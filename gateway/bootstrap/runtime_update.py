"""
Dernière release officielle de llama.cpp, et contrôles avant de basculer dessus.

`runtime update` suit la dernière release `bNNNNN` publiée par ggml-org au lieu
du tag épinglé (`runtime_pins`, qui reste le socle de `setup`/`runtime install`
et le plancher de sécurité). Ce module ne télécharge aucune archive et ne lance
rien : il dit QUELLE release, avec QUELLES empreintes, et si les commandes que
la gateway produit passent le `--help` du nouveau binaire. `quickstart_cli`
orchestre (installation à côté, bascule, redémarrage, retour arrière).

Confiance
---------
- Une seule origine : l'API GitHub du dépôt `ggml-org/llama.cpp`, URL fixe, sans
  jeton. Toute redirection hors de `api.github.com` est refusée.
- Taille et SHA-256 de chaque archive viennent du champ `digest` que GitHub
  calcule à la publication (le même que celui relevé à la main pour le pin) ;
  l'URL de téléchargement doit être exactement celle du tag, sur github.com.
- Contraintes de build (glibc, pilote, compute capability) : reprises de la
  table épinglée, backend par backend. Le workflow de release peut changer :
  le binaire posé est donc vérifié SUR L'HÔTE (version, `--list-devices`,
  flags) avant toute bascule — un binaire qui ne tourne pas n'est jamais actif.
- Jamais en dessous du build épinglé : c'est le plancher LLAMA_SERVER_MIN_BUILD.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import downloader
from .llama_flags import FlagTable, check_argv, parse_help
from .runtime_pins import (
    PINS,
    RELEASE_BUILD,
    RELEASE_REPOSITORY,
    RELEASE_TAG,
    Asset,
    Release,
    RuntimePin,
)

API_ROOT = "https://api.github.com/repos/ggml-org/llama.cpp"
# Les builds sont publiés plusieurs fois par jour : 30 releases couvrent
# largement une archive manquante sur les plus récentes.
RELEASES_URL = f"{API_ROOT}/releases?per_page=30"
API_HOST = "api.github.com"
MAX_API_BYTES = 16 * 1024 * 1024
MAX_REDIRECTS = 3
# Une archive CUDA pèse moins d'1 Gio aujourd'hui : au-delà, c'est suspect.
MAX_ASSET_BYTES = 4 * 1024 ** 3
_API_HEADERS = {
    "Accept": "application/vnd.github+json",
    "Accept-Encoding": "identity",
    "X-GitHub-Api-Version": "2022-11-28",
    # GitHub refuse les requêtes sans User-Agent ; nom générique, rien de l'hôte.
    "User-Agent": "EVARuntime",
}

_TAG_RE = re.compile(r"^b(\d{1,9})$")
_DIGEST_RE = re.compile(r"^sha256:([0-9a-f]{64})$")
_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")


class UpdateError(RuntimeError):
    """Résolution impossible ; le message s'adresse à l'opérateur."""


@dataclass(frozen=True)
class LatestRelease:
    """Une release publiée et la table de binaires qu'on en dérive."""
    release: Release
    published_at: str
    pins: tuple[RuntimePin, ...]


# ── API GitHub ────────────────────────────────────────────────────────────────

def _header(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


async def _get_json(url: str, transport: downloader.HttpTransport) -> Any:
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        try:
            response = await transport.open(current, _API_HEADERS)
        except downloader.DownloadError as exc:
            raise UpdateError(f"API GitHub injoignable : {exc}") from exc
        try:
            if response.status in (301, 302, 307, 308):
                target = urllib.parse.urlsplit(
                    urllib.parse.urljoin(current, _header(response.headers, "location") or "")
                )
                if target.scheme != "https" or target.hostname != API_HOST:
                    raise UpdateError("redirection inattendue de l'API GitHub")
                current = target.geturl()
                continue
            if response.status in (403, 429):
                remaining = _header(response.headers, "x-ratelimit-remaining")
                if response.status == 429 or remaining == "0":
                    retry_after = _header(response.headers, "retry-after")
                    if retry_after and retry_after.isdigit():
                        detail = f" — réessayez dans {retry_after} s"
                    else:
                        detail = " — réessayez dans une heure"
                    raise UpdateError(
                        f"API GitHub : quota de requêtes anonymes atteint (HTTP {response.status}){detail}"
                    )
                raise UpdateError("API GitHub : accès refusé (HTTP 403)")
            if response.status != 200:
                raise UpdateError(f"API GitHub : HTTP {response.status} sur {current}")
            body = bytearray()
            async for block in response.chunks():
                body += block
                if len(body) > MAX_API_BYTES:
                    raise UpdateError("réponse de l'API GitHub trop volumineuse")
        finally:
            await response.close()
        try:
            return json.loads(bytes(body))
        except ValueError as exc:
            raise UpdateError("réponse illisible de l'API GitHub") from exc
    raise UpdateError("trop de redirections de l'API GitHub")


def _expected_name(pinned_name: str, tag: str) -> str:
    """`llama-b13468-bin-ubuntu-x64.tar.gz` → même archive pour `tag`."""
    marker = f"-{RELEASE_TAG}-bin-"
    if marker not in pinned_name:
        raise AssertionError(f"archive épinglée sans « {marker} » : {pinned_name}")
    return pinned_name.replace(marker, f"-{tag}-bin-")


def _published_assets(document: Mapping[str, Any], tag: str) -> dict[str, tuple[int, str]]:
    """Archives prêtes d'une release : nom → (taille, sha256). Les autres sont ignorées."""
    found: dict[str, tuple[int, str]] = {}
    assets = document.get("assets")
    if not isinstance(assets, list):
        return found
    for asset in assets:
        if not isinstance(asset, dict) or asset.get("state") != "uploaded":
            continue
        name, size, digest = asset.get("name"), asset.get("size"), asset.get("digest")
        if not isinstance(name, str) or not isinstance(digest, str):
            continue
        if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= MAX_ASSET_BYTES:
            continue
        match = _DIGEST_RE.match(digest)
        expected_url = f"{RELEASE_REPOSITORY}/releases/download/{tag}/{name}"
        if match is None or asset.get("browser_download_url") != expected_url:
            continue
        found[name] = (size, match.group(1))
    return found


def derive_pins(release: Release, published: Mapping[str, tuple[int, str]]) -> tuple[RuntimePin, ...]:
    """
    La table épinglée transposée à `release` : mêmes backends et contraintes,
    archives de la nouvelle release. Un backend dont une archive manque (renommée,
    pas encore publiée) est absent de la table.
    """
    pins: list[RuntimePin] = []
    for pin in PINS:
        assets: list[Asset] = []
        for asset in pin.assets:
            name = _expected_name(asset.name, release.tag)
            if name not in published:
                break
            size, sha256 = published[name]
            assets.append(Asset(name=name, size=size, sha256=sha256, tag=release.tag))
        else:
            pins.append(replace(pin, assets=tuple(assets), release=release))
    return tuple(pins)


def candidate_releases(documents: Any) -> list[tuple[int, str, str, Mapping[str, Any]]]:
    """(build, tag, date, document) des releases `bNNNNN` publiées, du plus récent au plus ancien."""
    if not isinstance(documents, list):
        raise UpdateError("réponse inattendue de l'API GitHub (liste de releases attendue)")
    found = []
    for document in documents:
        if not isinstance(document, dict) or document.get("draft"):
            continue
        tag = document.get("tag_name")
        match = _TAG_RE.match(tag) if isinstance(tag, str) else None
        if match is None:
            continue   # « v1.2.0 » & co : pas une release de build
        published_at = document.get("published_at")
        found.append((int(match.group(1)), tag, published_at if isinstance(published_at, str) else "", document))
    found.sort(key=lambda item: item[0], reverse=True)
    return found


async def tag_commit(tag: str, transport: downloader.HttpTransport) -> str:
    """SHA-1 du commit désigné par le tag (tag léger, comme ceux de llama.cpp)."""
    if not _TAG_RE.match(tag):
        raise UpdateError(f"tag inattendu : {tag!r}")
    document = await _get_json(f"{API_ROOT}/git/ref/tags/{tag}", transport)
    target = document.get("object") if isinstance(document, dict) else None
    sha = target.get("sha") if isinstance(target, dict) else None
    if not isinstance(target, dict) or target.get("type") != "commit" or not isinstance(sha, str):
        raise UpdateError(f"le tag {tag} ne désigne pas directement un commit")
    if not _SHA1_RE.match(sha):
        raise UpdateError(f"commit illisible pour le tag {tag}")
    return sha


async def latest_releases(
    transport: downloader.HttpTransport, *, limit: int = 5,
) -> list[LatestRelease]:
    """
    Les releases `bNNNNN` les plus récentes, au moins aussi récentes que le pin,
    avec leur table de binaires. Sans commit (un appel de plus par release) :
    `with_commit` le complète pour la seule release retenue.
    """
    found: list[LatestRelease] = []
    for build, tag, published_at, document in candidate_releases(await _get_json(RELEASES_URL, transport)):
        if build < RELEASE_BUILD or len(found) >= limit:
            break
        release = Release(tag, build, "")
        found.append(LatestRelease(release, published_at, derive_pins(release, _published_assets(document, tag))))
    if not found:
        raise UpdateError("aucune release llama.cpp bNNNNN publiée sur GitHub à partir du build épinglé")
    return found


async def with_commit(latest: LatestRelease, transport: downloader.HttpTransport) -> LatestRelease:
    release = replace(latest.release, commit=await tag_commit(latest.release.tag, transport))
    return LatestRelease(
        release, latest.published_at, tuple(replace(pin, release=release) for pin in latest.pins),
    )


# ── Compatibilité des flags ───────────────────────────────────────────────────

def flag_problems(help_text: str, models: Iterable[Any]) -> list[str]:
    """
    Problèmes des commandes llama-server de `models` face au `--help` d'un binaire.

    Même garde-fou que `tests/test_llama_server_flags_pinned.py`, mais contre le
    binaire réellement posé et les modèles réellement enregistrés : un flag
    retiré par la nouvelle version empêcherait ces modèles de démarrer.
    """
    try:
        table: FlagTable = parse_help(help_text)
    except ValueError as exc:
        return [f"sortie --help illisible : {exc}"]
    problems: list[str] = []
    for model in models:
        argv = model.build_llama_cmd(Path("llama-server"), "127.0.0.1", 8081, Path("/dev/null"))[1:]
        problems.extend(f"{model.id} : {problem}" for problem in check_argv(argv, table))
    return problems


def describe_backends(pins: Sequence[RuntimePin]) -> str:
    return ", ".join(sorted({f"{pin.backend}/{pin.arch}" for pin in pins})) or "aucun"
