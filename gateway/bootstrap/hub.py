"""
Modèles hors catalogue : d'une référence Hugging Face à une entrée téléchargeable.

`evaruntime setup --model Qwen/Qwen3.5-0.8B` ou `evaruntime models pull
org/nom[:quantisation]` passent par ici. Le module lit l'API publique du Hub,
choisit un GGUF et rend une `catalog.CatalogEntry` : licence, téléchargement
vérifié, enregistrement et recette du premier token restent ceux du catalogue.

Ce que cette entrée garantit, et ce qu'elle ne garantit pas
-----------------------------------------------------------
- La révision (commit de 40 hexadécimaux) et le SHA-256 de chaque fichier sont
  relevés au moment de la résolution, puis imposés au téléchargement. Le fichier
  servi est donc celui que le Hub annonçait, et il ne change plus ensuite.
- Personne n'a REVU ces valeurs, contrairement à celles de `catalog.yaml` : c'est
  une confiance au premier usage, et la CLI le dit à l'opérateur.
- La licence est celle que déclarent les model cards. Inconnue de
  `catalog._LICENSES`, elle devient « other » : non permissive, donc jamais
  acceptée par `--yes`.

Choix du dépôt GGUF
-------------------
Un dépôt qui contient des GGUF est pris tel quel. Un dépôt de modèle de base
(safetensors) n'en contient pas : seules deux conversions sont alors retenues
d'office, celle du même éditeur (`org/nom-GGUF`) puis celle de `ggml-org`, les
mainteneurs de llama.cpp. Les autres conversions du Hub sont listées, jamais
choisies : le compteur de téléchargements d'un dépôt tiers n'est pas une preuve.

Tout champ lu dans une réponse du Hub est validé avant de servir : il entre dans
des URL, des noms de fichiers et l'affichage du terminal. Aucun jeton n'est
envoyé ; un dépôt privé ou gated est refusé.

Vision : le projecteur multimodal (mmproj)
------------------------------------------
Les projecteurs publiés dans le dépôt sont listés à part (`RepoInfo.projectors`),
jamais retenus par `resolve` : c'est l'appelant qui demande la vision
(`with_projector`). Le projecteur rejoint alors l'ensemble indivisible des
poids : même révision, SHA-256 imposé, rôle `mmproj` que `registry_writer`
inscrit en `mmproj_path` et `mmproj_sha256`, capability `vision`. Son nom publié
est souvent générique (`mmproj-F16.gguf`) : écrit à plat, il est préfixé du
dépôt pour que deux modèles vision cohabitent. Avant tout téléchargement, son
en-tête distant est confronté à celui du modèle texte (`check_projector`) :
llama.cpp refuse un projecteur dont la dimension de sortie diffère de
`embedding_length`. Une entrée du catalogue reste celle du catalogue.
"""
from __future__ import annotations

import http.client
import json
import math
import re
import urllib.parse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from . import catalog as catalog_mod
from . import downloader, gguf_meta, public_https

DEFAULT_ENDPOINT = downloader.DEFAULT_ENDPOINT
API_TIMEOUT_SECONDS = 30.0
MAX_API_BYTES = 8 * 1024 * 1024
MAX_REDIRECTS = 3

# Convertisseurs retenus d'office quand le dépôt demandé ne contient pas de GGUF.
TRUSTED_CONVERTERS: tuple[str, ...] = ("ggml-org",)

# Sans quantisation demandée : la première présente, sinon la plus petite.
QUANT_PREFERENCE: tuple[str, ...] = (
    "Q4_K_M", "Q4_K_S", "Q4_0", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "MXFP4",
)

DEFAULT_CTX_SIZE = 8192
ESTIMATION_ROUGH = "file_size"

_GIB = 1024 ** 3
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_SELECTOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}\.gguf$")
# Sous-dossier d'un dépôt (`UD-Q4_K_XL/`, `BF16/`) : un nom simple par niveau, peu de niveaux.
_FOLDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
MAX_FOLDER_DEPTH = 3
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})$")
_QUANT_RE = re.compile(
    r"(?:^|[-._])((?:I?Q\d+(?:_[A-Z0-9]+)*)|BF16|F16|F32|MXFP4(?:_[A-Z0-9]+)*)$", re.IGNORECASE,
)
_URL_PREFIXES = ("https://huggingface.co/", "https://hf.co/", "huggingface.co/", "hf.co/")
# Projecteur multimodal, matrice d'importance, modèle de brouillon DFlash : pas des poids à servir.
_AUXILIARY_MARKERS = ("mmproj", "imatrix", "dflash")
# Le projecteur, lui, accompagne les poids quand l'opérateur veut la vision.
_PROJECTOR_MARKER = "mmproj"
# Sans choix explicite : le plus fidèle des formats courants, puis le plus compact.
# Un projecteur quantisé plus bas abîme la lecture des images pour peu de mémoire gagnée.
PROJECTOR_PREFERENCE: tuple[str, ...] = ("F16", "BF16", "Q8_0", "F32")
# Au-delà, un dépôt qui publie des dizaines de projecteurs n'est pas un modèle vision ordinaire.
MAX_PROJECTORS = 8
_EMBEDDING_TASKS = frozenset({"feature-extraction", "sentence-similarity", "text-ranking"})
_API_HEADERS = {"Accept": "application/json", "Accept-Encoding": "identity"}


class HubError(RuntimeError):
    """La référence ne peut pas devenir une entrée téléchargeable. `exit_code` : 1 (état du Hub) ou 2 (usage)."""

    exit_code = 1


class InvalidReference(HubError):
    exit_code = 2


class NotFound(HubError):
    pass


class HubUnavailable(HubError):
    """Le Hub n'a pas répondu, ou pas utilement (réseau, HTTP 5xx) : réessayer plus tard peut suffire."""


class NoConversion(HubError):
    """Dépôt sans GGUF et sans conversion retenue d'office. `candidates` : conversions tierces déclarées."""

    def __init__(self, summary: str, candidates: tuple[str, ...]) -> None:
        message = summary
        if candidates:
            message += (
                " Conversions de tiers déclarées sur Hugging Face, non vérifiées par EVARuntime : "
                + ", ".join(candidates) + ". Pour en utiliser une, désignez-la explicitement."
            )
        super().__init__(message)
        self.summary = summary
        self.candidates = candidates


# ── Référence ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HubReference:
    repo_id: str
    selector: str | None = None     # quantisation (« Q8_0 ») ou nom de fichier GGUF

    def __str__(self) -> str:
        return self.repo_id + (f":{self.selector}" if self.selector else "")


def looks_like_reference(text: str) -> bool:
    """Un identifiant de catalogue ne contient jamais « / » ; une référence du Hub, toujours."""
    return "/" in text


def parse_reference(text: str) -> HubReference:
    """`org/nom`, `org/nom:Q8_0`, `org/nom:fichier.gguf` ou l'URL de la page du dépôt."""
    raw = text.strip()
    for prefix in _URL_PREFIXES:
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix):]
            break
    raw = raw.split("?", 1)[0].split("#", 1)[0].strip("/")
    path, _, selector = raw.partition(":")
    parts = path.split("/")
    # URL d'un fichier : org/nom/blob/main/[dossier/]fichier.gguf.
    if not selector and len(parts) >= 5 and parts[2] in ("blob", "resolve") and parts[-1].endswith(".gguf"):
        selector = parts[-1]
    # URL d'un dossier : org/nom/tree/main/UD-Q4_K_XL — le dossier désigne la quantisation.
    if not selector and len(parts) >= 5 and parts[2] == "tree":
        selector = parts[-1]
    repo_id = "/".join(parts[:2])
    if len(parts) > 2 and parts[2] not in ("tree", "blob", "resolve"):
        repo_id = path
    if not _REPO_RE.match(repo_id) or ".." in repo_id:
        raise InvalidReference(
            f"« {text.strip()} » n'est pas une référence Hugging Face : attendu org/nom, "
            "org/nom:quantisation ou l'URL du dépôt"
        )
    if selector and not _SELECTOR_RE.match(selector):
        raise InvalidReference(f"quantisation ou fichier illisible dans « {text.strip()} »")
    return HubReference(repo_id, selector or None)


# ── Dépôt lu sur le Hub ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class Variant:
    """Une quantisation : un GGUF, ou la série complète de ses shards."""
    label: str
    files: tuple[catalog_mod.CatalogFile, ...]

    @property
    def total_bytes(self) -> int:
        return sum(item.size_bytes or 0 for item in self.files)

    @property
    def primary_name(self) -> str:
        return self.files[0].name

    @property
    def folder(self) -> str | None:
        """Le sous-dossier du dépôt qui la range (`UD-Q4_K_XL`), ou None à la racine."""
        path = self.files[0].source_path
        return path.rsplit("/", 2)[-2] if path and "/" in path else None


@dataclass(frozen=True)
class Projector:
    """
    Un projecteur multimodal (`mmproj`) publié dans le dépôt : ce qui donne la vue au modèle.

    `file.name` est le nom écrit sur disque, préfixé du dépôt : beaucoup
    d'éditeurs publient un nom générique (`mmproj-F16.gguf`, `mmproj-model-f16.gguf`)
    et tout atterrit à plat dans le répertoire des modèles. Sans préfixe, le
    projecteur d'un second modèle serait refusé comme « fichier divergent ».
    `file.source_path` garde son chemin dans le dépôt, pour l'URL.
    """
    label: str
    file: catalog_mod.CatalogFile

    @property
    def size_bytes(self) -> int:
        return self.file.size_bytes or 0

    @property
    def remote_name(self) -> str:
        return self.file.remote_path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class RepoInfo:
    repo_id: str
    revision: str
    restricted: str | None          # « gated », « privé », « désactivé » : pourquoi il est refusé
    license_raw: str | None
    license_name: str | None
    license_link: str | None
    base_models: tuple[str, ...]
    tags: tuple[str, ...]
    task: str | None
    context_length: int | None
    variants: tuple[Variant, ...]
    gguf_files: int                 # GGUF listés par le Hub, utilisables ou non
    projectors: tuple[Projector, ...] = ()

    @property
    def owner(self) -> str:
        return self.repo_id.split("/", 1)[0]

    @property
    def name(self) -> str:
        return self.repo_id.split("/", 1)[1]


def _text(value: Any, limit: int = 120) -> str | None:
    """Chaîne du Hub rendue affichable : imprimable, bornée. Elle finit sur un terminal."""
    if isinstance(value, list):
        value = value[0] if value else None
    if not isinstance(value, str):
        return None
    cleaned = "".join(ch for ch in value if ch.isprintable()).strip()
    return cleaned[:limit] or None


def _repo_ids(value: Any) -> tuple[str, ...]:
    items = value if isinstance(value, list) else [value]
    return tuple(i for i in items if isinstance(i, str) and _REPO_RE.match(i) and ".." not in i)


def _https_url(value: Any) -> str | None:
    text = _text(value, 300)
    if text is None or " " in text:
        return None
    parts = urllib.parse.urlsplit(text)
    return text if parts.scheme == "https" and parts.hostname else None


def _positive_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _auxiliary(item: catalog_mod.CatalogFile) -> bool:
    """Tête MTP (`mtp-…`, dossier `MTP/`), projecteur, matrice d'importance ou brouillon : écarté."""
    segments = item.remote_path.lower().split("/")
    if any(segment == "mtp" or segment.startswith("mtp-") for segment in segments):
        return True
    return any(marker in segment for segment in segments for marker in _AUXILIARY_MARKERS)


def _variants(files: Sequence[catalog_mod.CatalogFile]) -> tuple[Variant, ...]:
    kept = [item for item in files if not _auxiliary(item)]
    # Les fichiers d'un dépôt atterrissent tous à plat dans le même répertoire local :
    # un même nom dans deux dossiers (casse ignorée, comme sous macOS) est ambigu, donc écarté.
    names = Counter(item.name.lower() for item in kept)
    singles: list[catalog_mod.CatalogFile] = []
    series: dict[str, list[catalog_mod.CatalogFile]] = {}
    for item in kept:
        if names[item.name.lower()] > 1:
            continue
        shard = _SHARD_RE.match(item.name[: -len(".gguf")])
        if shard:
            series.setdefault(shard.group("stem"), []).append(replace(item, role="weights_shard"))
        else:
            singles.append(item)

    groups: list[tuple[str, tuple[catalog_mod.CatalogFile, ...]]] = [
        (item.name[: -len(".gguf")], (item,)) for item in singles
    ]
    for stem, shards in series.items():
        ordered = tuple(sorted(shards, key=lambda f: f.name))
        try:
            catalog_mod.FileSet(files=ordered)      # série complète et contiguë, ou rien
        except catalog_mod.CatalogError:
            continue
        groups.append((stem, ordered))

    variants: list[Variant] = []
    seen: set[str] = set()
    for stem, members in sorted(groups, key=lambda g: g[0].lower()):
        match = _QUANT_RE.search(stem)
        label = match.group(1).upper() if match else stem
        if label in seen:
            label = stem                            # deux fichiers de même quantisation : le nom tranche
        seen.add(label)
        variants.append(Variant(label, members))
    return tuple(variants)


def _is_projector(item: catalog_mod.CatalogFile) -> bool:
    segments = item.remote_path.lower().split("/")
    if any(segment == "mtp" or segment.startswith("mtp-") for segment in segments):
        return False
    return any(_PROJECTOR_MARKER in segment for segment in segments)


def projector_local_name(repo_id: str, remote_name: str) -> str:
    """
    Nom sur disque d'un projecteur : `<éditeur>-<dépôt>-<nom distant>`.

    Le nom distant reste le suffixe exact (le téléchargeur le vérifie) ; le
    préfixe est raccourci pour rester sous la limite d'un nom de fichier GGUF.
    """
    owner, _, name = repo_id.partition("/")
    # `_FILE_RE` : 200 caractères au plus avant « .gguf », séparateur compris.
    room = 204 - len(remote_name)
    prefix = _slug(f"{owner}-{name}", room) if room > 0 else ""
    local = f"{prefix}-{remote_name}" if prefix else remote_name
    return local if _FILE_RE.match(local) else remote_name


def _projectors(files: Sequence[catalog_mod.CatalogFile], repo_id: str) -> tuple[Projector, ...]:
    found = [item for item in files if _is_projector(item)]
    # Même nom dans deux dossiers (casse ignorée) : ambigu, comme pour les poids.
    names = Counter(item.name.lower() for item in found)
    projectors: list[Projector] = []
    seen: set[str] = set()
    for item in sorted(found, key=lambda f: f.name.lower()):
        if names[item.name.lower()] > 1:
            continue
        stem = item.name[: -len(".gguf")]
        match = _QUANT_RE.search(stem)
        label = match.group(1).upper() if match else stem
        if label in seen:
            label = stem
        seen.add(label)
        projectors.append(Projector(label, replace(
            item, role="mmproj", name=projector_local_name(repo_id, item.name), source_path=item.remote_path,
        )))
    return tuple(projectors[:MAX_PROJECTORS])


def parse_model_info(document: Any) -> RepoInfo:
    """Réponse de `/api/models/<dépôt>?blobs=true`, validée champ par champ."""
    if not isinstance(document, Mapping):
        raise HubError("réponse inattendue de l'API Hugging Face")
    repo_id = document.get("id")
    revision = document.get("sha")
    if not isinstance(repo_id, str) or not _REPO_RE.match(repo_id) or ".." in repo_id:
        raise HubError("l'API Hugging Face a rendu un identifiant de dépôt illisible")
    if not isinstance(revision, str) or not _REVISION_RE.match(revision):
        raise HubError(f"« {repo_id} » : révision absente ou illisible, rien ne peut être épinglé")

    restricted = None
    if document.get("private") is True:
        restricted = "privé"
    elif document.get("disabled") is True:
        restricted = "désactivé"
    elif document.get("gated") is not False:
        restricted = "gated"

    card = document.get("cardData")
    card = card if isinstance(card, Mapping) else {}
    gguf = document.get("gguf")
    gguf = gguf if isinstance(gguf, Mapping) else {}
    tags = document.get("tags")

    files: list[catalog_mod.CatalogFile] = []
    gguf_files = 0
    siblings = document.get("siblings")
    for sibling in siblings if isinstance(siblings, list) else []:
        path = sibling.get("rfilename") if isinstance(sibling, Mapping) else None
        if not isinstance(path, str) or not path.endswith(".gguf"):
            continue
        gguf_files += 1
        *folders, name = path.split("/")
        if len(folders) > MAX_FOLDER_DEPTH or not all(
            _FOLDER_RE.match(folder) and ".." not in folder for folder in folders
        ):
            continue                                # chemin qui n'est pas une suite de noms simples
        lfs = sibling.get("lfs")
        lfs = lfs if isinstance(lfs, Mapping) else {}
        sha256, size = lfs.get("sha256"), _positive_int(lfs.get("size"))
        if not _FILE_RE.match(name) or not isinstance(sha256, str) or not _SHA256_RE.match(sha256) or size is None:
            continue                                # ni nom sûr, ni empreinte : inutilisable
        files.append(catalog_mod.CatalogFile(
            name=name, role="weights", sha256=sha256, size_bytes=size,
            source_path=path if folders else None,
        ))

    return RepoInfo(
        repo_id=repo_id,
        revision=revision,
        restricted=restricted,
        license_raw=_text(card.get("license"), 64),
        license_name=_text(card.get("license_name")),
        license_link=_https_url(card.get("license_link")),
        base_models=_repo_ids(card.get("base_model")),
        tags=tuple(t for t in tags if isinstance(t, str)) if isinstance(tags, list) else (),
        task=_text(document.get("pipeline_tag"), 64),
        context_length=_positive_int(gguf.get("context_length")),
        variants=_variants(files),
        gguf_files=gguf_files,
        projectors=_projectors(files, repo_id),
    )


# ── API publique du Hub ───────────────────────────────────────────────────────

async def _get_json(url: str, transport: downloader.HttpTransport) -> tuple[int, Any]:
    """GET sans jeton. Redirections suivies sur le même hôte seulement (dépôt renommé, casse)."""
    origin = urllib.parse.urlsplit(url)
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        try:
            response = await transport.open(current, _API_HEADERS)
        except downloader.DownloadError as exc:
            raise HubUnavailable(f"Hugging Face injoignable : {exc}") from exc
        try:
            if response.status in (301, 302, 303, 307, 308):
                target = urllib.parse.urlsplit(
                    urllib.parse.urljoin(current, response.headers.get("location") or "")
                )
                if target.scheme != "https" or target.hostname != origin.hostname:
                    raise HubError("redirection inattendue de l'API Hugging Face")
                current = target._replace(query=target.query or origin.query).geturl()
                continue
            if response.status != 200:
                return response.status, None
            body = bytearray()
            async for block in response.chunks():
                body += block
                if len(body) > MAX_API_BYTES:
                    raise HubError("réponse de l'API Hugging Face trop volumineuse")
        finally:
            await response.close()
        try:
            return 200, json.loads(bytes(body))
        except ValueError as exc:
            raise HubError("réponse illisible de l'API Hugging Face") from exc
    raise HubError("trop de redirections de l'API Hugging Face")


async def _model_info(repo_id: str, transport: downloader.HttpTransport, endpoint: str) -> RepoInfo | None:
    """None si le dépôt n'existe pas (le Hub répond 401 à un dépôt absent ou privé)."""
    status, document = await _get_json(f"{endpoint.rstrip('/')}/api/models/{repo_id}?blobs=true", transport)
    if status in (401, 403, 404):
        return None
    if status != 200:
        raise HubUnavailable(f"Hugging Face a répondu HTTP {status} pour « {repo_id} » : réessayez plus tard")
    return parse_model_info(document)


def _converts(candidate: RepoInfo, base: RepoInfo) -> bool:
    wanted = base.repo_id.lower()
    declared = {b.lower() for b in candidate.base_models}
    declared |= {t.rsplit(":", 1)[-1].lower() for t in candidate.tags if t.startswith("base_model:")}
    return wanted in declared


async def _trusted_conversion(
    base: RepoInfo, transport: downloader.HttpTransport, endpoint: str,
) -> tuple[RepoInfo | None, tuple[str, ...]]:
    owners = (base.owner,) + tuple(o for o in TRUSTED_CONVERTERS if o.lower() != base.owner.lower())
    tried: list[str] = []
    for owner in owners:
        repo_id = f"{owner}/{base.name}-GGUF"
        tried.append(repo_id)
        candidate = await _model_info(repo_id, transport, endpoint)
        if candidate is None or not candidate.variants or candidate.restricted:
            continue
        # Un tiers, même de confiance, doit déclarer qu'il convertit CE modèle.
        if owner != base.owner and not _converts(candidate, base):
            continue
        return candidate, tuple(tried)
    return None, tuple(tried)


async def _community_conversions(
    base: RepoInfo, transport: downloader.HttpTransport, endpoint: str, limit: int = 5,
) -> tuple[str, ...]:
    """Conversions GGUF déclarées par des tiers. Indicatif : un échec de cette recherche n'est pas une erreur."""
    relation = urllib.parse.quote(f"base_model:quantized:{base.repo_id}", safe="")
    url = f"{endpoint.rstrip('/')}/api/models?filter={relation}&sort=downloads&direction=-1&limit=40"
    try:
        status, document = await _get_json(url, transport)
    except HubError:
        return ()
    if status != 200 or not isinstance(document, list):
        return ()
    found: list[str] = []
    for item in document:
        if not isinstance(item, Mapping):
            continue
        repo_id, tags = item.get("id"), item.get("tags")
        if not isinstance(tags, list) or "gguf" not in tags:
            continue
        if not _repo_ids(repo_id) or item.get("gated") or item.get("private"):
            continue
        found.append(str(repo_id))
    return tuple(found[:limit])


# ── Choix de la quantisation ──────────────────────────────────────────────────

def pick_variant(variants: Sequence[Variant], selector: str | None, repo_id: str) -> Variant:
    """
    La quantisation désignée : son libellé (`Q4_K_XL`), le nom de son premier
    fichier, ou son sous-dossier (`UD-Q4_K_XL`, la forme que propose Hugging
    Face pour llama.cpp). Sans sélecteur : la préférée présente, sinon la plus petite.
    """
    if selector:
        wanted = selector.lower()
        for variant in variants:
            if wanted in (variant.label.lower(), variant.primary_name.lower(), (variant.folder or "").lower()):
                return variant
        raise HubError(
            f"« {selector} » n'existe pas dans {repo_id}. Disponibles : "
            + ", ".join(v.label for v in variants)
        )
    by_label = {variant.label: variant for variant in variants}
    for label in QUANT_PREFERENCE:
        if label in by_label:
            return by_label[label]
    return min(variants, key=lambda v: (v.total_bytes, v.label))


def pick_projector(projectors: Sequence[Projector], selector: str | None, repo_id: str) -> Projector:
    """
    Le projecteur désigné (libellé `F16` ou nom de fichier dans le dépôt).

    Sans sélecteur : le premier présent de `PROJECTOR_PREFERENCE`, sinon le plus petit.
    """
    if not projectors:
        raise HubError(
            f"« {repo_id} » ne publie aucun projecteur multimodal (mmproj) : "
            "la vision n'est pas disponible depuis ce dépôt"
        )
    if selector:
        wanted = selector.lower()
        for projector in projectors:
            if wanted in (projector.label.lower(), projector.remote_name.lower()):
                return projector
        raise HubError(
            f"projecteur « {selector} » absent de {repo_id}. Disponibles : "
            + ", ".join(p.label for p in projectors)
        )
    by_label = {projector.label: projector for projector in projectors}
    for label in PROJECTOR_PREFERENCE:
        if label in by_label:
            return by_label[label]
    return min(projectors, key=lambda p: (p.size_bytes, p.label))


def rough_estimate_gb(total_bytes: int) -> float:
    """
    Mémoire estimée sans en-tête GGUF : (poids × 1,1 + 1 Gio) × 1,2.

    Le cache KV dépend de dimensions que seul l'en-tête GGUF donne ; 10 % des
    poids en tiennent lieu quand `probe_header` n'a rien pu lire, jusqu'à ce que
    `quickstart.refine_estimate` relise le fichier vérifié.
    """
    return math.ceil((total_bytes * 1.1 + _GIB) * 1.2 / _GIB * 10) / 10


# ── Dimensionnement avant téléchargement ──────────────────────────────────────
#
# Toutes les quantisations d'un dépôt partagent l'architecture : couches, têtes
# KV et dimension de tête, donc le coût du cache KV par token. Un seul en-tête,
# lu à distance sur les premiers mégaoctets d'un fichier, suffit à estimer
# chaque quantisation et chaque contexte, sans rien télécharger.

ESTIMATION_HEADER = "gguf_header"
# Mêmes postes que `quickstart.refine_estimate` et le catalogue : 1 Gio de
# surcoût runtime, puis 20 % de marge sur le total.
RUNTIME_OVERHEAD_BYTES = _GIB
SAFETY_MARGIN = 0.20
# Paliers de lecture de l'en-tête distant : la plupart des métadonnées tiennent
# en 2 Mio ; un vocabulaire de 256 k tokens avec ses fusions approche 10 Mio.
HEADER_PROBE_STEPS: tuple[int, ...] = (2 * 1024 ** 2, 8 * 1024 ** 2, 24 * 1024 ** 2)
MIN_CTX_SIZE = 2048
CTX_STEP = 1024

# Poids non quantisés : jamais conseillés quand le dépôt publie autre chose.
# Ils doublent (au moins) la mémoire de Q8_0 et ralentissent le décodage, pour
# un gain de fidélité que Q8_0 rend déjà imperceptible.
UNQUANTIZED: frozenset[str] = frozenset({"F32", "F16", "BF16"})
# Moins de ~3 bits par poids : le modèle tient, mais sa qualité se dégrade nettement.
_DEGRADED_PREFIXES: tuple[str, ...] = ("IQ1", "IQ2", "Q2", "TQ1", "TQ2")


def degraded(label: str) -> bool:
    """Quantisation sous ~3 bits par poids : à n'utiliser que faute de mieux."""
    return label.upper().startswith(_DEGRADED_PREFIXES)


@dataclass(frozen=True)
class Sizing:
    """
    Ce qui dimensionne toutes les quantisations d'un dépôt : le coût KV d'un token.

    `kv_bytes_per_token` : cache K+V en f16 pour une séquence, d'après l'en-tête
    GGUF. None quand l'en-tête est illisible : l'estimation retombe alors sur
    `rough_estimate_gb`, et le contexte n'y change rien.
    """
    kv_bytes_per_token: int | None = None
    context_length: int | None = None
    architecture: str | None = None
    is_moe: bool = False
    # Dimension des embeddings du modèle texte : celle qu'un projecteur doit produire.
    embedding_length: int | None = None

    @property
    def basis(self) -> str:
        return ESTIMATION_HEADER if self.kv_bytes_per_token else ESTIMATION_ROUGH

    def estimate_gb(self, total_bytes: int, ctx_size: int, parallel: int = 1) -> float:
        """(poids + KV × contexte × slots + 1 Gio) × 1,2, arrondi au dixième supérieur."""
        if not self.kv_bytes_per_token:
            return rough_estimate_gb(total_bytes)
        kv = self.kv_bytes_per_token * ctx_size * parallel
        total = (total_bytes + kv + RUNTIME_OVERHEAD_BYTES) * (1 + SAFETY_MARGIN)
        return math.ceil(total / _GIB * 10) / 10

    def max_ctx_size(self, total_bytes: int, budget_gb: float, parallel: int = 1) -> int | None:
        """
        Le plus grand contexte (multiple de 1 024, borné par celui du modèle) qui tient.

        None quand le coût KV est inconnu ; 0 quand même `MIN_CTX_SIZE` ne tient pas.
        """
        if not self.kv_bytes_per_token:
            return None
        room = budget_gb * _GIB / (1 + SAFETY_MARGIN) - total_bytes - RUNTIME_OVERHEAD_BYTES
        tokens = int(max(room, 0) // (self.kv_bytes_per_token * parallel))
        if self.context_length:
            tokens = min(tokens, self.context_length)
        tokens -= tokens % CTX_STEP
        # L'arrondi au dixième de `estimate_gb` peut faire déborder le candidat.
        while tokens >= MIN_CTX_SIZE and self.estimate_gb(total_bytes, tokens, parallel) > budget_gb:
            tokens -= CTX_STEP
        return tokens if tokens >= MIN_CTX_SIZE else 0


def sizing_from_header(header: gguf_meta.GgufHeader) -> Sizing:
    estimate = gguf_meta.estimate_footprint(header, gguf_meta.EstimationInputs(
        ctx_size=1, parallel=1, cache_type_k="f16", cache_type_v="f16",
        runtime_overhead_bytes=RUNTIME_OVERHEAD_BYTES,
    ))
    return Sizing(
        kv_bytes_per_token=estimate.kv_cache_bytes or None,
        context_length=header.context_length,
        architecture=_text(header.architecture, 64),
        is_moe=header.is_moe,
        embedding_length=header.embedding_length,
    )


def sizing_of(header: gguf_meta.GgufHeader | None, source: RepoInfo) -> Sizing:
    """Le dimensionnement d'un dépôt : d'après son en-tête, sinon grossier (contexte du Hub)."""
    if header is None:
        return Sizing(context_length=source.context_length)
    sizing = sizing_from_header(header)
    if sizing.context_length is None and source.context_length:
        sizing = replace(sizing, context_length=source.context_length)
    return sizing


def default_ctx_size(sizing: Sizing, source: RepoInfo) -> int:
    """Le contexte servi par défaut : 8 192, ou moins si le modèle n'en déclare pas autant."""
    declared = sizing.context_length or source.context_length
    return min(declared or DEFAULT_CTX_SIZE, DEFAULT_CTX_SIZE)


def recommend_variant(
    variants: Sequence[Variant], sizing: Sizing, budget_gb: float, ctx_size: int,
) -> Variant | None:
    """
    La quantisation conseillée : la plus fidèle qui tient dans le budget à ce contexte.

    À modèle égal, plus de poids sur disque, c'est plus de bits par poids, donc
    plus de fidélité : la plus grosse qui tient l'emporte, Q8_0 au plus.
    F16/BF16/F32 ne sont retenus que si le dépôt ne publie rien d'autre. None :
    aucune ne tient.
    """
    quantized = [v for v in variants if v.label.upper() not in UNQUANTIZED]
    candidates = quantized or list(variants)
    fitting = [v for v in candidates if sizing.estimate_gb(v.total_bytes, ctx_size) <= budget_gb]
    if not fitting:
        return None
    return max(fitting, key=lambda v: (v.total_bytes, v.label))


async def _open_file(url: str, transport: downloader.HttpTransport, limit: int) -> downloader.HttpResponse:
    """
    GET des `limit` premiers octets d'un fichier du Hub, sans jeton.

    `resolve/` renvoie vers le CDN du Hub : chaque saut est revalidé (HTTPS,
    destination publique), comme dans le téléchargeur.
    """
    current = url
    for _ in range(downloader.MAX_REDIRECTS + 1):
        try:
            current = public_https.validate_url(current)
            response = await transport.open(
                current, {"Accept-Encoding": "identity", "Range": f"bytes=0-{limit - 1}"},
            )
        except (public_https.PublicHttpsError, downloader.DownloadError) as exc:
            raise HubUnavailable(f"en-tête GGUF illisible à distance : {exc}") from exc
        if response.status not in (301, 302, 303, 307, 308):
            return response
        location = response.headers.get("location")
        await response.close()
        if not location:
            raise HubUnavailable("redirection sans destination pendant la lecture de l'en-tête GGUF")
        current = urllib.parse.urljoin(current, location)
    raise HubUnavailable("trop de redirections pendant la lecture de l'en-tête GGUF")


async def probe_header(
    source: RepoInfo,
    variant: Variant,
    *,
    transport: downloader.HttpTransport | None = None,
    endpoint: str = DEFAULT_ENDPOINT,
    parse: Any = None,
) -> gguf_meta.GgufHeader | None:
    """
    En-tête GGUF du premier fichier d'une quantisation, lu sur ses premiers mégaoctets.

    Lecture par paliers (`HEADER_PROBE_STEPS`) : elle s'arrête dès que les
    métadonnées sont complètes. Rien n'est écrit sur disque. None si le Hub ne
    sert pas le fichier ou si l'en-tête ne tient pas dans le dernier palier :
    l'estimation grossière prend alors le relais, sans erreur.

    `parse` : l'analyse (CPU) de l'en-tête ; la gateway la pousse hors de sa
    boucle d'événements. Par défaut, `gguf_meta.parse_header_prefix`.
    """
    transport = transport or downloader.UrllibTransport(timeout=API_TIMEOUT_SECONDS)
    first = variant.files[0]
    size = first.size_bytes or 0
    limit = min(HEADER_PROBE_STEPS[-1], size) if size else HEADER_PROBE_STEPS[-1]
    url = (
        f"{endpoint.rstrip('/')}/{source.repo_id}/resolve/{source.revision}/"
        + urllib.parse.quote(first.remote_path)
    )
    label = f"{source.repo_id}/{first.remote_path}"

    async def attempt(data: bytes) -> gguf_meta.GgufHeader | None:
        try:
            if parse is None:
                return gguf_meta.parse_header_prefix(data, size or len(data), label)
            return await parse(data, size or len(data), label)
        except gguf_meta.GgufError:
            return None

    try:
        response = await _open_file(url, transport, limit)
    except HubUnavailable:
        return None
    try:
        if response.status not in (200, 206):
            return None
        body = bytearray()
        steps = [step for step in HEADER_PROBE_STEPS if step < limit] + [limit]
        async for block in response.chunks():
            body += block
            if len(body) < steps[0]:
                continue
            header = await attempt(bytes(body))
            if header is not None:
                return header
            while steps and len(body) >= steps[0]:
                steps.pop(0)
            if not steps:
                return None
        # Flux terminé avant le palier suivant : petit fichier, ou serveur avare.
        return await attempt(bytes(body)) if body else None
    except (downloader.DownloadError, OSError, http.client.HTTPException):
        # Coupure en cours de lecture : l'estimation grossière prend le relais.
        return None
    finally:
        await response.close()


# ── Projecteur multimodal : vérifié avant téléchargement ──────────────────────

PROJECTOR_COMPATIBLE = "compatible"
PROJECTOR_INCOMPATIBLE = "incompatible"
PROJECTOR_UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProjectorCheck:
    """
    Verdict sur un couple modèle texte + projecteur, établi sur les deux en-têtes distants.

    `incompatible` : llama-server refuserait de charger ce couple, ou le fichier
    ne donne pas la vue. `unknown` : un en-tête manque ou ne déclare pas la
    dimension ; llama-server tranchera au chargement.
    """
    status: str
    detail: str
    has_audio: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"compat": self.status, "detail": self.detail, "has_audio": self.has_audio}


def check_projector(header: gguf_meta.GgufHeader | None, text_embedding_length: int | None) -> ProjectorCheck:
    """Règle de llama.cpp (`mtmd`) : la dimension produite par le projecteur est celle du modèle texte."""
    if header is None:
        return ProjectorCheck(
            PROJECTOR_UNKNOWN,
            "en-tête du projecteur illisible à distance : compatibilité vérifiée seulement au chargement",
        )
    facts = header.projector
    if facts is None:
        return ProjectorCheck(
            PROJECTOR_INCOMPATIBLE,
            f"ce fichier n'est pas un projecteur multimodal (architecture {header.architecture or 'inconnue'})",
        )
    if facts.has_vision is False:
        return ProjectorCheck(
            PROJECTOR_INCOMPATIBLE, "projecteur sans encodeur d'images (audio seul) : il ne donne pas la vue",
            facts.has_audio,
        )
    dim = facts.projection_dim
    if dim and text_embedding_length and dim != text_embedding_length:
        return ProjectorCheck(
            PROJECTOR_INCOMPATIBLE,
            f"le projecteur produit des embeddings de {dim}, le modèle texte en attend {text_embedding_length} : "
            "llama-server refuserait de charger ce couple",
            facts.has_audio,
        )
    if dim and text_embedding_length:
        return ProjectorCheck(
            PROJECTOR_COMPATIBLE, f"dimension de projection {dim}, identique à celle du modèle texte",
            facts.has_audio,
        )
    return ProjectorCheck(
        PROJECTOR_UNKNOWN,
        "dimension de projection non déclarée (ou modèle texte illisible) : vérifiée seulement au chargement",
        facts.has_audio,
    )


async def probe_projector(
    source: RepoInfo,
    projector: Projector,
    *,
    transport: downloader.HttpTransport | None = None,
    endpoint: str = DEFAULT_ENDPOINT,
    parse: Any = None,
) -> gguf_meta.GgufHeader | None:
    """En-tête distant d'un projecteur (quelques kilo-octets de métadonnées, pas de vocabulaire)."""
    return await probe_header(
        source, Variant(projector.label, (projector.file,)), transport=transport, endpoint=endpoint, parse=parse,
    )


# ── Entrée ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Resolution:
    reference: HubReference
    source: RepoInfo                 # le dépôt GGUF retenu
    base: RepoInfo | None            # le modèle de base, quand il est connu
    variant: Variant
    entry: catalog_mod.CatalogEntry
    catalogued: bool                 # True : c'est une entrée revue de catalog.yaml
    recorded_on: str
    # Projecteur joint aux poids (vision) ; None : texte seul. Jamais choisi par
    # `resolve` : l'appelant le demande par `with_projector`.
    projector: Projector | None = None

    @property
    def converted(self) -> bool:
        """Le dépôt demandé ne contenait pas de GGUF : une conversion a été retenue à sa place."""
        return self.source.repo_id.lower() != self.reference.repo_id.lower()

    @property
    def pull_reference(self) -> str:
        return f"{self.source.repo_id}:{self.variant.label}"


def _slug(text: str, limit: int) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", text.lower())
    slug = re.sub(r"\.{2,}", ".", slug).strip("._-")
    return slug[:limit].strip("._-")


def _entry_id(variant: Variant, source: RepoInfo, catalog: catalog_mod.Catalog) -> str:
    stem = variant.primary_name[: -len(".gguf")]
    shard = _SHARD_RE.match(stem)
    base = _slug(shard.group("stem") if shard else stem, 63)
    if len(base) < 3:
        base = _slug(f"{source.name}-{base}", 63)
    if catalog.get(base) is None:
        return base
    # Même nom qu'une entrée revue, autre provenance : l'éditeur lève l'ambiguïté.
    suffix = "-" + _slug(source.owner, 20)
    candidate = base[: 63 - len(suffix)].strip("._-") + suffix
    if catalog.get(candidate) is not None:
        raise HubError(f"identifiant « {candidate} » déjà pris par le catalogue")
    return candidate


def _license(source: RepoInfo, base: RepoInfo | None, recorded_on: str) -> catalog_mod.LicenseBlock:
    notes = [
        f"Licences relevées sur les model cards Hugging Face le {recorded_on}, sans revue par "
        "EVARuntime : la mention d'une model card n'est pas une validation juridique."
    ]
    undeclared: list[str] = []

    def ref(repo: RepoInfo) -> catalog_mod.LicenseRef:
        license_id = catalog_mod.license_id_or_other(repo.license_raw)
        if license_id == "other":
            declared = repo.license_name or repo.license_raw or "aucune licence déclarée"
            undeclared.append(f"{repo.repo_id} : {declared}" + (f" ({repo.license_link})" if repo.license_link else ""))
        return catalog_mod.LicenseRef(
            id=license_id, repo_id=repo.repo_id,
            url=repo.license_link or f"https://huggingface.co/{repo.repo_id}",
        )

    fine_tune = ref(source)
    if base is not None:
        base_ref = ref(base)
        if base.restricted == "gated":
            notes.append(
                f"Le dépôt du modèle de base ({base.repo_id}) est gated : son éditeur exige une "
                "acceptation nominative."
            )
    elif source.base_models:
        base_ref = catalog_mod.LicenseRef(id="other", repo_id=source.base_models[0])
        undeclared.append(f"{source.base_models[0]} : modèle de base introuvable ou privé, licence non relevée")
    else:
        base_ref = fine_tune
        notes.append("Le dépôt ne déclare aucun modèle de base : sa licence vaut pour l'ensemble.")

    return catalog_mod.LicenseBlock(
        base_model=base_ref, fine_tune=fine_tune, gated=False,
        redistribution_allowed=base_ref.permissive and fine_tune.permissive,
        operator_acceptance_required=True,
        usage_terms=("Licence hors table EVARuntime — " + " ; ".join(undeclared)) if undeclared else None,
        notes=" ".join(notes),
    )


def _build(
    reference: HubReference, source: RepoInfo, base: RepoInfo | None, variant: Variant,
    catalog: catalog_mod.Catalog, recorded_on: str, projector: Projector | None = None,
) -> Resolution:
    # Même dépôt, même fichier qu'une entrée revue : c'est elle qui sert, avec sa
    # révision et son projecteur éventuel (le catalogue en décide, pas l'appelant).
    for known in catalog.entries:
        weights = sorted(f.name for f in known.files if f.role != "mmproj")
        if known.repo_id.lower() == source.repo_id.lower() and weights[0] == variant.primary_name:
            return Resolution(reference, source, base, variant, known, True, recorded_on)

    model_name = re.sub(r"-gguf$", "", source.name, flags=re.IGNORECASE)
    files = variant.files + ((projector.file,) if projector else ())
    total = variant.total_bytes + (projector.size_bytes if projector else 0)
    estimate = rough_estimate_gb(total)
    vision = f" + vision ({projector.label})" if projector else ""
    entry = catalog_mod.CatalogEntry(
        id=_entry_id(variant, source, catalog),
        family=_slug(model_name, 63) or "hors-catalogue",
        display_name=f"{model_name} — {variant.label}{vision}",
        description=f"Hors catalogue EVARuntime : {source.repo_id}, {variant.label}{vision}.",
        use_cases=("chat",),
        provider="huggingface",
        repo_id=source.repo_id,
        repo_url=f"https://huggingface.co/{source.repo_id}",
        revision=source.revision,
        revision_recorded_on=recorded_on,
        files=catalog_mod.FileSet(files=files),
        license=_license(source, base, recorded_on),
        runtime=catalog_mod.RuntimeBlock(
            min_llama_build=0,
            capabilities=("text_generation", "streaming") + (("vision",) if projector else ()),
            requires_mmproj=projector is not None,
            defaults=catalog_mod.RuntimeDefaults(
                ctx_size=min(source.context_length or DEFAULT_CTX_SIZE, DEFAULT_CTX_SIZE),
                parallel=1, cache_type_k="f16", cache_type_v="f16",
            ),
        ),
        resources=catalog_mod.ResourceEstimate(
            disk_gb=round(total / _GIB, 2),
            initial_vram_gb=estimate, initial_ram_gb=estimate,
            estimation_basis=ESTIMATION_ROUGH,
        ),
    )
    return Resolution(reference, source, base, variant, entry, False, recorded_on, projector)


def with_variant(resolution: Resolution, selector: str, catalog: catalog_mod.Catalog) -> Resolution:
    """La même résolution pour une autre quantisation du dépôt, sans nouvel appel réseau."""
    source = resolution.source
    variant = pick_variant(source.variants, selector, source.repo_id)
    return _build(
        resolution.reference, source, resolution.base, variant, catalog, resolution.recorded_on,
        resolution.projector,
    )


def with_projector(
    resolution: Resolution, projector: Projector | None, catalog: catalog_mod.Catalog,
) -> Resolution:
    """
    La même résolution avec (ou sans) projecteur multimodal, sans nouvel appel réseau.

    Avec : le projecteur rejoint l'ensemble indivisible des fichiers (même
    révision, SHA-256 imposé) et l'entrée déclare `vision`. Une entrée revue du
    catalogue reste celle du catalogue.
    """
    return _build(
        resolution.reference, resolution.source, resolution.base, resolution.variant, catalog,
        resolution.recorded_on, projector,
    )


async def resolve(
    reference: HubReference,
    catalog: catalog_mod.Catalog,
    *,
    transport: downloader.HttpTransport | None = None,
    endpoint: str = DEFAULT_ENDPOINT,
    today: str | None = None,
) -> Resolution:
    transport = transport or downloader.UrllibTransport(timeout=API_TIMEOUT_SECONDS)
    recorded_on = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    info = await _model_info(reference.repo_id, transport, endpoint)
    if info is None:
        raise NotFound(
            f"« {reference.repo_id} » est introuvable sur Hugging Face, ou privé (aucun jeton n'est envoyé)"
        )

    if info.variants:
        source = info
        base = await _model_info(info.base_models[0], transport, endpoint) if info.base_models else None
    else:
        base = info
        found, tried = await _trusted_conversion(info, transport, endpoint)
        if found is None:
            community = await _community_conversions(info, transport, endpoint)
            reason = (
                "aucun de ses GGUF n'est utilisable (chemin ou nom illisible, empreinte absente, "
                "série de shards incomplète, ou fichier auxiliaire : projecteur, tête MTP, brouillon)"
                if info.gguf_files else "il ne contient pas de GGUF"
            )
            message = (
                f"« {info.repo_id} » : {reason}, et aucune conversion n'est publiée par son "
                f"éditeur ni par {', '.join(TRUSTED_CONVERTERS)} ({', '.join(tried)})."
            )
            raise NoConversion(message, community)
        source = found

    if source.restricted:
        raise HubError(
            f"« {source.repo_id} » est {source.restricted} : il exige un compte et une acceptation "
            "nominative, que setup et pull ne prennent pas en charge"
        )
    if source.task in _EMBEDDING_TASKS:
        raise HubError(
            f"« {source.repo_id} » est un modèle d'embeddings ({source.task}) : la recette du premier "
            "token est une conversation, déclarez-le à la main dans le registre"
        )
    variant = pick_variant(source.variants, reference.selector, source.repo_id)
    return _build(reference, source, base, variant, catalog, recorded_on)


__all__ = [
    "DEFAULT_CTX_SIZE", "ESTIMATION_HEADER", "ESTIMATION_ROUGH", "MAX_FOLDER_DEPTH", "MAX_PROJECTORS",
    "PROJECTOR_COMPATIBLE", "PROJECTOR_INCOMPATIBLE", "PROJECTOR_PREFERENCE", "PROJECTOR_UNKNOWN",
    "QUANT_PREFERENCE", "TRUSTED_CONVERTERS", "UNQUANTIZED",
    "HubError", "HubReference", "HubUnavailable", "InvalidReference", "NoConversion", "NotFound",
    "Projector", "ProjectorCheck", "RepoInfo", "Resolution", "Sizing", "Variant",
    "check_projector", "default_ctx_size", "degraded", "looks_like_reference", "parse_model_info",
    "parse_reference", "pick_projector", "pick_variant", "probe_header", "probe_projector",
    "projector_local_name", "recommend_variant", "resolve", "rough_estimate_gb",
    "sizing_from_header", "sizing_of", "with_projector", "with_variant",
]
