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
"""
from __future__ import annotations

import json
import math
import re
import urllib.parse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from . import catalog as catalog_mod
from . import downloader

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
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})$")
_QUANT_RE = re.compile(
    r"(?:^|[-._])((?:I?Q\d+(?:_[A-Z0-9]+)*)|BF16|F16|F32|MXFP4(?:_[A-Z0-9]+)*)$", re.IGNORECASE,
)
_URL_PREFIXES = ("https://huggingface.co/", "https://hf.co/", "huggingface.co/", "hf.co/")
_AUXILIARY_MARKERS = ("mmproj", "imatrix")
_EMBEDDING_TASKS = frozenset({"feature-extraction", "sentence-similarity", "text-ranking"})
_API_HEADERS = {"Accept": "application/json", "Accept-Encoding": "identity"}


class HubError(RuntimeError):
    """La référence ne peut pas devenir une entrée téléchargeable. `exit_code` : 1 (état du Hub) ou 2 (usage)."""

    exit_code = 1


class InvalidReference(HubError):
    exit_code = 2


class NotFound(HubError):
    pass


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
    # URL d'un fichier : org/nom/blob/main/fichier.gguf.
    if not selector and len(parts) >= 5 and parts[2] in ("blob", "resolve") and parts[-1].endswith(".gguf"):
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
    nested_gguf: int                # GGUF rangés en sous-dossiers, non pris en charge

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


def _variants(files: Sequence[catalog_mod.CatalogFile]) -> tuple[Variant, ...]:
    singles: list[catalog_mod.CatalogFile] = []
    series: dict[str, list[catalog_mod.CatalogFile]] = {}
    for item in files:
        lowered = item.name.lower()
        if lowered.startswith("mtp-") or any(marker in lowered for marker in _AUXILIARY_MARKERS):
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
    nested = 0
    siblings = document.get("siblings")
    for sibling in siblings if isinstance(siblings, list) else []:
        name = sibling.get("rfilename") if isinstance(sibling, Mapping) else None
        if not isinstance(name, str) or not name.endswith(".gguf"):
            continue
        if "/" in name:
            nested += 1
            continue
        lfs = sibling.get("lfs")
        lfs = lfs if isinstance(lfs, Mapping) else {}
        sha256, size = lfs.get("sha256"), _positive_int(lfs.get("size"))
        if not _FILE_RE.match(name) or not isinstance(sha256, str) or not _SHA256_RE.match(sha256) or size is None:
            continue                                # ni nom sûr, ni empreinte : inutilisable
        files.append(catalog_mod.CatalogFile(name=name, role="weights", sha256=sha256, size_bytes=size))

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
        nested_gguf=nested,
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
            raise HubError(f"Hugging Face injoignable : {exc}") from exc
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
        raise HubError(f"Hugging Face a répondu HTTP {status} pour « {repo_id} » : réessayez plus tard")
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
    if selector:
        wanted = selector.lower()
        for variant in variants:
            if wanted in (variant.label.lower(), variant.primary_name.lower()):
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


def rough_estimate_gb(total_bytes: int) -> float:
    """
    Mémoire estimée AVANT téléchargement : (poids × 1,1 + 1 Gio) × 1,2.

    Le cache KV dépend de dimensions que seul l'en-tête GGUF donne ; 10 % des
    poids en tiennent lieu jusqu'à ce que `quickstart.refine_estimate` relise le
    fichier vérifié.
    """
    return math.ceil((total_bytes * 1.1 + _GIB) * 1.2 / _GIB * 10) / 10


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
    catalog: catalog_mod.Catalog, recorded_on: str,
) -> Resolution:
    # Même dépôt, même fichier qu'une entrée revue : c'est elle qui sert, avec sa révision.
    for known in catalog.entries:
        weights = sorted(f.name for f in known.files if f.role != "mmproj")
        if known.repo_id.lower() == source.repo_id.lower() and weights[0] == variant.primary_name:
            return Resolution(reference, source, base, variant, known, True, recorded_on)

    model_name = re.sub(r"-gguf$", "", source.name, flags=re.IGNORECASE)
    estimate = rough_estimate_gb(variant.total_bytes)
    entry = catalog_mod.CatalogEntry(
        id=_entry_id(variant, source, catalog),
        family=_slug(model_name, 63) or "hors-catalogue",
        display_name=f"{model_name} — {variant.label}",
        description=f"Hors catalogue EVARuntime : {source.repo_id}, {variant.label}.",
        use_cases=("chat",),
        provider="huggingface",
        repo_id=source.repo_id,
        repo_url=f"https://huggingface.co/{source.repo_id}",
        revision=source.revision,
        revision_recorded_on=recorded_on,
        files=catalog_mod.FileSet(files=variant.files),
        license=_license(source, base, recorded_on),
        runtime=catalog_mod.RuntimeBlock(
            min_llama_build=0,
            capabilities=("text_generation", "streaming"),
            defaults=catalog_mod.RuntimeDefaults(
                ctx_size=min(source.context_length or DEFAULT_CTX_SIZE, DEFAULT_CTX_SIZE),
                parallel=1, cache_type_k="f16", cache_type_v="f16",
            ),
        ),
        resources=catalog_mod.ResourceEstimate(
            disk_gb=round(variant.total_bytes / _GIB, 2),
            initial_vram_gb=estimate, initial_ram_gb=estimate,
            estimation_basis=ESTIMATION_ROUGH,
        ),
    )
    return Resolution(reference, source, base, variant, entry, False, recorded_on)


def with_variant(resolution: Resolution, selector: str, catalog: catalog_mod.Catalog) -> Resolution:
    """La même résolution pour une autre quantisation du dépôt, sans nouvel appel réseau."""
    source = resolution.source
    variant = pick_variant(source.variants, selector, source.repo_id)
    return _build(resolution.reference, source, resolution.base, variant, catalog, resolution.recorded_on)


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
                "ses GGUF sont rangés en sous-dossiers, ce qui n'est pas pris en charge"
                if info.nested_gguf else "il ne contient pas de GGUF"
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
    "DEFAULT_CTX_SIZE", "ESTIMATION_ROUGH", "QUANT_PREFERENCE", "TRUSTED_CONVERTERS",
    "HubError", "HubReference", "InvalidReference", "NoConversion", "NotFound",
    "RepoInfo", "Resolution", "Variant",
    "looks_like_reference", "parse_model_info", "parse_reference", "pick_variant",
    "resolve", "rough_estimate_gb", "with_variant",
]
