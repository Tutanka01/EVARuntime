"""
Découvrir des drafts sur Hugging Face au-delà de la table de `drafts.py` (ADV-004).

La table `DRAFT_FAMILIES` ne connaît que quelques familles. Pour les autres, ce
module cherche sur le Hub de PETITS modèles du même éditeur et de la même
famille que la cible, puis les rend à `drafts.hub_candidates`, qui leur applique
exactement le chemin des candidats de la table : `bootstrap.hub.resolve`
(éditeur, puis ggml-org ; jamais une conversion tierce d'office), lecture de
l'en-tête GGUF distant, `compat.check` et rapport de taille.

Pistes, toutes lues dans l'en-tête GGUF de la cible :

- éditeurs : propriétaire de `general.base_model.0.repo_url`, puis
  `general.organization` ; ggml-org (convertisseur retenu d'office par
  `bootstrap.hub`) est toujours interrogé en plus ;
- familles : le nom du modèle de base coupé avant sa taille (`Qwen3-8B-Base` →
  `Qwen3`), puis `general.basename` ;
- taille : `general.size_label`, sinon le nom du modèle de base.

Garde-fous :

- une recherche par éditeur ne retient que des dépôts de CET éditeur ; chez un
  éditeur, seulement des dépôts de poids (sans GGUF), pour que `hub.resolve`
  choisisse lui-même la conversion (la sienne, puis ggml-org) ; chez ggml-org,
  seulement des dépôts GGUF. Un dépôt tiers n'est donc jamais proposé ;
- chaque champ rendu par le Hub est validé avant de servir (identifiant de
  dépôt, propriétaire, tags), comme dans `bootstrap.hub` ;
- l'URL de recherche n'est construite que d'un éditeur et d'une famille
  validés par expression régulière, puis encodés, vers l'hôte fixe du Hub :
  aucun jeton, même transport (et même proxy sortant) que les téléchargements ;
- tout est borné : `MAX_SEARCHES` recherches, `SEARCH_LIMIT` résultats lus par
  recherche, `MAX_DISCOVERED` références proposées à la vérification.
"""
from __future__ import annotations

import math
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Mapping

from bootstrap import downloader, gguf_meta, hub

MAX_SEARCHES = 3
SEARCH_LIMIT = 40
MAX_DISCOVERED = 4
# Pré-filtre sur le nom : au plus la moitié des paramètres de la cible. Le
# filtre définitif reste le rapport des tailles de fichier (`MAX_USEFUL_RATIO`).
MAX_PARAM_RATIO = 0.5
_IDEAL_PARAM_RATIO = 1 / 15

_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
# Taille dans un nom : `8B`, `0.6B`, `270m`, `E2B` (Gemma « effective »), `8x7B`.
_SIZE_TOKEN_RE = re.compile(r"^(?:e)?(?:(\d+)x)?(\d+(?:\.\d+)?)([bm])$", re.IGNORECASE)
# Dépôts qui ne sont pas des poids de chat servables tels quels par llama.cpp.
_EXCLUDED_TOKENS = frozenset({
    "fp8", "awq", "gptq", "mlx", "int4", "int8", "bnb", "4bit", "8bit", "onnx", "nvfp4", "exl2",
    "eagle", "eagle3", "dflash", "mtp", "speculator", "embedding", "embeddings", "reranker",
    "guard", "vl", "vision", "audio", "tts", "asr", "ocr",
})
_TEXT_TASKS = frozenset({"text-generation", "image-text-to-text"})

Searcher = Callable[[str, str], Awaitable[Any]]


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[-_\s]+", name) if t]


def _size_of_token(token: str) -> float | None:
    match = _SIZE_TOKEN_RE.match(token)
    if match is None:
        return None
    experts = int(match.group(1)) if match.group(1) else 1
    value = float(match.group(2)) * experts
    return value / 1000 if match.group(3).lower() == "m" else value


def params_in_name(name: str | None) -> float | None:
    """Milliards de paramètres annoncés par un nom (`Qwen3-0.6B` → 0,6), sinon None."""
    if not name:
        return None
    for token in _tokens(name):
        size = _size_of_token(token)
        if size is not None and size > 0:
            return size
    return None


def _stem_of(name: str) -> str | None:
    """Le nom coupé avant sa taille : `Llama-3.1-8B-Instruct` → `Llama-3.1`."""
    tokens = _tokens(name)
    for index, token in enumerate(tokens):
        if _size_of_token(token) is not None:
            stem = "-".join(tokens[:index])
            return stem if _STEM_RE.match(stem) else None
    return None


@dataclass(frozen=True)
class Leads:
    """Ce que l'en-tête de la cible permet de chercher."""
    publishers: tuple[str, ...]
    stems: tuple[str, ...]
    target_params_b: float | None

    def searches(self) -> list[tuple[str, str]]:
        """(éditeur, famille) dans l'ordre d'intérêt, bornées à `MAX_SEARCHES`."""
        if not self.stems:
            return []
        planned: list[tuple[str, str]] = []
        if self.publishers:
            planned.append((self.publishers[0], self.stems[0]))
        planned += [(owner, self.stems[0]) for owner in hub.TRUSTED_CONVERTERS]
        planned += [(p, s) for p in self.publishers for s in self.stems]
        unique: list[tuple[str, str]] = []
        for pair in planned:
            key = (pair[0].lower(), pair[1].lower())
            if key not in {(a.lower(), b.lower()) for a, b in unique}:
                unique.append(pair)
        return unique[:MAX_SEARCHES]


def leads(header: gguf_meta.GgufHeader) -> Leads:
    base = getattr(header, "base_model_repo", None)
    base_owner, base_name = base.split("/", 1) if base else (None, None)

    publishers: list[str] = []
    for owner in (base_owner, getattr(header, "organization", None)):
        if owner and _OWNER_RE.match(owner) and ".." not in owner:
            if owner.lower() not in {p.lower() for p in publishers}:
                publishers.append(owner)
    # ggml-org n'est pas un éditeur : il est interrogé à part (convertisseur retenu).
    trusted = {o.lower() for o in hub.TRUSTED_CONVERTERS}
    publishers = [p for p in publishers if p.lower() not in trusted]

    stems: list[str] = []
    basename = (header.basename or "").replace(" ", "-")
    for stem in (_stem_of(base_name) if base_name else None, basename or None):
        if stem and _STEM_RE.match(stem) and stem.lower() not in {s.lower() for s in stems}:
            stems.append(stem)

    target = params_in_name(header.size_label) or params_in_name(base_name)
    return Leads(tuple(publishers), tuple(stems), target)


def search_url(author: str, stem: str, endpoint: str = hub.DEFAULT_ENDPOINT) -> str:
    """URL de recherche du Hub, construite seulement de valeurs validées."""
    if not _OWNER_RE.match(author) or ".." in author or not _STEM_RE.match(stem):
        raise ValueError("éditeur ou famille illisible : recherche refusée")
    query = urllib.parse.urlencode({
        "author": author, "search": stem, "sort": "downloads", "direction": "-1",
        "limit": str(SEARCH_LIMIT),
    })
    return f"{endpoint.rstrip('/')}/api/models?{query}"


async def hub_search(
    author: str, stem: str, *, transport: Any, endpoint: str = hub.DEFAULT_ENDPOINT,
) -> Any:
    """GET de la recherche, sans jeton, par le transport de la gateway. Lève `hub.HubError`."""
    transport = transport or downloader.UrllibTransport(timeout=hub.API_TIMEOUT_SECONDS)
    status, document = await hub._get_json(search_url(author, stem, endpoint), transport)
    if status != 200:
        raise hub.HubUnavailable(f"Hugging Face a répondu HTTP {status} à la recherche")
    return document


@dataclass(frozen=True)
class Found:
    repo_id: str
    params_b: float


def parse_search(document: Any, author: str) -> list[Found]:
    """Dépôts d'une réponse de recherche, validés champ par champ ; le reste est ignoré."""
    if not isinstance(document, list):
        return []
    trusted = author.lower() in {o.lower() for o in hub.TRUSTED_CONVERTERS}
    out: list[Found] = []
    for item in document[:SEARCH_LIMIT]:
        if not isinstance(item, Mapping):
            continue
        ids = hub._repo_ids(item.get("id"))
        if len(ids) != 1 or not isinstance(item.get("id"), str):
            continue
        repo_id = ids[0]
        owner, name = repo_id.split("/", 1)
        if owner.lower() != author.lower():
            continue                                    # jamais un dépôt d'un autre que l'éditeur cherché
        if item.get("private") is True or item.get("disabled") is True:
            continue
        tags = item.get("tags")
        tags = [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else []
        is_gguf = "gguf" in tags or name.lower().endswith("-gguf")
        # ggml-org : ses conversions GGUF ; un éditeur : ses poids, convertis ensuite par `hub.resolve`.
        if is_gguf != trusted:
            continue
        if trusted and item.get("gated") not in (None, False):
            continue
        task = item.get("pipeline_tag")
        if isinstance(task, str) and task not in _TEXT_TASKS:
            continue
        if {t.lower() for t in _tokens(name)} & _EXCLUDED_TOKENS:
            continue
        params = params_in_name(name)
        if params is None:
            continue                                    # taille inconnue : rien ne dit qu'il est petit
        out.append(Found(repo_id, params))
    return out


def _is_base(item: Found) -> bool:
    return "base" in {t.lower() for t in _tokens(item.repo_id.rsplit("/", 1)[-1])}


_VARIANT_SUFFIXES = ("-gguf", "-instruct", "-base", "-chat", "-it")


def model_key(reference: str) -> str:
    """
    Clé de déduplication : le nom sans éditeur, quantisation ni suffixe de
    variante (`-GGUF`, `-Instruct`, `-Base`, `-it`). `Qwen/Qwen3-0.6B`,
    `ggml-org/Qwen3-0.6B-GGUF` et `Qwen/Qwen3-0.6B-Base` désignent le même draft.
    """
    name = reference.split(":", 1)[0].rsplit("/", 1)[-1].lower()
    changed = True
    while changed:
        changed = False
        for suffix in _VARIANT_SUFFIXES:
            if name.endswith(suffix) and len(name) > len(suffix):
                name, changed = name[: -len(suffix)], True
    return name


@dataclass(frozen=True)
class Discovery:
    references: tuple[str, ...]
    searched: tuple[str, ...]           # « éditeur · famille », pour l'affichage
    problems: tuple[str, ...]

    @staticmethod
    def trusted_source(reference: str, source_repo_id: str) -> bool:
        """
        Le dépôt GGUF retenu par `hub.resolve` pour une référence découverte vient
        de son éditeur ou d'un convertisseur retenu d'office. Redondant avec
        `hub.resolve` par construction ; tenu ici pour qu'un changement de ce
        dernier ne fasse jamais proposer un tiers.
        """
        owner = source_repo_id.split("/", 1)[0].lower()
        allowed = {reference.split("/", 1)[0].lower()} | {o.lower() for o in hub.TRUSTED_CONVERTERS}
        return owner in allowed


async def discover(
    target: gguf_meta.GgufHeader,
    *,
    search: Searcher,
    exclude: Iterable[str] = (),
    limit: int = MAX_DISCOVERED,
) -> Discovery:
    """
    Petits modèles de la même famille trouvés sur le Hub, à vérifier ensuite.

    `exclude` : références déjà prévues (table, saisie de l'opérateur), comparées
    par `model_key`. Une recherche en échec devient une ligne lisible, jamais une
    exception.
    """
    found_leads = leads(target)
    plan = found_leads.searches()
    if not plan or limit <= 0:
        return Discovery((), (), ())
    seen = {model_key(ref) for ref in exclude}
    problems: list[str] = []
    pool: dict[str, Found] = {}
    target_params = found_leads.target_params_b
    for author, stem in plan:
        try:
            document = await search(author, stem)
        except Exception as exc:  # noqa: BLE001 — une recherche en échec n'interrompt pas les autres
            problems.append(f"recherche {author} · {stem} : {exc}")
            continue
        for item in parse_search(document, author):
            key = model_key(item.repo_id)
            if key in seen:
                continue
            if target_params is not None and item.params_b > target_params * MAX_PARAM_RATIO:
                continue
            # `X-Base` et `X-Instruct` : un seul des deux, l'instruct de préférence.
            current = pool.get(key)
            if current is None or (_is_base(current) and not _is_base(item)):
                pool[key] = item

    def distance(item: Found) -> tuple[float, int, str]:
        base_penalty = 1 if _is_base(item) else 0
        if target_params:
            gap = abs(math.log(item.params_b / target_params / _IDEAL_PARAM_RATIO))
        else:
            gap = item.params_b
        return (gap, base_penalty, item.repo_id.lower())

    ranked = sorted(pool.values(), key=distance)[:limit]
    return Discovery(
        tuple(item.repo_id for item in ranked),
        tuple(f"{author} · {stem}" for author, stem in plan),
        tuple(problems),
    )


__all__ = [
    "MAX_DISCOVERED", "MAX_PARAM_RATIO", "MAX_SEARCHES", "SEARCH_LIMIT",
    "Discovery", "Found", "Leads", "Searcher",
    "discover", "hub_search", "leads", "model_key", "params_in_name", "parse_search", "search_url",
]
