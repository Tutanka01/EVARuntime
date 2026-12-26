"""
Trouver un modèle draft pour le speculative decoding, et le prouver compatible.

Deux sources, un seul critère d'acceptation — `compat.check`, la règle de
llama.cpp appliquée aux empreintes de vocabulaire :

- **sur disque** : tous les GGUF de `ALLOWED_MODEL_DIRS`. Aucun téléchargement ;
  l'en-tête de chaque fichier est lu une fois puis gardé en cache (chemin,
  taille, date de modification) ;
- **sur Hugging Face** : une courte liste de petits modèles de la même famille,
  résolus par `bootstrap.hub` exactement comme `evaruntime models pull`
  (éditeur, puis ggml-org ; jamais un tiers d'office). L'en-tête GGUF du
  candidat est lu à distance sur ses premiers mégaoctets, vocabulaire compris :
  la compatibilité est établie AVANT le téléchargement, pas espérée. La table
  n'est qu'un point de départ : `discovery.py` cherche en plus, sur le Hub, de
  plus petits modèles du même éditeur et de la même famille, qui suivent
  ensuite exactement le même chemin (provenance `discovered`).

Un draft utile est beaucoup plus petit que sa cible : chaque token proposé
coûte une passe du draft, et le gain vient de ce que la cible en vérifie
plusieurs d'un coup. Les candidats sont classés par compatibilité, puis par
rapport de taille.

EAGLE-3 et DFlash (têtes entraînées pour une cible précise) n'empruntent pas ce
chemin : leurs poids sont publiés au format Hugging Face et doivent être
convertis contre la cible (`convert_hf_to_gguf.py --target-model-dir`). Ils sont
signalés comme options avancées, avec la commande, sans être téléchargés.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Literal, Sequence

from aio_compat import wait_for
from bootstrap import gguf_meta

from . import compat

log = logging.getLogger(__name__)

Origin = Literal["local", "hub"]
# Type de speculative decoding qu'un fichier candidat appelle côté llama-server.
DraftSpecType = Literal["draft", "mtp", "eagle3", "dflash", "dflash2"]
# D'où vient un candidat Hugging Face : la table revue ci-dessous, la saisie de
# l'opérateur, ou la recherche par éditeur et famille (`advisor/discovery.py`).
Provenance = Literal["curated", "operator", "discovered"]

_DFLASH2_MARKER_RE = re.compile(r"(?<![a-z0-9])dflash[-_]?2(?![a-z0-9])", re.IGNORECASE)
_DFLASH_MARKER_RE = re.compile(r"(?<![a-z0-9])dflash(?![a-z0-9])", re.IGNORECASE)
_EAGLE3_MARKER_RE = re.compile(r"(?<![a-z0-9])eagle[-_]?3(?![a-z0-9])", re.IGNORECASE)
_MTP_MARKER_RE = re.compile(r"(?<![a-z0-9])mtp(?![a-z0-9])", re.IGNORECASE)

# Rapport de taille draft/cible : au-delà, le draft coûte presque autant que
# la cible et le speculative decoding ne rapporte plus rien.
MAX_USEFUL_RATIO = 0.25
IDEAL_RATIO = 1 / 15
# Références Hugging Face vérifiées par recherche (résolution + en-tête distant) :
# saisie de l'opérateur, puis table, puis découvertes jusqu'à ce plafond.
MAX_HUB_REFERENCES = 8


@dataclass(frozen=True)
class DraftFamily:
    """Petits modèles de base à essayer, et quand les essayer."""
    key: str
    architectures: tuple[str, ...]
    bases: tuple[str, ...]
    pre_tokenizers: tuple[str, ...] = ()
    name_hint: str | None = None


# Bases vérifiées sur Hugging Face le 11 décembre 2026 (conversion GGUF publiée
# par l'éditeur ou par ggml-org). La compatibilité n'est jamais présumée de
# cette table : elle est prouvée sur l'en-tête de chaque candidat.
DRAFT_FAMILIES: tuple[DraftFamily, ...] = (
    DraftFamily("qwen3.5", ("qwen35", "qwen35moe"), ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B")),
    DraftFamily("qwen3", ("qwen3", "qwen3moe", "qwen3next"), ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")),
    DraftFamily(
        "qwen2.5-coder", ("qwen2",), ("Qwen/Qwen2.5-Coder-0.5B-Instruct",), name_hint="coder",
    ),
    DraftFamily("qwen2.5", ("qwen2",), ("Qwen/Qwen2.5-0.5B-Instruct",)),
    DraftFamily("gemma3", ("gemma3",), ("google/gemma-3-270m-it", "google/gemma-3-1b-it")),
    DraftFamily("gemma4", ("gemma4",), ("google/gemma-4-E2B-it",)),
    DraftFamily(
        "mistral-tekken", ("mistral3", "llama"), ("mistralai/Ministral-3-3B-Instruct-2512",),
        pre_tokenizers=("tekken",),
    ),
)


@dataclass(frozen=True)
class AdvancedOption:
    """Accélération par tête entraînée (EAGLE-3, DFlash) : conversion requise."""
    method: Literal["eagle3", "dflash"]
    repo_id: str
    target_hint: str

    def to_dict(self, target_repo_hint: str | None = None) -> dict[str, Any]:
        spec_type = "draft-eagle3" if self.method == "eagle3" else "draft-dflash"
        out_name = self.repo_id.split("/", 1)[1] + ".gguf"
        return {
            "method": self.method,
            "repo_id": self.repo_id,
            "target_hint": self.target_hint,
            "spec_type": spec_type,
            "convert_command": (
                f"python convert_hf_to_gguf.py {self.repo_id} "
                f"--target-model-dir {target_repo_hint or '<dépôt HF de la cible>'} "
                f"--outtype bf16 --outfile {out_name}"
            ),
        }


# Liste publiée dans docs/speculative.md de llama.cpp au commit épinglé.
_ADVANCED: tuple[tuple[str, str, AdvancedOption], ...] = (
    ("llama", "3.1", AdvancedOption("eagle3", "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", "Llama 3.1 8B Instruct")),
    ("llama", "3.3", AdvancedOption("eagle3", "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B", "Llama 3.3 70B Instruct")),
    ("qwen3", "1.7b", AdvancedOption("eagle3", "AngelSlim/Qwen3-1.7B_eagle3", "Qwen3 1.7B")),
    ("qwen3", "4b", AdvancedOption("eagle3", "AngelSlim/Qwen3-4B_eagle3", "Qwen3 4B")),
    ("qwen3", "4b", AdvancedOption("dflash", "z-lab/Qwen3-4B-DFlash", "Qwen3 4B")),
    ("qwen3", "8b", AdvancedOption("eagle3", "AngelSlim/Qwen3-8B_eagle3", "Qwen3 8B")),
    ("qwen3", "14b", AdvancedOption("eagle3", "AngelSlim/Qwen3-14B_eagle3", "Qwen3 14B")),
    ("qwen3", "32b", AdvancedOption("eagle3", "AngelSlim/Qwen3-32B_eagle3", "Qwen3 32B")),
    ("qwen3moe", "30b", AdvancedOption("eagle3", "AngelSlim/Qwen3-a3B_eagle3", "Qwen3 30B-A3B")),
    ("gpt-oss", "20b", AdvancedOption("eagle3", "RedHatAI/gpt-oss-20b-speculator.eagle3", "gpt-oss 20B")),
    ("gpt-oss", "120b", AdvancedOption("eagle3", "nvidia/gpt-oss-120b-Eagle3-long-context", "gpt-oss 120B")),
    ("gemma4", "31b", AdvancedOption("eagle3", "RedHatAI/gemma-4-31B-it-speculator.eagle3", "Gemma 4 31B")),
    ("gemma4", "26b", AdvancedOption("eagle3", "RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3", "Gemma 4 26B-A4B")),
)


def _identity(header: gguf_meta.GgufHeader) -> str:
    return " ".join(
        part for part in (header.basename, header.size_label, header.model_name) if part
    ).lower()


def families_for(header: gguf_meta.GgufHeader) -> list[DraftFamily]:
    arch = (header.architecture or "").lower()
    pre = (header.tokenizer.pre if header.tokenizer else None) or ""
    ident = _identity(header)
    matched: list[DraftFamily] = []
    for family in DRAFT_FAMILIES:
        if family.pre_tokenizers and pre not in family.pre_tokenizers:
            continue
        if arch not in family.architectures and not family.pre_tokenizers:
            continue
        if family.name_hint and family.name_hint not in ident:
            continue
        matched.append(family)
    # Une famille spécialisée (coder) passe devant la générique.
    matched.sort(key=lambda f: f.name_hint is None)
    return matched


def advanced_options(header: gguf_meta.GgufHeader) -> list[AdvancedOption]:
    arch = (header.architecture or "").lower()
    ident = _identity(header)
    out = []
    for family_arch, size, option in _ADVANCED:
        if arch != family_arch:
            continue
        if re.search(rf"(?<![\d.]){re.escape(size)}(?![\d])", ident):
            out.append(option)
    return out


@dataclass(frozen=True)
class DraftCandidate:
    origin: Origin
    label: str
    size_bytes: int
    size_ratio: float
    compat: compat.DraftCompat
    path: str | None = None
    reference: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    quant: str | None = None
    license: str | None = None
    family: str | None = None
    provenance: Provenance | None = None
    spec_type: DraftSpecType = "draft"

    @property
    def useful(self) -> bool:
        return self.compat.usable and self.size_ratio <= MAX_USEFUL_RATIO

    def rank_key(self) -> tuple[int, int, float]:
        compat_rank = {"compatible": 0, "unknown": 1, "incompatible": 2}[self.compat.status]
        confidence_rank = 0 if self.compat.confidence == "verified" else 1
        distance = abs(math.log(max(self.size_ratio, 1e-6) / IDEAL_RATIO))
        return (compat_rank + (0 if self.size_ratio <= MAX_USEFUL_RATIO else 3), confidence_rank, distance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": self.origin,
            "label": self.label,
            "size_bytes": self.size_bytes,
            "size_gb": round(self.size_bytes / 1024 ** 3, 2),
            "size_ratio": round(self.size_ratio, 4),
            "useful": self.useful,
            "compat": self.compat.to_dict(),
            "path": self.path,
            "reference": self.reference,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "quant": self.quant,
            "license": self.license,
            "family": self.family,
            "provenance": self.provenance,
            "spec_type": self.spec_type,
        }


# ── Disque ────────────────────────────────────────────────────────────────────

_HEADER_CACHE_MAX = 512
_header_cache: dict[tuple[str, int, int], gguf_meta.GgufHeader | None] = {}


def cached_header(path: Path) -> gguf_meta.GgufHeader | None:
    """En-tête d'un GGUF local, relu seulement si le fichier a changé. Bloquant."""
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _header_cache:
        return _header_cache[key]
    try:
        header: gguf_meta.GgufHeader | None = gguf_meta.inspect_gguf(path)
    except gguf_meta.GgufError:
        header = None
    if len(_header_cache) >= _HEADER_CACHE_MAX:
        _header_cache.pop(next(iter(_header_cache)))
    _header_cache[key] = header
    return header


_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _is_candidate_file(path: Path) -> bool:
    name = path.name.lower()
    if "mmproj" in name:
        return False
    shard = _SHARD_RE.search(name)
    return shard is None or shard.group(1) == "00001"


def _candidate_spec_type(
    target: gguf_meta.GgufHeader,
    header: gguf_meta.GgufHeader,
    path: Path,
) -> DraftSpecType:
    """
    Type de speculative decoding appelé par un GGUF candidat sur disque.

    Une tête compagnon (MTP, EAGLE-3, DFlash, DFlash 2) exige le `--spec-type`
    correspondant ; la lancer en `draft` (`draft-simple`) échoue au chargement.
    """
    arch = (header.architecture or "").lower()
    if arch in ("eagle", "eagle3"):
        return "eagle3"
    if arch == "dflash2":
        return "dflash2"
    if arch == "dflash":
        return "dflash"
    if path.parent.name.lower() == "mtp":
        return "mtp"
    hints = " ".join(
        part for part in (path.name, header.model_name, header.basename) if part
    )
    if _DFLASH2_MARKER_RE.search(hints):
        return "dflash2"
    if _DFLASH_MARKER_RE.search(hints):
        return "dflash"
    if _EAGLE3_MARKER_RE.search(hints):
        return "eagle3"
    if _MTP_MARKER_RE.search(hints):
        return "mtp"
    # Compagnon MTP sans marqueur dans le nom : même architecture et dimension que
    # la cible, mais uniquement les couches MTP (ex. NemoChonk : 41 blocs déclarés
    # pour 29 tenseurs, ou fichier composé presque uniquement de tenseurs `.mtp.`).
    if (
        header.architecture
        and header.architecture == target.architecture
        and header.embedding_length
        and header.embedding_length == target.embedding_length
    ):
        if (
            header.block_count
            and target.block_count
            and header.block_count > target.block_count
            and 0 < header.tensor_count < header.block_count
        ):
            return "mtp"
        if (
            header.tensors is not None
            and header.tensors.mtp_tensor_count > 0
            and header.tensors.count <= header.tensors.mtp_tensor_count + 10
        ):
            return "mtp"
    return "draft"


def local_candidates(
    target: gguf_meta.GgufHeader,
    target_path: Path,
    files: Iterable[Path],
    *,
    header_of: Callable[[Path], gguf_meta.GgufHeader | None] = cached_header,
    limit: int = 8,
) -> list[DraftCandidate]:
    """Les GGUF du disque qui pourraient servir de draft à `target`. Bloquant."""
    if target.tokenizer is None or not target.file_size:
        return []
    try:
        target_resolved = target_path.resolve()
    except OSError:
        target_resolved = target_path
    found: list[DraftCandidate] = []
    for path in files:
        try:
            if path.resolve() == target_resolved:
                continue
        except OSError:
            continue
        if not _is_candidate_file(path):
            continue
        header = header_of(path)
        if header is None or header.tokenizer is None:
            continue
        ratio = header.file_size / target.file_size
        if ratio >= 1.0:
            continue
        verdict = compat.check(target.tokenizer, header.tokenizer)
        if verdict.status == "incompatible":
            continue
        found.append(DraftCandidate(
            origin="local",
            label=path.name,
            size_bytes=header.file_size,
            size_ratio=ratio,
            compat=verdict,
            path=str(path),
            spec_type=_candidate_spec_type(target, header, path),
        ))
    found.sort(key=DraftCandidate.rank_key)
    return found[:limit]


# ── Hugging Face ──────────────────────────────────────────────────────────────

# Quantisation d'un draft : Q8_0 tant qu'il reste petit (l'acceptation suit la
# fidélité du draft), Q4_K_M au-delà.
_DRAFT_Q8_MAX_BYTES = 2 * 1024 ** 3
_DRAFT_QUANTS = ("Q8_0", "Q4_K_M", "Q4_0")

Resolver = Callable[[str], Awaitable[Any]]
Prober = Callable[[Any, Any], Awaitable[gguf_meta.GgufHeader | None]]
# `discover(déjà_prévues, plafond)` → objet `discovery.Discovery` (références,
# recherches faites, échecs, `trusted_source`). Injecté : ce module ne parle
# jamais au réseau lui-même.
Discoverer = Callable[[Sequence[str], int], Awaitable[Any]]

NO_FAMILY = "aucune famille de draft connue pour cette architecture : indiquez un dépôt"
NO_LEAD = (
    "aucune famille de draft connue, et aucun petit modèle du même éditeur ni de la même "
    "famille trouvé sur Hugging Face : indiquez un dépôt"
)


def pick_draft_variant(variants: Sequence[Any]) -> Any | None:
    by_label = {v.label: v for v in variants}
    q8 = by_label.get("Q8_0")
    if q8 is not None and q8.total_bytes <= _DRAFT_Q8_MAX_BYTES:
        return q8
    for label in _DRAFT_QUANTS[1:]:
        if label in by_label:
            return by_label[label]
    return q8 or (min(variants, key=lambda v: v.total_bytes) if variants else None)


@dataclass(frozen=True)
class HubSearch:
    """Résultat d'une recherche Hugging Face : candidats vérifiés, échecs, et pourquoi rien."""
    candidates: list[DraftCandidate]
    problems: list[str]
    searched: list[str]
    explanation: str | None

    @property
    def found_useful(self) -> bool:
        return any(c.useful for c in self.candidates)


def explain(candidates: Sequence[DraftCandidate], problems: Sequence[str]) -> str | None:
    """Pourquoi aucun candidat n'est utilisable, en une phrase ; None s'il y en a un."""
    if any(c.useful for c in candidates):
        return None
    if not candidates:
        if problems and problems[0] in (NO_FAMILY, NO_LEAD):
            return problems[0]
        return "aucun candidat n'a pu être vérifié sur Hugging Face (détail des échecs ci-dessous)"
    incompatible = sum(1 for c in candidates if c.compat.status == "incompatible")
    unknown = sum(1 for c in candidates if c.compat.status == "unknown")
    too_big = sum(
        1 for c in candidates if c.compat.usable and c.size_ratio > MAX_USEFUL_RATIO
    )
    parts = []
    if incompatible:
        parts.append(f"{incompatible} au vocabulaire différent (llama.cpp les refuserait)")
    if too_big:
        parts.append(f"{too_big} trop gros (plus de {MAX_USEFUL_RATIO:.0%} de la cible)")
    if unknown:
        parts.append(f"{unknown} non vérifiable(s)")
    return f"{len(candidates)} candidat(s) vérifié(s), aucun utilisable : " + ", ".join(parts)


async def search_hub(
    target: gguf_meta.GgufHeader,
    *,
    resolve: Resolver,
    probe: Prober,
    extra_references: Sequence[str] = (),
    discover: Discoverer | None = None,
    timeout: float = 45.0,
) -> HubSearch:
    """
    Candidats Hugging Face vérifiés : saisie de l'opérateur, table, puis découverte.

    `resolve(reference)` → `hub.Resolution` ; `probe(source, variant)` → en-tête
    distant ; `discover` (facultatif) → petits modèles du même éditeur et de la
    même famille. Injectés : la gateway leur donne son transport (proxy sortant).
    Une référence découverte passe exactement par le même chemin qu'une
    référence de la table ; elle n'est en plus lue à distance que si son fichier
    est assez petit pour servir de draft, et que si le dépôt retenu vient de son
    éditeur ou de ggml-org.
    """
    if target.tokenizer is None or not target.file_size:
        problem = "vocabulaire de la cible illisible : aucune vérification possible"
        return HubSearch([], [problem], [], problem)

    async def run() -> HubSearch:
        references: list[tuple[str, str | None, Provenance]] = [
            (ref, None, "operator") for ref in extra_references
        ]
        for family in families_for(target):
            references += [(base, family.key, "curated") for base in family.bases]
        references = references[:MAX_HUB_REFERENCES]
        searched: list[str] = []
        problems: list[str] = []
        found: Any = None
        room = MAX_HUB_REFERENCES - len(references)
        if discover is not None and room > 0:
            found = await discover([ref for ref, _, _ in references], room)
            searched = list(found.searched)
            problems += list(found.problems)
            references += [(ref, None, "discovered") for ref in list(found.references)[:room]]
        if not references:
            problems.insert(0, NO_LEAD if discover is not None else NO_FAMILY)
            return HubSearch([], problems, searched, problems[0])

        async def one(reference: str, family: str | None, provenance: Provenance) -> DraftCandidate | str:
            try:
                resolution = await resolve(reference)
            except Exception as exc:  # noqa: BLE001 — chaque échec devient une ligne lisible
                return f"{reference} : {exc}"
            source = resolution.source
            if provenance == "discovered" and not found.trusted_source(reference, source.repo_id):
                return f"{reference} : conversion {source.repo_id} d'un tiers, jamais retenue d'office"
            variant = pick_draft_variant(source.variants)
            if variant is None:
                return f"{reference} : aucune quantisation GGUF"
            ratio = variant.total_bytes / target.file_size
            if provenance == "discovered" and ratio > MAX_USEFUL_RATIO:
                # Inutile de lire l'en-tête d'un candidat qui ne servirait pas.
                return f"{reference} : trop gros pour servir de draft ({ratio:.0%} de la cible)"
            header = await probe(source, variant)
            if header is None or header.tokenizer is None:
                return f"{reference} : en-tête GGUF illisible à distance"
            return DraftCandidate(
                origin="hub",
                label=f"{source.repo_id}:{variant.label}",
                size_bytes=variant.total_bytes,
                size_ratio=ratio,
                compat=compat.check(target.tokenizer, header.tokenizer),
                reference=f"{source.repo_id}:{variant.label}",
                repo_id=source.repo_id,
                revision=source.revision,
                quant=variant.label,
                license=source.license_name or source.license_raw,
                family=family,
                provenance=provenance,
            )

        results = await asyncio.gather(*(one(*ref) for ref in references))
        candidates: list[DraftCandidate] = []
        seen: set[str] = set()
        for result in results:
            if isinstance(result, str):
                problems.append(result)
            elif (result.repo_id or "").lower() not in seen:
                # Deux références résolues vers le même dépôt GGUF : la première (table) l'emporte.
                seen.add((result.repo_id or "").lower())
                candidates.append(result)
        candidates.sort(key=DraftCandidate.rank_key)
        return HubSearch(candidates, problems, searched, explain(candidates, problems))

    try:
        return await wait_for(run(), timeout=timeout)
    except asyncio.TimeoutError:
        problem = f"Hugging Face n'a pas répondu en {timeout:.0f} s"
        return HubSearch([], [problem], [], problem)


async def hub_candidates(
    target: gguf_meta.GgufHeader,
    *,
    resolve: Resolver,
    probe: Prober,
    extra_references: Sequence[str] = (),
    discover: Discoverer | None = None,
    timeout: float = 45.0,
) -> tuple[list[DraftCandidate], list[str]]:
    """Candidats Hugging Face vérifiés, et les raisons des échecs (lisibles)."""
    result = await search_hub(
        target, resolve=resolve, probe=probe, extra_references=extra_references,
        discover=discover, timeout=timeout,
    )
    return result.candidates, result.problems
