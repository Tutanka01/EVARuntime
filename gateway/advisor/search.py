"""
Espace de recherche de l'auto-tune : quelles variantes valent une mesure, et dans
quel ordre.

La recherche procède par coordonnées : une dimension à la fois (speculative,
experts MoE, cache KV, Flash Attention, batch, threads, slots), chaque option
mesurée contre la meilleure configuration trouvée jusque-là. Une option n'est
retenue que si elle gagne au-delà du bruit de mesure ; on passe ensuite à la
dimension suivante. Le coût reste linéaire en nombre d'options (chaque essai
est un rechargement de llama-server), là où une grille complète serait
exponentielle. Les dimensions sont ordonnées par gain attendu, pour que le
budget d'essais serve d'abord aux leviers qui comptent ; une fois la
configuration actuelle mesurée, le labo passe le batch en tête quand le
traitement du prompt pèse au moins la moitié de la requête type.

Les options viennent de deux sources :
- les constats du conseiller qui portent un patch de vitesse (action
  `ab_test`) et tiennent en mémoire (`fits_after` non faux) ;
- les alternatives connues de llama.cpp pour les réglages que le conseiller
  ne chiffre pas (ubatch, Flash Attention, threads).

La longueur de draft n'est pas une liste fixe : `draft_step` double ou divise
par deux la longueur, entre 2 et 16, comme les règles du conseiller, à partir
de la meilleure configuration speculative du moment, celle du registre ou celle
qu'une option du conseiller vient de faire adopter (3 -> 6 -> 12 -> 16, ou
3 -> 2). Un pas de +1 tomberait souvent dans le bruit de mesure. Le labo monte
tant que le pas gagne, descend si le premier pas vers le haut ne gagne pas, et
s'arrête au premier pas qui ne gagne pas. La désactivation du speculative est mesurée en dernier,
contre la meilleure longueur trouvée.

`ngram-mod` est exclu de l'auto-tune : son gain dépend des répétitions du
trafic (code, RAG), que la charge synthétique ne reproduit pas. Il reste
mesurable en A/B, à interpréter avec cette réserve.

Module pur : la mesure est faite par `perf_lab.py`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .rules import _DRAFTING_TYPES

_FULL_PRECISION = ("f32", "f16", "bf16")
_UBATCH = (512, 1024, 2048)

# Constats du conseiller dont le patch vise la vitesse, par dimension.
_ADVISOR_DIMENSIONS = {
    "acceleration.mtp_available": "speculative",
    "acceleration.local_draft": "speculative",
    "acceleration.high_acceptance": "speculative",
    "acceleration.low_acceptance": "speculative",
    "memory.moe_bring_back": "moe",
    "memory.kv_quant": "kv_cache",
    "throughput.prompt_batch": "batch",
    "throughput.slots": "slots",
}

_LABELS = {
    "speculative": "Speculative decoding",
    "moe": "Experts MoE sur GPU",
    "kv_cache": "Type du cache KV",
    "flash_attn": "Flash Attention",
    "batch": "Taille de batch (prompt)",
    "threads": "Threads CPU",
    "slots": "Slots parallèles",
}
_ORDER = ("speculative", "moe", "kv_cache", "flash_attn", "batch", "threads", "slots")


@dataclass(frozen=True)
class Option:
    label: str
    patch: dict[str, Any]
    source: str  # "advisor:<id du constat>" ou "search"

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "patch": self.patch, "source": self.source}


@dataclass(frozen=True)
class Dimension:
    key: str
    label: str
    options: tuple[Option, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "label": self.label,
                "options": [o.to_dict() for o in self.options]}


def merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Compose deux patchs : `llama_params` fusionnés, `speculative` remplacé."""
    out: dict[str, Any] = {}
    params = {**(base.get("llama_params") or {}), **(patch.get("llama_params") or {})}
    if params:
        out["llama_params"] = params
    if "speculative" in patch:
        out["speculative"] = patch["speculative"]
    elif "speculative" in base:
        out["speculative"] = base["speculative"]
    return out


def effective(
    llama_params: Mapping[str, Any], speculative: Mapping[str, Any] | None, patch: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Configuration obtenue en appliquant `patch` à la configuration courante."""
    params = {**llama_params, **(patch.get("llama_params") or {})}
    spec = patch["speculative"] if "speculative" in patch else speculative
    return params, (dict(spec) if spec else None)


def _changes_something(
    llama_params: Mapping[str, Any], speculative: Mapping[str, Any] | None, patch: Mapping[str, Any],
) -> bool:
    params, spec = effective(llama_params, speculative, patch)
    return params != dict(llama_params) or spec != (dict(speculative) if speculative else None)


def _speculative_options(
    speculative: Mapping[str, Any] | None, objective: str,
) -> list[Option]:
    if objective == "prefill" or not speculative:
        return []
    # Le speculative ralentit parfois : sa désactivation est toujours mesurée.
    return [Option("speculative désactivé", {"speculative": None}, "search")]


def draft_step(
    speculative: Mapping[str, Any] | None, objective: str, *, up: bool,
) -> Option | None:
    """Longueur de draft doublée (`up`) ou divisée par deux, entre 2 et 16 ; None si elle ne bouge pas."""
    if objective == "prefill" or not speculative or speculative.get("type") not in _DRAFTING_TYPES:
        return None
    spec = dict(speculative)
    current = int(spec.get("draft_max") or 16)
    n = min(16, 2 * current) if up else max(2, current // 2)
    if (n <= current) if up else (n >= current):
        return None
    draft_min = min(int(spec.get("draft_min") or 0), n)
    return Option(
        f"draft_max {n}", {"speculative": {**spec, "draft_max": n, "draft_min": draft_min}}, "search",
    )


def dimensions(
    *,
    llama_params: Mapping[str, Any],
    speculative: Mapping[str, Any] | None,
    findings: Sequence[Mapping[str, Any]],
    objective: str,
    unified: bool,
    cpu_cores: int,
    block_count: int | None = None,
) -> list[Dimension]:
    """Dimensions à explorer, ordonnées par gain attendu, options dédupliquées."""
    by_key: dict[str, list[Option]] = {key: [] for key in _ORDER}

    for finding in findings:
        dim = _ADVISOR_DIMENSIONS.get(str(finding.get("id")))
        patch = finding.get("patch")
        if dim is None or not patch or finding.get("fits_after") is False:
            continue
        if dim == "speculative" and objective == "prefill":
            continue
        if dim == "slots" and objective != "throughput":
            continue
        if dim == "batch" and objective == "decode":
            continue
        clean = {k: v for k, v in patch.items() if k in ("llama_params", "speculative")}
        if clean:
            by_key[dim].append(Option(str(finding.get("title") or finding["id"]), clean,
                                      f"advisor:{finding['id']}"))

    by_key["speculative"].extend(_speculative_options(speculative, objective))

    # Cache KV : f16 et q8_0 sont les deux points utiles (q4 dégrade la qualité).
    ctk, ctv = llama_params.get("cache_type_k"), llama_params.get("cache_type_v")
    for kind in ("f16", "q8_0"):
        if (ctk, ctv) != (kind, kind):
            by_key["kv_cache"].append(Option(
                f"cache KV {kind}", {"llama_params": {"cache_type_k": kind, "cache_type_v": kind}},
                "search",
            ))

    # Flash Attention : sans objet si le cache V est quantisé (llama-server
    # l'active de toute façon, il est requis).
    if ctv in _FULL_PRECISION:
        current = bool(llama_params.get("flash_attn"))
        by_key["flash_attn"].append(Option(
            "Flash Attention auto" if current else "Flash Attention forcée",
            {"llama_params": {"flash_attn": not current}}, "search",
        ))

    if objective != "decode":
        ubatch = int(llama_params.get("ubatch_size") or 512)
        batch = int(llama_params.get("batch_size") or 2048)
        for size in _UBATCH:
            if size != ubatch:
                by_key["batch"].append(Option(
                    f"ubatch {size}",
                    {"llama_params": {"ubatch_size": size, "batch_size": max(batch, size)}},
                    "search",
                ))

    # Threads : ne comptent que si le CPU calcule (experts ou couches en RAM).
    cpu_work = bool(llama_params.get("cpu_moe") or llama_params.get("n_cpu_moe"))
    ngl = int(llama_params.get("n_gpu_layers") if llama_params.get("n_gpu_layers") is not None else 999)
    if block_count and ngl < block_count:
        cpu_work = True
    if cpu_work and not unified and cpu_cores >= 4:
        current = int(llama_params.get("threads") or 0)
        for threads in sorted({cpu_cores, max(2, cpu_cores // 2)}, reverse=True):
            if threads != current:
                by_key["threads"].append(Option(
                    f"{threads} threads", {"llama_params": {"threads": threads}}, "search",
                ))

    out: list[Dimension] = []
    for key in _ORDER:
        seen: list[dict[str, Any]] = []
        options: list[Option] = []
        for option in by_key[key]:
            if option.patch in seen or not _changes_something(llama_params, speculative, option.patch):
                continue
            seen.append(option.patch)
            options.append(option)
        if options:
            out.append(Dimension(key, _LABELS[key], tuple(options)))
    return out
