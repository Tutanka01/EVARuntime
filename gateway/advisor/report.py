"""
Rapport du conseiller pour un modèle du registre : tout ce que la console affiche.

`build` est bloquant (lecture d'en-têtes GGUF locaux) et s'exécute hors de la
boucle asyncio ; la route lui passe les données déjà collectées (mesures,
métriques live, trafic, matériel). Le rapport ne contient que des nombres, des
booléens et des chemins déjà visibles de l'administrateur dans le registre.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bootstrap.gguf_meta import GgufHeader

from . import drafts, memory, rules
from .usage import ConfigEffect, UsageProfile

HeaderOf = Callable[[Path], "GgufHeader | None"]


@dataclass
class Inputs:
    model_id: str
    path: Path
    vram_gb: float
    llama_params: dict[str, Any]
    speculative: dict[str, Any] | None
    budget_gb: float
    unified: bool
    hardware: dict[str, Any]
    ram_total_gb: float | None = None
    mmproj_path: Path | None = None
    measured: dict[str, Any] | None = None
    live: dict[str, Any] | None = None
    usage: UsageProfile | None = None
    local_files: Sequence[Path] = ()
    header_of: HeaderOf = drafts.cached_header
    extra: dict[str, Any] = field(default_factory=dict)
    loaded: bool = False
    # Résumé du journal des événements (`events_api.advisor_summary`).
    events: dict[str, Any] | None = None
    # Trafic chronométré avant/après le dernier changement de configuration.
    config_effect: ConfigEffect | None = None
    # Inactivité avant déchargement EFFECTIVE (réglage du modèle, sinon global ;
    # 0 = jamais). None : inconnue, la règle ne propose alors aucune valeur.
    idle_timeout_seconds: int | None = None


def gguf_summary(header: GgufHeader) -> dict[str, Any]:
    """Ce que la console montre d'un en-tête : faits du fichier, sans chemin."""
    tensors = header.tensors
    return {
        "architecture": header.architecture,
        "model_name": header.model_name,
        "basename": header.basename,
        "size_label": header.size_label,
        "file_size_gb": round(header.file_size / memory.GIB, 2),
        "block_count": header.block_count,
        "context_length": header.context_length,
        "embedding_length": header.embedding_length,
        "head_count": header.head_count,
        "head_count_kv": header.head_count_kv,
        "vocab_size": header.vocab_size,
        "is_moe": header.is_moe,
        "expert_count": header.expert_count,
        "expert_used_count": header.expert_used_count,
        "expert_gb": (
            round(tensors.expert_bytes / memory.GIB, 2) if tensors and tensors.expert_bytes else None
        ),
        "has_mtp": header.has_mtp,
        "nextn_predict_layers": header.nextn_predict_layers,
        "sliding_window": header.sliding_window,
        "swa_layer_count": header.swa_layer_count,
        "quantization_types": sorted(tensors.bytes_by_type) if tensors and tensors.bytes_by_type else [],
        "tokenizer": header.tokenizer.to_dict() if header.tokenizer else None,
        "template": header.template.to_dict() if header.template else None,
        "sampling": dict(header.sampling),
    }


def _file_size(path: Path | None) -> int | None:
    if path is None:
        return None
    try:
        return path.stat().st_size
    except OSError:
        return None


Replan = Callable[[Mapping[str, Any]], "memory.MemoryPlan | None"]


def planner(inputs: Inputs) -> tuple[GgufHeader | None, Replan]:
    """
    En-tête de la cible et fonction de recalcul mémoire pour un patch.

    `replan(patch)` rend le plan mémoire de la configuration courante modifiée
    par `patch` (même forme que les patchs des constats), ou None si l'en-tête
    est illisible. Bloquant (lecture d'en-têtes) : hors boucle asyncio.
    """
    header = inputs.header_of(inputs.path)
    spec = inputs.speculative
    draft_path = Path(spec["draft_path"]) if spec and spec.get("draft_path") else None
    draft_header = inputs.header_of(draft_path) if draft_path else None
    mmproj_bytes = _file_size(inputs.mmproj_path)

    def replan(patch: Mapping[str, Any]) -> memory.MemoryPlan | None:
        if header is None:
            return None
        params = {**inputs.llama_params, **(patch.get("llama_params") or {})}
        new_spec = patch["speculative"] if "speculative" in patch else spec
        new_draft = draft_header
        if new_spec and new_spec.get("draft_path") and (
            draft_path is None or Path(new_spec["draft_path"]) != draft_path
        ):
            new_draft = inputs.header_of(Path(new_spec["draft_path"]))
        return memory.plan(
            header, params,
            budget_gb=inputs.budget_gb, unified=inputs.unified, ram_total_gb=inputs.ram_total_gb,
            speculative=new_spec, draft_header=new_draft, mmproj_bytes=mmproj_bytes,
            measured=inputs.measured,
        )

    return header, replan


def build(inputs: Inputs) -> dict[str, Any]:
    """Rapport complet. Bloquant : à appeler via `asyncio.to_thread`."""
    header, replan = planner(inputs)
    spec = inputs.speculative
    draft_path = Path(spec["draft_path"]) if spec and spec.get("draft_path") else None
    draft_header = inputs.header_of(draft_path) if draft_path else None

    plan = replan({})
    local: list[drafts.DraftCandidate] = []
    advanced: list[drafts.AdvancedOption] = []
    families: list[dict[str, Any]] = []
    if header is not None:
        local = drafts.local_candidates(
            header, inputs.path, inputs.local_files, header_of=inputs.header_of,
        )
        advanced = drafts.advanced_options(header)
        families = [{"key": f.key, "bases": list(f.bases)} for f in drafts.families_for(header)]

    ctx = rules.Context(
        model_id=inputs.model_id,
        llama_params=dict(inputs.llama_params),
        speculative=dict(spec) if spec else None,
        vram_gb=inputs.vram_gb,
        unified=inputs.unified,
        header=header,
        plan=plan,
        replan=replan,
        draft_header=draft_header,
        measured=inputs.measured,
        live=inputs.live,
        usage=inputs.usage,
        local_drafts=local,
        advanced=advanced,
        ram_total_gb=inputs.ram_total_gb,
        loaded=inputs.loaded,
        events=inputs.events,
        config_effect=inputs.config_effect,
        idle_timeout_seconds=inputs.idle_timeout_seconds,
    )
    # Sans en-tête lisible, seules les règles du journal ont de quoi conclure.
    findings = rules.evaluate(ctx) if header is not None else rules.evaluate(ctx, rules.EVENT_RULES)
    counts = {severity: 0 for severity in rules.SEVERITY_ORDER}
    for finding in findings:
        counts[finding.severity] += 1

    return {
        "model_id": inputs.model_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "header_readable": header is not None,
        "gguf": gguf_summary(header) if header else None,
        "draft_gguf": gguf_summary(draft_header) if draft_header else None,
        "hardware": inputs.hardware,
        "config": {
            "vram_gb": inputs.vram_gb,
            "llama_params": dict(inputs.llama_params),
            "speculative": dict(spec) if spec else None,
            "per_request_ctx": ctx.per_seq_ctx,
            "idle_timeout_seconds": inputs.idle_timeout_seconds,
        },
        "memory": plan.to_dict() if plan else None,
        "measured": inputs.measured,
        "live": inputs.live,
        "usage": inputs.usage.to_dict() if inputs.usage else None,
        "events": inputs.events,
        "drafts": {
            "local": [c.to_dict() for c in local],
            "advanced": [a.to_dict() for a in advanced],
            "hub_families": families,
        },
        "findings": [f.to_dict() for f in findings],
        "summary": counts,
    }
