"""
Fiches de configuration mesurées : une configuration, ce qu'elle a mesuré ici.

Module sans FastAPI. `build` assemble la fiche d'un modèle à partir de ce que le
labo et le benchmark ont enregistré pour SA configuration courante ; `check_identity`
et `trial_plan` préparent l'essai d'une fiche importée.

Ce que la fiche contient : le runtime (version de llama.cpp), un résumé matériel
(GPU, VRAM, mémoire unifiée, cœurs, famille d'OS), l'identité du GGUF d'après son
en-tête (architecture, nom publié, quantisation, taille, SHA-256 seulement s'il
est attesté au registre), la configuration (paramètres llama.cpp, speculative
sans fichier draft) et les mesures de cette configuration.

Ce qu'elle ne contient jamais : chemin de fichier, identifiant de modèle de
l'opérateur, nom d'hôte, identifiant ou numéro de série de GPU, adresse IP, trafic,
utilisateur, prompt. Une fiche importée n'est qu'une variante à mesurer : ses
chiffres ne sont jamais repris comme vérité locale.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from advisor import report
from bootstrap.gguf_meta import GgufHeader
from model_registry import DRAFT_MODEL_SPEC_TYPES
from schemas import (
    ConfigCard,
    ConfigCardConfig,
    ConfigCardDraft,
    ConfigCardHardware,
    ConfigCardMeasurement,
    ConfigCardMemory,
    ConfigCardModel,
    ConfigCardObjective,
    ConfigCardPrefill,
    ConfigCardRuntime,
    ConfigCardSpeculative,
    ConfigCardStat,
)

SCHEMA_VERSION = 1


class NoMeasurementError(LookupError):
    """Aucune mesure terminée ne correspond à la configuration courante."""


class UnreadableHeaderError(ValueError):
    """En-tête GGUF illisible : l'identité du modèle ne peut pas être établie."""


class IdentityMismatchError(ValueError):
    """La fiche ne décrit pas le même fichier que le modèle local."""


def release_tag(build: int | None) -> str | None:
    """Version de llama.cpp au format des publications (`b13079`), None si inconnue."""
    return f"b{build}" if build else None


# ── Mesures ───────────────────────────────────────────────────────────────────

def _stat(raw: Any) -> ConfigCardStat | None:
    if not isinstance(raw, Mapping) or raw.get("median") is None:
        return None
    return ConfigCardStat(
        median=raw["median"], min=raw.get("min"), max=raw.get("max"),
        n=raw.get("n"), spread_pct=raw.get("spread_pct"),
    )


def _memory(raw: Any) -> ConfigCardMemory | None:
    if not isinstance(raw, Mapping):
        return None
    return ConfigCardMemory(
        device_total_mib=raw.get("device_total_mib"),
        host_total_mib=raw.get("host_total_mib"),
        kv_bytes_per_token=raw.get("kv_bytes_per_token"),
        layers_offloaded=raw.get("layers_offloaded"),
        layers_total=raw.get("layers_total"),
    )


def _prefill(workload: Mapping[str, Any]) -> list[ConfigCardPrefill]:
    return [
        ConfigCardPrefill(tokens=point["tokens"], tps=_stat(point.get("tps")))
        for point in workload.get("prefill") or []
        if isinstance(point, Mapping) and isinstance(point.get("tokens"), int)
    ]


def _same_config(run: Mapping[str, Any], model: Mapping[str, Any]) -> bool:
    """La configuration enregistrée avec le run est celle du registre aujourd'hui."""
    return (run.get("llama_params") or {}) == (model.get("llama_params") or {}) and (
        (run.get("speculative") or None) == (model.get("speculative") or None)
    )


def _recency(run: Mapping[str, Any]) -> str:
    return str(run.get("finished_at") or run.get("started_at") or "")


def _from_benchmark(job: Mapping[str, Any]) -> ConfigCardMeasurement | None:
    workload = job.get("workload") or {}
    decode = _stat(workload.get("decode_tps"))
    if decode is None and job.get("decode_tokens_per_second"):
        decode = ConfigCardStat(
            median=job["decode_tokens_per_second"], spread_pct=job.get("decode_spread_pct"),
        )
    prefill = _prefill(workload)
    if decode is None and not prefill:
        return None
    return ConfigCardMeasurement(
        source="benchmark",
        measured_at=job.get("finished_at") or job.get("started_at"),
        decode_tps=decode,
        prefill=prefill,
        aggregate_tps=job.get("aggregate_tokens_per_second"),
        concurrency_streams=job.get("concurrency_streams"),
        memory=_memory(job.get("memory")),
        disturbed=bool(job.get("foreign_requests") or workload.get("disturbed")),
    )


def _from_experiment(exp: Mapping[str, Any]) -> ConfigCardMeasurement | None:
    """Mesure de la configuration actuelle de l'expérience (essai t0)."""
    t0 = next((t for t in exp.get("trials") or [] if t.get("trial_id") == "t0"), None)
    if not t0 or t0.get("status") != "completed" or not t0.get("workload"):
        return None
    workload = t0["workload"]
    decode = _stat(workload.get("decode_tps"))
    prefill = _prefill(workload)
    if decode is None and not prefill:
        return None
    concurrency = workload.get("concurrency") or {}
    objective = exp.get("objective")
    return ConfigCardMeasurement(
        source="experiment",
        measured_at=exp.get("finished_at") or exp.get("started_at"),
        objective=ConfigCardObjective(
            key=objective["key"],
            prompt_tokens=objective.get("prompt_tokens"),
            completion_tokens=objective.get("completion_tokens"),
            cache_ratio=objective.get("cache_ratio"),
        ) if isinstance(objective, Mapping) else None,
        decode_tps=decode,
        prefill=prefill,
        aggregate_tps=concurrency.get("aggregate_tps"),
        concurrency_streams=concurrency.get("streams"),
        memory=_memory(t0.get("memory")),
        drift_pct=exp.get("drift_pct"),
        fidelity_floor_pct=exp.get("fidelity_floor_pct"),
        disturbed=bool(workload.get("disturbed") or workload.get("foreign_requests")),
    )


def measurements_for(
    model: Mapping[str, Any],
    benchmarks: Sequence[Mapping[str, Any]],
    experiments: Sequence[Mapping[str, Any]],
) -> list[ConfigCardMeasurement]:
    """Dernier benchmark et dernière expérience terminés pour la configuration courante."""
    found: list[ConfigCardMeasurement] = []
    for runs, convert in ((benchmarks, _from_benchmark), (experiments, _from_experiment)):
        for run in sorted(runs, key=_recency, reverse=True):
            if run.get("status") != "completed" or not _same_config(run, model):
                continue
            measurement = convert(run)
            if measurement is not None:
                found.append(measurement)
                break
    return found


# ── Export ────────────────────────────────────────────────────────────────────

def _identity(header: GgufHeader) -> dict[str, Any]:
    summary = report.gguf_summary(header)
    return {
        "architecture": summary["architecture"],
        "general_name": summary["model_name"],
        "size_label": summary["size_label"],
        "quantization": summary["quantization_types"],
        "file_size_bytes": header.file_size,
    }


def build(
    *,
    model: Mapping[str, Any],
    header: GgufHeader | None,
    draft_header: GgufHeader | None,
    hardware: Mapping[str, Any],
    runtime_release: str | None,
    benchmarks: Sequence[Mapping[str, Any]],
    experiments: Sequence[Mapping[str, Any]],
    now: datetime | None = None,
) -> ConfigCard:
    """
    Fiche du modèle `model` (forme `ModelDefinition.to_dict()`).

    Lève `UnreadableHeaderError` sans en-tête et `NoMeasurementError` quand rien
    n'a été mesuré pour la configuration courante.
    """
    if header is None or not header.architecture or header.file_size <= 0:
        raise UnreadableHeaderError("En-tête GGUF illisible : l'identité du modèle est inconnue.")
    measurements = measurements_for(model, benchmarks, experiments)
    if not measurements:
        raise NoMeasurementError(
            "Aucune mesure n'existe pour la configuration actuelle de ce modèle : "
            "lancez d'abord un benchmark ou une expérience du labo de performance."
        )
    identity = _identity(header)
    spec_raw = model.get("speculative")
    speculative = None
    requires_draft = False
    draft = None
    if spec_raw:
        fields = ConfigCardSpeculative.model_fields
        speculative = ConfigCardSpeculative(**{k: v for k, v in spec_raw.items() if k in fields})
        requires_draft = speculative.type in DRAFT_MODEL_SPEC_TYPES or bool(spec_raw.get("draft_path"))
        if requires_draft and draft_header is not None:
            draft = ConfigCardDraft(**_identity(draft_header))
    gpu_name = str(hardware.get("gpu_name") or "")
    return ConfigCard(
        schema_version=SCHEMA_VERSION,
        created_at=(now or datetime.now(timezone.utc)).isoformat(),
        runtime=ConfigCardRuntime(llama_cpp_release=runtime_release),
        hardware=ConfigCardHardware(
            gpu_names=[gpu_name] if gpu_name else [],
            total_vram_gb=float(hardware.get("total_vram_gb") or 0),
            unified_memory=bool(hardware.get("unified_memory")),
            cpu_cores=int(hardware.get("cpu_cores") or 1),
            os_family=str(hardware.get("platform_system") or ""),
        ),
        model=ConfigCardModel(
            **identity,
            basename=header.basename,
            sha256=model.get("sha256"),
        ),
        config=ConfigCardConfig(
            llama_params=dict(model.get("llama_params") or {}),
            speculative=speculative,
            requires_draft=requires_draft,
            draft=draft,
            vram_gb=float(model["vram_gb"]),
        ),
        measurements=measurements,
    )


# ── Import comme essai A/B ────────────────────────────────────────────────────

def check_identity(
    card: ConfigCard, *, local_sha256: str | None, header: GgufHeader | None,
) -> None:
    """
    Refuse une fiche qui ne décrit pas le fichier local.

    Deux empreintes attestées doivent être égales. Faute de preuve par hash, la
    même architecture et la même taille de fichier sont exigées.
    """
    theirs = card.model.sha256
    if theirs and local_sha256:
        if theirs != local_sha256:
            raise IdentityMismatchError(
                "La fiche décrit un autre fichier : son empreinte SHA-256 diffère de celle "
                "du modèle local."
            )
        return
    if header is None:
        raise IdentityMismatchError(
            "En-tête GGUF local illisible : impossible de comparer la fiche au modèle."
        )
    if card.model.architecture != header.architecture:
        raise IdentityMismatchError(
            "La fiche décrit une autre architecture que le modèle local ; "
            "aucune empreinte SHA-256 ne permet d'établir l'identité."
        )
    if card.model.file_size_bytes != header.file_size:
        raise IdentityMismatchError(
            "La fiche décrit un fichier de taille différente du modèle local ; "
            "aucune empreinte SHA-256 ne permet d'établir l'identité."
        )


@dataclass(frozen=True)
class TrialPlan:
    patch: dict[str, Any]
    objective: str
    applied: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)

    @property
    def note(self) -> str:
        parts = ["Fiche importée : seule sa configuration est mesurée ici, ses chiffres ne sont pas repris."]
        parts.append("Appliqué : " + (", ".join(self.applied) or "rien") + ".")
        if self.dropped:
            parts.append("Ignoré : " + " ; ".join(self.dropped) + ".")
        return " ".join(parts)


def trial_plan(card: ConfigCard) -> TrialPlan:
    """Patch de la variante unique de l'essai, et ce qui a été appliqué ou ignoré."""
    config = card.config
    patch: dict[str, Any] = {}
    applied: list[str] = []
    dropped: list[str] = []
    if config.llama_params:
        patch["llama_params"] = dict(config.llama_params)
        applied.append(f"llama_params ({len(config.llama_params)} paramètre(s))")
    spec = config.speculative
    if spec is not None:
        if config.requires_draft or spec.type in DRAFT_MODEL_SPEC_TYPES:
            dropped.append(
                f"speculative '{spec.type}' (la fiche suppose un fichier draft, non transféré ; "
                "essai sans sa partie speculative)"
            )
        else:
            patch["speculative"] = spec.model_dump(exclude_none=True)
            applied.append(f"speculative ({spec.type})")
    dropped.append("vram_gb (recalculé localement)")
    dropped.append("mesures, matériel et runtime d'origine (indicatifs seulement)")
    objective = next(
        (m.objective.key for m in card.measurements if m.objective is not None), "auto",
    )
    return TrialPlan(patch=patch, objective=objective, applied=applied, dropped=dropped)
