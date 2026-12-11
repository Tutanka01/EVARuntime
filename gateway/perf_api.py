"""
Routes de performance (/admin/…) : benchmark 1-clic et labo de performance.

- benchmark : mesure de la configuration servie, sans couper les clients (le
  modèle reste partagé ; les requêtes servies pendant la mesure sont comptées
  et signalées) ;
- expériences : configuration actuelle contre variantes, en exclusivité
  (`perf_lab.py`), avec une recommandation chiffrée au-delà du bruit.

L'historique fusionne les runs en mémoire (en cours, récents) et ceux
persistés en SQLite (`perf_runs`), qui survivent aux redémarrages.
Mode local uniquement : en cluster, llama-server vit sur les nœuds (501).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ValidationError

import database as db
import load_report
from advisor import usage
from advisor_api import USAGE_WINDOW_HOURS, gather_inputs, local_gguf_files
from auth import require_admin
from background import fire_and_forget
from benchmark import benchmark_runner
from config import settings
from model_manager import model_manager
from perf_lab import Variant, perf_lab
from perf_scheduler import scheduler as autotune_scheduler
from schemas import (
    AutotuneScheduleResponse,
    BenchmarkJobResponse,
    ExperimentRequest,
    ExperimentResponse,
)

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["performance"])

HISTORY_LIMIT = 30


def _require_local(feature: str) -> None:
    if settings.cluster_mode != "local":
        raise HTTPException(
            status_code=501, detail=f"{feature} n'est disponible qu'en mode local.",
        )


def _require_model(model_id: str) -> None:
    if model_manager.registry.get(model_id) is None:
        raise HTTPException(
            status_code=404, detail=f"Modèle '{model_id}' introuvable dans le registre.",
        )


async def _traffic_profile(model_id: str) -> usage.UsageProfile | None:
    try:
        rows = await db.get_model_traffic_samples(model_id, USAGE_WINDOW_HOURS)
        return usage.profile(rows, window_hours=USAGE_WINDOW_HOURS)
    except Exception:  # noqa: BLE001 — sans journal d'usage, la mesure garde ses tailles par défaut
        log.exception("Performance : journal d'usage illisible pour '%s'", model_id)
        return None


async def _persisted(model_id: str, kind: str) -> list[dict[str, Any]]:
    try:
        return await db.list_perf_runs(model_id, kind, limit=HISTORY_LIMIT)
    except Exception:  # noqa: BLE001 — l'historique persistant est un confort
        log.exception("Performance : historique persistant illisible pour '%s'", model_id)
        return []


def _valid(schema: type[BaseModel], run: dict[str, Any]) -> bool:
    """Un run persisté par une version antérieure peut ne plus avoir la forme du contrat."""
    try:
        schema.model_validate(run)
    except ValidationError:
        return False
    return True


def _merge(
    live: list[dict[str, Any]],
    stored: list[dict[str, Any]],
    *,
    key: str,
    schema: type[BaseModel],
) -> list[dict[str, Any]]:
    """Runs en mémoire d'abord (état le plus frais), puis persistés, du plus récent au plus ancien."""
    seen = {run[key] for run in live}
    merged = live + [run for run in stored if run.get(key) not in seen and _valid(schema, run)]
    merged.sort(key=lambda run: str(run.get("started_at") or ""), reverse=True)
    return merged[:HISTORY_LIMIT]


async def _stored_run(run_id: str, schema: type[BaseModel]) -> dict[str, Any] | None:
    try:
        run = await db.get_perf_run(run_id)
    except Exception:  # noqa: BLE001
        log.exception("Performance : lecture du run '%s' impossible", run_id)
        return None
    return run if run is not None and _valid(schema, run) else None


# ── Benchmark 1-clic ──────────────────────────────────────────────────────────

@router.post("/models/{model_id}/benchmark", response_model=BenchmarkJobResponse, status_code=202)
async def start_model_benchmark(
    model_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """
    Mesure la configuration servie d'un modèle (asynchrone, 202).

    Charge le modèle s'il ne l'est pas (démarrage à froid mesuré), puis exécute
    une charge déterministe : échauffement, génération répétée (médiane et
    dispersion), prefill à taille exacte (512 tokens et la médiane des prompts
    du trafic réel), puis concurrence sur tous les slots. Le modèle continue de
    servir ses clients ; les requêtes servies pendant la mesure sont comptées
    et le résultat est alors signalé comme perturbé.
    """
    _require_local("Le benchmark 1-clic")
    _require_model(model_id)
    is_reserved = getattr(model_manager, "is_reserved", None)
    if is_reserved is not None and is_reserved(model_id):
        raise HTTPException(
            status_code=409,
            detail=f"Le modèle '{model_id}' est réservé par une expérience du labo de performance.",
        )
    profile = await _traffic_profile(model_id)
    representative = profile.p50_prompt_tokens if profile is not None and profile.significant else None

    # Après un redémarrage, le dernier run persisté sert de point de comparaison.
    if not any(job["status"] == "completed" for job in benchmark_runner.list_for_model(model_id)):
        for job in await _persisted(model_id, "benchmark"):
            if job.get("status") == "completed" and _valid(BenchmarkJobResponse, job):
                benchmark_runner.remember_previous(job)
                break
    try:
        job = benchmark_runner.start(
            model_manager, model_id, representative_prompt=representative or None,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.to_dict()


@router.get("/models/{model_id}/benchmarks", response_model=list[BenchmarkJobResponse])
async def list_model_benchmarks(
    model_id: str,
    _: None = Depends(require_admin),
) -> list[dict]:
    """Benchmarks d'un modèle, le plus récent d'abord (mémoire et historique persistant)."""
    _require_model(model_id)
    return _merge(
        benchmark_runner.list_for_model(model_id),
        await _persisted(model_id, "benchmark"),
        key="job_id",
        schema=BenchmarkJobResponse,
    )


@router.get("/benchmarks/{job_id}", response_model=BenchmarkJobResponse)
async def get_benchmark_job(
    job_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """État courant et résultats d'un benchmark."""
    job = benchmark_runner.get_job(job_id)
    if job is not None:
        return job.to_dict()
    stored = await _stored_run(job_id, BenchmarkJobResponse)
    if stored is None or "job_id" not in stored:
        raise HTTPException(status_code=404, detail=f"Benchmark '{job_id}' introuvable.")
    return stored


# ── Labo de performance ───────────────────────────────────────────────────────

@router.post(
    "/models/{model_id}/experiments", response_model=ExperimentResponse, status_code=202,
)
async def start_experiment(
    model_id: str,
    body: ExperimentRequest,
    _: None = Depends(require_admin),
) -> dict:
    """
    Lance une expérience du labo de performance (asynchrone, 202).

    - `baseline` : recharge et mesure la configuration du registre (relevé
      mémoire exact du journal de llama-server compris) ;
    - `ab` : configuration actuelle contre 1 à 4 variantes (patchs du registre,
      typiquement ceux des constats du conseiller) ;
    - `autotune` : recherche par coordonnées sur le speculative, l'offload MoE,
      le cache KV, flash-attention, les batchs, les threads et les slots, dans
      un budget de `max_trials` essais.

    Le modèle est réservé pendant l'expérience : ses clients reçoivent 503 et
    `Retry-After`, après drain des requêtes en cours (409 si elles ne se
    terminent pas, sauf `force`). Il est rechargé avec la configuration du
    registre à la fin s'il servait avant. Rien n'est écrit au registre : la
    recommandation est un patch à appliquer par `PATCH /admin/models/{id}`.
    """
    _require_local("Le labo de performance")
    _require_model(model_id)
    other = None
    if benchmark_runner.is_running:
        other = "Un benchmark est en cours : attendez sa fin pour lancer une expérience."
    inputs = await gather_inputs(model_id)
    inputs = replace(inputs, local_files=await asyncio.to_thread(local_gguf_files))
    variants = [
        Variant(v.label, v.patch.model_dump(exclude_unset=True)) for v in body.variants
    ]
    try:
        exp = await perf_lab.start(
            model_manager,
            model_id,
            inputs,
            kind=body.kind,
            variants=variants,
            objective=body.objective,
            max_trials=body.max_trials,
            force=body.force,
            other_measure=other,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return exp.to_dict()


@router.get("/models/{model_id}/experiments", response_model=list[ExperimentResponse])
async def list_experiments(
    model_id: str,
    _: None = Depends(require_admin),
) -> list[dict]:
    """Expériences d'un modèle, la plus récente d'abord (mémoire et historique persistant)."""
    _require_model(model_id)
    return _merge(
        perf_lab.list_for_model(model_id),
        await _persisted(model_id, "experiment"),
        key="experiment_id",
        schema=ExperimentResponse,
    )


@router.get("/experiments/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(
    experiment_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """État courant, essais et recommandation d'une expérience."""
    exp = perf_lab.get(experiment_id)
    if exp is not None:
        return exp.to_dict()
    stored = await _stored_run(experiment_id, ExperimentResponse)
    if stored is None or "experiment_id" not in stored:
        raise HTTPException(status_code=404, detail=f"Expérience '{experiment_id}' introuvable.")
    return stored


@router.post(
    "/experiments/{experiment_id}/cancel", response_model=ExperimentResponse, status_code=202,
)
async def cancel_experiment(
    experiment_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """
    Annule l'expérience en cours. Le modèle est libéré aussitôt (sans
    rechargement) : la prochaine requête le relance avec la configuration du
    registre.
    """
    exp = perf_lab.get(experiment_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Expérience '{experiment_id}' introuvable.")
    if not perf_lab.cancel(experiment_id):
        raise HTTPException(status_code=409, detail="Cette expérience n'est plus en cours.")
    return exp.to_dict()


@router.get("/autotune/schedule", response_model=AutotuneScheduleResponse)
async def get_autotune_schedule(_: None = Depends(require_admin)) -> dict:
    """
    État de l'auto-tune planifié (lecture seule) : activé ou non, dernière
    décision et sa raison, prochain modèle éligible, dernière mesure par modèle,
    tels que vus au dernier tick de l'ordonnanceur. Aucune action possible ici :
    la configuration passe par l'environnement (`AUTOTUNE_SCHEDULE_*`).
    """
    return autotune_scheduler.state()


# ── Persistance (branchée par le lifespan de main.py) ─────────────────────────

_load_report_lock: asyncio.Lock | None = None


async def _write_load_report(model_id: str) -> None:
    """
    Écrit l'état COURANT du relevé d'un modèle, pas celui de l'événement.

    Sérialisées par un verrou, les écritures successives laissent toujours en
    base le dernier état en mémoire, quel que soit l'ordre d'achèvement des
    tâches (un essai du labo suivi de la restauration du relevé, par exemple).
    """
    lock = _load_report_lock or asyncio.Lock()
    async with lock:
        stored = load_report.latest(model_id)
        if stored is None:
            await db.delete_load_report(model_id)
        else:
            await db.save_load_report(model_id, stored.measured_at, stored.to_payload())


def _load_report_sink(model_id: str, _stored: load_report.StoredReport | None) -> None:
    fire_and_forget(_write_load_report(model_id), name="load-report-persist")


def _run_sink(kind: str):
    def sink(run: dict[str, Any]) -> None:
        fire_and_forget(db.save_perf_run(kind, run), name=f"perf-run-{kind}")
    return sink


async def start_persistence() -> None:
    """Démarrage : réhydrate les relevés mémoire persistés, puis branche la persistance."""
    global _load_report_lock
    _load_report_lock = asyncio.Lock()
    try:
        restored = 0
        for model_id, payload in await db.list_load_reports():
            # Un modèle retiré du registre ne retrouve pas son relevé.
            if model_manager.registry.get(model_id) is None:
                continue
            restored += int(load_report.restore(model_id, payload))
        if restored:
            log.info("Relevés mémoire réhydratés : %d modèle(s).", restored)
    except Exception:  # noqa: BLE001 — un historique illisible ne bloque pas le démarrage
        log.exception("Relevés mémoire persistés illisibles : ignorés.")
    load_report.set_sink(_load_report_sink)
    benchmark_runner.on_finished = _run_sink("benchmark")
    perf_lab.on_finished = _run_sink("experiment")


async def stop_measurements() -> None:
    """
    Arrêt : interrompt la mesure en cours. Le labo rend son modèle dans son
    `finally` ; la persistance du run part en tâche de fond, vidée par
    `drain_pending` avant la fermeture de la base.
    """
    await perf_lab.shutdown()
    await benchmark_runner.shutdown()


def detach_persistence() -> None:
    load_report.set_sink(None)
    benchmark_runner.on_finished = None
    perf_lab.on_finished = None
