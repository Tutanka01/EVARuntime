"""
Routes des fiches de configuration mesurées (/admin/models/{id}/config-card).

- export : la fiche JSON de la configuration courante, avec ses mesures locales
  (409 si rien n'a été mesuré pour elle) ;
- essai : une fiche importée devient l'unique variante d'une expérience A/B du
  labo, par le même chemin que `POST /admin/models/{id}/experiments` (validation
  du registre, plan mémoire, réservation). Rien n'est écrit au registre.

Mode local uniquement, comme le labo : en cluster, llama-server vit sur les nœuds (501).
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

import config_cards
import database as db
import perf_api
from advisor import drafts
from advisor_api import gather_inputs
from auth import require_admin
from benchmark import benchmark_runner
from config import settings
from llama_version import probe_llama_version
from model_manager import model_manager
from perf_lab import perf_lab
from schemas import (
    ConfigCard,
    ExperimentPatchRequest,
    ExperimentRequest,
    ExperimentResponse,
    ExperimentVariantRequest,
)

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["performance"])

_HISTORY_LIMIT = 30


def _require_local() -> None:
    if settings.cluster_mode != "local":
        raise HTTPException(
            status_code=501, detail="Les fiches de configuration ne sont disponibles qu'en mode local.",
        )


def _model_or_404(model_id: str):
    model = model_manager.registry.get(model_id)
    if model is None:
        raise HTTPException(
            status_code=404, detail=f"Modèle '{model_id}' introuvable dans le registre.",
        )
    return model


async def _runs(live: list[dict[str, Any]], model_id: str, kind: str, key: str) -> list[dict[str, Any]]:
    """Runs en mémoire puis persistés (sans doublon), pour retrouver les mesures."""
    try:
        stored = await db.list_perf_runs(model_id, kind, limit=_HISTORY_LIMIT)
    except Exception:  # noqa: BLE001 — l'historique persistant est un confort
        log.exception("Fiche de configuration : historique illisible pour '%s'", model_id)
        stored = []
    seen = {run[key] for run in live}
    return live + [run for run in stored if run.get(key) not in seen]


def _headers(path: Path, draft_path: str | None):
    """En-têtes GGUF de la cible et de son draft. Bloquant : hors boucle asyncio."""
    return drafts.cached_header(path), drafts.cached_header(Path(draft_path)) if draft_path else None


@router.get("/models/{model_id}/config-card", response_model=ConfigCard)
async def export_config_card(
    model_id: str,
    _: None = Depends(require_admin),
) -> ConfigCard:
    """
    Fiche de configuration du modèle : identité du GGUF d'après son en-tête,
    configuration courante et mesures de CETTE configuration (benchmark et
    expérience les plus récents).

    Elle ne contient ni chemin, ni identifiant de modèle, ni trafic, ni
    identifiant de machine. Le SHA-256 n'y figure que s'il est attesté au
    registre (jamais calculé ici). 409 si la configuration actuelle n'a pas été
    mesurée.
    """
    _require_local()
    model = _model_or_404(model_id)
    model_dict = model.to_dict()
    inputs = await gather_inputs(model_id)
    draft_path = (model_dict.get("speculative") or {}).get("draft_path")
    header, draft_header = await asyncio.to_thread(_headers, Path(model.path), draft_path)
    benchmarks = await _runs(benchmark_runner.list_for_model(model_id), model_id, "benchmark", "job_id")
    experiments = await _runs(perf_lab.list_for_model(model_id), model_id, "experiment", "experiment_id")
    try:
        probe = await probe_llama_version(settings.llama_server_bin)
        release = config_cards.release_tag(probe.build)
    except Exception:  # noqa: BLE001 — la version est un confort, pas un préalable
        release = None
    try:
        return config_cards.build(
            model=model_dict,
            header=header,
            draft_header=draft_header,
            hardware=inputs.hardware,
            runtime_release=release,
            benchmarks=benchmarks,
            experiments=experiments,
        )
    except config_cards.NoMeasurementError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except config_cards.UnreadableHeaderError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/models/{model_id}/config-card/trial", response_model=ExperimentResponse, status_code=202,
)
async def trial_config_card(
    model_id: str,
    card: ConfigCard,
    _: None = Depends(require_admin),
) -> dict:
    """
    Essaie la configuration d'une fiche importée comme variante d'une expérience A/B.

    L'identité est vérifiée d'abord (409) : deux SHA-256 attestés égaux, ou, faute
    de preuve par hash, même architecture et même taille de fichier. Une fiche
    dont le speculative suppose un fichier draft est essayée sans cette partie ; la
    note de l'expérience dit ce qui a été appliqué et ignoré. Les chiffres de la
    fiche ne sont jamais repris : l'expérience mesure ici, avec la validation, le
    contrôle mémoire et la réservation d'une expérience A/B ordinaire.
    """
    _require_local()
    model = _model_or_404(model_id)
    header, _draft = await asyncio.to_thread(_headers, Path(model.path), None)
    try:
        config_cards.check_identity(card, local_sha256=model.sha256, header=header)
    except config_cards.IdentityMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    plan = config_cards.trial_plan(card)
    if not plan.patch:
        raise HTTPException(
            status_code=422, detail="La fiche ne contient aucune configuration applicable à essayer.",
        )
    body = ExperimentRequest(
        kind="ab",
        objective=plan.objective,
        variants=[ExperimentVariantRequest(
            label="Fiche importée", patch=ExperimentPatchRequest(**plan.patch),
        )],
    )
    result = await perf_api.start_experiment(model_id, body, None)
    result["notes"] = [plan.note, *result.get("notes", [])]
    live = perf_lab.get(result["experiment_id"])
    if live is not None:
        live.notes.insert(0, plan.note)
    return result
