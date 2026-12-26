"""
Routes du conseiller de modèles.

- `GET  /admin/models/{id}/advice` : rapport complet (mémoire mesurée ou
  calculée, trafic, métriques live, drafts sur disque, constats chiffrés avec
  leur patch). Lit des en-têtes GGUF locaux : mode local uniquement.
- `POST /admin/models/{id}/drafts/search` : candidats drafts sur Hugging Face,
  chacun vérifié sur son en-tête distant avant d'être proposé. Réseau sortant
  par le même transport que les téléchargements (`DOWNLOAD_PROXY`).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException

import database as db
import events_api
import hub_pull
import load_report
from admin import _hub_transport, _max_model_capacity_gb, _scan_allowed_gguf_files
from advisor import discovery, drafts, report, rules, usage
from auth import require_admin
from bootstrap import hub
from config import settings
from metrics import _collect_llama_metrics
from model_manager import model_manager
from schemas import DraftSearchRequest, DraftSearchResponse, ModelAdviceResponse
from tuning import detect_hardware_profile

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["advisor"])

USAGE_WINDOW_HOURS = 168
DRAFT_SEARCH_TIMEOUT_SECONDS = 60.0


def _require_local(feature: str) -> None:
    if settings.cluster_mode != "local":
        raise HTTPException(
            status_code=501,
            detail=f"{feature} n'est disponible qu'en mode local : en cluster, les fichiers vivent sur les nœuds.",
        )


def _model_or_404(model_id: str):
    model = model_manager.registry.get(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Modèle '{model_id}' introuvable dans le registre.")
    return model


def _speculative_dict(model) -> dict[str, Any] | None:
    spec = model.speculative
    if spec is None:
        return None
    out = {k: v for k, v in asdict(spec).items() if v is not None}
    if out.get("draft_path") is not None:
        out["draft_path"] = str(out["draft_path"])
    return out


def _is_loaded(model_id: str) -> bool:
    is_loaded = getattr(model_manager, "is_model_loaded", None)
    return bool(is_loaded(model_id)) if is_loaded is not None else False


def _config_effect(
    model_id: str, rows: list[dict], events: dict | None,
) -> usage.ConfigEffect | None:
    """Trafic avant/après le dernier changement de configuration du journal, s'il y en a un."""
    changes = (events or {}).get("config_changes") or []
    if not rows or not changes:
        return None
    try:
        return usage.config_effect(
            rows,
            changed_at=changes[0]["created_at"],
            since=changes[1]["created_at"] if len(changes) > 1 else None,
            changed_keys=changes[0].get("changed_keys") or [],
        )
    except Exception:  # noqa: BLE001 — la vérification est un plus, jamais un prérequis
        log.exception("Conseiller : comparaison avant/après illisible pour '%s'", model_id)
        return None


async def gather_inputs(model_id: str) -> report.Inputs:
    """
    Tout ce que le conseiller croise pour un modèle, collecté sur la boucle.

    Partagé avec le labo de performance (`perf_lab.py`), qui en tire le profil
    de trafic, le plan mémoire de chaque variante et les patchs à mesurer.
    Les fichiers GGUF du répertoire autorisé sont listés plus tard, hors boucle.
    """
    model = _model_or_404(model_id)

    status_data = model_manager.status()
    vram_budget = status_data.get("vram_budget") or {}
    hw = detect_hardware_profile(
        total_vram_gb=float(vram_budget.get("total_gb") or settings.total_vram_gb),
        budget_net_gb=float(vram_budget.get("budget_net_gb") or settings.effective_vram_budget_gb()),
        gpu_measurement=vram_budget.get("gpu_measurement"),
    )
    budget = _max_model_capacity_gb() or hw.budget_net_gb

    stored = load_report.latest(model_id)
    # Relevé du collecteur : lire `/metrics` ici remettrait ses jauges à zéro.
    live = (await _collect_llama_metrics()).get(model_id)
    rows: list[dict] = []
    try:
        rows = await db.get_model_traffic_samples(model_id, USAGE_WINDOW_HOURS)
        profile = usage.profile(rows, window_hours=USAGE_WINDOW_HOURS)
    except Exception:  # noqa: BLE001 — sans journal d'usage, le rapport reste utile
        log.exception("Conseiller : journal d'usage illisible pour '%s'", model_id)
        profile = None
    events = await events_api.advisor_summary(model_id)
    effect = _config_effect(model_id, rows, events)

    return report.Inputs(
        model_id=model_id,
        path=Path(model.path),
        vram_gb=float(model.vram_gb),
        llama_params=asdict(model.llama_params),
        speculative=_speculative_dict(model),
        budget_gb=float(budget),
        unified=hw.unified_memory,
        hardware=hw.to_dict(),
        ram_total_gb=hw.ram_total_gb,
        mmproj_path=Path(model.mmproj_path) if model.mmproj_path else None,
        measured=stored.to_dict() if stored else None,
        live=live,
        usage=profile,
        loaded=_is_loaded(model_id),
        events=events,
        config_effect=effect,
        idle_timeout_seconds=(
            model.idle_timeout_seconds
            if model.idle_timeout_seconds is not None
            else settings.idle_timeout_seconds
        ),
    )


def local_gguf_files() -> list[Path]:
    """Fichiers GGUF des répertoires autorisés (drafts candidats). Bloquant."""
    allowed = list(settings.allowed_model_dirs or [])
    return [Path(f["path"]) for f in _scan_allowed_gguf_files(allowed) if not f["is_mmproj"]]


@router.get("/models/{model_id}/advice", response_model=ModelAdviceResponse)
async def model_advice(model_id: str, _: None = Depends(require_admin)) -> dict:
    """
    Rapport du conseiller pour un modèle du registre.

    Mémoire poste par poste (mesurée au dernier chargement quand la
    configuration n'a pas changé, sinon calculée depuis l'en-tête GGUF), profil
    de trafic des 7 derniers jours, métriques live si le modèle est chargé,
    drafts compatibles sur disque et constats triés du plus grave au moins grave.
    Chaque constat porte, s'il y a lieu, le patch du registre qui le corrige et
    son effet sur l'empreinte mémoire.
    """
    _require_local("Le conseiller")
    inputs = await gather_inputs(model_id)

    def _build() -> dict:
        return report.build(replace(inputs, local_files=local_gguf_files()))

    return await asyncio.to_thread(_build)


@router.post("/models/{model_id}/drafts/search", response_model=DraftSearchResponse)
async def search_hub_drafts(
    model_id: str,
    body: DraftSearchRequest = Body(default_factory=DraftSearchRequest),
    _: None = Depends(require_admin),
) -> dict:
    """
    Petits modèles de la même famille sur Hugging Face, vérifiés avant téléchargement.

    Sources : le dépôt saisi, la table revue des familles, puis une recherche
    bornée par éditeur et famille d'après l'en-tête GGUF (`advisor/discovery.py`).
    Chaque candidat est résolu comme `evaruntime models pull` (éditeur, puis
    ggml-org ; jamais une conversion tierce d'office), puis son en-tête GGUF
    est lu à distance : le vocabulaire est comparé à celui de la cible selon la
    règle de llama.cpp. Les échecs sont rendus, un par ligne, sans interrompre
    la recherche. Rien n'est téléchargé : `POST /admin/hub/pulls` avec
    `purpose: "draft"` s'en charge ensuite. Si aucun candidat n'est utilisable,
    la réponse dit pourquoi et liste les accélérations sans téléchargement.
    """
    _require_local("La recherche de drafts")
    model = _model_or_404(model_id)
    header = await asyncio.to_thread(drafts.cached_header, Path(model.path))
    if header is None:
        raise HTTPException(status_code=422, detail="En-tête GGUF du modèle illisible : rien à comparer.")

    transport = _hub_transport(timeout=hub.API_TIMEOUT_SECONDS)
    catalog = hub_pull.load_catalog()

    async def resolve(reference: str) -> hub.Resolution:
        return await hub.resolve(hub.parse_reference(reference), catalog, transport=transport)

    async def probe(source: hub.RepoInfo, variant: hub.Variant):
        return await hub.probe_header(
            source, variant, transport=transport, parse=hub_pull._parse_off_loop,
        )

    async def search(author: str, stem: str):
        return await discovery.hub_search(author, stem, transport=transport)

    async def discover(planned, room: int) -> discovery.Discovery:
        return await discovery.discover(header, search=search, exclude=planned, limit=room)

    extra = (body.reference,) if body.reference else ()
    result = await drafts.search_hub(
        header, resolve=resolve, probe=probe, extra_references=extra, discover=discover,
        timeout=DRAFT_SEARCH_TIMEOUT_SECONDS,
    )
    alternatives = []
    if not result.found_useful:
        spec = model.speculative
        alternatives = [
            f.to_dict() for f in rules.speculative_alternatives(
                header, drafts.advanced_options(header), spec.type if spec else None,
            )
        ]
    return {
        "candidates": [c.to_dict() for c in result.candidates],
        "problems": result.problems,
        "searched": result.searched,
        "explanation": result.explanation,
        "alternatives": alternatives,
    }
