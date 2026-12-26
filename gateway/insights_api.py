"""
Routes admin : analyses agrégées de l'usage (`/admin/insights/*`).

Couche mince : elle valide les paramètres, photographie l'état des modèles sur
la boucle asyncio, puis confie le calcul à `insights_cache` (thread dédié,
résultat gardé quelques secondes). Définitions des indicateurs : `insights_data`.

`tz` : minutes à AJOUTER à UTC pour obtenir l'heure locale du navigateur
(Paris l'hiver : 60 ; New York l'hiver : -300), soit
`-new Date().getTimezoneOffset()` en JavaScript.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Annotated, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query

import insights
import insights_overview
import insights_posture
import insights_requests
import model_events
from auth import require_admin
from config import settings
from insights_cache import cached
from insights_data import PERIODS
from insights_requests import LIMIT_MAX, Filters
from insights_schemas import (
    CapacityInsights,
    FleetEvents,
    ModelsInsights,
    OverviewInsights,
    PerformanceInsights,
    PostureInsights,
    ReliabilityInsights,
    RequestDetail,
    RequestList,
    TrafficInsights,
)
from model_manager import model_manager
from perf_workload import per_slot_context
from telemetry_collector import collector

router = APIRouter(prefix="/admin/insights", tags=["insights"], dependencies=[Depends(require_admin)])

# Import du module = démarrage du processus, à une seconde près.
_STARTED_AT = time.time()
# Délai avant de juger absente la télémétrie d'une gateway qui démarre.
_TELEMETRY_GRACE_SECONDS = 120
# Une page de requêtes doit montrer celle qui vient de finir.
_LIST_TTL_SECONDS = 2.0
_TYPICAL_TTL_SECONDS = 60.0
_MAX_SQLITE_ID = 2**63 - 1
# Bornes epoch acceptées par `sql_time` (1970-01-01 00:00:00 .. 9999-12-31 23:59:59 UTC).
_MIN_EPOCH_S = 0
_MAX_EPOCH_S = 253_402_300_799

Period = Annotated[Literal["24h", "7d", "30d"], Query(description="Période glissante, jusqu'à maintenant")]
ModelFilter = Annotated[Optional[str], Query(max_length=128, description="Limiter à un modèle")]
TimeZone = Annotated[int, Query(
    ge=-840, le=840, description="Minutes à ajouter à UTC pour obtenir l'heure locale",
)]
Label = Annotated[Optional[str], Query(max_length=64)]


def _fleet() -> dict[str, insights.ModelFacts]:
    """
    Photographie du registre. En mode cluster, un modèle n'a qu'une copie à la
    fois : ses slots sont ceux de sa définition, comme en local.
    """
    states = {m.get("id"): m.get("state") for m in model_manager.status().get("models", [])}
    fleet = {}
    for model in model_manager.registry.list_all():
        params = vars(model.llama_params) if getattr(model, "llama_params", None) else {}
        fleet[model.id] = insights.ModelFacts(
            state=str(states.get(model.id) or "unloaded"),
            enabled=bool(model.enabled),
            slots=params.get("parallel") or None,
            ctx_per_request=per_slot_context(params) or None,
            has_sha256=bool(getattr(model, "sha256", None)),
        )
    return fleet


@router.get("/overview", response_model=OverviewInsights)
async def insights_overview_route() -> dict:
    """Indicateurs des 24 dernières heures, comparés aux 24 précédentes, et points d'attention."""
    fleet, snapshot = _fleet(), collector.latest()
    now = time.time()
    expected = settings.telemetry_enabled and now - _STARTED_AT > _TELEMETRY_GRACE_SECONDS
    return await cached(
        ("overview",), lambda: insights_overview.overview(fleet, snapshot, expected, now)
    )


@router.get("/performance", response_model=PerformanceInsights)
async def insights_performance(period: Period = "24h", model: ModelFilter = None) -> dict:
    """Latence, vitesse et décomposition du temps des requêtes réussies."""
    now = time.time()
    return await cached(("performance", period, model), lambda: insights.performance(period, model, now))


@router.get("/capacity", response_model=CapacityInsights)
async def insights_capacity(period: Period = "24h", model: ModelFilter = None, tz: TimeZone = 0) -> dict:
    """Simultanéité reconstruite, attente, vitesse selon la charge et chargements."""
    fleet, now = _fleet(), time.time()
    return await cached(
        ("capacity", period, model, tz), lambda: insights.capacity(period, model, tz, fleet, now)
    )


@router.get("/reliability", response_model=ReliabilityInsights)
async def insights_reliability(period: Period = "24h", model: ModelFilter = None) -> dict:
    """Réussites, erreurs, abandons, refus, présence en mémoire et événements."""
    fleet, now = _fleet(), time.time()
    return await cached(
        ("reliability", period, model), lambda: insights.reliability(period, model, fleet, now)
    )


@router.get("/traffic", response_model=TrafficInsights)
async def insights_traffic(period: Period = "24h", model: ModelFilter = None, tz: TimeZone = 0) -> dict:
    """
    Volumes, routes, heures, tailles et premiers utilisateurs, d'un modèle ou de
    tous ; `models` compare toujours tous les modèles.
    """
    now = time.time()
    return await cached(("traffic", period, model, tz), lambda: insights.traffic(period, model, tz, now))


@router.get("/models", response_model=ModelsInsights)
async def insights_models(period: Period = "24h") -> dict:
    """Une ligne par modèle du registre ou ayant servi sur la période."""
    fleet, now = _fleet(), time.time()
    return await cached(("models", period), lambda: insights.models_comparison(period, fleet, now))


def _epoch(value: datetime) -> float:
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()


@router.get("/requests", response_model=RequestList)
async def insights_requests_list(
    period: Period = "24h",
    from_: Annotated[Optional[datetime], Query(
        alias="from", description="Fin de requête au plus tôt (ISO 8601, UTC par défaut) ; remplace `period`",
    )] = None,
    to: Annotated[Optional[datetime], Query(description="Fin de requête, exclue (défaut : maintenant)")] = None,
    model: ModelFilter = None,
    username: Annotated[Optional[str], Query(max_length=128)] = None,
    endpoint: Label = None,
    finish: Label = None,
    status: Annotated[Optional[Literal["ok", "error", "client_error", "server_error", "aborted"]], Query(
        description="`error` réunit `client_error` (4xx) et `server_error` (5xx)",
    )] = None,
    min_duration_ms: Annotated[Optional[int], Query(ge=0, le=_MAX_SQLITE_ID)] = None,
    q: Annotated[Optional[str], Query(max_length=128, description="Début d'un identifiant de requête")] = None,
    sort: Literal["recent", "duration", "ttft", "wait", "tokens"] = "recent",
    offset: Annotated[int, Query(ge=0, le=_MAX_SQLITE_ID)] = 0,
    limit: Annotated[int, Query(ge=1, le=LIMIT_MAX)] = 50,
) -> dict:
    """Journal des requêtes, filtré, trié (décroissant) et paginé ; `total` est exact."""
    now = time.time()
    try:
        # Le journal est à la seconde : une borne fractionnaire est arrondie vers le haut.
        # Sans `to`, on aligne la fin sur la grille du cache (`_LIST_TTL_SECONDS`)
        # pour que deux appels rapprochés partagent la même page en cache.
        end = (
            math.ceil(_epoch(to))
            if to
            else int(math.ceil(now / _LIST_TTL_SECONDS) * _LIST_TTL_SECONDS) + 1
        )
        start = math.ceil(_epoch(from_)) if from_ else end - PERIODS[period][0]
    except (OverflowError, ValueError):
        raise HTTPException(status_code=422, detail="Date hors limites.")
    if not (_MIN_EPOCH_S <= start <= _MAX_EPOCH_S and _MIN_EPOCH_S <= end <= _MAX_EPOCH_S):
        raise HTTPException(status_code=422, detail="Date hors limites.")
    if start >= end:
        raise HTTPException(status_code=422, detail="from doit précéder to.")
    filters = Filters(
        start=start, end=end, model=model, username=username, endpoint=endpoint, finish=finish,
        status=status, min_duration_ms=min_duration_ms, request_id_prefix=q,
    )
    return await cached(
        ("requests", filters, sort, offset, limit),
        lambda: insights_requests.list_requests(filters, sort, offset, limit), _LIST_TTL_SECONDS,
    )


@router.get("/requests/{request_id}", response_model=RequestDetail)
async def insights_request_detail(
    request_id: Annotated[int, Path(ge=1, le=_MAX_SQLITE_ID, description="`id` d'une ligne de la liste")],
) -> dict:
    """Une requête, celles qui étaient actives en même temps (anonymes) et les médianes du modèle."""
    # Ne jamais mettre en cache un 404 (None) : une requête qui vient de finir
    # doit être visible aussitôt à l'essai suivant.
    detail = await cached(
        ("request", request_id),
        lambda: insights_requests.request_detail(request_id),
        cache_none=False,
    )
    if detail is None:
        raise HTTPException(status_code=404, detail="Requête introuvable.")
    model, now = detail["request"]["model"], time.time()
    typical = await cached(
        ("typical", model), lambda: insights_requests.typical(model, now), _TYPICAL_TTL_SECONDS
    )
    return {**detail, "typical": typical}


@router.get("/events", response_model=FleetEvents)
async def insights_events(
    limit: Annotated[int, Query(ge=1, le=LIMIT_MAX)] = 50,
    kind: Annotated[Optional[str], Query(max_length=32)] = None,
    model: ModelFilter = None,
    before: Annotated[Optional[int], Query(ge=1, le=_MAX_SQLITE_ID)] = None,
) -> dict:
    """Événements de cycle de vie de tous les modèles, le plus récent d'abord."""
    if kind is not None and kind not in model_events.KINDS:
        raise HTTPException(status_code=422, detail=f"kind doit valoir : {', '.join(model_events.KINDS)}.")
    page = await cached(
        ("events", limit, kind, model, before),
        lambda: insights_requests.list_events(limit, kind, model, before), _LIST_TTL_SECONDS,
    )
    return {**page, "items": [insights.event_payload(row) for row in page["items"]]}


@router.get("/posture", response_model=PostureInsights)
async def insights_posture_route() -> dict:
    """Version, stockage, clés à revoir, quotas et empreintes déclarées."""
    fleet, now = _fleet(), time.time()
    return await cached(("posture",), lambda: insights_posture.posture(fleet, _STARTED_AT, now))
