"""
Routes admin : télémétrie instantanée et historique.

  GET /admin/telemetry/live             — dernier relevé du collecteur
  GET /admin/telemetry/history?window=  — courbes, ≤ 360 points par série

Aucune sonde n'est lancée ici : tout vient de `telemetry_collector`.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import APIRouter, Depends, Query

from auth import require_admin
from telemetry_collector import collector
from telemetry_schemas import HistoryWindow, LiveSnapshot, TelemetryHistory
from telemetry_store import WINDOWS

router = APIRouter(
    prefix="/admin/telemetry", tags=["telemetry"], dependencies=[Depends(require_admin)]
)

# Relire 30 jours de minutes prend des secondes et un point y couvre 2 h : le
# résultat est gardé un demi-pas (5 s pour 1 h), et un calcul en cours sert
# tous les onglets.
_CACHE_MAX_SECONDS = 120.0
_cache: dict[str, tuple[float, asyncio.Task[dict[str, Any]]]] = {}


def _evict_on_failure(
    window: str, entry: tuple[float, asyncio.Task[dict[str, Any]]]
) -> None:
    """Retire du cache toute tâche échouée ou annulée et consomme son exception."""
    task = entry[1]
    if task.cancelled():
        if _cache.get(window) is entry:
            del _cache[window]
        return
    if task.exception() is not None and _cache.get(window) is entry:
        del _cache[window]


def clear_cache() -> None:
    """Annule les calculs d'historique en cours et vide le cache (arrêt)."""
    entries = list(_cache.values())
    _cache.clear()
    for _ts, task in entries:
        if not task.done():
            task.cancel()


async def _cached_history(window: str) -> dict[str, Any]:
    now = time.monotonic()
    entry = _cache.get(window)
    loop = asyncio.get_running_loop()
    keep = min(_CACHE_MAX_SECONDS, WINDOWS[window][1] / 2)
    if (
        entry is None
        or now - entry[0] > keep
        or entry[1].get_loop() is not loop
        or entry[1].cancelled()
        or (entry[1].done() and entry[1].exception() is not None)
    ):
        task = loop.create_task(collector.history(window), name=f"history-{window}")
        entry = now, task
        _cache[window] = entry
        task.add_done_callback(lambda _t, w=window, e=entry: _evict_on_failure(w, e))
    # shield : le client qui part n'annule pas le calcul des autres.
    return await asyncio.shield(entry[1])


@router.get("/live", response_model=LiveSnapshot)
async def telemetry_live() -> dict[str, Any]:
    """Dernier relevé. `stale` : plus vieux que trois intervalles ; `null` : non mesuré."""
    return collector.snapshot()


@router.get("/history", response_model=TelemetryHistory)
async def telemetry_history(window: HistoryWindow = Query("1h")) -> dict[str, Any]:
    """
    Séries complètes et alignées : un intervalle sans relevé vaut `null`.
    `<métrique>` est la moyenne ; `<métrique>_max` s'y ajoute dès 6 h.
    """
    if window == "15m":
        return await collector.history(window)
    return await _cached_history(window)
