"""
Journal des événements d'un modèle : routes admin et persistance SQLite.

- `GET  /admin/models/{id}/events?limit=…` : derniers événements (chargé,
  échec de chargement, crash, éviction, déchargement d'inactivité,
  configuration modifiée), le plus récent d'abord ;
- `POST /admin/models/{id}/events/ack` : acquitte tous les incidents du
  modèle (le badge de la console disparaît).

La persistance est branchée par le lifespan de `main.py` (`start_persistence`)
comme celle des relevés mémoire : `model_events` reste sans E/S, ce module
écrit chaque événement en tâche de fond, hors du chemin de la requête ou du
chargement qui l'a produit.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query

import database as db
import insights_cache
import model_events
from auth import require_admin
from background import fire_and_forget
from model_manager import model_manager
from schemas import ModelEventResponse, ModelEventsAckResponse

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["events"])

EVENTS_LIMIT_MAX = 200
# Fenêtre lue par le conseiller (crashs répétés, évictions fréquentes).
ADVISOR_WINDOW_HOURS = 24
# Fenêtre des changements de configuration lus par le conseiller : celle du
# profil de trafic (`advisor_api.USAGE_WINDOW_HOURS`), pour comparer avant/après.
CONFIG_CHANGES_WINDOW_HOURS = 168

# Écritures et acquittements sérialisés : un acquittement passe après les
# événements déjà planifiés, qui ne réapparaissent donc pas non acquittés.
# Un verrou par boucle d'événements : les tests enchaînent des boucles, et un
# verrou asyncio ne se partage pas entre deux boucles.
_write_lock: tuple[asyncio.AbstractEventLoop, asyncio.Lock] | None = None


def _lock() -> asyncio.Lock:
    global _write_lock
    loop = asyncio.get_running_loop()
    if _write_lock is None or _write_lock[0] is not loop:
        _write_lock = (loop, asyncio.Lock())
    return _write_lock[1]


def _model_or_404(model_id: str) -> None:
    if model_manager.registry.get(model_id) is None:
        raise HTTPException(status_code=404, detail=f"Modèle '{model_id}' introuvable dans le registre.")


@router.get("/models/{model_id}/events", response_model=list[ModelEventResponse])
async def list_model_events(
    model_id: str,
    limit: int = Query(50, ge=1, le=EVENTS_LIMIT_MAX),
    _: None = Depends(require_admin),
) -> list[dict]:
    """
    Journal du modèle, le plus récent d'abord : la cause d'un échec ou d'un
    crash reste consultable après coup. Rétention : 90 jours, 200 événements
    par modèle au plus.
    """
    _model_or_404(model_id)
    return await db.list_model_events(model_id, limit=limit)


@router.post("/models/{model_id}/events/ack", response_model=ModelEventsAckResponse)
async def acknowledge_model_events(
    model_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """Acquitte tous les événements du modèle : plus d'incident en attente."""
    _model_or_404(model_id)
    async with _lock():
        count = await db.acknowledge_model_events(model_id)
    model_events.acknowledge(model_id)
    insights_cache.invalidate()
    log.info("Admin : événements de '%s' acquittés (%d).", model_id, count)
    return {"model_id": model_id, "acknowledged": count}


async def advisor_summary(model_id: str) -> dict | None:
    """Événements des dernières 24 h, pour les règles du conseiller. None si illisible."""
    since = (
        datetime.now(timezone.utc) - timedelta(hours=ADVISOR_WINDOW_HOURS)
    ).isoformat(timespec="seconds")
    try:
        rows = await db.list_model_events(model_id, limit=EVENTS_LIMIT_MAX, since=since)
    except Exception:  # noqa: BLE001 — sans journal, le rapport reste utile
        log.exception("Conseiller : journal des événements illisible pour '%s'", model_id)
        return None
    summary = summarize(rows, window_hours=ADVISOR_WINDOW_HOURS)
    # Les deux derniers changements de configuration sur la fenêtre de trafic
    # du conseiller (7 jours, plus longue que les 24 h des incidents).
    try:
        changes = await db.list_model_events(
            model_id, limit=2, kind=model_events.CONFIG_CHANGED,
            since=(
                datetime.now(timezone.utc) - timedelta(hours=CONFIG_CHANGES_WINDOW_HOURS)
            ).isoformat(timespec="seconds"),
        )
    except Exception:  # noqa: BLE001 — sans ces dates, seule la vérification d'un changement manque
        log.exception("Conseiller : changements de configuration illisibles pour '%s'", model_id)
        changes = []
    summary["config_changes"] = [
        {
            "created_at": row.get("created_at"),
            "changed_keys": list((row.get("data") or {}).get("changed_keys") or []),
        }
        for row in changes
    ]
    return summary


# Événements dont l'enchaînement dit si un modèle revient juste après un
# déchargement d'inactivité, et clés numériques de `data` qu'ils portent.
_TIMELINE_KINDS = (model_events.LOAD_OK, model_events.IDLE_UNLOADED, model_events.EVICTED)
_TIMELINE_NUMBERS = ("load_seconds", "idle_seconds")


def _timeline(rows: list[dict]) -> list[dict]:
    """Chargements, déchargements d'inactivité et évictions, du plus ancien au plus récent.

    Horodatage et durées seulement : ni source, ni détail, ni identifiant de requête.
    """
    out: list[dict] = []
    for row in reversed(rows):  # `rows` : le plus récent d'abord
        kind = row.get("kind")
        if kind not in _TIMELINE_KINDS:
            continue
        item: dict = {"kind": kind, "created_at": row.get("created_at")}
        data = row.get("data") or {}
        for key in _TIMELINE_NUMBERS:
            value = data.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                item[key] = value
        out.append(item)
    return out


def summarize(rows: list[dict], *, window_hours: int) -> dict:
    """Résumé pur d'une liste d'événements (le plus récent d'abord)."""
    counts = dict.fromkeys(model_events.KINDS, 0)
    for row in rows:
        if row.get("kind") in counts:
            counts[row["kind"]] += 1

    def latest(kind: str) -> dict | None:
        row = next((r for r in rows if r.get("kind") == kind), None)
        if row is None:
            return None
        return {
            "created_at": row.get("created_at"),
            "source": row.get("source"),
            "detail": row.get("detail"),
            "data": row.get("data") or {},
        }

    return {
        "window_hours": window_hours,
        "counts": counts,
        "timeline": _timeline(rows),
        "last_crash": latest(model_events.CRASHED),
        "last_load_failure": latest(model_events.LOAD_FAILED),
        "unacked_incidents": sum(
            1 for r in rows
            if r.get("kind") in model_events.INCIDENT_KINDS and not r.get("acknowledged_at")
        ),
    }


# ── Persistance (branchée par le lifespan de main.py) ─────────────────────────

async def _write(event: model_events.ModelEvent) -> None:
    async with _lock():
        await db.save_model_event(event.to_dict())


def _sink(event: model_events.ModelEvent) -> None:
    fire_and_forget(_write(event), name="model-event-persist")


async def start_persistence() -> None:
    """Démarrage : réhydrate le résumé des incidents, puis branche la persistance."""
    try:
        for row in await db.unacked_incident_summaries():
            if model_manager.registry.get(row["model_id"]) is None:
                continue
            model_events.restore_summary(
                row["model_id"], row["count"], row["kind"], row["created_at"],
            )
    except Exception:  # noqa: BLE001 — un journal illisible ne bloque pas le démarrage
        log.exception("Journal des événements illisible : résumé des incidents ignoré.")
    model_events.set_sink(_sink)


def detach_persistence() -> None:
    model_events.set_sink(None)
