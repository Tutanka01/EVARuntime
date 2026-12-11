"""
Auto-tune planifié : le labo de performance mesure seul, quand personne ne s'en sert.

Opt-in (`AUTOTUNE_SCHEDULE_ENABLED`), mode local uniquement. Une seule tâche
périodique, démarrée et arrêtée par le lifespan de `main.py`. À chaque tick
(`TICK_SECONDS`), au plus une expérience `autotune` est lancée, et seulement si
TOUT tient :

1. aucune expérience du labo ni benchmark en cours, pas d'attente en cours
   après une mesure planifiée interrompue ou en échec (`backoff`) ;
2. aucune demande de modèle depuis `AUTOTUNE_SCHEDULE_QUIET_MINUTES`
   (`LocalModelManager.last_request_at`, posé par chaque `ensure_model_loaded`) ;
3. aucun modèle pinné par une requête ;
4. l'heure courante (UTC) est parmi les `QUIET_HOURS` heures les plus calmes
   des 7 derniers jours de `usage_log`. Avec moins de `MIN_HISTORY_REQUESTS`
   requêtes (ou un journal illisible), seule l'inactivité décide ;
5. un modèle est dû : activé, lisible, dans `AUTOTUNE_SCHEDULE_MODELS` (vide =
   tous), jamais mesuré ou dont le dernier auto-tune réussi (manuel ou
   planifié) date d'au moins `AUTOTUNE_SCHEDULE_MIN_INTERVAL_DAYS` jours —
   sauf si ses `llama_params`/`speculative` ont changé depuis. Le plus
   anciennement mesuré passe en premier.

L'expérience est marquée `origin: scheduled` et cède au trafic : la première
requête cliente sur le modèle réservé l'annule (`perf_lab._yield_to_traffic`) ;
ce client reçoit le 503 + Retry-After de la réservation, le suivant recharge la
configuration du registre. Une mesure annulée ou en échec ne compte pas comme
mesurée, et l'ordonnanceur attend au moins une période calme avant de relancer.

Rien n'est jamais appliqué : la recommandation rejoint l'historique des
expériences, comme une expérience lancée depuis la console.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import database as db
from advisor_api import gather_inputs, local_gguf_files
from benchmark import benchmark_runner
from config import settings
from model_manager import model_manager
from perf_lab import Experiment, perf_lab

log = logging.getLogger(__name__)

TICK_SECONDS = 300
HISTORY_HOURS = 168
# Heures de la journée considérées calmes : les 6 moins chargées (ex aequo inclus).
QUIET_HOURS = 6
# En dessous (une requête par heure en moyenne sur 7 jours), l'histogramme ne
# dit rien : l'inactivité seule décide.
MIN_HISTORY_REQUESTS = 168
RUNS_LOOKBACK = 50


# ── Décision pure (testée sans horloge ni attente) ───────────────────────────

@dataclass(frozen=True)
class Candidate:
    model_id: str
    last_at: datetime | None = None  # dernier auto-tune réussi, manuel ou planifié
    last_experiment_id: str | None = None
    last_origin: str | None = None
    config_changed: bool = False  # llama_params/speculative ≠ ceux du dernier auto-tune
    failed_at: datetime | None = None  # dernier auto-tune planifié en échec (hors cession)


@dataclass(frozen=True)
class Probes:
    now: datetime  # UTC
    idle_seconds: float
    busy_reason: str | None
    active_requests: bool
    hourly_counts: Mapping[int, int] | None
    candidates: Sequence[Candidate]
    backoff_until: datetime | None = None


@dataclass(frozen=True)
class Decision:
    model_id: str | None
    reason: str
    next_model: str | None = None
    quiet_hours: frozenset[int] | None = None


def quiet_hours(counts: Mapping[int, int] | None) -> frozenset[int] | None:
    """Les heures UTC les plus calmes ; None quand l'historique est trop maigre."""
    if counts is None:
        return None
    hours = {h: int(counts.get(h, 0)) for h in range(24)}
    if sum(hours.values()) < MIN_HISTORY_REQUESTS:
        return None
    ceiling = sorted(hours.values())[QUIET_HOURS - 1]
    return frozenset(h for h, n in hours.items() if n <= ceiling)


def not_due_reason(c: Candidate, now: datetime, min_interval: timedelta) -> str | None:
    """Pourquoi ce modèle n'est pas à mesurer maintenant ; None s'il est dû."""
    if c.failed_at is not None and now - c.failed_at < min_interval:
        return "dernier auto-tune planifié en échec il y a moins de l'intervalle minimal"
    if c.last_at is None or c.config_changed:
        return None
    if now - c.last_at < min_interval:
        return "mesuré il y a moins de l'intervalle minimal, configuration inchangée"
    return None


def pick(candidates: Sequence[Candidate], now: datetime, min_interval: timedelta) -> Candidate | None:
    """Le modèle dû le plus anciennement mesuré (jamais mesuré d'abord)."""
    due = [c for c in candidates if not_due_reason(c, now, min_interval) is None]
    if not due:
        return None
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    return min(due, key=lambda c: (c.last_at or epoch, c.model_id))


def decide(p: Probes, *, quiet_seconds: float, min_interval: timedelta) -> Decision:
    """Lancer (model_id) ou attendre (raison en français), sans effet de bord."""
    nxt = pick(p.candidates, p.now, min_interval)
    hours = quiet_hours(p.hourly_counts)
    base = {"next_model": nxt.model_id if nxt else None, "quiet_hours": hours}

    def wait(reason: str) -> Decision:
        return Decision(None, reason, **base)

    if p.busy_reason:
        return wait(f"Mesure déjà en cours : {p.busy_reason}")
    if p.backoff_until is not None and p.now < p.backoff_until:
        minutes = max(1, round((p.backoff_until - p.now).total_seconds() / 60))
        return wait(
            "Attente après une mesure planifiée interrompue ou en échec "
            f"(encore {minutes} min)."
        )
    if p.idle_seconds < quiet_seconds:
        return wait(
            f"Trafic récent : dernière requête il y a {int(p.idle_seconds // 60)} min, "
            f"{int(quiet_seconds // 60)} min de calme exigées."
        )
    if p.active_requests:
        return wait("Une requête est en cours de traitement.")
    if hours is not None and p.now.hour not in hours:
        return wait(
            f"{p.now.hour:02d} h UTC n'est pas parmi les heures les plus calmes "
            "des 7 derniers jours."
        )
    if not p.candidates:
        return wait("Aucun modèle éligible (activé, lisible, dans la liste visée).")
    if nxt is None:
        return wait(
            "Aucun modèle à mesurer : tous mesurés récemment, configuration inchangée."
        )
    return Decision(nxt.model_id, f"Auto-tune planifié lancé sur '{nxt.model_id}'.", **base)


# ── Ordonnanceur ─────────────────────────────────────────────────────────────

def _normalized(value: Any) -> Any:
    """Forme JSON : un run persisté se compare à la configuration en mémoire."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _readable(path: Path | str) -> bool:
    p = Path(path)
    return p.is_file() and os.access(p, os.R_OK)


def _parse(stamp: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(stamp))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


class AutotuneScheduler:
    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._task: asyncio.Task[None] | None = None
        self._disabled_reason: str | None = None
        self._current: Experiment | None = None
        self._backoff_until: datetime | None = None
        self._last: Decision | None = None
        self._last_at: datetime | None = None
        self._candidates: list[Candidate] = []
        # Dernière mesure planifiée par modèle (mémoire du processus).
        self._runs: dict[str, dict[str, Any]] = {}
        self._failed_at: dict[str, datetime] = {}

    # ── Cycle de vie ─────────────────────────────────────────────────────────

    def start(self) -> None:
        if not settings.autotune_schedule_enabled:
            self._disabled_reason = "Désactivé (AUTOTUNE_SCHEDULE_ENABLED=false)."
            return
        if settings.cluster_mode != "local":
            self._disabled_reason = (
                "Non démarré : le labo de performance n'existe qu'en mode local."
            )
            log.info("Auto-tune planifié non démarré : CLUSTER_MODE=%s.", settings.cluster_mode)
            return
        self._disabled_reason = None
        self._task = asyncio.create_task(self._loop(), name="autotune-schedule")
        log.info(
            "Auto-tune planifié actif : %d min de calme, %d jour(s) entre deux mesures.",
            settings.autotune_schedule_quiet_minutes,
            settings.autotune_schedule_min_interval_days,
        )

    async def stop(self) -> None:
        """Arrêt : annule la tâche périodique (avant l'arrêt du labo)."""
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(TICK_SECONDS)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — un tick raté ne tue pas l'ordonnanceur
                log.exception("Auto-tune planifié : tick en échec (reprise au suivant).")

    # ── Tick ─────────────────────────────────────────────────────────────────

    async def tick(self) -> Decision:
        now = self._clock()
        self._collect(now)
        quiet = settings.autotune_schedule_quiet_minutes * 60.0
        min_interval = timedelta(days=settings.autotune_schedule_min_interval_days)
        seen_request = model_manager.last_request_at
        probes = await self._probes(now)
        decision = decide(probes, quiet_seconds=quiet, min_interval=min_interval)
        self._last, self._last_at = decision, now
        for c in probes.candidates:
            why = not_due_reason(c, now, min_interval)
            if why:
                log.debug("Auto-tune planifié : '%s' ignoré (%s).", c.model_id, why)
        if decision.model_id is None:
            log.debug("Auto-tune planifié : %s", decision.reason)
            return decision
        return await self._launch(decision, seen_request, now)

    async def _probes(self, now: datetime) -> Probes:
        busy = perf_lab.busy_reason()
        if busy is None and benchmark_runner.is_running:
            busy = "un benchmark est en cours."
        try:
            counts: Mapping[int, int] | None = await db.get_hourly_request_counts(HISTORY_HOURS)
        except Exception:  # noqa: BLE001 — sans histogramme, l'inactivité seule décide
            log.debug("Auto-tune planifié : journal d'usage illisible.", exc_info=True)
            counts = None
        self._candidates = await self._gather_candidates()
        return Probes(
            now=now,
            idle_seconds=time.monotonic() - model_manager.last_request_at,
            busy_reason=busy,
            active_requests=model_manager.has_active_requests(),
            hourly_counts=counts,
            candidates=self._candidates,
            backoff_until=self._backoff_until,
        )

    async def _gather_candidates(self) -> list[Candidate]:
        wanted = set(settings.autotune_schedule_models)
        models = [
            m for m in model_manager.registry.list_enabled() if not wanted or m.id in wanted
        ]
        readable = await asyncio.to_thread(lambda: [m for m in models if _readable(m.path)])
        out: list[Candidate] = []
        for model in readable:
            try:
                stored = await db.list_perf_runs(model.id, "experiment", limit=RUNS_LOOKBACK)
            except Exception:  # noqa: BLE001
                log.debug("Auto-tune planifié : historique illisible pour '%s'.", model.id)
                stored = []
            runs = [
                r for r in perf_lab.list_for_model(model.id) + stored
                if r.get("kind") == "autotune" and r.get("status") == "completed"
            ]
            last = max(runs, key=lambda r: str(r.get("started_at") or ""), default=None)
            current = model.to_dict()
            changed = last is not None and (
                _normalized(last.get("llama_params")) != _normalized(current.get("llama_params"))
                or _normalized(last.get("speculative")) != _normalized(current.get("speculative"))
            )
            out.append(Candidate(
                model_id=model.id,
                last_at=_parse(last.get("finished_at") or last.get("started_at")) if last else None,
                last_experiment_id=last.get("experiment_id") if last else None,
                last_origin=(last.get("origin") or "manual") if last else None,
                config_changed=changed,
                failed_at=self._failed_at.get(model.id),
            ))
        return out

    async def _launch(self, decision: Decision, seen_request: float, now: datetime) -> Decision:
        model_id = decision.model_id
        if model_id is None:
            raise RuntimeError("Ordonnanceur du labo : décision de lancement sans modèle.")

        def refused(reason: str, *, model_fault: bool) -> Decision:
            if model_fault:
                self._failed_at[model_id] = now
            self._backoff_until = now + timedelta(minutes=settings.autotune_schedule_quiet_minutes)
            self._last = replace(decision, model_id=None, reason=reason)
            log.debug("Auto-tune planifié : lancement refusé pour '%s'.", model_id)
            return self._last

        try:
            inputs = await gather_inputs(model_id)
            inputs = replace(inputs, local_files=await asyncio.to_thread(local_gguf_files))
            if model_manager.last_request_at != seen_request:
                self._last = replace(
                    decision, model_id=None, reason="Requête arrivée pendant la préparation.",
                )
                log.debug("Auto-tune planifié : requête arrivée, '%s' non lancé.", model_id)
                return self._last
            exp = await perf_lab.start(
                model_manager, model_id, inputs, kind="autotune", origin="scheduled",
            )
        except RuntimeError as exc:
            # Labo ou benchmark occupé entre-temps : le moment, pas le modèle.
            return refused(f"Lancement refusé : {exc}", model_fault=False)
        except Exception as exc:  # noqa: BLE001 — préparation impossible pour ce modèle
            return refused(f"Lancement refusé : {exc}", model_fault=True)
        self._current = exp
        self._runs[model_id] = {"experiment_id": exp.experiment_id, "status": exp.status}
        log.info("Auto-tune planifié lancé : '%s' (%s).", model_id, exp.experiment_id)
        return decision

    def _collect(self, now: datetime) -> None:
        """Bilan de la mesure planifiée précédente, une fois terminée."""
        exp = self._current
        if exp is None or exp.status in ("pending", "running"):
            return
        self._current = None
        self._runs[exp.model_id] = {"experiment_id": exp.experiment_id, "status": exp.status}
        if exp.status == "completed":
            self._failed_at.pop(exp.model_id, None)
            return
        # Annulée par un client, ou réservation refusée (requêtes actives) :
        # ce n'est pas le modèle qui est en cause, seulement le moment.
        yielded = exp.yielded or (bool(exp.trials) and exp.trials[0].status == "skipped")
        if not yielded:
            self._failed_at[exp.model_id] = now
        self._backoff_until = now + timedelta(minutes=settings.autotune_schedule_quiet_minutes)

    # ── État (GET /admin/autotune/schedule) ──────────────────────────────────

    def state(self) -> dict[str, Any]:
        last = self._last
        min_interval = timedelta(days=settings.autotune_schedule_min_interval_days)
        now = self._clock()
        models = []
        for c in self._candidates:
            run = dict(self._runs.get(c.model_id) or {})
            if self._current is not None and self._current.model_id == c.model_id:
                run["status"] = self._current.status
            models.append({
                "model_id": c.model_id,
                "last_autotune_at": _iso(c.last_at),
                "last_experiment_id": c.last_experiment_id,
                "last_origin": c.last_origin,
                "config_changed": c.config_changed,
                "due": not_due_reason(c, now, min_interval) is None,
                "last_scheduled_status": run.get("status"),
                "last_scheduled_experiment_id": run.get("experiment_id"),
            })
        return {
            "enabled": settings.autotune_schedule_enabled,
            "running": self._task is not None and not self._task.done(),
            "reason": self._disabled_reason,
            "last_decision_at": _iso(self._last_at),
            "last_decision": last.reason if last else None,
            "next_model": last.next_model if last else None,
            "quiet_hours_utc": sorted(last.quiet_hours) if last and last.quiet_hours else None,
            "backoff_until": _iso(self._backoff_until),
            "current_experiment_id": self._current.experiment_id if self._current else None,
            "models": models,
        }


scheduler = AutotuneScheduler()
