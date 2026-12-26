"""
Collecteur unique de télémétrie de la console.

Une seule boucle lit tous les capteurs, à intervalle fixe. Les vues de la
console et l'exposition Prometheus lisent son dernier relevé : ouvrir dix
onglets ne lance aucune sonde de plus, et `/metrics` de llama-server, dont la
lecture remet des jauges à zéro, n'a plus qu'un seul lecteur régulier.

Chaque relevé va dans l'heure fine en mémoire et dans l'agrégat de la minute,
écrit dans SQLite à la minute suivante (`telemetry_store`). Ni une sonde, ni la
base, ne peut arrêter la boucle.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from pathlib import Path
from typing import Any

import live_stats
import model_manager as model_manager_module
import telemetry_store as store
from aio_compat import wait_for
from config import settings
from node_telemetry import NodeTelemetry, ProbeSlot

log = logging.getLogger(__name__)

# Laisse passer le démarrage ; un lifespan plus court (tests) ne sonde rien.
_FIRST_SAMPLE_DELAY_SECONDS = 1.0
# Attente des sondes à chaque relevé : la suivante part toujours à l'heure.
_GRACE_SECONDS = 1.5
_LAG_PERIOD_SECONDS = 0.25
_WRITE_TIMEOUT_SECONDS = 10.0
_STOP_WRITE_TIMEOUT_SECONDS = 2.0
# Un relevé plus vieux que trois intervalles n'est plus présenté comme actuel.
_STALE_INTERVALS = 3
# Une sonde garde sa dernière valeur au moins ce temps : llama-server ne répond
# pas pendant l'évaluation d'un gros lot de prompt.
_MIN_PROBE_AGE_SECONDS = 15.0
# Minutes gardées en attente si la base refuse les écritures.
_MAX_PENDING_ROWS = 2_000
# Nœud affiché pour la machine de l'orchestrateur en cluster.
GATEWAY_NODE = "gateway"

_STARTED_AT = time.monotonic()


def _manager() -> Any:
    # Relu à chaque fois : les tests remplacent le singleton du module.
    return model_manager_module.model_manager


def _disk_roles() -> list[tuple[str, Path]]:
    """Répertoires à mesurer ; seul leur rôle sort de la sonde."""
    models: list[Path] = []
    if settings.cluster_mode == "local":
        models = [Path(p) for p in settings.allowed_model_dirs]
        if not models:
            models = sorted({
                Path(model.path).parent for model in _manager().registry.list_all()
            })
    roles = [("models", path) for path in models]
    if str(settings.db_path) != ":memory:":
        roles.append(("database", settings.db_path.parent))
    roles.append(("logs", settings.log_dir))
    return roles


def _gateway_entry(
    process: dict[str, Any], queue: dict[str, Any], lag_ms: float | None
) -> dict[str, Any]:
    return {
        "uptime_seconds": round(time.monotonic() - _STARTED_AT, 1),
        **live_stats.snapshot(),
        "queue_enabled": bool(queue.get("enabled", False)),
        "queue_waiters": queue.get("waiters") or 0,
        "queue_max": queue.get("max_waiters") or 0,
        "event_loop_lag_ms": lag_ms,
        "rss_bytes": process.get("rss_bytes"),
        "cpu_pct": process.get("cpu_pct"),
    }


def _totals(models: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """
    Somme des modèles mesurés. Aucun modèle chargé : le débit est réellement
    nul. Des modèles chargés mais aucun mesuré : on ne sait pas, donc None.
    """
    ready = [model for model in models if model["state"] == "ready"]

    def total(name: str) -> float | int | None:
        values = [model[name] for model in ready if model[name] is not None]
        if ready and not values:
            return None
        amount = sum(values)
        return round(amount, 2) if isinstance(amount, float) else amount

    return {name: total(name) for name in store.TOTAL_METRICS}


class TelemetryCollector:
    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._interval = settings.telemetry_interval_seconds
        self._ring = store.RecentRing(self._interval)
        self._minute = store.MinuteAggregator()
        self._latest: dict[str, Any] | None = None
        self._llama: dict[str, dict] | None = None
        self._pending: list[store.Row] = []
        self._writer: asyncio.Task | None = None
        self._write_failing = False
        self._lag_ms: float | None = None
        self._node: NodeTelemetry | None = None
        self._cluster: ProbeSlot | None = None
        self._tasks: list[asyncio.Task] = []

    # ── Cycle de vie ──────────────────────────────────────────────────────────

    def start(self) -> None:
        """
        Démarre la boucle de collecte (inerte si TELEMETRY_ENABLED=false). Un
        lifespan relancé repart d'un état neuf : rien n'est lié à une boucle
        d'événements précédente.
        """
        loop = asyncio.get_running_loop()
        if any(not task.done() and task.get_loop() is loop for task in self._tasks):
            return
        self._reset()
        if not settings.telemetry_enabled:
            return
        self._tasks = [
            loop.create_task(self._run(), name="telemetry-collector"),
            loop.create_task(self._watch_loop_lag(), name="telemetry-loop-lag"),
        ]

    async def stop(self) -> None:
        """Arrête la boucle et écrit la minute en cours."""
        tasks, self._tasks = self._tasks, []
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for probe in (self._node, self._cluster):
            if probe is not None:
                await probe.stop()
        self._node = self._cluster = None
        self._pending.extend(self._minute.drain())
        writer, self._writer = self._writer, None
        try:
            if writer is not None:
                await wait_for(asyncio.shield(writer), _STOP_WRITE_TIMEOUT_SECONDS)
            await wait_for(self._write_pending(), _STOP_WRITE_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            if writer is not None and not writer.done():
                writer.cancel()
                await asyncio.gather(writer, return_exceptions=True)
            log.warning("Dernière minute de télémétrie abandonnée : base occupée.")
        except BaseException:
            if writer is not None and not writer.done():
                writer.cancel()
                await asyncio.gather(writer, return_exceptions=True)
            raise

    def _build_probes(self) -> None:
        manager = _manager()
        local = settings.cluster_mode == "local"
        self._node = NodeTelemetry(
            "local" if local else GATEWAY_NODE,
            managers=(lambda: getattr(_manager(), "_managers", {})) if local else dict,
            disk_roles=_disk_roles,
            cuda_visible_devices=settings.cuda_visible_devices,
            idle_timeout_seconds=settings.idle_timeout_seconds,
            gpu=local,
        )
        if not local and hasattr(manager, "collect_telemetry"):
            self._cluster = ProbeSlot("cluster", lambda: _manager().collect_telemetry())

    # ── Boucles ───────────────────────────────────────────────────────────────

    async def _run(self) -> None:
        await asyncio.sleep(_FIRST_SAMPLE_DELAY_SECONDS)
        self._build_probes()
        while True:
            started = time.time()
            # Horodatage calé sur la grille de l'intervalle : les points tombent
            # toujours dans le bon seau, et aucun retard ne se cumule.
            nominal = math.floor(started / self._interval + 0.05) * self._interval
            try:
                await self._collect(nominal)
            except Exception:
                log.exception("Relevé de télémétrie abandonné.")
            now = time.time()
            following = (math.floor(now / self._interval + 0.05) + 1) * self._interval
            await asyncio.sleep(max(0.05, following - now))

    async def _watch_loop_lag(self) -> None:
        """Pire retard de réveil depuis le dernier relevé : ce que subit une requête."""
        loop = asyncio.get_running_loop()
        while True:
            expected = loop.time() + _LAG_PERIOD_SECONDS
            await asyncio.sleep(_LAG_PERIOD_SECONDS)
            late = max(0.0, (loop.time() - expected) * 1000)
            self._lag_ms = round(max(self._lag_ms or 0.0, late), 2)

    async def _collect(self, ts: float) -> None:
        probes = self._node
        if probes is None:
            return
        max_age = max(_MIN_PROBE_AGE_SECONDS, _STALE_INTERVALS * self._interval)
        grace = min(_GRACE_SECONDS, self._interval / 2)
        if self._cluster is not None:
            task = self._cluster.kick()
            node, _ = await asyncio.gather(
                probes.sample(grace, max_age), asyncio.wait([task], timeout=2 * grace)
            )
        else:
            node = await probes.sample(grace, max_age)
        remote = self._cluster.current(max_age) if self._cluster is not None else None
        snapshot = self._assemble(node, remote)
        self._latest = snapshot
        if self._cluster is not None:
            self._llama = remote["llama"] if remote is not None else None
        else:
            self._llama = node["llama"]

        points, labels = store.flatten(snapshot), store.gpu_labels(snapshot)
        self._ring.add(ts, points, labels)
        self._pending.extend(self._minute.add(ts, points, labels))
        if self._pending and (self._writer is None or self._writer.done()):
            # Hors de la boucle de relevé : une base verrouillée ne la retarde pas.
            self._writer = asyncio.create_task(self._write_pending(), name="telemetry-write")

    def _assemble(self, node: dict[str, Any], remote: dict[str, Any] | None) -> dict[str, Any]:
        lag_ms, self._lag_ms = self._lag_ms, None
        nodes = [node, *(remote["nodes"] if remote else [])]
        unavailable = dict(node["unavailable"])
        if self._cluster is not None and self._cluster.error:
            unavailable["cluster"] = self._cluster.error
        if remote:
            unavailable.update(remote["unavailable"])
            for other in remote["nodes"]:
                for name, code in other["unavailable"].items():
                    unavailable[f"{other['node']}:{name}"] = code
        try:
            status = _manager().status()
        except Exception as exc:  # noqa: BLE001
            log.warning("Statut des modèles illisible : %s", type(exc).__name__)
            status, unavailable["models"] = {}, "status_unavailable"
        models = [model for entry in nodes for model in entry["models"]]
        if remote:
            self._apply_placement(models)
        return {
            "enabled": True,
            "ts": int(time.time() * 1000),
            "interval_seconds": self._interval,
            "stale": False,
            "unavailable": unavailable,
            "gateway": _gateway_entry(
                node["process"], status.get("capacity_queue") or {}, lag_ms
            ),
            "totals": _totals(models),
            "models": models,
            "gpus": [gpu for entry in nodes for gpu in entry["gpus"]],
            "hosts": [entry["host"] for entry in nodes],
        }

    @staticmethod
    def _apply_placement(models: list[dict[str, Any]]) -> None:
        """
        En cluster, le trafic va droit au llama-server : l'agent ignore depuis
        quand un modèle est inactif et quand il sera déchargé, la gateway le sait.
        """
        manager = _manager()
        idle = {
            (node["node_id"], loaded["model_id"]): (
                0.0 if loaded["active_requests"] else loaded["idle_seconds"]
            )
            for node in manager.cluster_status() for loaded in node["loaded_models"]
        }
        timeouts = {
            model.id: getattr(model, "idle_timeout_seconds", None)
            for model in manager.registry.list_all()
        }
        for model in models:
            own = timeouts.get(model["id"])
            model["idle_seconds"] = idle.get((model["node"], model["id"]))
            model["idle_timeout_seconds"] = (
                settings.idle_timeout_seconds if own is None else own
            ) or None

    # ── Écriture ──────────────────────────────────────────────────────────────

    async def _write_pending(self) -> None:
        batch = self._pending[:]
        if not batch:
            return
        try:
            await wait_for(store.write_rows(batch), _WRITE_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 — l'historique ne vaut pas une panne
            # Une ligne par panne ; les minutes en attente repartiront ensemble.
            if not self._write_failing:
                log.warning("Écriture de la télémétrie impossible : %s", type(exc).__name__)
            self._write_failing = True
            del self._pending[:-_MAX_PENDING_ROWS]
            return
        self._write_failing = False
        del self._pending[:len(batch)]

    # ── Lecture ───────────────────────────────────────────────────────────────

    def _is_stale(self) -> bool:
        if self._latest is None:
            return True
        age = time.time() - self._latest["ts"] / 1000
        # Âge négatif : l'horloge système a reculé, le relevé n'est plus datable.
        return not -self._interval <= age <= _STALE_INTERVALS * self._interval

    def latest(self) -> dict | None:
        """Dernier `LiveSnapshot`, ou None tant qu'aucun relevé n'a abouti."""
        if self._latest is None:
            return None
        return {**self._latest, "stale": self._is_stale()}

    def snapshot(self) -> dict[str, Any]:
        """`LiveSnapshot` toujours servi : sans relevé, seul l'état de la gateway est connu."""
        latest = self.latest()
        if latest is not None:
            return {**latest, "enabled": settings.telemetry_enabled}
        try:
            queue = _manager().status().get("capacity_queue") or {}
        except Exception:  # noqa: BLE001
            queue = {}
        return {
            "enabled": settings.telemetry_enabled,
            "ts": None,
            "interval_seconds": self._interval,
            # Pas encore de premier relevé juste après un démarrage : normal.
            "stale": not self._tasks
            or time.monotonic() - _STARTED_AT > _STALE_INTERVALS * self._interval,
            "unavailable": {},
            "gateway": _gateway_entry({}, queue, None),
            "totals": dict.fromkeys(store.TOTAL_METRICS),
            "models": [], "gpus": [], "hosts": [],
        }

    def llama_metrics(self) -> dict[str, dict] | None:
        """
        Métriques llama-server du dernier relevé, au format de
        `/admin/metrics/llama`. None s'il n'est pas frais : à l'appelant de sonder.
        """
        if self._is_stale() or self._llama is None:
            return None
        return self._llama

    async def history(self, window: str) -> dict[str, Any]:
        """`TelemetryHistory` : mémoire pour 15m et 1h, SQLite au-delà."""
        now = time.time()
        last = self._ring.last_ts
        if window in store.MEMORY_WINDOWS and last is not None and not self._is_stale():
            now = last
        grid = store.make_grid(window, now, self._interval)
        if window in store.MEMORY_WINDOWS:
            first = self._ring.first_ts
            # Mémoire vidée par un redémarrage : SQLite complète ce qui précède.
            if first is None or first > grid.start:
                await store.fill_from_database(grid, before=first)
            store.fill_from_memory(grid, self._ring)
        else:
            await store.fill_from_database(grid)
        return store.render(grid, window, await store.load_markers(grid))


collector = TelemetryCollector()
