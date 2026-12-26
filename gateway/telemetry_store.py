"""
Historique de télémétrie : 1 h fine en mémoire, puis une ligne par minute dans
SQLite (`telemetry_samples`).

Un relevé est aplati en `{(scope, key): {métrique: valeur}}`. Une valeur
absente n'est jamais stockée : à la lecture, un trou reste un trou.

Ligne SQLite : `payload` est un objet JSON `{métrique: [moyenne, maximum]}`, ou
un nombre seul quand les deux sont égaux (cas courant d'une machine au repos,
qui divise la taille de l'historique). `_index` et `_name` décrivent un GPU.
"""
from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import database as db

SeriesKey = tuple[str, str]  # (scope, key)
Values = dict[str, float]

GATEWAY_METRICS = (
    "in_flight", "streaming", "requests_per_minute", "refusals_per_minute",
    "active_users_5m", "reserved_tokens", "queue_waiters", "queue_max",
    "event_loop_lag_ms", "rss_bytes", "cpu_pct",
)
TOTAL_METRICS = ("decode_tps", "prefill_tps", "slots_busy", "slots_total", "requests_deferred")
MODEL_METRICS = (
    "decode_tps", "prefill_tps", "per_request_tps", "slots_busy", "slots_total",
    "requests_deferred", "context_used_tokens", "context_total_tokens",
    "cache_hit_ratio", "acceptance_ratio", "tokens_per_decode", "rss_bytes",
    "cpu_pct", "gpu_memory_mb",
)
# `throttled` : part du temps passé bridé (0–1), absente du relevé instantané.
GPU_METRICS = (
    "utilization_pct", "memory_utilization_pct", "temperature_c",
    "temperature_limit_c", "power_w", "power_limit_w", "clock_sm_mhz",
    "clock_mem_mhz", "fan_pct", "memory_used_mb", "memory_total_mb", "throttled",
)
HOST_METRICS = (
    "cpu_pct", "load_1m", "memory_total_bytes", "memory_available_bytes",
    "swap_total_bytes", "swap_used_bytes", "network_rx_bps", "network_tx_bps",
    "disk_read_bps", "disk_write_bps",
)
METRICS: dict[str, tuple[str, ...]] = {
    "gateway": GATEWAY_METRICS + TOTAL_METRICS,
    "model": MODEL_METRICS,
    "gpu": GPU_METRICS,
    "host": HOST_METRICS,
}

MEMORY_SECONDS = 3600
MAX_POINTS = 360
MAX_MARKERS = 500
# fenêtre → (durée, pas), en secondes ; jamais plus de MAX_POINTS points.
WINDOWS: dict[str, tuple[int, int]] = {
    "15m": (900, 5),
    "1h": (3600, 10),
    "6h": (6 * 3600, 60),
    "24h": (24 * 3600, 240),
    "7d": (7 * 86400, 1800),
    "30d": (30 * 86400, 7200),
}
MEMORY_WINDOWS = frozenset({"15m", "1h"})


def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _pick(source: Mapping[str, Any], names: Iterable[str]) -> Values:
    return {
        name: float(value) for name in names
        if _finite(value := source.get(name))
    }


def series_key(node: str, name: str) -> str:
    """Un identifiant de nœud ne contient pas « / » (`nodes_config`)."""
    return f"{node}/{name}"


def flatten(snapshot: Mapping[str, Any]) -> dict[SeriesKey, Values]:
    """LiveSnapshot → valeurs numériques par série."""
    points: dict[SeriesKey, Values] = {
        ("gateway", ""): {
            **_pick(snapshot["gateway"], GATEWAY_METRICS),
            **_pick(snapshot["totals"], TOTAL_METRICS),
        }
    }
    for model in snapshot["models"]:
        points["model", series_key(model["node"], model["id"])] = _pick(model, MODEL_METRICS)
    for gpu in snapshot["gpus"]:
        if gpu.get("visible") is False:
            continue
        points["gpu", series_key(gpu["node"], gpu["uuid"])] = {
            **_pick(gpu, GPU_METRICS), "throttled": 1.0 if gpu["throttle_reasons"] else 0.0,
        }
    for host in snapshot["hosts"]:
        points["host", host["node"]] = _pick(host, HOST_METRICS)
    return points


def gpu_labels(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        series_key(gpu["node"], gpu["uuid"]): {"index": gpu["index"], "name": gpu["name"]}
        for gpu in snapshot["gpus"]
        if gpu.get("visible") is not False
    }


# ── Agrégat par minute ────────────────────────────────────────────────────────

def _compact(value: float) -> float | int:
    """Cinq chiffres significatifs : la précision d'un capteur, pas d'un double."""
    rounded = float(f"{value:.5g}")
    return int(rounded) if rounded.is_integer() else rounded


@dataclass
class _Accumulator:
    total: float = 0.0
    count: int = 0
    maximum: float = -math.inf

    def add(self, value: float) -> None:
        self.total += value
        self.count += 1
        self.maximum = max(self.maximum, value)


Row = tuple[int, str, str, str]


@dataclass
class MinuteAggregator:
    """Moyenne et maximum de chaque métrique sur la minute en cours."""

    minute: int | None = None
    _series: dict[SeriesKey, dict[str, _Accumulator]] = field(default_factory=dict)
    _labels: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add(
        self, ts: float, points: Mapping[SeriesKey, Values], labels: Mapping[str, dict[str, Any]]
    ) -> list[Row]:
        """Intègre un relevé ; rend les lignes de la minute précédente si elle est close."""
        minute = int(ts // 60) * 60
        rows = self.drain() if self.minute is not None and minute != self.minute else []
        self.minute = minute
        self._labels.update(labels)
        for key, values in points.items():
            metrics = self._series.setdefault(key, {})
            for name, value in values.items():
                metrics.setdefault(name, _Accumulator()).add(value)
        return rows

    def drain(self) -> list[Row]:
        if self.minute is None:
            return []
        rows: list[Row] = []
        for (scope, key), metrics in self._series.items():
            payload: dict[str, Any] = {}
            for name, acc in metrics.items():
                average, maximum = _compact(acc.total / acc.count), _compact(acc.maximum)
                payload[name] = average if average == maximum else [average, maximum]
            if not payload:
                continue
            if scope == "gpu" and key in self._labels:
                payload["_index"] = self._labels[key]["index"]
                payload["_name"] = self._labels[key]["name"]
            rows.append((self.minute, scope, key, json.dumps(payload, separators=(",", ":"))))
        self._series.clear()
        self._labels.clear()
        self.minute = None
        return rows


async def write_rows(rows: list[Row]) -> None:
    async with db.get_db() as conn:
        await conn.executemany(
            "INSERT OR REPLACE INTO telemetry_samples (ts, scope, key, payload) "
            "VALUES (?, ?, ?, ?)",
            rows,
        )
        await conn.commit()


# ── Heure fine en mémoire ─────────────────────────────────────────────────────

class RecentRing:
    """Dernière heure, un point par relevé ; bornée en nombre de points."""

    def __init__(self, interval_seconds: float) -> None:
        self._points: deque[tuple[float, dict[SeriesKey, Values]]] = deque(
            maxlen=math.ceil(MEMORY_SECONDS / interval_seconds) + 2
        )
        self.labels: dict[str, dict[str, Any]] = {}

    def add(
        self, ts: float, points: dict[SeriesKey, Values], labels: Mapping[str, dict[str, Any]]
    ) -> None:
        self._points.append((ts, points))
        self.labels.update(labels)

    @property
    def first_ts(self) -> float | None:
        return self._points[0][0] if self._points else None

    @property
    def last_ts(self) -> float | None:
        return self._points[-1][0] if self._points else None

    def points(self) -> list[tuple[float, dict[SeriesKey, Values]]]:
        return list(self._points)


# ── Rééchantillonnage ─────────────────────────────────────────────────────────

@dataclass
class Grid:
    """Grille complète ; chaque série a toutes ses colonnes, None hors mesure."""

    start: int
    step: int
    count: int
    with_max: bool
    series: dict[SeriesKey, dict[str, list[float | None]]] = field(default_factory=dict)
    labels: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def end(self) -> int:
        return self.start + self.step * self.count

    @property
    def timestamps_ms(self) -> list[int]:
        return [(self.start + i * self.step) * 1000 for i in range(self.count)]

    def index(self, ts: float) -> int | None:
        position = int((ts - self.start) // self.step)
        return position if 0 <= position < self.count else None

    def columns(self, key: SeriesKey) -> dict[str, list[float | None]]:
        if key not in self.series:
            names = METRICS[key[0]]
            if self.with_max:
                names = tuple(n for name in names for n in (name, f"{name}_max"))
            self.series[key] = {name: [None] * self.count for name in names}
        return self.series[key]

    def put(
        self, key: SeriesKey, metric: str, position: int, average: float, maximum: float
    ) -> None:
        if key[0] not in METRICS or metric not in METRICS[key[0]]:
            return  # métrique d'une version antérieure
        if not (0 <= position < self.count and _finite(average) and _finite(maximum)):
            return
        columns = self.columns(key)
        columns[metric][position] = _compact(average)
        if self.with_max:
            columns[f"{metric}_max"][position] = _compact(maximum)


def make_grid(window: str, now: float, interval_seconds: float) -> Grid:
    """
    Le dernier point est le dernier intervalle déjà mesuré : un point en
    attente de sa première mesure creuserait un trou permanent à droite.
    """
    duration, step = WINDOWS[window]
    memory = window in MEMORY_WINDOWS
    if memory:
        step = max(step, math.ceil(interval_seconds))
        newest = now
    else:
        # Dernière minute close, avec le temps de l'écrire.
        newest = (int(now - interval_seconds - 5) // 60) * 60 - 60
    count = min(MAX_POINTS, duration // step)
    last = int(newest // step) * step
    return Grid(last - (count - 1) * step, step, count, with_max=not memory)


def fill_from_memory(grid: Grid, ring: RecentRing) -> None:
    sums: dict[tuple[SeriesKey, str, int], _Accumulator] = {}
    for ts, points in ring.points():
        position = grid.index(ts)
        if position is None:
            continue
        for key, values in points.items():
            for metric, value in values.items():
                sums.setdefault((key, metric, position), _Accumulator()).add(value)
    for (key, metric, position), acc in sums.items():
        grid.put(key, metric, position, acc.total / acc.count, acc.maximum)
    grid.labels.update(ring.labels)


# Agrégé par SQLite, dans le thread d'aiosqlite : 30 jours font des centaines de
# milliers de lignes JSON, à ne surtout pas décoder dans la boucle asyncio.
_HISTORY_SQL = """
SELECT scope, key, metric, (ts - :start) / :step AS position,
       AVG(average) AS average, MAX(maximum) AS maximum
FROM (
    SELECT s.scope, s.key, s.ts, m.key AS metric,
           CASE m.type WHEN 'array' THEN json_extract(m.value, '$[0]') ELSE m.value END AS average,
           CASE m.type WHEN 'array' THEN json_extract(m.value, '$[1]') ELSE m.value END AS maximum
    FROM telemetry_samples AS s, json_each(s.payload) AS m
    WHERE s.ts >= :start AND s.ts < :end
      AND m.key NOT IN ('_index', '_name')
      AND m.type IN ('integer', 'real', 'array')
)
WHERE typeof(average) IN ('integer', 'real')
  AND typeof(maximum) IN ('integer', 'real')
GROUP BY scope, key, metric, position
"""
_LABELS_SQL = """
SELECT key, MAX(ts), json_extract(payload, '$._index') AS gpu_index,
       json_extract(payload, '$._name') AS name
FROM telemetry_samples
WHERE scope = 'gpu' AND ts >= :start AND ts < :end
GROUP BY key
"""


async def fill_from_database(grid: Grid, before: float | None = None) -> None:
    """
    Remplit la grille depuis les minutes archivées, jusqu'à `before`.

    Sur une grille plus fine que la minute (reprise après redémarrage), chaque
    minute vaut pour tous les points qu'elle couvre.
    """
    end = grid.end if before is None else min(grid.end, before)
    if end <= grid.start:
        return
    fine = grid.step < 60
    step = 60 if fine else grid.step
    start = grid.start // 60 * 60 if fine else grid.start
    params = {"start": start, "end": end, "step": step}
    async with db.get_db() as conn:
        rows = await (await conn.execute(_HISTORY_SQL, params)).fetchall()
        labels = await (await conn.execute(_LABELS_SQL, {"start": start, "end": end})).fetchall()
    for row in rows:
        average, maximum = row["average"], row["maximum"]
        if not (_finite(average) and _finite(maximum)):
            continue
        key = (row["scope"], row["key"])
        if not fine:
            grid.put(key, row["metric"], row["position"], average, maximum)
            continue
        minute = start + row["position"] * 60
        first = max(0, math.ceil((minute - grid.start) / grid.step))
        while first < grid.count and (at := grid.start + first * grid.step) < min(minute + 60, end):
            if at >= minute:
                grid.put(key, row["metric"], first, average, maximum)
            first += 1
    for row in labels:
        grid.labels.setdefault(row["key"], {"index": row["gpu_index"], "name": row["name"]})


async def load_markers(grid: Grid) -> list[dict[str, Any]]:
    """Événements de modèle de la fenêtre, les plus récents si elle en déborde."""
    since = datetime.fromtimestamp(grid.start, timezone.utc).isoformat(timespec="seconds")
    async with db.get_db() as conn:
        rows = await (await conn.execute(
            "SELECT created_at, kind, model_id FROM model_events "
            "WHERE created_at >= ? ORDER BY id DESC LIMIT ?",
            (since, MAX_MARKERS),
        )).fetchall()
    markers = []
    for row in reversed(rows):
        try:
            created = datetime.fromisoformat(row["created_at"])
        except ValueError:
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        markers.append({
            "t": int(created.timestamp() * 1000), "kind": row["kind"], "model_id": row["model_id"],
        })
    return markers


def render(grid: Grid, window: str, markers: list[dict[str, Any]]) -> dict[str, Any]:
    """Grille → `TelemetryHistory`."""
    def of(scope: str) -> list[tuple[str, dict[str, list[float | None]]]]:
        return sorted((key, columns) for (s, key), columns in grid.series.items() if s == scope)

    models, gpus = [], []
    for key, columns in of("model"):
        node, _, model_id = key.partition("/")
        models.append({"id": model_id, "node": node, "metrics": columns})
    for key, columns in of("gpu"):
        node, _, uuid = key.partition("/")
        label = grid.labels.get(key, {})
        gpus.append({
            "node": node, "uuid": uuid, "index": label.get("index"),
            "name": label.get("name") or "", "metrics": columns,
        })
    return {
        "window": window,
        "step_seconds": grid.step,
        "ts": grid.timestamps_ms,
        "gateway": grid.columns(("gateway", "")),
        "models": models,
        "gpus": gpus,
        "hosts": [{"node": node, "metrics": columns} for node, columns in of("host")],
        "markers": markers,
    }
