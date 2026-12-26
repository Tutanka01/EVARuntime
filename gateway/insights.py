"""
Analyses de la console (`/admin/insights/*`) : construction des réponses.

Fonctions SYNCHRONES, exécutées par `insights_cache` dans un thread dédié ;
elles ne touchent ni à la boucle asyncio ni au gestionnaire de modèles, dont
l'API leur passe une photographie (`ModelFacts`). Définitions des indicateurs :
`insights_data`. Calculs : `insights_stats`.
"""
from __future__ import annotations

import json
import math
import sqlite3
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import chain
from operator import sub

import insights_data as data
import insights_stats as stats
import model_events
from insights_data import Window


@dataclass(frozen=True)
class ModelFacts:
    """Ce que le registre et le gestionnaire disent d'un modèle, sans chemin."""
    state: str
    enabled: bool
    slots: int | None
    ctx_per_request: int | None
    has_sha256: bool


Fleet = Mapping[str, ModelFacts]


def _slots(fleet: Fleet, model: str) -> int | None:
    return fleet[model].slots if model in fleet else None


def _ctx(fleet: Fleet, model: str) -> int | None:
    return fleet[model].ctx_per_request if model in fleet else None


# ── Événements ────────────────────────────────────────────────────────────────

def event_payload(row: dict) -> dict:
    try:
        payload = json.loads(row["data"] or "{}")
    except (TypeError, ValueError):
        payload = {}
    return {
        "id": row["id"], "created_at": row["created_at"], "model_id": row["model_id"],
        "kind": row["kind"], "source": row["source"], "detail": row["detail"],
        "data": payload if isinstance(payload, dict) else {},
        "acknowledged_at": row["acknowledged_at"],
    }


def _markers(rows: Iterable[dict]) -> list[dict]:
    return sorted(
        ({"t": r["t"] * 1000, "kind": r["kind"], "model_id": r["model_id"]} for r in rows),
        key=lambda m: m["t"],
    )


@dataclass(frozen=True)
class _Load:
    model: str
    end: int
    seconds: float


def _loads(events: Iterable[dict]) -> list[_Load]:
    """Chargements réussis dont la durée finie est connue."""
    out = []
    for row in events:
        seconds = event_payload(row)["data"].get("load_seconds") if row["kind"] == model_events.LOAD_OK else None
        if (
            isinstance(seconds, (int, float))
            and not isinstance(seconds, bool)
            and math.isfinite(seconds)
            and seconds >= 0
        ):
            out.append(_Load(row["model_id"], row["t"], float(seconds)))
    return out


def _count_kinds(events: Iterable[dict]) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for row in events:
        key = (row["model_id"], row["kind"])
        counts[key] = counts.get(key, 0) + 1
    return counts


# ── Performance ───────────────────────────────────────────────────────────────

_LATENCY = ("ttft", "duration", "wait", "decode_tps", "prefill_tps")
_PERF_SUMS = ("requests", "streamed", *data.PHASES, *data.CACHE, *data.DRAFT)


@dataclass
class PerfData:
    """Mesures d'une fenêtre, avant mise en forme."""
    window: Window
    columns: dict                     # requêtes réussies seulement
    by_bucket: dict[str, list[list[float]]]
    sums: list[dict]                  # par intervalle de la série

    @classmethod
    def load(
        cls, conn: sqlite3.Connection, window: Window, model: str | None = None,
        extra: Sequence[str] = (),
    ) -> PerfData:
        where, params = window.where(model)
        columns, _ = data.load(conn, f"{where} AND {data.OK}", params, ("end_s", *_LATENCY, *extra))
        slices = data.bucket_slices(columns["end_s"], window)
        by_bucket = {name: [stats.measured(columns[name][part]) for part in slices] for name in _LATENCY}
        sums = [row for (row,) in data.sums_between(conn, window.cuts, _PERF_SUMS, model=model)]
        return cls(window, columns, by_bucket, sums)

    @cached_property
    def ordered(self) -> dict[str, list[float]]:
        """Chaque mesure triée sur toute la fenêtre, par fusion des intervalles déjà triés."""
        return {name: sorted(chain.from_iterable(parts)) for name, parts in self.by_bucket.items()}

    def summary(self) -> dict:
        total = data.add_sums(self.sums, _PERF_SUMS)
        return {
            "requests": total["requests"], "timed": total["timed"], "streamed": total["streamed"],
            "ttft_ms": stats.percentiles(self.ordered["ttft"]),
            "duration_ms": stats.percentiles(self.ordered["duration"]),
            "wait_ms": stats.percentiles(self.ordered["wait"]),
            "decode_tps": stats.percentiles(self.ordered["decode_tps"]),
            "prefill_tps": stats.percentiles(self.ordered["prefill_tps"]),
            "cache_hit_ratio": stats.ratio(total["cache_hit"], total["cache_base"]),
            "acceptance_ratio": stats.ratio(total["draft_accepted"], total["draft_tokens"]),
            "phases": data.phase_breakdown(total),
        }

    def series(self) -> list[dict]:
        out = []
        for i, (start, sums) in enumerate(zip(self.window.buckets, self.sums)):
            ttft, duration, wait, decode, prefill = (self.by_bucket[name][i] for name in _LATENCY)
            out.append({
                "t": start * 1000, "requests": sums["requests"],
                "ttft_p50": stats.percentile(ttft, 50),
                "ttft_p95": stats.percentile(ttft, 95),
                "ttft_p99": stats.percentile(ttft, 99),
                "duration_p50": stats.percentile(duration, 50),
                "duration_p95": stats.percentile(duration, 95),
                "wait_p50": stats.percentile(wait, 50),
                "wait_p95": stats.percentile(wait, 95),
                "decode_tps_p50": stats.percentile(decode, 50),
                "decode_tps_p10": stats.percentile(decode, 10),
                "decode_tps_p90": stats.percentile(decode, 90),
                "prefill_tps_p50": stats.percentile(prefill, 50),
                "cache_hit_ratio": stats.ratio(sums["cache_hit"], sums["cache_base"]),
                "acceptance_ratio": stats.ratio(sums["draft_accepted"], sums["draft_tokens"]),
                "phases": data.phase_breakdown(sums),
            })
        return out


def _ttft_by_prompt(evaluated: Sequence[int], ttft: Sequence[int]) -> list[dict]:
    """Premier token selon la taille de prompt évaluée ; tranches sans mesure omises."""
    groups: list[list[int]] = [[] for _ in stats.PROMPT_EDGES]
    limits = stats.PROMPT_EDGES[1:]
    for size, value in zip(evaluated, ttft):
        if size >= 0 and value >= 0:
            groups[bisect_right(limits, size)].append(value)
    out = []
    for i, values in enumerate(groups):
        if values:
            values.sort()
            out.append({
                "from": stats.PROMPT_EDGES[i], "to": limits[i] if i < len(limits) else None,
                "requests": len(values),
                "ttft_p50": stats.percentile(values, 50), "ttft_p95": stats.percentile(values, 95),
            })
    return out


def performance(period: str, model: str | None, now: float) -> dict:
    window = Window.last(period, now)
    with data.reader() as conn:
        current = PerfData.load(conn, window, model, extra=("evaluated",))
        before = window.previous()
        previous = (
            PerfData.load(conn, before, model).summary()
            if data.usage_covers(conn, before.start, now) else None
        )
        models = data.models_in(conn, window)
        changes = data.events(conn, window, model, (model_events.CONFIG_CHANGED,))
    decode = current.ordered["decode_tps"]
    return window.meta | {
        "model": model, "models": models,
        "summary": current.summary(), "previous": previous, "series": current.series(),
        "histograms": {
            "ttft_ms": stats.histogram(current.ordered["ttft"], stats.DURATION_EDGES_MS),
            "duration_ms": stats.histogram(current.ordered["duration"], stats.DURATION_EDGES_MS),
            "decode_tps": stats.histogram(decode, stats.linear_edges(decode)),
        },
        "ttft_by_prompt": _ttft_by_prompt(current.columns["evaluated"], current.columns["ttft"]),
        "markers": _markers(changes),
    }


# ── Capacité ──────────────────────────────────────────────────────────────────

# Sous ce nombre de requêtes, la vitesse d'un niveau de simultanéité est du bruit.
MIN_LEVEL_REQUESTS = 10
MIN_ADMISSION_MS = 100


@dataclass
class Activity:
    """Intervalles d'activité (ms) des requêtes d'une fenêtre, par modèle."""
    models: list[str]
    groups: list[list[int]]           # indices de lignes, par modèle
    starts: list[int]
    ends: list[int]
    lo: int
    hi: int
    observed: bool                    # au moins une requête connue, même hors de la fenêtre

    @classmethod
    def build(
        cls, conn: sqlite3.Connection, window: Window, columns: dict, models: list[str], now: float
    ) -> Activity:
        ends = stats.spread_ends_ms(columns["end_s"], columns["model"])
        # Durée inconnue (-1) : la requête ne compte pas dans la simultanéité.
        starts = [
            end - active if active > 0 else end for end, active in zip(ends, columns["active_ms"])
        ]
        groups: list[list[int]] = [[] for _ in models]
        for i, m in enumerate(columns["model"]):
            groups[m].append(i)
        # Avant la première requête connue, rien n'a été observé : ne pas
        # compter des semaines d'inactivité sur une installation d'hier.
        lo = window.start * 1000
        oldest = data.oldest_usage(conn)
        if oldest is not None and oldest >= window.start:
            lo = max(lo, min(oldest * 1000, min(starts, default=oldest * 1000)))
        hi = max(lo, min(window.end * 1000, int(now * 1000)))
        return cls(models, groups, starts, ends, lo, hi, oldest is not None)

    def concurrency(self, group: Sequence[int] | None = None) -> stats.Concurrency:
        if group is None:
            return stats.Concurrency(self.starts, self.ends, self.lo, self.hi)
        return stats.Concurrency(
            stats.pick(self.starts, group), stats.pick(self.ends, group), self.lo, self.hi
        )


def _speed_by_concurrency(columns: dict, activity: Activity, usage: stats.Concurrency) -> list[dict]:
    """
    Vitesse de génération selon le niveau MOYEN vécu par chaque requête pendant
    sa propre génération (elle comprise), arrondi à l'entier.
    """
    rows = [i for i, speed in enumerate(columns["decode_tps"]) if speed >= 0]
    ends = stats.pick(activity.ends, rows)
    starts = map(sub, ends, stats.pick(columns["generation_ms"], rows))
    levels = [int(level + 0.5) or 1 for level in usage.averages(starts, ends)]
    top = max(levels, default=0)
    speeds: list[list[float]] = [[] for _ in range(top + 1)]
    waits: list[list[int]] = [[] for _ in range(top + 1)]
    for level, speed, wait in zip(
        levels, stats.pick(columns["decode_tps"], rows), stats.pick(columns["wait"], rows)
    ):
        speeds[level].append(speed)
        waits[level].append(wait)
    out = []
    for level in range(1, top + 1):
        ordered = sorted(speeds[level])
        enough = len(ordered) >= MIN_LEVEL_REQUESTS
        median = stats.percentile(ordered, 50) if enough else None
        out.append({
            "level": level, "requests": len(ordered),
            "decode_tps_p50": median,
            "decode_tps_p10": stats.percentile(ordered, 10) if enough else None,
            "decode_tps_p90": stats.percentile(ordered, 90) if enough else None,
            "total_tps": round(level * median, 2) if median is not None else None,
            "wait_p95": stats.percentile(stats.measured(waits[level]), 95) if enough else None,
        })
    return out


def _heatmap(activity: Activity, usage: stats.Concurrency, tz: int) -> list[dict]:
    """Simultanéité moyenne et maximale de chaque heure locale observée."""
    cells: dict[tuple[int, int], list[int]] = {}
    for weekday, hour, a, b in stats.local_hours(activity.lo, activity.hi, tz):
        cell = cells.setdefault((weekday, hour), [0, 0, 0])
        cell[0] += usage.integral(a, b)
        cell[1] += b - a
        cell[2] = max(cell[2], usage.peak(a, b))
    return [
        {
            "weekday": weekday, "hour": hour,
            "concurrency_avg": round(area / span, 3), "concurrency_peak": peak,
        }
        for (weekday, hour), (area, span, peak) in sorted(cells.items())
    ]


def _affected_by_loads(
    conn: sqlite3.Connection, window: Window, model: str | None, loads: list[_Load]
) -> list[int]:
    """
    Attentes d'admission (triées) des requêtes réussies arrivées pendant un
    chargement de leur modèle : leur attente [arrivée, départ] recouvre celle du
    chargement, à une seconde près (résolution du journal). Une attente
    insignifiante est écartée : à cette résolution, une requête arrivée juste
    après le chargement ne se distinguerait pas.
    """
    if not loads:
        return []
    by_model: dict[str, list[tuple[float, float]]] = {}
    for load in loads:
        by_model.setdefault(load.model, []).append((load.end - load.seconds, load.end))
    where, params = window.where(model)
    out = []
    for name, ready, admission in conn.execute(
        f"SELECT l.model, {data.END_S} - l.duration_ms / 1000.0, l.admission_ms FROM usage_log l "
        f"WHERE {where} AND {data.OK} AND l.duration_ms IS NOT NULL AND l.admission_ms >= ?",
        (*params, MIN_ADMISSION_MS),
    ):
        arrival = ready - admission / 1000
        if any(arrival < end + 1 and ready > start - 1 for start, end in by_model.get(name, ())):
            out.append(admission)
    return sorted(out)


def capacity(period: str, model: str | None, tz: int, fleet: Fleet, now: float) -> dict:
    window = Window.last(period, now)
    with data.reader() as conn:
        where, params = window.where(model)
        columns, names = data.load(
            conn, where, params,
            ("end_s", "active_ms", "generation_ms", "decode_tps", "wait", "tokens"),
            with_model=True,
        )
        activity = Activity.build(conn, window, columns, names, now)
        refusals = data.refusals(conn, window, model)
        load_events = data.events(conn, window, model, (model_events.LOAD_OK,))
        loads = _loads(load_events)
        affected = _affected_by_loads(conn, window, model, loads)
        models = names if model is None else data.models_in(conn, window)

    usage = activity.concurrency()
    refused_at: dict[int, int] = {}
    for item in refusals:
        if item["reason"] in data.CAPACITY_REASONS:
            refused_at[item["bucket"]] = refused_at.get(item["bucket"], 0) + item["count"]

    per_model = []
    for m, name in enumerate(names):
        group = activity.groups[m]
        own = usage if len(names) == 1 else activity.concurrency(group)
        occupancy = own.occupancy_ms()
        slots = _slots(fleet, name)
        tokens = stats.measured(stats.pick(columns["tokens"], group))
        per_model.append({
            "model": name, "slots": slots,
            "concurrency_p95": stats.active_time_p95(occupancy),
            "concurrency_peak": own.peak(),
            "saturated_ratio": stats.saturated_ratio(occupancy, slots),
            "wait_p95": stats.percentile(stats.measured(stats.pick(columns["wait"], group)), 95),
            "ctx_per_request": _ctx(fleet, name),
            "tokens_p95": stats.percentile(tokens, 95),
            "tokens_max": tokens[-1] if tokens else None,
            "_requests": len(group),
        })
    per_model.sort(key=lambda r: (-r.pop("_requests"), r["model"]))

    known = [s for s in (_slots(fleet, name) for name in ([model] if model else names)) if s]
    seconds = sorted(load.seconds for load in loads)
    slices = data.bucket_slices(columns["end_s"], window)
    return window.meta | {
        "model": model, "models": sorted(models),
        "slots": sum(known) if known else None,
        "series": [
            {
                "t": start * 1000,
                "concurrency_avg": round(usage.average(start * 1000, (start + window.step) * 1000), 3),
                "concurrency_peak": usage.peak(start * 1000, (start + window.step) * 1000),
                "wait_p95": stats.percentile(stats.measured(columns["wait"][part]), 95),
                "refused": refused_at.get(i, 0),
            }
            for i, (start, part) in enumerate(zip(window.buckets, slices))
        ],
        "occupancy": [
            {"level": level, "seconds": round(ms / 1000, 1)}
            for level, ms in enumerate(usage.occupancy_ms())
        ] if activity.observed else [],
        "speed_by_concurrency": _speed_by_concurrency(columns, activity, usage),
        "heatmap": _heatmap(activity, usage, tz) if activity.observed else [],
        "per_model": per_model,
        "request_sizes": stats.histogram(stats.measured(columns["tokens"]), stats.TOKEN_EDGES),
        "loads": {
            "count": len(load_events),
            "seconds_p50": stats.percentile(seconds, 50),
            "seconds_total": round(sum(seconds), 1),
            "affected_requests": len(affected),
            "admission_p95_ms": stats.percentile(affected, 95),
        },
    }


# ── Fiabilité ─────────────────────────────────────────────────────────────────

RECENT_EVENTS = 100
# Un relevé par minute : au-delà, le modèle a quitté la mémoire entre les deux.
_RESIDENCY_GAP_S = 90


def outcome(status: int | None) -> str:
    """Classe d'une réponse, comme `insights_data` la définit en SQL."""
    if status is None or status == 200:
        return "ok"
    if status == 499:
        return "aborted"
    return "server_error" if status >= 500 else "client_error"


def _no_outcomes() -> dict[str, int]:
    return {"ok": 0, "client_error": 0, "server_error": 0, "aborted": 0, "refused": 0}


def _statuses(conn: sqlite3.Connection, window: Window, model: str | None) -> list[dict]:
    where, params = window.where(model)
    return data.rows(
        conn,
        f"SELECT {window.bucket_sql} AS bucket, l.model, l.status_code AS status, COUNT(*) AS n "
        f"FROM usage_log l WHERE {where} GROUP BY 1, 2, 3",
        params,
    )


def _outcomes(statuses: Iterable[dict], refusals: Iterable[dict]) -> dict[str, int]:
    counts = _no_outcomes()
    for row in statuses:
        counts[outcome(row["status"])] += row["n"]
    counts["refused"] = data.refused(refusals)
    return counts


def _availability(counts: dict, refusals: Iterable[dict]) -> float | None:
    return data.availability(
        counts["ok"], counts["server_error"], data.refused(refusals, data.UNAVAILABLE_REASONS)
    )


_MODEL_KEYS_SQL = """
WITH RECURSIVE model_keys(k) AS (
    SELECT MIN(key) FROM telemetry_samples WHERE scope = 'model'
    UNION ALL
    SELECT (SELECT MIN(key) FROM telemetry_samples WHERE scope = 'model' AND key > k)
    FROM model_keys WHERE k IS NOT NULL
)
SELECT k FROM model_keys WHERE k IS NOT NULL
"""

_RESIDENCY_KEY_SQL = """
SELECT ts, prev, nxt FROM (
    SELECT ts,
           LAG(ts) OVER (ORDER BY ts) AS prev,
           LEAD(ts) OVER (ORDER BY ts) AS nxt
    FROM telemetry_samples
    WHERE scope = 'model' AND key = ? AND ts >= ? AND ts < ?
) WHERE prev IS NULL OR ts - prev > ? OR nxt IS NULL OR nxt - ts > ?
"""


def _residency(conn: sqlite3.Connection, window: Window, model: str | None) -> list[dict]:
    """
    Présence en mémoire, réunie sur tous les nœuds.

    Les clés `scope = 'model'` sont trouvées par sauts sur la clé primaire
    `(scope, key, ts)` puis chaque clé retenue n'est lue que sur `[start, end[`,
    sans parcourir tout l'historique ni les autres modèles.
    """
    keys = [row[0] for row in conn.execute(_MODEL_KEYS_SQL)]
    segments: dict[str, list[tuple[int, int]]] = {}
    for key in keys:
        # « nœud/modèle » (`telemetry_store.series_key`) : un nœud n'a jamais de « / ».
        name = key.split("/", 1)[-1]
        if model is not None and name != model:
            continue
        starts: list[int] = []
        ends: list[int] = []
        for ts, prev, nxt in conn.execute(
            _RESIDENCY_KEY_SQL, (key, window.start, window.end, _RESIDENCY_GAP_S, _RESIDENCY_GAP_S)
        ):
            if prev is None or ts - prev > _RESIDENCY_GAP_S:
                starts.append(ts)
            if nxt is None or nxt - ts > _RESIDENCY_GAP_S:
                ends.append(ts + 60)
        if starts:
            segments.setdefault(name, []).extend(zip(starts, ends))
    return [
        {
            "model": name,
            "segments": [(a * 1000, min(b, window.end) * 1000) for a, b in stats.merge_segments(found)],
        }
        for name, found in sorted(segments.items())
    ]


def reliability(period: str, model: str | None, fleet: Fleet, now: float) -> dict:
    window = Window.last(period, now)
    with data.reader() as conn:
        statuses = _statuses(conn, window, model)
        refusals = data.refusals(conn, window, model)
        before = window.previous()
        previous = previous_availability = None
        if data.refusals_cover(conn, before.start, now):
            old_refusals = data.refusals(conn, before, model)
            previous = _outcomes(_statuses(conn, before, model), old_refusals)
            previous_availability = _availability(previous, old_refusals)

        where, params = window.where(model)
        finish = data.rows(
            conn,
            f"SELECT l.model, l.finish_reason AS reason, COUNT(*) AS n FROM usage_log l "
            f"WHERE {where} AND {data.OK} AND l.finish_reason IS NOT NULL GROUP BY 1, 2",
            params,
        )
        refusal_where = "minute >= ? AND minute < ?"
        refusal_params = [data.sql_time(window.start)[:16], data.sql_time(window.end)[:16]]
        if model is not None:
            refusal_where += " AND model = ?"
            refusal_params.append(model)
        breakdown = data.rows(
            conn,
            f"""
            SELECT reason, status, SUM(count) AS count,
                   COUNT(DISTINCT CASE WHEN user_id != 0 THEN user_id END) AS users,
                   CAST(strftime('%s', MAX(minute)) AS INTEGER) * 1000 AS last_at
            FROM refusals WHERE {refusal_where} GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2
            """,
            refusal_params,
        )
        events = data.events(conn, window, model)
        models = data.models_in(conn, window)
        residency = _residency(conn, window, model)

    buckets = window.buckets
    series = [{"t": t * 1000} | _no_outcomes() for t in buckets]
    by_reason: list[dict[str, int]] = [{} for _ in buckets]
    per_model: dict[str, dict[str, int]] = {}
    codes: dict[tuple[int, str], int] = {}
    for row in statuses:
        kind = outcome(row["status"])
        series[row["bucket"]][kind] += row["n"]
        per_model.setdefault(row["model"], _no_outcomes())[kind] += row["n"]
        code = (row["status"] or 200, "model")
        codes[code] = codes.get(code, 0) + row["n"]
    for row in refusals:
        series[row["bucket"]]["refused"] += row["count"]
        reasons = by_reason[row["bucket"]]
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + row["count"]
        # Un nom de modèle absent du registre vient du client : pas de ligne pour lui.
        if row["model"] in per_model or row["model"] in fleet:
            per_model.setdefault(row["model"], _no_outcomes())["refused"] += row["count"]
        code = (row["status"], "gateway")
        codes[code] = codes.get(code, 0) + row["count"]

    finished: dict[str, dict[str, int]] = {}
    reasons_total: dict[str, int] = {}
    for row in finish:
        finished.setdefault(row["model"], {})[row["reason"]] = row["n"]
        reasons_total[row["reason"]] = reasons_total.get(row["reason"], 0) + row["n"]
    kinds = _count_kinds(events)
    for name, kind in kinds:
        if kind in (model_events.CRASHED, model_events.LOAD_FAILED, model_events.EVICTED):
            per_model.setdefault(name, _no_outcomes())

    totals = _outcomes(statuses, refusals)
    return window.meta | {
        "model": model, "models": sorted(models),
        "totals": totals, "previous": previous,
        "availability": _availability(totals, refusals),
        "previous_availability": previous_availability,
        "series": series,
        "status_codes": [
            {"status": status, "source": source, "count": n}
            for (status, source), n in sorted(codes.items(), key=lambda c: (-c[1], c[0]))
        ],
        "refusals": breakdown,
        "refusal_series": [
            {"t": t * 1000, "by_reason": reasons} for t, reasons in zip(buckets, by_reason)
        ],
        "finish_reasons": [
            {"reason": r, "count": n} for r, n in sorted(reasons_total.items(), key=lambda i: (-i[1], i[0]))
        ],
        "per_model": [
            {
                "model": name, "totals": counts,
                "truncated_ratio": stats.ratio(
                    finished.get(name, {}).get("length"), sum(finished.get(name, {}).values())
                ),
                "crashes": kinds.get((name, model_events.CRASHED), 0),
                "load_failures": kinds.get((name, model_events.LOAD_FAILED), 0),
                "evictions": kinds.get((name, model_events.EVICTED), 0),
            }
            for name, counts in sorted(per_model.items(), key=lambda i: (-sum(i[1].values()), i[0]))
        ],
        "residency": residency,
        "events": [event_payload(row) for row in events[:RECENT_EVENTS]],
    }


# ── Trafic ────────────────────────────────────────────────────────────────────

TOP_USERS = 10


def _active_users(conn: sqlite3.Connection, window: Window, model: str | None) -> int:
    where, params = window.where(model)
    return conn.execute(
        f"SELECT COUNT(DISTINCT l.user_id) FROM usage_log l WHERE {where}", params
    ).fetchone()[0]


def traffic(period: str, model: str | None, tz: int, now: float) -> dict:
    window = Window.last(period, now)
    with data.reader() as conn:
        where, params = window.where(model)
        columns, _ = data.load(conn, where, params, ("arrival_s", "prompt", "completion"))
        fields = (*data.VOLUME, *data.FEATURES)
        # Tous les modèles, même filtré : `models` situe celui qu'on regarde.
        everything = data.sums_between(conn, window.cuts, fields, by_model=True)
        cells = [[r for r in found if model in (None, r["model"])] for found in everything]
        hour_rows = data.local_hour_sums(conn, window, tz, ("requests", "tokens"), model=model)
        endpoints = data.rows(
            conn,
            f"SELECT l.endpoint, COUNT(*) AS requests FROM usage_log l "
            f"WHERE {where} AND l.endpoint IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
            params,
        )
        users = data.rows(
            conn,
            f"""
            SELECT u.username, t.requests, t.tokens, t.last_request FROM (
                SELECT l.user_id, COUNT(*) AS requests, SUM(l.total_tokens) AS tokens,
                       MAX({data.END_S}) * 1000 AS last_request
                FROM usage_log l WHERE {where} GROUP BY 1
            ) t JOIN users u ON u.id = t.user_id
            ORDER BY t.tokens DESC, t.requests DESC, u.username
            """,
            params,
        )
        before = window.previous()
        previous = None
        if data.usage_covers(conn, before.start, now):
            old = data.sums_for(conn, before, data.VOLUME, model=model)[0]
            previous = {k: old[k] for k in ("requests", "prompt_tokens", "completion_tokens")}
            previous["active_users"] = _active_users(conn, before, model)

    totals = data.add_sums(chain(*cells), fields)
    peak, peak_at = stats.peak_per_minute(columns["arrival_s"])
    volumes = ("requests", "prompt_tokens", "cached_tokens", "completion_tokens")
    series = [
        {"t": t * 1000, **data.add_sums(found, volumes), "by_model": {r["model"]: r["tokens"] for r in found}}
        for t, found in zip(window.buckets, cells)
    ]
    models = [
        {"model": name, **volume}
        for name, volume in data.sums_by(chain(*everything), "model", ("requests", "tokens")).items()
    ]
    heatmap: dict[tuple[int, int], dict] = {}
    for weekday, hour, _, _ in stats.local_hours(window.start * 1000, window.end * 1000, tz):
        heatmap.setdefault(
            (weekday, hour), {"weekday": weekday, "hour": hour, "requests": 0, "tokens": 0}
        )
    for row in hour_rows:
        weekday, hour = row["weekday"], row["hour"]
        if weekday is None or hour is None:
            continue
        cell = heatmap.setdefault(
            (weekday, hour), {"weekday": weekday, "hour": hour, "requests": 0, "tokens": 0}
        )
        cell["requests"] += row["requests"]
        cell["tokens"] += row["tokens"]
    return window.meta | {
        "totals": {
            **{k: totals[k] for k in ("requests", "prompt_tokens", "completion_tokens", "cached_tokens")},
            "active_users": len(users), "peak_rpm": peak,
            "peak_rpm_at": peak_at * 1000 if peak_at is not None else None,
        },
        "previous": previous,
        "series": series,
        "models": sorted(models, key=lambda m: (-m["tokens"], -m["requests"], m["model"])),
        "heatmap": [heatmap[key] for key in sorted(heatmap)],
        "endpoints": endpoints,
        "features": {k: totals[k] for k in data.FEATURES},
        "prompt_sizes": stats.histogram(stats.measured(columns["prompt"]), stats.TOKEN_EDGES),
        "completion_sizes": stats.histogram(stats.measured(columns["completion"]), stats.TOKEN_EDGES),
        "top_users": users[:TOP_USERS],
    }


# ── Comparaison des modèles ───────────────────────────────────────────────────

def models_comparison(period: str, fleet: Fleet, now: float) -> dict:
    window = Window.last(period, now)
    fields = (*data.VOLUME, *data.OUTCOMES[1:], *data.CACHE, *data.DRAFT, *data.FINISH)
    with data.reader() as conn:
        where, params = window.where()
        columns, names = data.load(
            conn, where, params,
            ("end_s", "active_ms", "ttft", "wait", "decode_tps", "prefill_tps", "tokens"),
            with_model=True,
        )
        activity = Activity.build(conn, window, columns, names, now)
        cells = data.sums_between(conn, window.cuts, fields, by_model=True)
        events = data.events(conn, window, kinds=(
            model_events.LOAD_OK, model_events.CRASHED, model_events.EVICTED,
        ))
    kinds = _count_kinds(events)
    loads: dict[str, list[float]] = {}
    for load in _loads(events):
        loads.setdefault(load.model, []).append(load.seconds)

    sums = data.sums_by(chain(*cells), "model", fields)
    trends: dict[str, list[int]] = {name: [0] * len(cells) for name in names}
    for i, found in enumerate(cells):
        for row in found:
            trends[row["model"]][i] = row["requests"]
    empty = dict.fromkeys(fields, 0)
    groups = dict(zip(names, activity.groups))
    out = []
    for name in dict.fromkeys([*names, *fleet]):
        rows = groups.get(name, [])
        total = sums.get(name, empty)

        def pct(column: str, p: int) -> float | None:
            return stats.percentile(stats.measured(stats.pick(columns[column], rows)), p)

        ttft = stats.measured(stats.pick(columns["ttft"], rows))
        out.append({
            "model": name,
            "state": fleet[name].state if name in fleet else "removed",
            "requests": total["requests"], "tokens": total["tokens"],
            "error_ratio": stats.ratio(total["error"], total["requests"]),
            "truncated_ratio": stats.ratio(total["truncated"], total["finished"]),
            "ttft_p50": stats.percentile(ttft, 50), "ttft_p95": stats.percentile(ttft, 95),
            "decode_tps_p50": pct("decode_tps", 50), "prefill_tps_p50": pct("prefill_tps", 50),
            "wait_p95": pct("wait", 95),
            "cache_hit_ratio": stats.ratio(total["cache_hit"], total["cache_base"]),
            "acceptance_ratio": stats.ratio(total["draft_accepted"], total["draft_tokens"]),
            "concurrency_peak": activity.concurrency(rows).peak() if rows else 0,
            "slots": _slots(fleet, name), "ctx_per_request": _ctx(fleet, name),
            "tokens_p95": pct("tokens", 95),
            "loads": kinds.get((name, model_events.LOAD_OK), 0),
            "load_seconds_p50": stats.percentile(sorted(loads.get(name, ())), 50),
            "crashes": kinds.get((name, model_events.CRASHED), 0),
            "evictions": kinds.get((name, model_events.EVICTED), 0),
            "last_request": columns["end_s"][rows[-1]] * 1000 if rows else None,
            "trend": trends.get(name) or [0] * len(cells),
        })
    out.sort(key=lambda r: (-r["tokens"], -r["requests"], r["model"]))
    return window.meta | {"models": out}


# ── Ensemble des utilisateurs, pour situer une fiche ──────────────────────────

def fleet_reference(where: str, params: Sequence[object]) -> dict:
    """Médianes de TOUS les utilisateurs sur la fenêtre `where` d'une fiche."""
    with data.reader() as conn:
        columns, _ = data.load(conn, f"{where} AND {data.OK}", params, ("ttft", "decode_tps", "wait"))
        cache = data.rows(
            conn, f"SELECT {data.sums_sql(data.CACHE)} FROM usage_log l WHERE {where}", params
        )[0]
    return {
        "ttft_p50": stats.percentile(stats.measured(columns["ttft"]), 50),
        "decode_tps_p50": stats.percentile(stats.measured(columns["decode_tps"]), 50),
        "wait_p95": stats.percentile(stats.measured(columns["wait"]), 95),
        "cache_hit_ratio": stats.ratio(cache["cache_hit"], cache["cache_base"]),
    }
