"""
Lecture de l'usage pour les analyses : définitions des indicateurs, fenêtres de
temps et requêtes SQL (lecture seule).

Les définitions sont écrites ICI et nulle part ailleurs ; `/admin/insights/*`,
la fiche d'un utilisateur (`user_usage.py`) et l'aperçu (`database.get_overview_stats`,
qui en reprend les classes de statut) donnent donc la même valeur.

- `usage_log.timestamp` est la FIN de la requête (UTC, à la seconde) ;
  `duration_ms` court depuis que le modèle est prêt, `admission_ms` de l'arrivée
  jusque-là (file de capacité + chargement).
- Réussite : statut 200, ou NULL (lignes anciennes). Abandon : 499, le client est
  parti. Erreur serveur : ≥ 500. Erreur client : tout autre statut. Un refus
  avant le modèle n'est pas dans `usage_log` mais dans `refusals`.
- Percentiles, vitesses, cache et phases : requêtes RÉUSSIES seulement.
- NULL = non mesuré. Une colonne chargée en mémoire (`load`) le code par -1.
"""
from __future__ import annotations

import math
import sqlite3
from array import array
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from config import settings

# ── Définitions (alias `l` = usage_log) ───────────────────────────────────────

OK = "(l.status_code IS NULL OR l.status_code = 200)"
ABORTED = "(l.status_code IS NOT NULL AND l.status_code = 499)"
SERVER_ERROR = "(l.status_code IS NOT NULL AND l.status_code >= 500)"
CLIENT_ERROR = "(l.status_code IS NOT NULL AND l.status_code NOT IN (200, 499) AND l.status_code < 500)"
# Échec : ni réussite, ni abandon du client.
ERROR = "(l.status_code IS NOT NULL AND l.status_code NOT IN (200, 499))"

END_S = "CAST(strftime('%s', l.timestamp) AS INTEGER)"
# Arrivée de la requête, au sens du limiteur de débit : attente comprise.
ARRIVAL_S = f"({END_S} - (COALESCE(l.duration_ms, 0) + COALESCE(l.admission_ms, 0)) / 1000)"

TIMED = (
    f"({OK} AND l.duration_ms IS NOT NULL AND l.prompt_ms IS NOT NULL "
    "AND l.predicted_ms IS NOT NULL)"
)
SLOT_WAIT_MS = f"(CASE WHEN {TIMED} THEN MAX(0, l.duration_ms - l.prompt_ms - l.predicted_ms) END)"
WAIT_MS = f"({SLOT_WAIT_MS} + COALESCE(l.admission_ms, 0))"
DECODABLE = f"({OK} AND l.completion_tokens >= 2 AND l.predicted_ms > 0)"
DECODE_TPS = f"(CASE WHEN {DECODABLE} THEN l.completion_tokens * 1000.0 / l.predicted_ms END)"
PREFILL_TPS = (
    f"(CASE WHEN {OK} AND l.prompt_ms > 0 AND l.prompt_tokens > l.cached_tokens "
    "THEN (l.prompt_tokens - l.cached_tokens) * 1000.0 / l.prompt_ms END)"
)
# Temps d'occupation du GPU : hors attente d'un slot quand llama-server a
# rapporté ses durées, sinon la vie entière de la requête (`advisor/usage.py`).
ACTIVE_MS = (
    "(CASE WHEN l.prompt_ms IS NOT NULL AND l.predicted_ms IS NOT NULL "
    "THEN MIN(l.duration_ms, l.prompt_ms + l.predicted_ms) ELSE l.duration_ms END)"
)

# Somme des tokens servis par le cache, et des prompts dont le cache est connu.
_CACHE_KNOWN = f"({OK} AND l.cached_tokens IS NOT NULL)"
CACHE_HIT_SUM = f"SUM(CASE WHEN {_CACHE_KNOWN} THEN MIN(l.cached_tokens, l.prompt_tokens) END)"
CACHE_BASE_SUM = f"SUM(CASE WHEN {_CACHE_KNOWN} THEN l.prompt_tokens END)"
_DRAFT_KNOWN = f"({OK} AND l.draft_tokens > 0 AND l.draft_accepted IS NOT NULL)"


def _when(condition: str, value: str) -> str:
    return f"CASE WHEN {condition} THEN {value} END"


# ── Agrégats additifs ─────────────────────────────────────────────────────────
#
# Des sommes et des comptes, jamais des moyennes : le total d'une période est la
# somme de ses intervalles, sans seconde requête.

SUMS: dict[str, str] = {
    "requests": "COUNT(*)",
    "ok": f"COUNT({_when(OK, '1')})",
    "aborted": f"COUNT({_when(ABORTED, '1')})",
    "server_error": f"COUNT({_when(SERVER_ERROR, '1')})",
    "error": f"COUNT({_when(ERROR, '1')})",
    "prompt_tokens": "SUM(l.prompt_tokens)",
    "completion_tokens": "SUM(l.completion_tokens)",
    "tokens": "SUM(l.total_tokens)",
    "cached_tokens": "SUM(MIN(l.cached_tokens, l.prompt_tokens))",
    "timed": f"COUNT({_when(TIMED, '1')})",
    "streamed": "COUNT(CASE WHEN l.stream = 1 THEN 1 END)",
    "cache_hit": CACHE_HIT_SUM,
    "cache_base": CACHE_BASE_SUM,
    "draft_accepted": f"SUM({_when(_DRAFT_KNOWN, 'l.draft_accepted')})",
    "draft_tokens": f"SUM({_when(_DRAFT_KNOWN, 'l.draft_tokens')})",
    "admission_n": f"COUNT({_when(TIMED, 'l.admission_ms')})",
    "admission_ms": f"SUM({_when(TIMED, 'l.admission_ms')})",
    "slot_wait_ms": f"SUM({SLOT_WAIT_MS})",
    "prompt_ms": f"SUM({_when(TIMED, 'l.prompt_ms')})",
    "generation_ms": f"SUM({_when(TIMED, 'l.predicted_ms')})",
    "finished": f"COUNT({_when(OK, 'l.finish_reason')})",
    "truncated": f"COUNT(CASE WHEN {OK} AND l.finish_reason = 'length' THEN 1 END)",
    "measured": "COUNT(COALESCE(l.stream, l.has_tools, l.has_images))",
    "with_tools": "COUNT(CASE WHEN l.has_tools = 1 THEN 1 END)",
    "with_images": "COUNT(CASE WHEN l.has_images = 1 THEN 1 END)",
}
VOLUME = ("requests", "prompt_tokens", "completion_tokens", "tokens", "cached_tokens")
OUTCOMES = ("requests", "ok", "error", "server_error", "aborted")
CACHE = ("cache_hit", "cache_base")
DRAFT = ("draft_accepted", "draft_tokens")
PHASES = ("timed", "admission_n", "admission_ms", "slot_wait_ms", "prompt_ms", "generation_ms")
FINISH = ("finished", "truncated")
FEATURES = ("measured", "streamed", "with_tools", "with_images")


def sums_sql(fields: Iterable[str]) -> str:
    return ", ".join(f"COALESCE({SUMS[f]}, 0) AS {f}" for f in fields)


def add_sums(rows: Iterable[dict], fields: Sequence[str]) -> dict:
    total = dict.fromkeys(fields, 0)
    for row in rows:
        for field in fields:
            total[field] += row[field]
    return total


def phase_breakdown(sums: dict) -> dict:
    """Décomposition moyenne d'une requête réussie et chronométrée."""
    def mean(total: str, count: str) -> float | None:
        return round(sums[total] / sums[count], 1) if sums[count] else None

    return {
        "admission_ms": mean("admission_ms", "admission_n"),
        "slot_wait_ms": mean("slot_wait_ms", "timed"),
        "prompt_ms": mean("prompt_ms", "timed"),
        "generation_ms": mean("generation_ms", "timed"),
    }


# ── Refus ─────────────────────────────────────────────────────────────────────

# Le service n'a pas pu prendre la requête : ces refus dégradent la
# disponibilité. Une clé invalide ou un quota atteint, non.
CAPACITY_REASONS = ("queue_full", "queue_timeout", "model_reserved", "no_capacity", "load_failed")
UNAVAILABLE_REASONS = (*CAPACITY_REASONS, "internal")


def availability(ok: int, server_error: int, unavailable: int) -> float | None:
    """Requêtes abouties / (abouties + erreurs serveur + refus du service)."""
    attempts = ok + server_error + unavailable
    return round(ok / attempts, 4) if attempts else None


# ── Fenêtre de temps ──────────────────────────────────────────────────────────

# Période → (durée, intervalle des séries), en secondes.
PERIODS: dict[str, tuple[int, int]] = {
    "24h": (86_400, 1_800),
    "7d": (7 * 86_400, 7_200),
    "30d": (30 * 86_400, 21_600),
}


def sql_time(epoch_s: int) -> str:
    # Année sur 4 chiffres explicites : sous glibc, strftime('%Y') ne complète
    # pas les années < 1000 par des zéros, ce qui fausse l'ordre lexicographique.
    dt = datetime.fromtimestamp(epoch_s, timezone.utc)
    return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d} {dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"


@dataclass(frozen=True)
class Window:
    """Intervalle [start, end[ en secondes epoch, découpé en intervalles égaux."""

    start: int
    end: int
    step: int
    period: str = "24h"

    @classmethod
    def last(cls, period: str, now: float, step: int | None = None) -> Window:
        """
        Période glissante, terminée à la minute qui s'achève : les refus sont
        agrégés à la minute, usage et refus couvrent ainsi le même intervalle.
        """
        length, default_step = PERIODS[period]
        end = math.ceil(now / 60) * 60
        return cls(end - length, end, step or default_step, period)

    def previous(self) -> Window:
        length = self.end - self.start
        return Window(self.start - length, self.start, self.step, self.period)

    @property
    def buckets(self) -> list[int]:
        """Début de chaque intervalle de la série, en secondes."""
        return list(range(self.start, self.end, self.step))

    @property
    def cuts(self) -> list[int]:
        """Bornes des intervalles, fin de fenêtre comprise."""
        return [*self.buckets, self.end]

    @property
    def meta(self) -> dict:
        return {
            "period": self.period, "from": self.start * 1000, "to": self.end * 1000,
            "bucket_seconds": self.step,
        }

    @property
    def bucket_sql(self) -> str:
        return f"(({END_S} - {self.start}) / {self.step})"

    def where(self, model: str | None = None) -> tuple[str, list[object]]:
        sql = "l.timestamp >= ? AND l.timestamp < ?"
        params: list[object] = [sql_time(self.start), sql_time(self.end)]
        if model is not None:
            sql += " AND l.model = ?"
            params.append(model)
        return sql, params


# ── Accès ─────────────────────────────────────────────────────────────────────

@contextmanager
def reader() -> Iterator[sqlite3.Connection]:
    """
    Connexion SYNCHRONE en lecture seule, pour un thread de calcul (jamais la
    boucle asyncio). Une seule transaction : tous les chiffres d'une réponse
    décrivent la même photographie de la base.
    """
    conn = sqlite3.connect(settings.db_path, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        for pragma in ("query_only = ON", "busy_timeout = 5000", "cache_size = -65536", "temp_store = MEMORY"):
            conn.execute(f"PRAGMA {pragma}")
        conn.execute("BEGIN")
        yield conn
    finally:
        conn.close()


def rows(conn: sqlite3.Connection, sql: str, params: Sequence[object] = ()) -> list[dict]:
    return [dict(r) for r in conn.execute(sql, params)]


# Colonnes chargées en mémoire : (type de tableau, expression).
COLUMNS: dict[str, tuple[str, str]] = {
    "end_s": ("q", END_S),
    "arrival_s": ("q", ARRIVAL_S),
    "ttft": ("q", f"CASE WHEN {OK} THEN l.ttft_ms END"),
    "duration": ("q", f"CASE WHEN {OK} THEN l.duration_ms END"),
    "wait": ("q", WAIT_MS),
    "decode_tps": ("d", DECODE_TPS),
    "prefill_tps": ("d", PREFILL_TPS),
    # Prompt réellement évalué, hors cache.
    "evaluated": ("q", f"CASE WHEN {OK} THEN MAX(0, l.prompt_tokens - l.cached_tokens) END"),
    "active_ms": ("q", ACTIVE_MS),
    "generation_ms": ("q", "l.predicted_ms"),
    "tokens": ("q", f"CASE WHEN {OK} AND l.total_tokens > 0 THEN l.total_tokens END"),
    "prompt": ("q", f"CASE WHEN {OK} AND l.prompt_tokens > 0 THEN l.prompt_tokens END"),
    "completion": ("q", f"CASE WHEN {OK} AND l.completion_tokens > 0 THEN l.completion_tokens END"),
}
_CHUNK = 4_096


class _Indices(dict):
    """Numérote les valeurs dans l'ordre où elles apparaissent."""

    def __missing__(self, key: str) -> int:
        self[key] = index = len(self)
        return index


def load(
    conn: sqlite3.Connection, where: str, params: Sequence[object], names: Sequence[str],
    *, with_model: bool = False,
) -> tuple[dict[str, array], list[str]]:
    """
    Colonnes demandées, dans l'ordre du temps, en tableaux compacts (-1 = non
    mesuré). `with_model` ajoute la colonne `model`, un indice dans la liste
    rendue. Lecture par petits blocs : le thread rend la main à la boucle
    asyncio entre deux, et la mémoire reste à 8 octets par valeur.
    """
    out = {name: array(COLUMNS[name][0]) for name in names}
    select = [f"COALESCE({COLUMNS[name][1]}, -1)" for name in names]
    ids = _Indices()
    if with_model:
        select.append("l.model")
        out["model"] = array("q")
    targets = list(out.values())
    cursor = conn.cursor()
    cursor.row_factory = None
    cursor.execute(
        f"SELECT {', '.join(select)} FROM usage_log l WHERE {where} ORDER BY l.timestamp", params
    )
    while chunk := cursor.fetchmany(_CHUNK):
        columns: list[Sequence] = list(zip(*chunk))
        if with_model:
            columns[-1] = [ids[name] for name in columns[-1]]
        for target, values in zip(targets, columns):
            target.extend(values)
    return out, list(ids)


def bucket_slices(end_s: Sequence[int], window: Window) -> list[slice]:
    """Tranche de lignes de chaque intervalle (`end_s` est croissant)."""
    cuts = [bisect_left(end_s, t) for t in window.cuts]
    return [slice(a, b) for a, b in zip(cuts, cuts[1:])]


def sums_for(
    conn: sqlite3.Connection, window: Window, fields: Sequence[str], *,
    model: str | None = None, by_model: bool = False,
) -> list[dict]:
    """Agrégats additifs sur toute la fenêtre, en une seule requête SQL."""
    where, params = window.where(model)
    return rows(
        conn,
        f"SELECT {'l.model, ' if by_model else ''}{sums_sql(fields)} FROM usage_log l "
        f"WHERE {where}{' GROUP BY l.model' if by_model else ''}",
        params,
    )


def local_hour_sums(
    conn: sqlite3.Connection, window: Window, tz: int, fields: Sequence[str], *,
    model: str | None = None,
) -> list[dict]:
    """Agrégats additifs par (jour de semaine, heure locale), en une requête SQL."""
    where, params = window.where(model)
    offset = f"{tz:+d} minutes"
    return rows(
        conn,
        f"SELECT (CAST(strftime('%w', l.timestamp, ?) AS INTEGER) + 6) % 7 AS weekday, "
        f"CAST(strftime('%H', l.timestamp, ?) AS INTEGER) AS hour, {sums_sql(fields)} "
        f"FROM usage_log l WHERE {where} GROUP BY 1, 2",
        (offset, offset, *params),
    )


def sums_between(
    conn: sqlite3.Connection, cuts: Sequence[int], fields: Sequence[str], *,
    model: str | None = None, by_model: bool = False,
) -> list[list[dict]]:
    """
    Agrégats additifs de chaque intervalle [borne, borne suivante[ (secondes
    epoch) : une ligne par intervalle, ou une par modèle présent (`by_model`).

    Pour un découpage régulier (séries), une seule requête `GROUP BY` remplace
    la boucle d'une requête par intervalle.
    """
    if len(cuts) < 2:
        return []
    n = len(cuts) - 1
    start, end = cuts[0], cuts[-1]
    step = cuts[1] - cuts[0]
    uniform = (
        step > 0
        and all(cuts[i + 1] - cuts[i] == step for i in range(n - 1))
        and 0 < cuts[-1] - cuts[-2] <= step
    )
    if uniform:
        where = "l.timestamp >= ? AND l.timestamp < ?"
        params: list[object] = [sql_time(start), sql_time(end)]
        if model is not None:
            where += " AND l.model = ?"
            params.append(model)
        found = rows(
            conn,
            f"SELECT (({END_S} - ?) / ?) AS bucket, {'l.model, ' if by_model else ''}{sums_sql(fields)} "
            f"FROM usage_log l WHERE {where} GROUP BY 1{', l.model' if by_model else ''}",
            (start, step, *params),
        )
        if by_model:
            out: list[list[dict]] = [[] for _ in range(n)]
            for row in found:
                bucket = row.pop("bucket")
                if bucket is not None and 0 <= bucket < n:
                    out[bucket].append(row)
            return out
        empty = dict.fromkeys(fields, 0)
        out = [[dict(empty)] for _ in range(n)]
        for row in found:
            bucket = row.pop("bucket")
            if bucket is not None and 0 <= bucket < n:
                out[bucket] = [row]
        return out

    sql = (
        f"SELECT {'l.model, ' if by_model else ''}{sums_sql(fields)} FROM usage_log l "
        f"WHERE l.timestamp >= ? AND l.timestamp < ?{' AND l.model = ?' if model is not None else ''} "
        f"{'GROUP BY l.model' if by_model else ''}"
    )
    tail = () if model is None else (model,)
    times = [sql_time(t) for t in cuts]
    return [rows(conn, sql, (a, b, *tail)) for a, b in zip(times, times[1:])]


def sums_by(found: Iterable[dict], key: str, fields: Sequence[str]) -> dict[str, dict]:
    """Regroupe des agrégats additifs par la valeur de `key`."""
    out: dict[str, dict] = {}
    for row in found:
        total = out.setdefault(row[key], dict.fromkeys(fields, 0))
        for field in fields:
            total[field] += row[field]
    return out


def models_in(conn: sqlite3.Connection, window: Window) -> list[str]:
    """Modèles ayant du trafic sur la fenêtre, le plus sollicité d'abord."""
    where, params = window.where()
    return [r["model"] for r in rows(
        conn, f"SELECT l.model, COUNT(*) AS n FROM usage_log l WHERE {where} GROUP BY 1 ORDER BY n DESC, 1",
        params,
    )]


def oldest_usage(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT CAST(strftime('%s', MIN(timestamp)) AS INTEGER) FROM usage_log").fetchone()
    return row[0]


# ── Comparaison à la période précédente ───────────────────────────────────────

def usage_covers(conn: sqlite3.Connection, start: int, now: float) -> bool:
    """
    L'historique d'usage est-il complet depuis `start` ? Non si la rétention a
    pu en effacer une partie, ou si la première requête connue est plus récente :
    l'écart mesurerait la purge ou l'installation, pas le service.
    """
    days = settings.usage_retention_days
    if days > 0 and start < now - days * 86_400:
        return False
    oldest = oldest_usage(conn)
    return oldest is not None and oldest <= start


def refusals_cover(conn: sqlite3.Connection, start: int, now: float) -> bool:
    """
    Les refus étaient-ils déjà journalisés à `start` ? Ils ne le sont que depuis
    la migration 8, comme `usage_log.endpoint` : « aucun refus » avant cette date
    ne serait pas une mesure.
    """
    if not usage_covers(conn, start, now):
        return False
    limit = sql_time(start)
    if conn.execute("SELECT 1 FROM refusals WHERE minute <= ? LIMIT 1", (limit[:16],)).fetchone():
        return True
    row = conn.execute(
        "SELECT endpoint IS NOT NULL FROM usage_log WHERE timestamp <= ? ORDER BY timestamp DESC LIMIT 1",
        (limit,),
    ).fetchone()
    return bool(row and row[0])


# ── Refus ─────────────────────────────────────────────────────────────────────

MINUTE_S = "CAST(strftime('%s', r.minute) AS INTEGER)"


def refusals(conn: sqlite3.Connection, window: Window, model: str | None = None) -> list[dict]:
    """Refus de la fenêtre, par intervalle de la série, motif, statut et modèle."""
    where = "r.minute >= ? AND r.minute < ?"
    params: list[object] = [sql_time(window.start)[:16], sql_time(window.end)[:16]]
    if model is not None:
        where += " AND r.model = ?"
        params.append(model)
    return rows(
        conn,
        f"""
        SELECT ({MINUTE_S} - {window.start}) / {window.step} AS bucket,
               r.reason, r.status, r.model, SUM(r.count) AS count
        FROM refusals r WHERE {where} GROUP BY 1, 2, 3, 4
        """,
        params,
    )


def refused(items: Iterable[dict], reasons: Sequence[str] | None = None) -> int:
    return sum(r["count"] for r in items if reasons is None or r["reason"] in reasons)


# ── Événements de la flotte ───────────────────────────────────────────────────

def events(
    conn: sqlite3.Connection, window: Window, model: str | None = None,
    kinds: Sequence[str] | None = None,
) -> list[dict]:
    """
    Événements de cycle de vie de la fenêtre, le plus récent d'abord, avec leur
    instant `t` (secondes). Le journal garde 200 événements par modèle.
    """
    where = "e.t >= ? AND e.t < ?"
    params: list[object] = [window.start, window.end]
    if model is not None:
        where += " AND e.model_id = ?"
        params.append(model)
    if kinds is not None:
        where += f" AND e.kind IN ({', '.join('?' * len(kinds))})"
        params.extend(kinds)
    return rows(
        conn,
        f"""
        SELECT * FROM (
            SELECT id, created_at, model_id, kind, source, detail, data, acknowledged_at,
                   CAST(strftime('%s', created_at) AS INTEGER) AS t
            FROM model_events
        ) e WHERE {where} ORDER BY e.id DESC
        """,
        params,
    )
