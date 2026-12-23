"""
Statistiques d'usage détaillées d'UN utilisateur (`GET /admin/users/{u}/usage`).

Lecture seule de `usage_log`, dans une unique transaction : totaux, courbe,
répartitions et débit décrivent la même photographie de la base, même si des
requêtes se terminent pendant le calcul. Tout est agrégé en SQL, jamais sur un
journal tronqué par une limite de lignes.

Conventions, communes aux autres rapports d'usage :
- jours et heures en UTC, date de fin incluse ;
- erreur = statut HTTP renseigné et différent de 200 ;
- durées et vitesse calculées sur les seules requêtes réussies : un refus en
  5 ms ferait passer un service lent pour rapide.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import aiosqlite

import database as db

_ERROR = "(l.status_code IS NOT NULL AND l.status_code != 200)"

_COUNTERS = f"""
    COUNT(*)                              AS request_count,
    COUNT(CASE WHEN {_ERROR} THEN 1 END)  AS error_count,
    COALESCE(SUM(l.prompt_tokens), 0)     AS prompt_tokens,
    COALESCE(SUM(l.completion_tokens), 0) AS completion_tokens,
    COALESCE(SUM(l.total_tokens), 0)      AS total_tokens
"""

# Vitesse de génération : tokens produits / temps de génération rapporté par
# llama.cpp. NULL si aucune requête de la sélection ne porte cette mesure.
_TOKENS_PER_SECOND = f"""
    SUM(CASE WHEN l.predicted_ms > 0 AND NOT {_ERROR} THEN l.completion_tokens END) * 1000.0
      / SUM(CASE WHEN l.predicted_ms > 0 AND NOT {_ERROR} THEN l.predicted_ms END)
"""

_PERCENTILES = (50, 95, 99)

# Au-delà de deux jours, une courbe horaire devient illisible.
_HOURLY_MAX_DAYS = 2


def _sql_time(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


def _midnight(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=timezone.utc)


def _previous_window(
    from_date: date, to_date: date, now: datetime, retention_days: int
) -> tuple[datetime, datetime] | None:
    """
    Fenêtre de comparaison : même durée ÉCOULÉE, juste avant la période.

    Une période en cours est comparée au même avancement : « aujourd'hui à
    10 h » contre « hier jusqu'à 10 h », sinon la journée entamée paraîtrait
    toujours en baisse. None si la rétention a pu effacer une partie de cette
    fenêtre : l'écart mesurerait la purge, pas l'usage.
    """
    shift = timedelta(days=(to_date - from_date).days + 1)
    start = _midnight(from_date)
    if start >= now:
        return None
    end = min(start + shift, now)
    if retention_days > 0 and start - shift < now - timedelta(days=retention_days):
        return None
    return start - shift, end - shift


async def _rows(conn: aiosqlite.Connection, sql: str, params: list[object]) -> list[dict]:
    return [dict(r) for r in await conn.execute_fetchall(sql, params)]


async def _percentiles(
    conn: aiosqlite.Connection, column: str, where: str, params: list[object]
) -> dict[str, int | None]:
    """Percentiles exacts (rang le plus proche) d'une colonne, requêtes réussies seulement."""
    ranks = ", ".join(f"({p} * n + 99) / 100" for p in _PERCENTILES)
    rows = await _rows(
        conn,
        f"""
        SELECT value, rank, n FROM (
            SELECT l.{column} AS value,
                   ROW_NUMBER() OVER (ORDER BY l.{column}) AS rank,
                   COUNT(*) OVER () AS n
            FROM usage_log l
            WHERE {where} AND l.{column} IS NOT NULL AND NOT {_ERROR}
        )
        WHERE rank IN ({ranks})
        """,
        params,
    )
    by_rank = {r["rank"]: r["value"] for r in rows}
    n = rows[0]["n"] if rows else 0
    return {f"p{p}": by_rank.get((p * n + 99) // 100) for p in _PERCENTILES}


async def get_user_usage(
    user_id: int,
    from_date: date | None = None,
    to_date: date | None = None,
    *,
    retention_days: int = 0,
    now: datetime | None = None,
) -> dict:
    """Toutes les statistiques d'un utilisateur sur une période (jours UTC inclus)."""
    now = now or datetime.now(timezone.utc)
    last_day = to_date or now.date()

    conditions = ["l.user_id = ?"]
    params: list[object] = [user_id]
    if from_date:
        conditions.append("l.timestamp >= ?")
        params.append(_sql_time(_midnight(from_date)))
    if to_date:
        conditions.append("l.timestamp < ?")
        params.append(_sql_time(_midnight(to_date + timedelta(days=1))))
    where = " AND ".join(conditions)

    hourly = from_date is not None and (last_day - from_date).days < _HOURLY_MAX_DAYS
    bucket = "strftime('%Y-%m-%d %H:00', l.timestamp)" if hourly else "date(l.timestamp)"
    previous = (
        _previous_window(from_date, last_day, now, retention_days) if from_date else None
    )

    async with db.get_db() as conn:
        await conn.execute("BEGIN")

        totals = (await _rows(
            conn,
            f"""
            SELECT {_COUNTERS},
                   COUNT(DISTINCT date(l.timestamp)) AS active_days,
                   MIN(l.timestamp) AS first_request,
                   MAX(l.timestamp) AS last_request,
                   {_TOKENS_PER_SECOND} AS tokens_per_second,
                   -- Rapporté aux seuls prompts dont le cache a été mesuré.
                   SUM(l.cached_tokens) * 1.0
                     / NULLIF(SUM(CASE WHEN l.cached_tokens IS NOT NULL
                                       THEN l.prompt_tokens END), 0) AS cache_hit_ratio
            FROM usage_log l WHERE {where}
            """,
            params,
        ))[0]

        previous_totals = None
        if previous:
            start, end = (_sql_time(t) for t in previous)
            previous_totals = (await _rows(
                conn,
                f"""
                SELECT {_COUNTERS} FROM usage_log l
                WHERE l.user_id = ? AND l.timestamp >= ? AND l.timestamp < ?
                """,
                [user_id, start, end],
            ))[0]
            previous_totals |= {"from_time": start, "to_time": end}

        # Débit : même définition que le limiteur, une fenêtre GLISSANTE de
        # 60 s. Le journal horodate la FIN des requêtes ; l'arrivée s'en déduit
        # par la durée.
        rate_rows = await _rows(
            conn,
            f"""
            SELECT bucket, MAX(rpm) AS peak_rpm, started_at FROM (
                SELECT {bucket} AS bucket,
                       datetime(started, 'unixepoch') AS started_at,
                       COUNT(*) OVER (
                           ORDER BY started RANGE BETWEEN 59 PRECEDING AND CURRENT ROW
                       ) AS rpm
                FROM (
                    SELECT l.timestamp,
                           CAST(strftime('%s', l.timestamp) AS INTEGER)
                             - COALESCE(l.duration_ms, 0) / 1000 AS started
                    FROM usage_log l WHERE {where}
                ) l
            )
            GROUP BY bucket
            """,
            params,
        )
        peak_by_bucket = {r["bucket"]: r["peak_rpm"] for r in rate_rows}
        peak = max(rate_rows, key=lambda r: r["peak_rpm"], default=None)

        series = await _rows(
            conn,
            f"""
            SELECT {bucket} AS bucket, {_COUNTERS}
            FROM usage_log l WHERE {where} GROUP BY 1 ORDER BY 1
            """,
            params,
        )
        for point in series:
            point["peak_rpm"] = peak_by_bucket.get(point["bucket"], 0)

        by_model = await _rows(
            conn,
            f"""
            SELECT l.model, {_COUNTERS},
                   AVG(CASE WHEN NOT {_ERROR} THEN l.duration_ms END) AS avg_duration_ms,
                   {_TOKENS_PER_SECOND} AS tokens_per_second,
                   MAX(l.timestamp) AS last_request
            FROM usage_log l WHERE {where}
            GROUP BY l.model ORDER BY total_tokens DESC, request_count DESC
            """,
            params,
        )
        by_key = await _rows(
            conn,
            f"""
            SELECT k.key_prefix, k.name, k.is_active, k.expires_at, {_COUNTERS},
                   MAX(l.timestamp) AS last_request
            FROM usage_log l LEFT JOIN api_keys k ON k.id = l.api_key_id
            WHERE {where}
            GROUP BY l.api_key_id ORDER BY total_tokens DESC, request_count DESC
            """,
            params,
        )
        status_codes = await _rows(
            conn,
            f"""
            SELECT l.status_code, COUNT(*) AS request_count, MAX(l.timestamp) AS last_request
            FROM usage_log l WHERE {where}
            GROUP BY l.status_code ORDER BY request_count DESC
            """,
            params,
        )
        heatmap = await _rows(
            conn,
            f"""
            SELECT (CAST(strftime('%w', l.timestamp) AS INTEGER) + 6) % 7 AS weekday,
                   CAST(strftime('%H', l.timestamp) AS INTEGER) AS hour,
                   COUNT(*) AS request_count,
                   COALESCE(SUM(l.total_tokens), 0) AS total_tokens
            FROM usage_log l WHERE {where} GROUP BY 1, 2 ORDER BY 1, 2
            """,
            params,
        )
        # Fenêtres du quota : indépendantes de la période affichée.
        rolling = (await _rows(
            conn,
            """
            SELECT COALESCE(SUM(total_tokens), 0) AS used_30d,
                   COALESCE(SUM(CASE WHEN timestamp >= ? THEN total_tokens END), 0) AS used_7d
            FROM usage_log WHERE user_id = ? AND timestamp >= ?
            """,
            [_sql_time(now - timedelta(days=7)), user_id, _sql_time(now - timedelta(days=30))],
        ))[0]

        duration = await _percentiles(conn, "duration_ms", where, params)
        ttft = await _percentiles(conn, "ttft_ms", where, params)

    return {
        "from_date": from_date.isoformat() if from_date else None,
        "to_date": last_day.isoformat(),
        "bucket": "hour" if hourly else "day",
        "totals": totals,
        "previous": previous_totals,
        "duration_ms": duration,
        "ttft_ms": ttft,
        "peak_rpm": peak["peak_rpm"] if peak else 0,
        "peak_rpm_at": peak["started_at"] if peak else None,
        "quota": rolling,
        "series": series,
        "by_model": by_model,
        "by_key": by_key,
        "status_codes": status_codes,
        "heatmap": heatmap,
    }
