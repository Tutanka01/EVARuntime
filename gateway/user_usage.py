"""
Statistiques d'usage détaillées d'UN utilisateur (`GET /admin/users/{u}/usage`).

Lecture seule de `usage_log`, hors de la boucle asyncio (`insights_cache.run`)
dans une unique transaction (`insights_data.reader`) : totaux, courbe,
répartitions, débit et analyses décrivent la même photographie de la base,
même si des requêtes se terminent pendant le calcul. Tout est agrégé en SQL ou
par flux de blocs, jamais sur un journal tronqué par une limite de lignes.

Conventions :
- jours et heures en UTC, date de fin incluse ;
- réussite, erreur, attente, vitesses et cache : définitions de `insights_data`,
  les mêmes que dans `/admin/insights/*`. Un client parti avant la fin (499)
  n'est donc pas une erreur ; il reste visible dans `status_codes` ;
- durées et vitesse calculées sur les seules requêtes réussies : un refus en
  5 ms ferait passer un service lent pour rapide.
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, time, timedelta, timezone

import insights
import insights_cache
import insights_data as data
import insights_stats as stats

_COUNTERS = f"""
    COUNT(*)                              AS request_count,
    COUNT(CASE WHEN {data.ERROR} THEN 1 END)  AS error_count,
    COALESCE(SUM(l.prompt_tokens), 0)     AS prompt_tokens,
    COALESCE(SUM(l.completion_tokens), 0) AS completion_tokens,
    COALESCE(SUM(l.total_tokens), 0)      AS total_tokens
"""

# Vitesse de génération : tokens produits / temps de génération rapporté par
# llama.cpp. NULL si aucune requête de la sélection ne porte cette mesure.
_TOKENS_PER_SECOND = f"""
    SUM(CASE WHEN {data.DECODABLE} THEN l.completion_tokens END) * 1000.0
      / SUM(CASE WHEN {data.DECODABLE} THEN l.predicted_ms END)
"""

_PERCENTILES = (50, 95, 99)

# Au-delà de deux jours, une courbe horaire devient illisible.
_HOURLY_MAX_DAYS = 2
_CHUNK = 4_096


def _sql_time(value: datetime) -> str:
    return (
        f"{value.year:04d}-{value.month:02d}-{value.day:02d} "
        f"{value.hour:02d}:{value.minute:02d}:{value.second:02d}"
    )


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
    try:
        end = min(start + shift, now)
        prev_start, prev_end = start - shift, end - shift
    except OverflowError:
        return None
    if retention_days > 0 and prev_start < now - timedelta(days=retention_days):
        return None
    return prev_start, prev_end


def _percentiles(
    conn: sqlite3.Connection, column: str, where: str, params: list[object]
) -> dict[str, int | None]:
    """Percentiles exacts (rang le plus proche) d'une colonne, requêtes réussies seulement."""
    ranks = ", ".join(f"({p} * n + 99) / 100" for p in _PERCENTILES)
    rows = data.rows(
        conn,
        f"""
        SELECT value, rank, n FROM (
            SELECT l.{column} AS value,
                   ROW_NUMBER() OVER (ORDER BY l.{column}) AS rank,
                   COUNT(*) OVER () AS n
            FROM usage_log l
            WHERE {where} AND l.{column} IS NOT NULL AND {data.OK}
        )
        WHERE rank IN ({ranks})
        """,
        params,
    )
    by_rank = {r["rank"]: r["value"] for r in rows}
    n = rows[0]["n"] if rows else 0
    return {f"p{p}": by_rank.get((p * n + 99) // 100) for p in _PERCENTILES}


# ── Clé `insights` ────────────────────────────────────────────────────────────

_MEASURES = ("ttft", "wait", "decode_tps", "prefill_tps", "prompt", "completion")
_SUMS = (*data.PHASES, *data.CACHE, *data.FEATURES)
# La référence de tous les utilisateurs bouge lentement et se lit sur toute la période.
_FLEET_TTL_SECONDS = 60.0
# Sans borne de début (`from_date` absent), borner la référence de la flotte
# évite de parcourir tout l'historique de tous les comptes à chaque fiche.
_FLEET_DEFAULT_DAYS = 90


def _compute_insights(
    conn: sqlite3.Connection, where: str, params: list[object], bucket: str,
    refusals_where: str, refusals_params: list[object], refusals_bucket: str,
) -> dict:
    """Construit `UserInsights` (hors `fleet`) dans la transaction de lecture."""
    sums_rows = data.rows(
        conn,
        f"SELECT {bucket} AS bucket, {data.sums_sql(_SUMS)} FROM usage_log l WHERE {where} GROUP BY 1",
        params,
    )
    finish_reasons = data.rows(
        conn,
        f"""
        SELECT l.finish_reason AS reason, COUNT(*) AS count FROM usage_log l
        WHERE {where} AND {data.OK} AND l.finish_reason IS NOT NULL
        GROUP BY 1 ORDER BY 2 DESC, 1
        """,
        params,
    )
    endpoints = data.rows(
        conn,
        f"""
        SELECT l.endpoint, COUNT(*) AS requests FROM usage_log l
        WHERE {where} AND l.endpoint IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1
        """,
        params,
    )
    refusals = data.rows(
        conn,
        f"""
        SELECT r.reason, r.status, SUM(r.count) AS count, MAX({data.MINUTE_S}) * 1000 AS last_at
        FROM refusals r WHERE {refusals_where} GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2
        """,
        refusals_params,
    )
    refused_rows = data.rows(
        conn,
        f"SELECT {refusals_bucket} AS bucket, SUM(r.count) AS count FROM refusals r "
        f"WHERE {refusals_where} GROUP BY 1",
        refusals_params,
    )

    # Lecture par blocs de tuples (sans dictionnaire par ligne) pour borner la
    # mémoire même sur un compte très actif.
    measures = ", ".join(data.COLUMNS[name][1] for name in _MEASURES)
    cursor = conn.cursor()
    cursor.row_factory = None
    cursor.execute(
        f"SELECT {bucket}, {measures} FROM usage_log l WHERE {where} AND {data.OK}", params
    )
    all_wait: list[float] = []
    all_decode: list[float] = []
    all_prefill: list[float] = []
    all_prompt: list[float] = []
    all_completion: list[float] = []
    bucket_ttft: dict[str, list[float]] = {}
    bucket_decode: dict[str, list[float]] = {}
    bucket_wait: dict[str, list[float]] = {}
    while chunk := cursor.fetchmany(_CHUNK):
        for bkt, ttft_v, wait_v, decode_v, prefill_v, prompt_v, completion_v in chunk:
            if ttft_v is not None:
                bucket_ttft.setdefault(bkt, []).append(ttft_v)
            if wait_v is not None:
                all_wait.append(wait_v)
                bucket_wait.setdefault(bkt, []).append(wait_v)
            if decode_v is not None:
                all_decode.append(decode_v)
                bucket_decode.setdefault(bkt, []).append(decode_v)
            if prefill_v is not None:
                all_prefill.append(prefill_v)
            if prompt_v is not None:
                all_prompt.append(prompt_v)
            if completion_v is not None:
                all_completion.append(completion_v)

    sums = {row["bucket"]: row for row in sums_rows}
    refused = {row["bucket"]: row["count"] for row in refused_rows}
    total = data.add_sums(sums_rows, _SUMS)

    series = []
    for bkt in sorted({*sums, *refused}):
        ttft = sorted(bucket_ttft.get(bkt, ()))
        cache = sums.get(bkt, {})
        series.append({
            "bucket": bkt,
            "ttft_p50": stats.percentile(ttft, 50), "ttft_p95": stats.percentile(ttft, 95),
            "decode_tps_p50": stats.percentile(sorted(bucket_decode.get(bkt, ())), 50),
            "wait_p95": stats.percentile(sorted(bucket_wait.get(bkt, ())), 95),
            "refused": refused.get(bkt, 0),
            "cache_hit_ratio": stats.ratio(cache.get("cache_hit"), cache.get("cache_base")),
        })

    return {
        "wait_ms": stats.percentiles(sorted(all_wait)),
        "decode_tps": stats.percentiles(sorted(all_decode)),
        "prefill_tps_p50": stats.percentile(sorted(all_prefill), 50),
        "phases": data.phase_breakdown(total),
        "series": series,
        "refusals": refusals,
        "finish_reasons": finish_reasons,
        "endpoints": endpoints,
        "features": {name: total[name] for name in data.FEATURES},
        "prompt_sizes": stats.histogram(sorted(all_prompt), stats.TOKEN_EDGES),
        "completion_sizes": stats.histogram(sorted(all_completion), stats.TOKEN_EDGES),
    }


def _compute_user_usage(
    user_id: int,
    where: str,
    params: list[object],
    bucket: str,
    refusals_where: str,
    refusals_params: list[object],
    refusals_bucket: str,
    previous: tuple[datetime, datetime] | None,
    now: datetime,
) -> dict:
    """Toutes les lectures SQLite d'une fiche utilisateur, sur un seul instantané."""
    with data.reader() as conn:
        totals = data.rows(
            conn,
            f"""
            SELECT {_COUNTERS},
                   COUNT(DISTINCT date(l.timestamp)) AS active_days,
                   MIN(l.timestamp) AS first_request,
                   MAX(l.timestamp) AS last_request,
                   {_TOKENS_PER_SECOND} AS tokens_per_second,
                   -- Rapporté aux seuls prompts dont le cache a été mesuré.
                   {data.CACHE_HIT_SUM} * 1.0 / NULLIF({data.CACHE_BASE_SUM}, 0)
                     AS cache_hit_ratio
            FROM usage_log l WHERE {where}
            """,
            params,
        )[0]

        previous_totals = None
        if previous:
            start, end = (_sql_time(t) for t in previous)
            previous_totals = data.rows(
                conn,
                f"""
                SELECT {_COUNTERS} FROM usage_log l
                WHERE l.user_id = ? AND l.timestamp >= ? AND l.timestamp < ?
                """,
                [user_id, start, end],
            )[0]
            previous_totals |= {"from_time": start, "to_time": end}

        # Débit : même définition que le limiteur, une fenêtre GLISSANTE de
        # 60 s. Le journal horodate la FIN des requêtes ; l'arrivée s'en déduit
        # par la durée et l'attente d'admission.
        rate_rows = data.rows(
            conn,
            f"""
            SELECT bucket, MAX(rpm) AS peak_rpm, started_at FROM (
                SELECT {bucket} AS bucket,
                       datetime(started, 'unixepoch') AS started_at,
                       COUNT(*) OVER (
                           ORDER BY started RANGE BETWEEN 59 PRECEDING AND CURRENT ROW
                       ) AS rpm
                FROM (
                    SELECT l.timestamp, {data.ARRIVAL_S} AS started
                    FROM usage_log l WHERE {where}
                ) l
            )
            GROUP BY bucket
            """,
            params,
        )
        peak_by_bucket = {r["bucket"]: r["peak_rpm"] for r in rate_rows}
        peak = max(rate_rows, key=lambda r: r["peak_rpm"], default=None)

        series = data.rows(
            conn,
            f"""
            SELECT {bucket} AS bucket, {_COUNTERS}
            FROM usage_log l WHERE {where} GROUP BY 1 ORDER BY 1
            """,
            params,
        )
        for point in series:
            point["peak_rpm"] = peak_by_bucket.get(point["bucket"], 0)

        by_model = data.rows(
            conn,
            f"""
            SELECT l.model, {_COUNTERS},
                   AVG(CASE WHEN {data.OK} THEN l.duration_ms END) AS avg_duration_ms,
                   {_TOKENS_PER_SECOND} AS tokens_per_second,
                   MAX(l.timestamp) AS last_request
            FROM usage_log l WHERE {where}
            GROUP BY l.model ORDER BY total_tokens DESC, request_count DESC
            """,
            params,
        )
        by_key = data.rows(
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
        status_codes = data.rows(
            conn,
            f"""
            SELECT l.status_code, COUNT(*) AS request_count, MAX(l.timestamp) AS last_request
            FROM usage_log l WHERE {where}
            GROUP BY l.status_code ORDER BY request_count DESC
            """,
            params,
        )
        heatmap = data.rows(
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
        rolling = data.rows(
            conn,
            """
            SELECT COALESCE(SUM(total_tokens), 0) AS used_30d,
                   COALESCE(SUM(CASE WHEN timestamp >= ? THEN total_tokens END), 0) AS used_7d
            FROM usage_log WHERE user_id = ? AND timestamp >= ?
            """,
            [_sql_time(now - timedelta(days=7)), user_id, _sql_time(now - timedelta(days=30))],
        )[0]

        duration = _percentiles(conn, "duration_ms", where, params)
        ttft = _percentiles(conn, "ttft_ms", where, params)
        user_insights = _compute_insights(
            conn, where, params, bucket, refusals_where, refusals_params, refusals_bucket
        )

    return {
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
        "insights": user_insights,
    }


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

    # Période, sans l'utilisateur : commune à ses requêtes, à ses refus et à la
    # référence de tous les utilisateurs.
    bounds: list[tuple[str, str]] = []
    if from_date:
        bounds.append((">=", _sql_time(_midnight(from_date))))
    if to_date and to_date < date.max:
        bounds.append(("<", _sql_time(_midnight(to_date + timedelta(days=1)))))
    period = " AND ".join(["1 = 1", *(f"l.timestamp {op} ?" for op, _ in bounds)])
    period_params: list[object] = [value for _, value in bounds]
    where = f"{period} AND l.user_id = ?"
    params: list[object] = [*period_params, user_id]

    hourly = from_date is not None and (last_day - from_date).days < _HOURLY_MAX_DAYS
    bucket = "strftime('%Y-%m-%d %H:00', l.timestamp)" if hourly else "date(l.timestamp)"
    # Même découpage pour les refus, dont la minute s'écrit « 2026-03-10 14:30 ».
    refusals_bucket = "substr(r.minute, 1, 13) || ':00'" if hourly else "substr(r.minute, 1, 10)"
    refusals_where = " AND ".join(["r.user_id = ?", *(f"r.minute {op} ?" for op, _ in bounds)])
    refusals_params: list[object] = [user_id, *(value[:16] for _, value in bounds)]
    previous = (
        _previous_window(from_date, last_day, now, retention_days) if from_date else None
    )

    if from_date is not None:
        fleet_period, fleet_params = period, period_params
    else:
        try:
            fleet_start = _sql_time(_midnight(last_day - timedelta(days=_FLEET_DEFAULT_DAYS)))
        except OverflowError:
            fleet_start = _sql_time(_midnight(date.min))
        fleet_bounds = [(">=", fleet_start), *(b for b in bounds if b[0] == "<")]
        fleet_period = " AND ".join(f"l.timestamp {op} ?" for op, _ in fleet_bounds)
        fleet_params = [value for _, value in fleet_bounds]

    result = await insights_cache.run(
        lambda: _compute_user_usage(
            user_id, where, params, bucket, refusals_where, refusals_params, refusals_bucket,
            previous, now,
        )
    )
    fleet = await insights_cache.cached(
        ("fleet", fleet_period, *fleet_params),
        lambda: insights.fleet_reference(fleet_period, fleet_params),
        _FLEET_TTL_SECONDS,
    )
    result["insights"]["fleet"] = fleet

    return {
        "from_date": from_date.isoformat() if from_date else None,
        "to_date": last_day.isoformat(),
        "bucket": "hour" if hourly else "day",
        **result,
    }
