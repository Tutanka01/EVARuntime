"""
Journal des requêtes de la console : liste filtrée, triée, paginée, et détail
d'une requête. Lecture seule ; aucune valeur reçue n'entre dans le texte SQL.
"""
from __future__ import annotations

from dataclasses import dataclass

import insights_data as data
import insights_stats as stats

LIMIT_MAX = 200
# Requêtes simultanées rendues dans un détail : au-delà, l'illustration est illisible.
CONCURRENT_MAX = 200
# Borne supérieure d'une requête (timeout 600 s + file + chargement) : limite la
# recherche des requêtes encore en cours à la fin de celle qu'on examine.
_LONGEST_S = 1_800
TYPICAL_DAYS = 7

SORTS: dict[str, str] = {
    "recent": "l.timestamp DESC",
    "duration": "l.duration_ms DESC",
    "ttft": "l.ttft_ms DESC",
    "wait": f"{data.WAIT_MS} DESC",
    "tokens": "l.total_tokens DESC",
}
STATUSES: dict[str, str] = {
    "ok": data.OK, "error": data.ERROR, "aborted": data.ABORTED,
    "client_error": data.CLIENT_ERROR, "server_error": data.SERVER_ERROR,
}

_SELECT = f"""
    SELECT l.id, l.request_id, {data.END_S} * 1000 AS ended_at,
           u.username, k.key_prefix, l.model, l.node, l.endpoint, l.stream,
           l.status_code AS status, l.finish_reason,
           l.prompt_tokens, l.cached_tokens, l.completion_tokens,
           l.admission_ms, {data.SLOT_WAIT_MS} AS slot_wait_ms, l.prompt_ms,
           l.predicted_ms AS generation_ms, l.ttft_ms, l.duration_ms,
           {data.DECODE_TPS} AS decode_tps, {data.PREFILL_TPS} AS prefill_tps,
           l.draft_tokens, l.draft_accepted, l.has_tools, l.has_images
    FROM usage_log l
    JOIN users u ON u.id = l.user_id
    LEFT JOIN api_keys k ON k.id = l.api_key_id
"""


@dataclass(frozen=True)
class Filters:
    start: int                        # secondes epoch, incluse
    end: int                          # exclue
    model: str | None = None
    username: str | None = None
    endpoint: str | None = None
    finish: str | None = None
    status: str | None = None
    min_duration_ms: int | None = None
    request_id_prefix: str | None = None

    def where(self) -> tuple[str, list[object]]:
        clauses = ["l.timestamp >= ?", "l.timestamp < ?"]
        params: list[object] = [data.sql_time(self.start), data.sql_time(self.end)]
        for clause, value in (
            ("l.model = ?", self.model),
            ("l.user_id = (SELECT id FROM users WHERE username = ?)", self.username),
            ("l.endpoint = ?", self.endpoint),
            ("l.finish_reason = ?", self.finish),
            ("l.duration_ms >= ?", self.min_duration_ms),
        ):
            if value is not None:
                clauses.append(clause)
                params.append(value)
        if self.request_id_prefix:
            # Pas de LIKE : « % » et « _ » sont des caractères comme les autres.
            clauses.append("substr(l.request_id, 1, ?) = ?")
            params += [len(self.request_id_prefix), self.request_id_prefix]
        if self.status is not None:
            clauses.append(STATUSES[self.status])
        return " AND ".join(clauses), params


def _row(row: dict) -> dict:
    """`started_at` est l'arrivée estimée : fin - durée - admission."""
    elapsed = (row["duration_ms"] or 0) + (row["admission_ms"] or 0)
    for name in ("decode_tps", "prefill_tps"):
        if row[name] is not None:
            row[name] = round(row[name], 2)
    for name in ("stream", "has_tools", "has_images"):
        if row[name] is not None:
            row[name] = bool(row[name])
    return row | {"started_at": row["ended_at"] - elapsed}


def list_requests(filters: Filters, sort: str, offset: int, limit: int) -> dict:
    where, params = filters.where()
    with data.reader() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM usage_log l WHERE {where}", params).fetchone()[0]
        found = data.rows(
            conn, f"{_SELECT} WHERE {where} ORDER BY {SORTS[sort]}, l.id DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )
    return {"items": [_row(r) for r in found], "total": total, "offset": offset, "limit": limit}


def request_detail(request_id: int) -> dict | None:
    """
    Une requête et celles du même modèle ACTIVES (au sens de la simultanéité :
    hors attente d'un slot) entre son arrivée et sa fin. Leur identité n'est pas
    rendue : la liste explique une lenteur, elle ne désigne personne.
    """
    with data.reader() as conn:
        found = data.rows(conn, f"{_SELECT} WHERE l.id = ?", (request_id,))
        if not found:
            return None
        request = _row(found[0])
        concurrent = data.rows(
            conn,
            f"""
            SELECT id, ended_at - active AS started_at, ended_at FROM (
                SELECT l.id, {data.END_S} * 1000 AS ended_at, {data.ACTIVE_MS} AS active
                FROM usage_log l
                WHERE l.timestamp >= ? AND l.timestamp < ? AND l.model = ? AND l.id != ?
            ) WHERE active > 0 AND ended_at - active < ? AND ended_at > ?
            ORDER BY started_at, id LIMIT ?
            """,
            (
                data.sql_time(request["started_at"] // 1000),
                data.sql_time(request["ended_at"] // 1000 + _LONGEST_S),
                request["model"], request_id,
                request["ended_at"], request["started_at"], CONCURRENT_MAX,
            ),
        )
    return {"request": request, "concurrent": concurrent}


def typical(model: str, now: float) -> dict:
    """Médianes du modèle sur les 7 derniers jours, requêtes réussies."""
    where, params = data.Window(int(now) - TYPICAL_DAYS * 86_400, int(now) + 1, 3_600).where(model)
    with data.reader() as conn:
        columns, _ = data.load(conn, where, params, ("ttft", "duration", "decode_tps", "wait", "prompt"))

    def median(name: str) -> float | None:
        return stats.percentile(stats.measured(columns[name]), 50)

    return {
        "ttft_ms": median("ttft"), "duration_ms": median("duration"),
        "decode_tps": median("decode_tps"), "wait_ms": median("wait"),
        "prompt_tokens": median("prompt"),
    }


def list_events(limit: int, kind: str | None, model: str | None, before: int | None) -> dict:
    clauses, params = ["1 = 1"], []
    for clause, value in (("kind = ?", kind), ("model_id = ?", model), ("id < ?", before)):
        if value is not None:
            clauses.append(clause)
            params.append(value)
    with data.reader() as conn:
        found = data.rows(
            conn, f"SELECT * FROM model_events WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?",
            [*params, limit + 1],
        )
    page = found[:limit]
    return {"items": page, "next_before": page[-1]["id"] if len(found) > limit else None}
