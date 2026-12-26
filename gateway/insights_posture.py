"""
État de la gateway elle-même (`/admin/insights/posture`) : base, clés à revoir,
quotas, empreintes déclarées. Lecture seule, sans chemin ni nom d'hôte.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import insights_data as data
from config import settings
from insights import Fleet
from version import VERSION

EXPIRES_SOON_DAYS = 30
# Une clé créée hier et pas encore utilisée n'est pas une anomalie.
NEVER_USED_AFTER_DAYS = 7
DORMANT_AFTER_DAYS = 90
KEY_ATTENTION_MAX = 100
_DAY_S = 86_400

_TABLES = (
    "usage_log", "refusals", "telemetry_samples", "model_events", "perf_runs",
    "load_reports", "users", "api_keys",
)


def epoch(raw: str | None) -> float | None:
    """Horodatage ISO de la base (sans fuseau = UTC), None si illisible."""
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()


def _key_reason(key: Mapping, now: float) -> str | None:
    """Motif principal, le plus urgent d'abord ; une clé n'en porte qu'un."""
    if key["expires_at"]:
        expires = epoch(key["expires_at"])
        # Date illisible : l'authentification refuse déjà cette clé.
        if expires is None or expires < now:
            return "expired"
        if expires < now + EXPIRES_SOON_DAYS * _DAY_S:
            return "expires_soon"
    if not key["last_used"]:
        created = epoch(key["created_at"])
        return "never_used" if created and created < now - NEVER_USED_AFTER_DAYS * _DAY_S else None
    used = epoch(key["last_used"])
    return "dormant" if used and used < now - DORMANT_AFTER_DAYS * _DAY_S else None


def keys(conn: sqlite3.Connection, now: float) -> dict:
    """Clés non révoquées des comptes actifs : comptes par motif et liste à revoir."""
    counts = {"active": 0, "expired": 0, "expires_soon": 0, "never_used": 0, "dormant": 0}
    attention = []
    for key in data.rows(
        conn,
        """
        SELECT u.username, k.key_prefix, k.expires_at, k.last_used, k.created_at
        FROM api_keys k JOIN users u ON u.id = k.user_id
        WHERE k.is_active = 1 AND u.is_active = 1
        """,
    ):
        reason = _key_reason(key, now)
        counts["active"] += reason != "expired"
        if reason:
            counts[reason] += 1
            attention.append(key | {"reason": reason})
    order = ("expired", "expires_soon", "never_used", "dormant")
    attention.sort(key=lambda k: (
        order.index(k["reason"]),
        epoch(k["expires_at"] if k["reason"].startswith("expire") else k["last_used"] or k["created_at"]) or 0,
        k["username"], k["key_prefix"],
    ))
    return counts | {"attention": attention}


def quotas(conn: sqlite3.Connection, now: float) -> list[dict]:
    """
    Consommation sur 30 jours glissants des comptes à quota, la plus haute
    d'abord. Projection : le rythme des 7 derniers jours tenu 30 jours ; None
    pour un compte qui a moins de 7 jours d'historique.
    """
    month, week = (data.sql_time(int(now) - days * _DAY_S) for days in (30, 7))
    out = []
    for row in data.rows(
        conn,
        """
        SELECT u.username, u.monthly_token_limit AS "limit",
               (SELECT COALESCE(SUM(l.total_tokens), 0) FROM usage_log l
                 WHERE l.user_id = u.id AND l.timestamp >= ?) AS used,
               (SELECT COALESCE(SUM(l.total_tokens), 0) FROM usage_log l
                 WHERE l.user_id = u.id AND l.timestamp >= ?) AS used_7d,
               (SELECT MIN(l.timestamp) FROM usage_log l WHERE l.user_id = u.id) AS first
        FROM users u WHERE u.is_active = 1 AND u.monthly_token_limit > 0
        """,
        (month, week),
    ):
        used_7d, first = row.pop("used_7d"), row.pop("first")
        out.append(row | {
            "ratio": round(row["used"] / row["limit"], 4),
            "projected_ratio": (
                round(used_7d / 7 * 30 / row["limit"], 4) if first and first <= week else None
            ),
        })
    return sorted(out, key=lambda q: (-q["ratio"], q["username"]))


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def posture(fleet: Fleet, started_at: float, now: float) -> dict:
    database = Path(settings.db_path)
    with data.reader() as conn:
        present = {r["name"] for r in data.rows(conn, "SELECT name FROM sqlite_master WHERE type = 'table'")}
        tables = [
            {"name": name, "rows": conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]}
            for name in _TABLES if name in present
        ]
        oldest = data.oldest_usage(conn)
        schema_version = conn.execute("PRAGMA user_version").fetchone()[0]
        key_state = keys(conn, now)
        quota_state = quotas(conn, now)
    key_state["attention"] = key_state["attention"][:KEY_ATTENTION_MAX]
    return {
        "gateway": {
            "version": VERSION, "started_at": int(started_at * 1000),
            "uptime_seconds": max(0, int(now - started_at)),
            "mode": settings.cluster_mode, "schema_version": schema_version,
        },
        "storage": {
            "database_bytes": _size(database),
            "wal_bytes": _size(database.with_name(database.name + "-wal")),
            "tables": tables,
            "oldest_usage": oldest * 1000 if oldest is not None else None,
            "usage_retention_days": settings.usage_retention_days,
            "telemetry_retention_days": settings.telemetry_retention_days,
        },
        "keys": key_state,
        "quotas": quota_state,
        "integrity": [
            {"model": name, "enabled": facts.enabled, "sha256": "configured" if facts.has_sha256 else "missing"}
            for name, facts in fleet.items()
        ],
    }
