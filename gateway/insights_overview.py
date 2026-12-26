"""
Vue d'ensemble des 24 dernières heures (`/admin/insights/overview`) :
indicateurs comparés aux 24 h précédentes, et points d'attention.

Un point d'attention désigne quelque chose à FAIRE. Chaque règle exige donc un
volume minimal : trois requêtes lentes un dimanche ne sont pas une alerte.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

import insights_data as data
import insights_posture
import insights_stats as stats
import model_events
from insights import Fleet
from insights_data import Window

_SPARK_STEP_S = 3_600

# ── Seuils ────────────────────────────────────────────────────────────────────

MIN_ATTEMPTS = 20                    # disponibilité
MIN_UNAVAILABLE = 3
AVAILABILITY_WARNING, AVAILABILITY_CRITICAL = 0.99, 0.95
MIN_CAPACITY_REFUSALS = 5
MIN_MEASURED = 30                    # percentile d'attente, réponses tronquées
WAIT_P95_HIGH_MS = 10_000
WAIT_P95_JUMP_MS, WAIT_JUMP_FACTOR = 3_000, 3
MIN_TRUNCATED, TRUNCATED_RATIO = 10, 0.10
QUOTA_RATIO = 0.80
KEY_URGENT_DAYS = 7
DISK_WARNING, DISK_CRITICAL = 0.10, 0.05
GPU_HOT_C = 85
# Bridages qui signalent un problème matériel. Le plafond de puissance n'en est
# pas un : un GPU en pleine génération l'atteint normalement.
GPU_THROTTLE_LABELS = {
    "thermal": "température", "power_brake": "alimentation électrique",
    "hw_slowdown": "protection matérielle",
}
# Au-delà, un signal individuel (quota, clé) est résumé en une ligne.
MAX_PER_RULE = 5

_SEVERITY = {"critical": 0, "warning": 1, "info": 2}


def _item(code: str, severity: str, title: str, detail: str, href: str | None) -> dict:
    return {"code": code, "severity": severity, "title": title, "detail": detail, "href": href}


def _user_href(username: str) -> str:
    """Fiche d'un utilisateur, comme `userHref` dans la console."""
    return f"#/users/{quote(username, safe='')}"


def _pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f} %".replace(".", ",")


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.1f} s".replace(".", ",")


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


# ── Indicateurs ───────────────────────────────────────────────────────────────

_FIELDS = (*data.VOLUME, *data.OUTCOMES[1:], *data.CACHE)


class _Day:
    """Mesures d'une journée glissante : valeur globale et 24 points horaires."""

    def __init__(self, conn: sqlite3.Connection, window: Window) -> None:
        self.window = window
        where, params = window.where()
        self.columns, _ = data.load(conn, where, params, ("end_s", "ttft", "wait", "decode_tps"))
        self.hours = [row for (row,) in data.sums_between(conn, window.cuts, _FIELDS)]
        self.total = data.add_sums(self.hours, _FIELDS)
        self.slices = data.bucket_slices(self.columns["end_s"], window)
        self.refusals = data.refusals(conn, window)
        self.users = conn.execute(
            f"SELECT COUNT(DISTINCT l.user_id) FROM usage_log l WHERE {where}", params
        ).fetchone()[0]
        self.users_by_hour = {r["b"]: r["n"] for r in data.rows(
            conn,
            f"SELECT {window.bucket_sql} AS b, COUNT(DISTINCT l.user_id) AS n "
            f"FROM usage_log l WHERE {where} GROUP BY 1",
            params,
        )}

    def percentile(self, column: str, p: int, part: slice = slice(None)) -> float | None:
        return stats.percentile(stats.measured(self.columns[column][part]), p)

    @staticmethod
    def availability(sums: Mapping, refusals: Sequence[dict]) -> float | None:
        return data.availability(
            sums["ok"], sums["server_error"], data.refused(refusals, data.UNAVAILABLE_REASONS)
        )


def _kpis(day: _Day, usage_before: _Day | None, refusals_before: _Day | None) -> dict:
    hours = range(len(day.window.buckets))
    refusals_at = [[r for r in day.refusals if r["bucket"] == i] for i in hours]

    def kpi(whole: Callable[[_Day], Any], spark: Callable[[int], Any], before: _Day | None) -> dict:
        return {
            "value": whole(day),
            "previous": whole(before) if before is not None else None,
            "spark": [spark(i) for i in hours],
        }

    def total(field: str) -> dict:
        return kpi(lambda d: d.total[field], lambda i: day.hours[i][field], usage_before)

    def latency(column: str, p: int) -> dict:
        return kpi(
            lambda d: d.percentile(column, p),
            lambda i: day.percentile(column, p, day.slices[i]), usage_before,
        )

    return {
        "requests": total("requests"),
        "tokens": total("tokens"),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "active_users": kpi(lambda d: d.users, lambda i: day.users_by_hour.get(i, 0), usage_before),
        "availability": kpi(
            lambda d: d.availability(d.total, d.refusals),
            lambda i: day.availability(day.hours[i], refusals_at[i]), refusals_before,
        ),
        "refused": kpi(
            lambda d: data.refused(d.refusals), lambda i: data.refused(refusals_at[i]), refusals_before,
        ),
        "ttft_p50_ms": latency("ttft", 50),
        "ttft_p95_ms": latency("ttft", 95),
        "decode_tps_p50": latency("decode_tps", 50),
        "wait_p95_ms": latency("wait", 95),
        "cache_hit_ratio": kpi(
            lambda d: stats.ratio(d.total["cache_hit"], d.total["cache_base"]),
            lambda i: stats.ratio(day.hours[i]["cache_hit"], day.hours[i]["cache_base"]), usage_before,
        ),
    }


# ── Points d'attention : service ──────────────────────────────────────────────

_REASON_LABELS = {
    "queue_full": "file pleine", "queue_timeout": "attente trop longue dans la file",
    "model_reserved": "modèle réservé", "no_capacity": "mémoire insuffisante",
    "load_failed": "échec de chargement",
}


def _incidents(conn: sqlite3.Connection, fleet: Fleet, since: int) -> list[dict]:
    """Crashs et échecs de chargement non acquittés, réunis en un seul point."""
    found = [r for r in data.rows(
        conn,
        """
        SELECT model_id, kind, COUNT(*) AS n, MAX(CAST(strftime('%s', created_at) AS INTEGER)) AS last
        FROM model_events
        WHERE acknowledged_at IS NULL AND kind IN (?, ?) GROUP BY 1, 2 ORDER BY 1, 2
        """,
        (model_events.CRASHED, model_events.LOAD_FAILED),
    ) if r["model_id"] in fleet]           # acquitter exige que le modèle existe encore
    if not found:
        return []
    labels = {
        model_events.CRASHED: ("arrêt inattendu", "arrêts inattendus"),
        model_events.LOAD_FAILED: ("échec de chargement", "échecs de chargement"),
    }
    models = {r["model_id"] for r in found}
    total = sum(r["n"] for r in found)
    return [_item(
        "incidents_unacknowledged",
        "critical" if any(r["last"] is not None and r["last"] >= since for r in found) else "warning",
        _plural(total, "incident non acquitté", "incidents non acquittés"),
        " ; ".join(f"{r['model_id']} : {_plural(r['n'], *labels[r['kind']])}" for r in found[:MAX_PER_RULE]),
        f"#/models/{quote(models.pop(), safe='')}" if len(models) == 1 else "#/reliability",
    )]


def _service(conn: sqlite3.Connection, day: _Day, before: _Day | None) -> list[dict]:
    out = []
    unavailable = data.refused(day.refusals, data.UNAVAILABLE_REASONS)
    lost = day.total["server_error"] + unavailable
    value = day.availability(day.total, day.refusals)
    if (
        value is not None and value < AVAILABILITY_WARNING and lost >= MIN_UNAVAILABLE
        and day.total["ok"] + lost >= MIN_ATTEMPTS
    ):
        out.append(_item(
            "availability_degraded", "critical" if value < AVAILABILITY_CRITICAL else "warning",
            f"Disponibilité à {_pct(value, 2)} sur 24 h",
            f"{_plural(day.total['server_error'], 'erreur serveur', 'erreurs serveur')} et "
            f"{_plural(unavailable, 'refus', 'refus')} faute de service.",
            "#/reliability",
        ))

    refused = data.refused(day.refusals, data.CAPACITY_REASONS)
    if refused >= MIN_CAPACITY_REFUSALS:
        reasons = {
            reason: data.refused(day.refusals, (reason,)) for reason in data.CAPACITY_REASONS
        }
        main = sorted((r for r in reasons if reasons[r]), key=lambda r: -reasons[r])
        out.append(_item(
            "capacity_refusals", "warning",
            f"{refused} requêtes refusées faute de capacité sur 24 h",
            ", ".join(f"{_REASON_LABELS[r]} : {reasons[r]}" for r in main) + ".",
            "#/capacity",
        ))

    waits = stats.measured(day.columns["wait"])
    p95 = stats.percentile(waits, 95)
    if p95 is not None and len(waits) >= MIN_MEASURED:
        old = stats.measured(before.columns["wait"]) if before is not None else []
        old_p95 = stats.percentile(old, 95) if len(old) >= MIN_MEASURED else None
        jumped = old_p95 is not None and p95 >= WAIT_P95_JUMP_MS and p95 >= WAIT_JUMP_FACTOR * old_p95
        if p95 >= WAIT_P95_HIGH_MS or jumped:
            detail = "Une requête sur vingt attend au moins ce temps avant d'être traitée"
            if old_p95 is not None:
                detail += f" (24 h précédentes : {_seconds(old_p95)})"
            out.append(_item(
                "wait_high", "warning", f"Attente p95 de {_seconds(p95)}", detail + ".", "#/capacity",
            ))

    finish = {
        row["model"]: row
        for row in data.sums_for(conn, day.window, data.FINISH, by_model=True)
    }
    total = data.add_sums(finish.values(), data.FINISH)
    share = stats.ratio(total["truncated"], total["finished"])
    if total["finished"] >= MIN_MEASURED and total["truncated"] >= MIN_TRUNCATED and share >= TRUNCATED_RATIO:
        worst = max(finish, key=lambda m: finish[m]["truncated"])
        out.append(_item(
            "truncated_answers", "warning",
            f"{_pct(share)} des réponses coupées par la limite de tokens",
            f"{total['truncated']} réponses sur {total['finished']}, surtout sur {worst}. "
            "max_tokens trop bas côté client, ou contexte trop court.",
            "#/reliability",
        ))
    return out


# ── Points d'attention : comptes ──────────────────────────────────────────────

def _capped(items: list[dict], code: str, noun: str, href: str) -> list[dict]:
    if len(items) <= MAX_PER_RULE:
        return items
    overflow = items[MAX_PER_RULE:]
    severity = min((item["severity"] for item in overflow), key=_SEVERITY.__getitem__)
    return [
        *items[:MAX_PER_RULE],
        _item(code, severity, f"Et {len(overflow)} {noun}", "Voir la liste complète.", href),
    ]


def _accounts(conn: sqlite3.Connection, now: float) -> list[dict]:
    high = [q for q in insights_posture.quotas(conn, now) if q["ratio"] >= QUOTA_RATIO]
    quota_items = [
        _item(
            "quota_high", "warning" if q["ratio"] >= 1 else "info",
            f"{q['username']} : quota épuisé" if q["ratio"] >= 1
            else f"{q['username']} : {_pct(q['ratio'])} du quota utilisé",
            "Ses requêtes sont refusées jusqu'à ce que la fenêtre de 30 jours glisse."
            if q["ratio"] >= 1 else "Consommation sur 30 jours glissants.",
            _user_href(q["username"]),
        )
        for q in high
    ]
    key_items = []
    for key in insights_posture.keys(conn, now)["attention"]:
        if key["reason"] != "expires_soon":
            continue
        days = max(0, int((insights_posture.epoch(key["expires_at"]) - now) // 86_400))
        key_items.append(_item(
            "key_expiring", "warning" if days < KEY_URGENT_DAYS else "info",
            f"{key['username']} : clé {key['key_prefix']} expire "
            + ("dans moins d'un jour" if days == 0 else f"dans {_plural(days, 'jour', 'jours')}"),
            "Émettre une nouvelle clé avant cette date évite une coupure.",
            _user_href(key["username"]),
        ))
    return (
        _capped(quota_items, "quota_high", "autres comptes au-delà de 80 % de leur quota", "#/users")
        + _capped(key_items, "key_expiring", "autres clés qui expirent sous 30 jours", "#/users?voir=cles")
    )


# ── Points d'attention : matériel ─────────────────────────────────────────────

def _on_node(node: object) -> str:
    return "" if node in (None, "", "local") else f" ({node})"


_DISK_ROLES = {"database": "base", "logs": "journaux"}


def _low_disks(host: Mapping) -> list[dict]:
    """
    Disques presque pleins. Modèles, base et journaux partagent souvent le même :
    même taille et même espace libre (à 1 % près) ne font qu'une alerte.
    """
    volumes: list[tuple[int, int, list[str]]] = []
    for disk in host.get("disks") or []:
        total, free = disk.get("total_bytes"), disk.get("free_bytes")
        if not total or free is None or free / total >= DISK_WARNING:
            continue
        label = _DISK_ROLES.get(disk.get("role"), "modèles")
        same = next((v for v in volumes if v[0] == total and abs(v[1] - free) < total / 100), None)
        if same is None:
            volumes.append((total, free, [label]))
        elif label not in same[2]:
            same[2].append(label)
    return [
        _item(
            "disk_low", "critical" if free / total < DISK_CRITICAL else "warning",
            f"Disque presque plein{_on_node(host.get('node'))} : {_pct(free / total)} libre",
            f"Il reste {free / 1e9:.0f} Go pour : {', '.join(labels)}.", "#/live",
        )
        for total, free, labels in volumes
    ]


def _hardware(snapshot: Mapping | None, telemetry_expected: bool) -> list[dict]:
    """`snapshot` : dernier `LiveSnapshot` ; chaque champ peut manquer isolément."""
    if snapshot is None or snapshot.get("stale"):
        # Désactivée volontairement : rien à signaler.
        if not telemetry_expected or (snapshot is not None and snapshot.get("enabled") is False):
            return []
        return [_item(
            "telemetry_stale", "warning", "Télémétrie interrompue",
            "Aucun relevé récent : l'état des GPU et de la machine n'est plus connu.", "#/live",
        )]
    out = []
    for gpu in snapshot.get("gpus") or []:
        if gpu.get("visible") is False:
            continue
        name = f"{gpu.get('name') or 'GPU'}{_on_node(gpu.get('node'))}"
        reasons = [GPU_THROTTLE_LABELS[r] for r in gpu.get("throttle_reasons") or [] if r in GPU_THROTTLE_LABELS]
        heat, limit = gpu.get("temperature_c"), gpu.get("temperature_limit_c")
        reading = f"{heat:.0f} °C" if heat is not None else ""
        if reasons:
            out.append(_item(
                "gpu_throttled", "critical", f"{name} : fréquence bridée",
                f"Cause : {', '.join(reasons)}." + (f" Température : {reading}." if reading else ""),
                "#/live",
            ))
        elif heat is not None and heat > GPU_HOT_C:
            out.append(_item(
                "gpu_hot", "critical" if limit and heat >= limit else "warning", f"{name} à {reading}",
                f"Limite du constructeur : {limit:.0f} °C." if limit
                else "Vérifier la ventilation avant que la fréquence ne soit bridée.",
                "#/live",
            ))
    for host in snapshot.get("hosts") or []:
        out += _low_disks(host)
    return out


# ── Réponse ───────────────────────────────────────────────────────────────────

def overview(fleet: Fleet, snapshot: Mapping | None, telemetry_expected: bool, now: float) -> dict:
    window = Window.last("24h", now, _SPARK_STEP_S)
    before = window.previous()
    with data.reader() as conn:
        day = _Day(conn, window)
        previous = _Day(conn, before) if data.usage_covers(conn, before.start, now) else None
        refusals_known = previous is not None and data.refusals_cover(conn, before.start, now)
        attention = [
            *_incidents(conn, fleet, window.start),
            *_service(conn, day, previous),
            *_hardware(snapshot, telemetry_expected),
            *_accounts(conn, now),
        ]
    # Tri stable : à gravité égale, le service passe avant le matériel et les comptes.
    attention.sort(key=lambda item: _SEVERITY[item["severity"]])
    return {
        "from": window.start * 1000, "to": window.end * 1000,
        "kpis": _kpis(day, previous, previous if refusals_known else None),
        "attention": attention,
    }
