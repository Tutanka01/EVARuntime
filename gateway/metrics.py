"""
Endpoints de métriques pour le dashboard admin.

Toutes les routes sont sous /admin/metrics/ et nécessitent le secret admin.
Elles ne sont accessibles que depuis le réseau campus (filtrage IP nginx).

Endpoints :
  GET /admin/metrics/overview      — KPIs temps réel
  GET /admin/metrics/timeseries    — série temporelle (requêtes / tokens)
  GET /admin/metrics/users         — stats par utilisateur avec quota
  GET /admin/metrics/status-codes  — distribution des codes HTTP
  GET /admin/metrics/llama         — métriques Prometheus llama-server → JSON
  GET /admin/metrics/prometheus    — exposition texte format Prometheus
"""
from __future__ import annotations

import asyncio
import logging
import math
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse

import database as db
import live_stats
import llama_metrics
import model_events
from auth import require_admin
from insights_stats import percentile
from model_manager import model_manager
from server_manager import ModelState
from telemetry import snapshots as telemetry_snapshots
from telemetry_collector import collector as telemetry_collector

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin/metrics", tags=["metrics"])

# ── Helpers ───────────────────────────────────────────────────────────────────

def _percentile(values: list[int], p: float) -> float | None:
    """Percentile d'une liste triée. p ∈ [0, 1]."""
    if not values:
        return None
    return float(values[max(0, int(p * len(values)) - 1)])


_parse_prometheus = llama_metrics.parse_prometheus


# ── Génération format d'exposition Prometheus (à la main, sans dépendance) ─────

def _esc_label(value: str) -> str:
    """
    Échappe une valeur de label selon le format d'exposition Prometheus :
    backslash, guillemet double et retour à la ligne. Cf.
    https://prometheus.io/docs/instrumenting/exposition_formats/
    """
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
    )


def _fmt_value(value: float | int) -> str:
    """Formate une valeur numérique Prometheus (entiers sans .0, NaN toléré)."""
    if isinstance(value, bool):  # bool est un int en Python — normaliser
        return "1" if value else "0"
    f = float(value)
    if f.is_integer():
        return str(int(f))
    return repr(f)


def _is_finite_number(value: object) -> bool:
    """Vrai pour un int/float fini (bool exclu) ; faux pour str, dict, inf, nan."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


_bad_llama_samples_seen: set[tuple[str, str]] = set()


def _warn_bad_llama_sample(model_id: str, key: str) -> None:
    """Journalise une fois par (modèle, métrique) — pas de spam à chaque scrape."""
    pair = (str(model_id), key)
    if pair in _bad_llama_samples_seen or len(_bad_llama_samples_seen) >= 256:
        return
    _bad_llama_samples_seen.add(pair)
    log.warning(
        "Métrique llama '%s' non numérique/non finie ignorée pour le modèle '%s'.",
        key, model_id,
    )


class _PromWriter:
    """
    Accumulateur de lignes d'exposition Prometheus.

    Émet `# HELP` / `# TYPE` une seule fois par métrique, puis les échantillons.
    Robuste : `sample()` ignore silencieusement les valeurs None (source
    indisponible) plutôt que d'émettre une ligne invalide.
    """

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._declared: set[str] = set()

    def declare(self, name: str, mtype: str, help_text: str) -> None:
        if name in self._declared:
            return
        self._declared.add(name)
        self._lines.append(f"# HELP {name} {help_text}")
        self._lines.append(f"# TYPE {name} {mtype}")

    def sample(
        self,
        name: str,
        value: float | int | None,
        labels: dict[str, str] | None = None,
    ) -> None:
        if value is None:
            return
        if labels:
            rendered = ",".join(
                f'{k}="{_esc_label(v)}"' for k, v in labels.items()
            )
            self._lines.append(f"{name}{{{rendered}}} {_fmt_value(value)}")
        else:
            self._lines.append(f"{name} {_fmt_value(value)}")

    def render(self) -> str:
        # Une ligne vide finale est recommandée par le format d'exposition.
        return "\n".join(self._lines) + "\n"


def _write_runtime_histograms(writer: _PromWriter) -> None:
    """Expose les histogrammes en mémoire au format Prometheus canonique."""
    for snapshot in telemetry_snapshots():
        writer.declare(snapshot.name, "histogram", snapshot.help_text)
        for series in snapshot.series:
            labels = {
                "model": series.model,
                "node": series.node,
                "outcome": series.outcome,
            }
            cumulative = 0
            for boundary, bucket_count in zip(
                snapshot.boundaries, series.buckets, strict=True
            ):
                cumulative += bucket_count
                writer.sample(
                    f"{snapshot.name}_bucket",
                    cumulative,
                    {**labels, "le": _fmt_value(boundary)},
                )
            writer.sample(
                f"{snapshot.name}_bucket",
                series.count,
                {**labels, "le": "+Inf"},
            )
            writer.sample(f"{snapshot.name}_sum", series.total, labels)
            writer.sample(f"{snapshot.name}_count", series.count, labels)


async def _usage_by_model() -> list[dict]:
    """
    Agrégat requêtes + tokens par (modèle, statut) sur les dernières 24h.
    Requête scopée ici (lecture seule) pour peupler eva_requests_total /
    eva_tokens_total sans modifier database.py. Robuste : renvoie [] si la
    table est vide ou en cas d'erreur d'accès (jamais d'exception propagée).
    """
    try:
        async with db.get_db() as conn:
            rows = await (await conn.execute(
                """
                SELECT
                    model,
                    COALESCE(CAST(status_code AS TEXT), 'unknown') AS status,
                    COUNT(*)                            AS requests,
                    COALESCE(SUM(prompt_tokens), 0)     AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens
                FROM usage_log
                WHERE timestamp >= datetime('now', '-24 hours')
                GROUP BY model, status
                """
            )).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        log.exception("Agrégation usage par modèle (prometheus) indisponible")
        return []


def _period_to_hours(period: str) -> int:
    mapping = {"24h": 24, "7d": 168, "30d": 720}
    return mapping.get(period, 24)


def _period_to_days(period: str) -> int:
    mapping = {"7d": 7, "30d": 30, "90d": 90}
    return mapping.get(period, 30)


# ── Endpoints ─────────────────────────────────────────────────────────────────

# Au-delà, les percentiles portent sur les requêtes les plus récentes.
_OVERVIEW_LATENCY_LIMIT = 100_000
# Au-delà, le tri quitte la boucle asyncio pour ne pas ralentir le trafic.
_SORT_OFFLOAD_THRESHOLD = 4_096


def _compute_overview_percentiles(
    samples: list[int],
) -> tuple[float | None, float | None, float | None]:
    samples.sort()
    return (
        percentile(samples, 50),
        percentile(samples, 95),
        percentile(samples, 99),
    )


def _compute_prometheus_percentiles(
    samples: list[int],
) -> tuple[tuple[str, float | None], ...]:
    samples.sort()
    return tuple(
        (q, _percentile(samples, p))
        for q, p in (("0.5", 0.50), ("0.95", 0.95), ("0.99", 0.99))
    )


@router.get("/overview")
async def metrics_overview(
    _: None = Depends(require_admin),
) -> dict:
    """
    KPIs principaux : requêtes aujourd'hui, tokens, latence, erreurs,
    utilisateurs actifs, statut du modèle.
    """
    overview = await db.get_overview_stats()

    # Même fenêtre et mêmes requêtes que `avg_latency_24h_ms` : réussies, sur 24 h.
    latency_samples = await db.get_latency_samples(period_hours=24, limit=_OVERVIEW_LATENCY_LIMIT)
    if len(latency_samples) >= _SORT_OFFLOAD_THRESHOLD:
        p50, p95, p99 = await asyncio.to_thread(
            _compute_overview_percentiles, latency_samples
        )
    else:
        p50, p95, p99 = _compute_overview_percentiles(latency_samples)

    return {
        **overview,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "latency_p99_ms": p99,
        "models": model_manager.status(),
    }


@router.get("/timeseries")
async def metrics_timeseries(
    period: Literal["24h", "7d", "30d"] = Query("24h"),
    _: None = Depends(require_admin),
) -> list[dict]:
    """
    Série temporelle des requêtes et tokens.
    - period=24h  → buckets horaires sur 24h
    - period=7d   → buckets journaliers sur 7 jours
    - period=30d  → buckets journaliers sur 30 jours
    """
    lookback_hours = _period_to_hours(period)
    bucket = "hour" if period == "24h" else "day"
    return await db.get_timeseries(bucket=bucket, lookback_hours=lookback_hours)


@router.get("/users")
async def metrics_users(
    period: Literal["7d", "30d", "90d"] = Query("30d"),
    _: None = Depends(require_admin),
) -> list[dict]:
    """Statistiques par utilisateur avec consommation quota."""
    period_days = _period_to_days(period)
    rows = await db.get_user_period_stats(period_days=period_days)

    # Calculer le % quota utilisé si une limite est définie.
    # On utilise tokens_30d (toujours sur 30 jours glissants) pour que la
    # comparaison avec monthly_token_limit reste correcte quelle que soit
    # la période d'affichage sélectionnée dans le dashboard.
    result = []
    for row in rows:
        entry = dict(row)
        limit = entry.get("monthly_token_limit", 0)
        if limit and limit > 0:
            entry["quota_used_pct"] = round(
                min(entry["tokens_30d"] / limit * 100, 100), 1
            )
        else:
            entry["quota_used_pct"] = None  # Illimité
        result.append(entry)

    return result


@router.get("/status-codes")
async def metrics_status_codes(
    period: Literal["24h", "7d", "30d"] = Query("24h"),
    _: None = Depends(require_admin),
) -> list[dict]:
    """Distribution des codes de statut HTTP sur la période."""
    hours = _period_to_hours(period)
    return await db.get_status_code_stats(period_hours=hours)


_shape_llama_metrics = llama_metrics.shape

# Jauges par modèle : (nom exposé, clé de `llama_metrics.shape`, aide).
# `kv_cache_usage_ratio` reste déclarée pour les tableaux de bord existants,
# mais le llama-server épinglé ne la publie plus : sans échantillon, elle est
# vide. Les trois suivantes la remplacent pour dimensionner slots et contexte.
_LLAMA_GAUGES: tuple[tuple[str, str, str], ...] = (
    ("eva_llama_kv_cache_usage_ratio", "kv_cache_usage_ratio",
     "Occupation du cache KV llama-server (0–1) ; vide avec le runtime épinglé."),
    ("eva_llama_tokens_per_second", "tokens_per_second",
     "Vitesse de génération vue par UNE requête (tokens/s), pas le débit total."),
    ("eva_llama_decode_tokens_per_second", "decode_tokens_per_second",
     "Débit de génération TOTAL du modèle, toutes requêtes confondues (tokens/s)."),
    ("eva_llama_prefill_tokens_per_second", "prefill_tokens_per_second",
     "Débit total d'évaluation des prompts, hors cache (tokens/s)."),
    ("eva_llama_slots_busy", "slots_busy",
     "Slots llama-server occupés par une requête."),
    ("eva_llama_slots_total", "slots_total",
     "Slots llama-server du modèle."),
    ("eva_llama_requests_processing", "requests_processing",
     "Requêtes en cours d'inférence sur llama-server."),
    ("eva_llama_requests_deferred", "requests_deferred",
     "Requêtes en attente de slot sur llama-server."),
    ("eva_llama_busy_slots_per_decode", "busy_slots_per_decode",
     "Slots occupés en moyenne par passe de décodage (concurrence réellement servie)."),
    ("eva_llama_prompt_cache_hit_ratio", "prompt_cache_hit_ratio",
     "Part des tokens de prompt servis par le cache de prompt (0–1)."),
    ("eva_llama_speculative_acceptance_ratio", "speculative_acceptance_ratio",
     "Part des tokens draftés acceptés par la cible (0–1)."),
)


async def _collect_llama_metrics_local() -> dict[str, dict]:
    """
    Collecte les métriques llama-server des modèles READY en mode local.
    Retourne {model_id: {clé: valeur|None}}. Vide en mode cluster (pas de
    _managers) ou si aucun modèle chargé. Jamais d'exception propagée.
    """
    result: dict[str, dict] = {}

    # Uniquement en mode local : en mode cluster, le manager n'a pas de pool
    # de sous-processus local (_managers).
    managers = getattr(model_manager, "_managers", None)
    if not managers:
        return {}

    ready_managers = [
        (mid, mgr)
        for mid, mgr in managers.items()
        if mgr.state == ModelState.READY
    ]
    if not ready_managers:
        return {}

    # trust_env=False : même raison que le client d'inférence (proxy.py). Cette
    # sonde porte `auth_headers()` — la clé interne — vers des URL loopback ;
    # un HTTP_PROXY d'environnement recevrait la clé et le texte des métriques.
    async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
        for model_id, mgr in ready_managers:
            try:
                resp = await client.get(
                    mgr.llama_url("/metrics"),
                    headers=mgr.auth_headers(),
                )
                if resp.status_code != 200:
                    continue
                result[model_id] = _shape_llama_metrics(_parse_prometheus(resp.text))
            except (httpx.ConnectError, httpx.TimeoutException, httpx.RequestError):
                pass
            except Exception:
                log.exception("Erreur métriques llama pour '%s'", model_id)

    return result


async def _collect_llama_metrics() -> dict[str, dict]:
    """
    Métriques llama-server, local OU cluster.

    Le dernier relevé du collecteur de télémétrie fait foi tant qu'il est
    frais : lire `/metrics` remet des jauges à zéro, deux lecteurs se les
    voleraient. Sinon (collecteur inactif ou en retard), sondage direct :

    - Local : interroge directement les sous-processus READY.
    - Cluster : délègue au ClusterManager (agrégation par nœud) si celui-ci
      expose `collect_llama_metrics()`. Sinon renvoie {} proprement.

    En cluster, les entrées sont taguées par node_id (via le champ "node" du
    dict retourné par le manager) pour éviter les collisions de model_id entre
    nœuds.
    """
    collected = telemetry_collector.llama_metrics()
    if collected is not None:
        return collected
    collector = getattr(model_manager, "collect_llama_metrics", None)
    if collector is not None:
        try:
            return await collector()
        except Exception:
            log.exception("Collecte métriques llama cluster indisponible")
            return {}
    return await _collect_llama_metrics_local()


@router.get("/llama")
async def metrics_llama(
    _: None = Depends(require_admin),
) -> dict:
    """
    Métriques temps réel de llama-server (format Prometheus → JSON).
    Interroge tous les modèles actuellement chargés (état READY).
    Retourne {} si aucun modèle n'est chargé ou en cas d'erreur.

    En mode cluster, l'agrégation est déléguée au ClusterManager et les entrées
    portent un champ "node" (node_id) — {} si l'agrégation n'est pas disponible.

    Clés par modèle : voir `llama_metrics.shape` (noms du runtime épinglé).
    `kv_cache_usage_ratio` n'est plus publié par llama-server : il vaut
    None ; `busy_slots_per_decode`, `n_tokens_max` et `requests_deferred` le
    remplacent pour dimensionner slots et contexte.

    `decode_tokens_per_second` est le débit TOTAL du modèle ; `tokens_per_second`
    reste la vitesse vue par une requête. Le premier, comme
    `prefill_tokens_per_second` et `slots_total`, vaut None sans collecteur.
    """
    return await _collect_llama_metrics()


# ── Exposition Prometheus texte ────────────────────────────────────────────────

_EVENT_COUNTERS: tuple[tuple[str, str, str], ...] = (
    ("eva_model_load_failures_total", model_events.LOAD_FAILED,
     "Chargements de llama-server en échec, par modèle (depuis le démarrage)."),
    ("eva_model_crashes_total", model_events.CRASHED,
     "Arrêts inattendus de llama-server en service, par modèle (depuis le démarrage)."),
    ("eva_model_evictions_total", model_events.EVICTED,
     "Évictions LRU pour faire place à un autre modèle (depuis le démarrage)."),
)

# (nom exposé, clé du relevé, facteur, aide)
_GPU_GAUGES: tuple[tuple[str, str, float, str], ...] = (
    ("eva_gpu_utilization_ratio", "utilization_pct", 0.01,
     "Part du temps où le GPU exécute au moins un calcul (0–1)."),
    ("eva_gpu_temperature_celsius", "temperature_c", 1, "Température du GPU (°C)."),
    ("eva_gpu_power_watts", "power_w", 1, "Puissance consommée par le GPU (W)."),
)
_HOST_GAUGES: tuple[tuple[str, str, float, str], ...] = (
    ("eva_host_cpu_ratio", "cpu_pct", 0.01, "Part de CPU occupée sur l'hôte (0–1)."),
    ("eva_host_load1", "load_1m", 1, "Charge moyenne de l'hôte sur 1 minute."),
    ("eva_host_memory_total_bytes", "memory_total_bytes", 1, "Mémoire de l'hôte (octets)."),
    ("eva_host_memory_available_bytes", "memory_available_bytes", 1,
     "Mémoire de l'hôte disponible sans pagination (octets)."),
)
_GATEWAY_GAUGES: tuple[tuple[str, str, float, str], ...] = (
    ("eva_requests_in_flight", "in_flight", 1, "Requêtes d'inférence en vol."),
    ("eva_requests_streaming", "streaming", 1, "Streams SSE en cours."),
    ("eva_capacity_queue_waiters", "queue_waiters", 1,
     "Requêtes en attente dans la file de capacité."),
    ("eva_event_loop_lag_seconds", "event_loop_lag_ms", 0.001,
     "Pire retard de la boucle asyncio depuis le relevé précédent (secondes)."),
)


def _write_gauges(
    writer: _PromWriter,
    gauges: tuple[tuple[str, str, float, str], ...],
    entries: list[tuple[dict, dict[str, str]]],
) -> None:
    for name, key, factor, help_text in gauges:
        writer.declare(name, "gauge", help_text)
        for entry, labels in entries:
            value = entry.get(key)
            if _is_finite_number(value):
                writer.sample(name, round(value * factor, 6), labels)


def _write_telemetry(writer: _PromWriter) -> None:
    """Relevé du collecteur ; rien de périmé n'est exposé comme actuel."""
    snapshot = telemetry_collector.latest()
    if snapshot is not None and not snapshot["stale"]:
        _write_gauges(writer, _GPU_GAUGES, [
            (gpu, {"node": gpu["node"], "gpu_uuid": gpu["uuid"]})
            for gpu in snapshot["gpus"] if gpu["visible"]
        ])
        _write_gauges(writer, _HOST_GAUGES, [
            (host, {"node": host["node"]}) for host in snapshot["hosts"]
        ])
        _write_gauges(writer, _GATEWAY_GAUGES, [(snapshot["gateway"], {})])

    writer.declare(
        "eva_refusals_total", "counter",
        "Requêtes refusées avant le modèle, par raison (depuis le démarrage).",
    )
    for reason, count in live_stats.refusal_totals().items():
        writer.sample("eva_refusals_total", count, {"reason": reason})


@router.get("/prometheus", response_class=PlainTextResponse)
async def metrics_prometheus(
    _: None = Depends(require_admin),
) -> PlainTextResponse:
    """
    Exposition au format texte Prometheus (version 0.0.4), généré à la main.

    Additif : ne remplace PAS les endpoints JSON existants. Robuste par
    construction — chaque source indisponible (aucun modèle, pas de nvidia-smi,
    mode cluster, DB vide) est silencieusement omise ou émise à 0, jamais 500.
    Ne divulgue AUCUN contenu de prompt (seulement des compteurs agrégés).
    """
    w = _PromWriter()

    # ── Requêtes & tokens par modèle (usage_log 24h) ──────────────────────────
    w.declare(
        "eva_requests_total", "counter",
        "Nombre de requêtes par modèle et code de statut (fenêtre 24h).",
    )
    w.declare(
        "eva_tokens_total", "counter",
        "Nombre de tokens par modèle et type (prompt|completion, fenêtre 24h).",
    )
    usage_rows = await _usage_by_model()
    for row in usage_rows:
        model = row.get("model") or "unknown"
        status = str(row.get("status") or "unknown")
        w.sample(
            "eva_requests_total",
            row.get("requests", 0),
            {"model": model, "status": status},
        )
    # Tokens agrégés par modèle (indépendants du statut) — regrouper d'abord.
    tokens_by_model: dict[str, dict[str, int]] = {}
    for row in usage_rows:
        model = row.get("model") or "unknown"
        acc = tokens_by_model.setdefault(model, {"prompt": 0, "completion": 0})
        acc["prompt"] += int(row.get("prompt_tokens", 0) or 0)
        acc["completion"] += int(row.get("completion_tokens", 0) or 0)
    for model, acc in tokens_by_model.items():
        w.sample("eva_tokens_total", acc["prompt"], {"model": model, "type": "prompt"})
        w.sample(
            "eva_tokens_total", acc["completion"],
            {"model": model, "type": "completion"},
        )

    # ── Latence (percentiles déjà calculés côté overview) ─────────────────────
    w.declare(
        "eva_request_latency_seconds", "gauge",
        "Percentiles de latence des requêtes (secondes, fenêtre 7j).",
    )
    try:
        samples = await db.get_latency_samples(period_hours=168)
        if len(samples) >= _SORT_OFFLOAD_THRESHOLD:
            quantiles = await asyncio.to_thread(_compute_prometheus_percentiles, samples)
        else:
            quantiles = _compute_prometheus_percentiles(samples)
        for q, ms in quantiles:
            if ms is not None:
                w.sample(
                    "eva_request_latency_seconds", ms / 1000.0, {"quantile": q}
                )
    except Exception:
        log.exception("Percentiles latence (prometheus) indisponibles")

    # ── VRAM & modèles chargés (status() — même format local/cluster) ─────────
    try:
        status = model_manager.status()
    except Exception:
        log.exception("status() indisponible pour l'exposition prometheus")
        status = {"vram_budget": {}, "models": []}

    budget = status.get("vram_budget") or {}
    w.declare("eva_vram_used_gb", "gauge", "VRAM utilisée estimée (GB).")
    w.declare("eva_vram_total_gb", "gauge", "VRAM totale du budget (GB).")
    w.declare("eva_vram_available_gb", "gauge", "VRAM disponible estimée (GB).")
    w.sample("eva_vram_used_gb", budget.get("used_gb"))
    w.sample("eva_vram_total_gb", budget.get("total_gb"))
    w.sample("eva_vram_available_gb", budget.get("available_gb"))

    # Mesures par UUID. En local elles viennent du budget ; en cluster elles
    # viennent du snapshot de chaque nœud. Les GPU hors périmètre CUDA restent
    # diagnosticables dans le JSON admin mais n'entrent jamais dans les séries.
    gpu_measurements: list[tuple[str, dict]] = []
    local_measurement = budget.get("gpu_measurement")
    if isinstance(local_measurement, dict):
        gpu_measurements.append(("local", local_measurement))
    cluster_status = getattr(model_manager, "cluster_status", None)
    if cluster_status is not None:
        try:
            for node in cluster_status():
                measurement = node.get("gpu_measurement")
                if isinstance(measurement, dict):
                    node_id = str(node.get("node_id") or "unknown")
                    if node.get("online") is False:
                        gpu_measurements.append((node_id, {"status": "unavailable"}))
                    else:
                        gpu_measurements.append((node_id, measurement))
        except Exception:
            log.exception("Inventaire GPU cluster indisponible")

    if gpu_measurements:
        w.declare(
            "eva_gpu_probe_success", "gauge",
            "Dernière sonde GPU exploitable (1) ou indisponible (0).",
        )
        w.declare(
            "eva_gpu_memory_used_bytes", "gauge",
            "VRAM utilisée mesurée par GPU visible (octets).",
        )
        w.declare(
            "eva_gpu_memory_total_bytes", "gauge",
            "VRAM totale mesurée par GPU visible (octets).",
        )
        w.declare(
            "eva_gpu_memory_available_bytes", "gauge",
            "VRAM disponible mesurée par GPU visible (octets).",
        )
        for node_id, measurement in gpu_measurements:
            measured = measurement.get("status") == "measured"
            w.sample(
                "eva_gpu_probe_success",
                1 if measured else 0,
                {"node": node_id},
            )
            if not measured:
                continue
            for device in measurement.get("devices", []):
                if (
                    not isinstance(device, dict)
                    or not device.get("uuid")
                    or not device.get("visible")
                ):
                    continue
                labels = {"node": node_id, "gpu_uuid": str(device["uuid"])}
                used = device.get("memory_used_bytes")
                total = device.get("memory_total_bytes")
                available = (
                    max(0, int(total) - int(used))
                    if isinstance(total, int) and isinstance(used, int)
                    else None
                )
                w.sample("eva_gpu_memory_used_bytes", used, labels)
                w.sample("eva_gpu_memory_total_bytes", total, labels)
                w.sample("eva_gpu_memory_available_bytes", available, labels)

    models = status.get("models") or []
    ready = sum(1 for m in models if m.get("state") == "ready")
    w.declare("eva_models_loaded", "gauge", "Nombre de modèles à l'état ready.")
    w.sample("eva_models_loaded", ready)

    # ── Événements de cycle de vie (model_events.py, depuis le démarrage) ─────
    # Une série par modèle du registre, à 0 tant que rien n'est arrivé : une
    # alerte `increase(...)` voit ainsi le premier incident. Cardinalité
    # bornée par le registre.
    for name, kind, help_text in _EVENT_COUNTERS:
        w.declare(name, "counter", help_text)
        for entry in models:
            model_id = entry.get("id")
            if model_id:
                w.sample(name, model_events.counter(kind, model_id), {"model": str(model_id)})

    # ── TTFT, chargement modèle et attente de capacité ────────────────────────
    _write_runtime_histograms(w)

    # ── GPU, hôte, trafic instantané et refus ─────────────────────────────────
    try:
        _write_telemetry(w)
    except Exception:
        log.exception("Télémétrie indisponible pour l'exposition prometheus")

    # ── Métriques llama.cpp par modèle (local ou cluster) ─────────────────────
    llama = await _collect_llama_metrics()
    if llama:
        for name, _key, help_text in _LLAMA_GAUGES:
            w.declare(name, "gauge", help_text)
        for model_id, m in llama.items():
            if not isinstance(m, dict):
                continue
            # Un doublon cluster est clé `model@node` : le label reste le modèle.
            labels = {"model": str(m.get("model") or model_id)}
            # Le collecteur cluster peut ajouter un node_id — le propager en label.
            node = m.get("node")
            if node:
                labels["node"] = str(node)
            for name, key, _help in _LLAMA_GAUGES:
                raw = m.get(key)
                if raw is None:
                    continue
                if not _is_finite_number(raw):
                    # Agent en décalage de version : on ignore l'échantillon.
                    _warn_bad_llama_sample(model_id, key)
                    continue
                w.sample(name, raw, labels)

    return PlainTextResponse(
        content=w.render(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
