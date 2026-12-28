"""
Analyses de la console (`/admin/insights/*`).

Jeux de données posés à la main ; les attendus sont calculés de tête et écrits
en commentaire, jamais recopiés d'une formule du code.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

import database as db
import insights
import insights_api
import insights_cache
import insights_data
import insights_overview
import insights_posture
import insights_requests
import insights_stats as stats
import main
import telemetry_store
import user_usage
from config import settings
from insights import ModelFacts
from telemetry_schemas import LiveDisk, LiveGateway, LiveGpu, LiveHost, LiveSnapshot, LiveTotals

NOW_DT = datetime(2026, 3, 11, 10, 0, 0, tzinfo=timezone.utc)      # mercredi
NOW = NOW_DT.timestamp()
FLEET = {
    "m1": ModelFacts("ready", True, 2, 8192, True),
    "m2": ModelFacts("unloaded", True, 4, 4096, False),
}


def _ms(stamp: str) -> int:
    return int(datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp() * 1000)


@pytest.fixture
async def base(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "insights.db")
    monkeypatch.setattr(settings, "usage_retention_days", 365)
    insights_cache.reset()
    await db.init_db()
    alice = await db.create_user(username="alice", monthly_token_limit=1000)
    bob = await db.create_user(username="bob")
    _, key = await db.create_api_key(alice["id"], name="k")
    yield {"alice": alice["id"], "bob": bob["id"], "key": key["id"], "prefix": key["key_prefix"]}
    insights_cache.reset()


def _write(sql: str, rows: list[tuple]) -> None:
    conn = sqlite3.connect(settings.db_path)
    try:
        conn.executemany(sql, rows)
        conn.commit()
    finally:
        conn.close()


def _log(user: int, stamp: str, *, model: str = "m1", status: int | None = 200, prompt: int = 0,
         completion: int = 0, duration: int | None = 0, **shape) -> None:
    values = {
        "user_id": user, "timestamp": stamp, "model": model, "prompt_tokens": prompt,
        "completion_tokens": completion, "total_tokens": prompt + completion,
        "duration_ms": duration, "status_code": status, **shape,
    }
    _write(f"INSERT INTO usage_log ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
           [tuple(values.values())])


def _refuse(stamp: str, reason: str, count: int, *, status: int = 429, model: str = "", user: int = 0) -> None:
    _write("INSERT INTO refusals (minute, reason, status, model, user_id, count) VALUES (?, ?, ?, ?, ?, ?)",
           [(stamp, reason, status, model, user, count)])


def _event(stamp: str, kind: str, *, model: str = "m1", ack: str | None = None, **payload) -> None:
    _write("INSERT INTO model_events (created_at, model_id, kind, source, data, acknowledged_at) "
           "VALUES (?, ?, ?, 'v1', ?, ?)", [(stamp + "+00:00", model, kind, json.dumps(payload), ack)])


def _reference(user: int) -> None:
    """Cinq requêtes de m1 le 11 mars entre 9 h et 10 h, une par situation."""
    # Attente 3 s de slot + 1 s d'admission, 100 tokens en 5 s = 20 t/s,
    # 800 tokens évalués en 2 s = 400 t/s.
    _log(user, "2026-03-11 09:00:00", prompt=1000, completion=100, duration=10_000, prompt_ms=2000,
         predicted_ms=5000, cached_tokens=200, ttft_ms=5000, admission_ms=1000, finish_reason="stop",
         endpoint="chat", stream=1, has_tools=1, has_images=0, draft_tokens=80, draft_accepted=60)
    # Prompt entièrement en cache : pas de vitesse de prompt. 120 tokens en 3 s = 40 t/s.
    _log(user, "2026-03-11 09:10:00", prompt=500, completion=120, duration=4000, prompt_ms=1000,
         predicted_ms=3000, cached_tokens=500, ttft_ms=1100, finish_reason="length",
         endpoint="chat", stream=0, has_tools=0, has_images=0)
    # Abandon, erreur du serveur : comptés, jamais dans une latence.
    _log(user, "2026-03-11 09:40:00", status=499, prompt=300, duration=60_000, ttft_ms=50_000)
    _log(user, "2026-03-11 09:41:00", status=502, prompt=0, duration=5)
    # Ligne ancienne : statut NULL = réussite, tout le reste non mesuré.
    _log(user, "2026-03-11 09:42:00", status=None, prompt=10, completion=10, duration=2000)


# ── Performance ───────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_performance_measures_successes_only(base):
    _reference(base["alice"])
    out = insights.performance("24h", None, NOW)

    s = out["summary"]
    assert (s["requests"], s["timed"], s["streamed"]) == (5, 2, 1)
    assert (s["ttft_ms"]["p50"], s["ttft_ms"]["p95"], s["ttft_ms"]["n"]) == (1100, 5000, 2)
    assert (s["duration_ms"]["p50"], s["duration_ms"]["p99"], s["duration_ms"]["n"]) == (4000, 10_000, 3)
    assert (s["wait_ms"]["p50"], s["wait_ms"]["p95"]) == (0, 4000)
    assert (s["decode_tps"]["p50"], s["decode_tps"]["p90"]) == (20, 40)
    assert (s["prefill_tps"]["p50"], s["prefill_tps"]["n"]) == (400, 1)
    assert s["cache_hit_ratio"] == 0.4667                  # 700 / 1500
    assert s["acceptance_ratio"] == 0.75
    # L'admission n'est connue que d'une requête sur deux : sa moyenne ne compte pas un zéro inventé.
    assert s["phases"] == {
        "admission_ms": 1000, "slot_wait_ms": 1500, "prompt_ms": 1500, "generation_ms": 4000,
    }

    assert (out["from"], out["to"]) == (_ms("2026-03-10 10:00:00"), _ms("2026-03-11 10:00:00"))
    assert len(out["series"]) == 48 and out["bucket_seconds"] == 1800
    first, second = out["series"][46], out["series"][47]
    assert (first["t"], first["requests"], first["ttft_p95"]) == (_ms("2026-03-11 09:00:00"), 2, 5000)
    # 3 requêtes, une seule réussie et non chronométrée.
    assert (second["requests"], second["duration_p50"], second["ttft_p50"], second["wait_p95"]) == (3, 2000, None, None)
    assert out["series"][0]["requests"] == 0 and out["series"][0]["phases"]["prompt_ms"] is None

    assert out["histograms"]["ttft_ms"][0] == {"from": 1000, "to": 1500, "count": 1}
    # 0 token évalué → première tranche ; 800 → [256, 1024[.
    assert [(b["from"], b["to"], b["requests"], b["ttft_p50"]) for b in out["ttft_by_prompt"]] == [
        (0, 256, 1, 1100), (256, 1024, 1, 5000),
    ]


@pytest.mark.anyio
async def test_window_bounds_are_inclusive_then_exclusive(base):
    a = base["alice"]
    _log(a, "2026-03-10 09:59:59", completion=1)          # hors période
    _log(a, "2026-03-10 10:00:00", completion=2)          # première seconde
    _log(a, "2026-03-11 09:59:59", completion=4)
    _log(a, "2026-03-11 10:00:00", completion=8)          # après la fin
    out = insights.traffic("24h", None, 0, NOW)
    assert (out["totals"]["requests"], out["totals"]["completion_tokens"]) == (2, 6)
    assert (out["series"][0]["requests"], out["series"][-1]["requests"]) == (1, 1)


@pytest.mark.anyio
async def test_traffic_of_one_model_leaves_the_comparison_whole(base):
    a, b = base["alice"], base["bob"]
    _log(a, "2026-03-11 09:00:00", prompt=100, completion=10, endpoint="chat", stream=1)
    _log(b, "2026-03-11 09:00:10", prompt=7, completion=3, model="m2", endpoint="embeddings", stream=0)
    _log(b, "2026-03-10 09:00:00", prompt=50, model="m2")
    _log(a, "2026-03-08 09:00:00")
    whole, one = (insights.traffic("24h", model, 0, NOW) for model in (None, "m2"))
    assert (whole["totals"]["requests"], one["totals"]["requests"]) == (2, 1)
    assert (one["totals"]["prompt_tokens"], one["totals"]["active_users"], one["totals"]["peak_rpm"]) == (7, 1, 1)
    assert (one["previous"]["requests"], one["previous"]["active_users"]) == (1, 1)
    assert [u["username"] for u in one["top_users"]] == ["bob"]
    assert [e["endpoint"] for e in one["endpoints"]] == ["embeddings"]
    assert sum(c["requests"] for c in one["heatmap"]) == sum(p["requests"] for p in one["series"]) == 1
    assert sum(b["count"] for b in one["prompt_sizes"]) == 1 and one["features"]["streamed"] == 0
    assert one["models"] == whole["models"] and [m["model"] for m in one["models"]] == ["m1", "m2"]


@pytest.mark.anyio
async def test_previous_period_is_null_when_history_does_not_cover_it(base, monkeypatch):
    a = base["alice"]
    _log(a, "2026-03-11 09:00:00", duration=100)
    _log(a, "2026-03-10 09:00:00", duration=700)
    # La plus ancienne ligne date du 10 à 9 h : le 9 mars n'a pas été observé en entier.
    assert insights.performance("24h", None, NOW)["previous"] is None
    assert insights.traffic("24h", None, 0, NOW)["previous"] is None

    _log(a, "2026-03-08 09:00:00", duration=1)
    assert insights.performance("24h", None, NOW)["previous"]["duration_ms"]["p50"] == 700
    assert insights.traffic("24h", None, 0, NOW)["previous"]["requests"] == 1

    monkeypatch.setattr(settings, "usage_retention_days", 1)   # purge possible depuis le 10 à 10 h
    assert insights.performance("24h", None, NOW)["previous"] is None


@pytest.mark.anyio
async def test_performance_markers_are_configuration_changes_of_the_period(base):
    _event("2026-03-11T08:00:00", "config_changed")
    _event("2026-03-11T08:01:00", "load_ok")
    _event("2026-03-11T08:02:00", "config_changed", model="m2")
    _event("2026-03-01T08:00:00", "config_changed")
    markers = insights.performance("24h", "m1", NOW)["markers"]
    assert markers == [{"t": _ms("2026-03-11 08:00:00"), "kind": "config_changed", "model_id": "m1"}]


# ── Cohérence entre routes ────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_the_same_indicator_has_the_same_value_everywhere(base):
    _reference(base["alice"])
    perf = insights.performance("24h", None, NOW)["summary"]
    row = next(m for m in insights.models_comparison("24h", FLEET, NOW)["models"] if m["model"] == "m1")
    kpis = insights_overview.overview(FLEET, None, False, NOW)["kpis"]
    capacity = insights.capacity("24h", None, 0, FLEET, NOW)
    reliability = insights.reliability("24h", None, FLEET, NOW)
    traffic = insights.traffic("24h", None, 0, NOW)
    user = await user_usage.get_user_usage(
        base["alice"], NOW_DT.date() - timedelta(days=1), NOW_DT.date(), now=NOW_DT
    )
    mine = user["insights"]

    assert perf["ttft_ms"]["p50"] == row["ttft_p50"] == kpis["ttft_p50_ms"]["value"] == user["ttft_ms"]["p50"] \
        == mine["fleet"]["ttft_p50"] == 1100
    assert perf["ttft_ms"]["p95"] == row["ttft_p95"] == kpis["ttft_p95_ms"]["value"] == 5000
    assert perf["decode_tps"]["p50"] == row["decode_tps_p50"] == kpis["decode_tps_p50"]["value"] \
        == mine["decode_tps"]["p50"] == mine["fleet"]["decode_tps_p50"] == 20
    assert perf["wait_ms"]["p95"] == row["wait_p95"] == kpis["wait_p95_ms"]["value"] \
        == capacity["per_model"][0]["wait_p95"] == mine["wait_ms"]["p95"] == mine["fleet"]["wait_p95"] == 4000
    assert perf["cache_hit_ratio"] == row["cache_hit_ratio"] == kpis["cache_hit_ratio"]["value"] \
        == mine["fleet"]["cache_hit_ratio"] == round(user["totals"]["cache_hit_ratio"], 4) == 0.4667
    assert perf["prefill_tps"]["p50"] == row["prefill_tps_p50"] == mine["prefill_tps_p50"] == 400
    assert perf["phases"] == mine["phases"]
    assert perf["requests"] == row["requests"] == kpis["requests"]["value"] == traffic["totals"]["requests"] \
        == user["totals"]["request_count"] == sum(v for k, v in reliability["totals"].items()) == 5
    assert row["error_ratio"] == 0.2 and user["totals"]["error_count"] == 1      # le 499 n'est pas une erreur
    assert kpis["availability"]["value"] == reliability["availability"] == 0.75  # 3 / (3 + 1)
    assert row["concurrency_peak"] == capacity["per_model"][0]["concurrency_peak"] == 1
    assert row["truncated_ratio"] == reliability["per_model"][0]["truncated_ratio"] == 0.5
    assert traffic["features"] == mine["features"] == {
        "measured": 2, "streamed": 1, "with_tools": 1, "with_images": 0,
    }


@pytest.mark.anyio
async def test_series_add_up_to_the_totals(base):
    _reference(base["alice"])
    _log(base["bob"], "2026-03-10 22:00:00", model="m2", prompt=40, completion=2, cached_tokens=30)
    out = insights.traffic("24h", None, 90, NOW)
    for field in ("requests", "prompt_tokens", "completion_tokens", "cached_tokens"):
        assert sum(p[field] for p in out["series"]) == out["totals"][field], field
    tokens = out["totals"]["prompt_tokens"] + out["totals"]["completion_tokens"]
    assert sum(sum(p["by_model"].values()) for p in out["series"]) == tokens
    assert sum(c["tokens"] for c in out["heatmap"]) == sum(m["tokens"] for m in out["models"]) == tokens
    assert [u["username"] for u in out["top_users"]] == ["alice", "bob"]
    assert out["totals"]["active_users"] == 2
    trends = insights.models_comparison("24h", FLEET, NOW)["models"]
    assert [sum(m["trend"]) for m in trends] == [m["requests"] for m in trends] == [5, 1]


# ── Trafic ────────────────────────────────────────────────────────────────────

@pytest.mark.anyio
@pytest.mark.parametrize(("tz", "cell"), [(0, (1, 23)), (60, (2, 0)), (-300, (1, 18))])
async def test_heatmap_uses_local_time_around_midnight(base, tz, cell):
    _log(base["alice"], "2026-03-10 23:30:00", duration=1000)          # mardi, 23 h 30 UTC
    busy = [c for c in insights.traffic("24h", None, tz, NOW)["heatmap"] if c["requests"]]
    assert [(c["weekday"], c["hour"], c["requests"]) for c in busy] == [(*cell, 1)]
    busy = [c for c in insights.capacity("24h", None, tz, FLEET, NOW)["heatmap"] if c["concurrency_peak"]]
    assert [(c["weekday"], c["hour"]) for c in busy] == [cell]


@pytest.mark.anyio
async def test_peak_rpm_counts_arrivals_before_the_admission_wait(base):
    a = base["alice"]
    # Arrivées à 08:00:00, 08:00:30 et 08:00:59 ; fins étalées sur 5 minutes.
    _log(a, "2026-03-11 08:00:00")
    _log(a, "2026-03-11 08:03:00", duration=30_000, admission_ms=120_000)
    _log(a, "2026-03-11 08:05:59", duration=300_000)
    _log(a, "2026-03-11 08:01:00")                                     # 60 s après la première
    totals = insights.traffic("24h", None, 0, NOW)["totals"]
    assert (totals["peak_rpm"], totals["peak_rpm_at"]) == (3, _ms("2026-03-11 08:00:59"))
    user = await user_usage.get_user_usage(a, NOW_DT.date(), now=NOW_DT)
    assert user["peak_rpm"] == 3


# ── Capacité ──────────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_occupancy_and_saturation_of_two_overlapping_requests(base):
    a = base["alice"]
    # Actives 10 s chacune, décalées de 5 s. La première a attendu 20 s un slot :
    # cette attente n'occupe pas le GPU.
    _log(a, "2026-03-11 09:00:10", prompt=100, completion=50, duration=30_000, prompt_ms=4000, predicted_ms=6000)
    _log(a, "2026-03-11 09:00:15", prompt=200, completion=50, duration=10_000, prompt_ms=4000, predicted_ms=6000)
    out = insights.capacity("24h", None, 0, FLEET, NOW)

    # Observation : de la première activité connue (09:00:00,5) à 10:00.
    assert out["occupancy"] == [
        {"level": 0, "seconds": 3584.5}, {"level": 1, "seconds": 10}, {"level": 2, "seconds": 5},
    ]
    model = out["per_model"][0]
    assert (model["concurrency_peak"], model["concurrency_p95"], model["slots"]) == (2, 2, 2)
    assert model["saturated_ratio"] == 0.3333                          # 5 s sur 15 s d'activité
    assert (model["tokens_p95"], model["tokens_max"], model["ctx_per_request"]) == (250, 250, 8192)
    assert (out["slots"], out["models"]) == (2, ["m1"])
    assert out["series"][46]["concurrency_peak"] == 2
    assert out["series"][46]["concurrency_avg"] == 0.011               # 20 s / 1799,5 s observées
    assert out["series"][46]["wait_p95"] == 20_000
    # Génération de la première : 1 s seule puis 5 s à deux, 1,83 en moyenne → niveau 2.
    # De la seconde : 1 s à deux puis 5 s seule, 1,17 → niveau 1.
    # Une requête ne fait pas une vitesse : le niveau est rendu, sans chiffre.
    assert [(s["level"], s["requests"], s["decode_tps_p50"]) for s in out["speed_by_concurrency"]] == [
        (1, 1, None), (2, 1, None),
    ]


@pytest.mark.anyio
async def test_speed_by_concurrency_uses_the_level_lived_during_generation(base):
    a = base["alice"]
    start = datetime(2026, 3, 11, 8, 0, 0)
    for i in range(10):
        # Seule : 100 tokens en 2 s = 50 t/s.
        alone = start + timedelta(minutes=2 * i)
        _log(a, str(alone), completion=100, duration=2000, prompt_ms=0, predicted_ms=2000)
        # Par deux, exactement en même temps : 60 tokens en 2 s = 30 t/s chacune.
        pair = alone + timedelta(minutes=1)
        for model in ("m1", "m2"):
            _log(a, str(pair), model=model, completion=60, duration=2000, prompt_ms=0, predicted_ms=2000)
    speeds = insights.capacity("24h", None, 0, FLEET, NOW)["speed_by_concurrency"]
    assert [(s["level"], s["requests"], s["decode_tps_p50"], s["total_tps"]) for s in speeds] == [
        (1, 10, 50, 50), (2, 20, 30, 60),
    ]
    # Filtré sur m1, l'autre modèle ne compte plus.
    only = insights.capacity("24h", "m1", 0, FLEET, NOW)
    assert [(s["level"], s["requests"]) for s in only["speed_by_concurrency"]] == [(1, 20)]
    assert only["models"] == ["m1", "m2"] and only["slots"] == 2


@pytest.mark.anyio
async def test_requests_of_a_removed_model_keep_their_data_without_slots(base):
    _log(base["alice"], "2026-03-11 09:00:00", model="ancien", duration=1000)
    out = insights.capacity("24h", None, 0, FLEET, NOW)
    assert out["slots"] is None and out["per_model"][0]["slots"] is None
    assert out["per_model"][0]["saturated_ratio"] is None and out["per_model"][0]["concurrency_peak"] == 1
    row = insights.models_comparison("24h", FLEET, NOW)["models"][0]
    assert (row["model"], row["state"], row["requests"]) == ("ancien", "removed", 1)


@pytest.mark.anyio
async def test_loads_and_the_requests_that_waited_for_them(base):
    a = base["alice"]
    _event("2026-03-11T09:00:30", "load_ok", load_seconds=30.0)        # 09:00:00 → 09:00:30
    _event("2026-03-11T09:30:00", "load_ok", model="m2", load_seconds=10.0)
    _event("2026-03-11T09:31:00", "load_ok")                           # durée inconnue : compté, exclu des durées
    # Arrivée 09:00:10, prête 09:00:30, finie 09:00:35.
    _log(a, "2026-03-11 09:00:35", duration=5000, admission_ms=20_000)
    # File de capacité longtemps après, sans chargement ; autre modèle ; attente nulle.
    _log(a, "2026-03-11 09:20:00", duration=5000, admission_ms=20_000)
    _log(a, "2026-03-11 09:00:35", model="m2", duration=5000, admission_ms=20_000)
    _log(a, "2026-03-11 09:00:36", duration=5000, admission_ms=2)
    cap_loads = insights.capacity("24h", None, 0, FLEET, NOW)["loads"]
    assert cap_loads == {
        "count": 3, "seconds_p50": 10, "seconds_total": 40, "affected_requests": 1, "admission_p95_ms": 20_000,
    }
    # Cohérence avec la comparaison des modèles : tous deux comptent tous les load_ok.
    comp_loads = sum(m["loads"] for m in insights.models_comparison("24h", FLEET, NOW)["models"])
    assert cap_loads["count"] == comp_loads == 3


@pytest.mark.anyio
async def test_loads_ignore_non_finite_seconds(base):
    """Un `load_seconds` NaN/Infinity ne doit pas casser la sérialisation JSON (500)."""
    _event("2026-03-11T09:00:30", "load_ok", load_seconds=12.5)
    for bad in ("NaN", "Infinity", "-Infinity"):
        _write(
            "INSERT INTO model_events (created_at, model_id, kind, source, data) "
            "VALUES (?, 'm1', 'load_ok', 'v1', ?)",
            [("2026-03-11T09:05:00+00:00", f'{{"load_seconds": {bad}}}')],
        )
    out = insights.capacity("24h", None, 0, FLEET, NOW)
    assert out["loads"]["count"] == 4
    assert out["loads"]["seconds_total"] == 12.5
    assert out["loads"]["seconds_p50"] == 12.5
    # Contrôle strict : la réponse entière est sérialisable en JSON standard sans NaN/Inf.
    json.dumps(out, allow_nan=False)


@pytest.mark.anyio
async def test_capacity_series_counts_capacity_refusals_only(base):
    _log(base["alice"], "2026-03-11 09:00:00")
    _refuse("2026-03-11 09:01", "queue_full", 3, model="m1")
    _refuse("2026-03-11 09:02", "rate_limit", 50, model="m1")
    assert insights.capacity("24h", None, 0, FLEET, NOW)["series"][46]["refused"] == 3


# ── Fiabilité ─────────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_reliability_classes_refusals_and_availability(base):
    _reference(base["alice"])
    _log(base["alice"], "2026-03-11 09:43:00", status=400)
    _refuse("2026-03-11 09:01", "queue_timeout", 1, status=503, model="m1", user=base["alice"])
    _refuse("2026-03-11 09:05", "rate_limit", 6, model="m1", user=base["alice"])
    _refuse("2026-03-11 09:06", "rate_limit", 4, model="m1", user=base["bob"])
    _refuse("2026-03-11 08:00", "auth_invalid", 9, status=401)
    _refuse("2026-03-10 09:59", "rate_limit", 1000)                    # hors période
    out = insights.reliability("24h", None, FLEET, NOW)

    assert out["totals"] == {"ok": 3, "client_error": 1, "server_error": 1, "aborted": 1, "refused": 20}
    # 3 abouties, 1 erreur serveur, 1 refus de capacité : ni le débit, ni la clé invalide.
    assert out["availability"] == 0.6
    for kind, total in out["totals"].items():
        assert sum(p[kind] for p in out["series"]) == total, kind
    assert out["refusals"][0] == {
        "reason": "rate_limit", "status": 429, "count": 10, "users": 2, "last_at": _ms("2026-03-11 09:06:00"),
    }
    assert next(r for r in out["refusals"] if r["reason"] == "auth_invalid")["users"] == 0
    assert out["refusal_series"][46]["by_reason"] == {"queue_timeout": 1, "rate_limit": 10}
    codes = {(c["status"], c["source"]): c["count"] for c in out["status_codes"]}
    assert codes == {(200, "model"): 3, (400, "model"): 1, (499, "model"): 1, (502, "model"): 1,
                     (503, "gateway"): 1, (429, "gateway"): 10, (401, "gateway"): 9}
    assert out["finish_reasons"] == [{"reason": "length", "count": 1}, {"reason": "stop", "count": 1}]
    assert [(m["model"], m["totals"]["refused"]) for m in out["per_model"]] == [("m1", 11)]
    assert out["previous"] is None and out["previous_availability"] is None


@pytest.mark.anyio
async def test_reliability_comparison_needs_refusals_to_have_been_recorded(base):
    a = base["alice"]
    _log(a, "2026-03-09 09:00:00")                                     # avant la migration 8 : pas d'endpoint
    _log(a, "2026-03-10 09:00:00", status=500)
    assert insights.reliability("24h", None, FLEET, NOW)["previous"] is None
    _log(a, "2026-03-09 09:30:00", endpoint="chat")                    # refus déjà journalisés
    out = insights.reliability("24h", None, FLEET, NOW)
    assert out["previous"]["server_error"] == 1 and out["previous_availability"] == 0


async def _archive(minute: int, *models: tuple[str, str]) -> None:
    """Une minute de présence, écrite par le vrai chemin du collecteur de télémétrie."""
    snapshot = {
        "gateway": {"in_flight": 0}, "totals": {}, "gpus": [], "hosts": [{"node": "local", "cpu_pct": 3}],
        "models": [{"node": node, "id": name, "slots_busy": 1, "cpu_pct": 12.5} for node, name in models],
    }
    aggregator = telemetry_store.MinuteAggregator()
    aggregator.add(minute + 5, telemetry_store.flatten(snapshot), {})
    await telemetry_store.write_rows(aggregator.drain())


@pytest.mark.anyio
async def test_residency_reads_what_the_collector_writes(base):
    minute = int(NOW) - 3600
    for i in (0, 1, 2, 10, 11):
        await _archive(minute + 60 * i, ("local", "m1"))
    # m2 passe d'un nœud à l'autre sans interruption : une seule présence.
    await _archive(minute + 60 * 20, ("n1", "m2"))
    await _archive(minute + 60 * 21, ("n1", "m2"), ("n2", "m2"))
    await _archive(minute + 60 * 22, ("n2", "m2"))
    await _archive(int(NOW) - 3 * 86_400, ("local", "m1"))             # hors période
    start = minute * 1000
    assert insights.reliability("24h", None, FLEET, NOW)["residency"] == [
        {"model": "m1", "segments": [(start, start + 180_000), (start + 600_000, start + 720_000)]},
        {"model": "m2", "segments": [(start + 1_200_000, start + 1_380_000)]},
    ]
    assert [r["model"] for r in insights.reliability("24h", "m2", FLEET, NOW)["residency"]] == ["m2"]

    # Vérifie que la requête par clé utilise directement la clé primaire (scope, key, ts).
    with insights_data.reader() as conn:
        plan = " ".join(
            row[-1]
            for row in conn.execute(
                f"EXPLAIN QUERY PLAN {insights._RESIDENCY_KEY_SQL}",
                ("local/m1", int(NOW) - 86_400, int(NOW), 90, 90),
            )
        )
    assert "PRIMARY KEY (scope=? AND key=? AND ts>? AND ts<?)" in plan, plan
    assert "USE TEMP B-TREE" not in plan, plan


# ── Cas vides ─────────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_empty_database_and_idle_period(base):
    for logged in (False, True):
        if logged:
            _log(base["alice"], "2026-01-01 00:00:00", duration=10)    # connue, mais hors période
        perf = insights.performance("7d", None, NOW)
        assert perf["summary"]["ttft_ms"] == {"p10": None, "p50": None, "p90": None, "p95": None, "p99": None, "n": 0}
        assert len(perf["series"]) == 84 and perf["histograms"]["decode_tps"] == [] and perf["models"] == []
        capacity = insights.capacity("7d", None, 0, FLEET, NOW)
        # Jamais servie : rien d'observé. Servie en janvier : une semaine d'inactivité, réelle.
        assert capacity["occupancy"] == ([{"level": 0, "seconds": 604_800}] if logged else [])
        assert len(capacity["heatmap"]) == (168 if logged else 0)
        assert capacity["per_model"] == [] and capacity["loads"]["seconds_p50"] is None
        reliability = insights.reliability("7d", None, FLEET, NOW)
        assert reliability["availability"] is None and len(reliability["series"]) == 84
        traffic = insights.traffic("7d", None, 0, NOW)
        assert (traffic["totals"]["peak_rpm"], traffic["totals"]["peak_rpm_at"]) == (0, None)
        assert [m["requests"] for m in insights.models_comparison("7d", FLEET, NOW)["models"]] == [0, 0]
        kpis = insights_overview.overview(FLEET, None, False, NOW)
        assert kpis["kpis"]["availability"]["value"] is None and kpis["attention"] == []
        assert all(len(k["spark"]) == 24 for k in kpis["kpis"].values())


# ── Points d'attention ────────────────────────────────────────────────────────

def _codes(snapshot: dict | None = None, *, expected: bool = False) -> list[tuple[str, str]]:
    items = insights_overview.overview(FLEET, snapshot, expected, NOW)["attention"]
    return [(i["code"], i["severity"]) for i in items]


@pytest.mark.anyio
async def test_attention_stays_silent_on_a_handful_of_requests(base):
    a = base["alice"]
    for i in range(3):
        _log(a, f"2026-03-11 09:0{i}:00", status=500)
        _log(a, f"2026-03-11 09:1{i}:00", duration=90_000, prompt_ms=0, predicted_ms=0, finish_reason="length")
    _refuse("2026-03-11 09:00", "queue_full", 2)
    assert _codes() == []


@pytest.mark.anyio
async def test_attention_on_service_quality(base):
    a = base["alice"]
    for i in range(40):                                                # 12 s d'attente, réponses coupées
        _log(a, f"2026-03-11 09:{i:02d}:00", duration=13_000, prompt_ms=500, predicted_ms=500, finish_reason="length")
    for i in range(5):
        _log(a, f"2026-03-11 08:0{i}:00", status=502)
    _refuse("2026-03-11 09:00", "queue_full", 6)
    _event("2026-03-11T09:00:00", "crashed")
    _event("2026-03-11T09:00:00", "crashed", ack="2026-03-11T09:30:00+00:00")
    _event("2026-03-11T09:00:00", "load_failed", model="retire")       # plus dans le registre
    items = insights_overview.overview(FLEET, None, False, NOW)["attention"]
    # 40 / (40 + 5 + 6) = 78,43 % : critique. Triés par gravité.
    assert [(i["code"], i["severity"]) for i in items] == [
        ("incidents_unacknowledged", "critical"), ("availability_degraded", "critical"),
        ("capacity_refusals", "warning"), ("wait_high", "warning"), ("truncated_answers", "warning"),
    ]
    assert items[0]["href"] == "#/models/m1" and items[0]["title"] == "1 incident non acquitté"
    assert "78,43 %" in items[1]["title"] and "file pleine : 6" in items[2]["detail"]


@pytest.mark.anyio
async def test_attention_on_accounts_points_to_the_user(base):
    _write("UPDATE users SET username = ? WHERE id = ?", [("anonymized-user:9", base["bob"])])
    _write("UPDATE users SET monthly_token_limit = 100 WHERE id = ?", [(base["bob"],)])
    _log(base["alice"], "2026-03-01 09:00:00", completion=810)         # 81 % de 1000
    _log(base["bob"], "2026-03-01 09:00:00", completion=100)           # 100 % de 100
    _write("UPDATE api_keys SET expires_at = ? WHERE id = ?", [("2026-03-14T10:00:00+00:00", base["key"])])
    items = insights_overview.overview(FLEET, None, False, NOW)["attention"]
    assert [(i["code"], i["severity"], i["href"]) for i in items] == [
        ("quota_high", "warning", "#/users/anonymized-user%3A9"),
        ("key_expiring", "warning", "#/users/alice"),
        ("quota_high", "info", "#/users/alice"),
    ]
    assert "expire dans 3 jours" in items[1]["title"]


@pytest.mark.anyio
async def test_attention_capped_preserves_severity_and_key_link(base):
    """Au-delà de MAX_PER_RULE, le résumé conserve la gravité max et pointe vers les clés."""
    for i in range(7):
        user = await db.create_user(username=f"q{i}", monthly_token_limit=100)
        _log(user["id"], "2026-03-01 09:00:00", completion=100)        # quota épuisé → warning
        _, key = await db.create_api_key(user["id"], name=f"k{i}")
        _write(
            "UPDATE api_keys SET expires_at = ? WHERE id = ?",
            [("2026-03-14T10:00:00+00:00" if i < 6 else "2026-03-28T10:00:00+00:00", key["id"])],
        )
    items = insights_overview.overview(FLEET, None, False, NOW)["attention"]
    quota_summary = next(i for i in items if i["code"] == "quota_high" and i["title"].startswith("Et "))
    key_summary = next(i for i in items if i["code"] == "key_expiring" and i["title"].startswith("Et "))
    assert (quota_summary["severity"], quota_summary["href"]) == ("warning", "#/users")
    assert (key_summary["severity"], key_summary["href"]) == ("warning", "#/users?voir=cles")


@pytest.mark.anyio
async def test_attention_incidents_tolerates_malformed_timestamp(base):
    _write(
        "INSERT INTO model_events (created_at, model_id, kind, source, data) "
        "VALUES ('pas-une-date', 'm1', 'crashed', 'v1', '{}')",
        [()],
    )
    items = insights_overview.overview(FLEET, None, False, NOW)["attention"]
    assert [(i["code"], i["severity"]) for i in items] == [("incidents_unacknowledged", "warning")]


def _snapshot(*, stale: bool = False, disks: tuple = (), **gpu) -> dict:
    """Relevé validé par le schéma réel du collecteur : une divergence casse ces tests."""
    return LiveSnapshot(
        enabled=True, ts=int(NOW * 1000), interval_seconds=5, stale=stale, unavailable={},
        gateway=LiveGateway(
            uptime_seconds=1, in_flight=0, streaming=0, requests_per_minute=0, refusals_per_minute=0,
            active_users_5m=0, reserved_tokens=0, queue_enabled=True, queue_waiters=0, queue_max=1,
        ),
        totals=LiveTotals(), models=[],
        gpus=[LiveGpu(**{"uuid": "GPU-0", "name": "GB10", "visible": True, **gpu})],
        hosts=[LiveHost(disks=[LiveDisk(role=r, total_bytes=t, free_bytes=f) for r, t, f in disks])],
    ).model_dump()


@pytest.mark.anyio
async def test_attention_on_hardware_tolerates_missing_fields(base):
    assert _codes(_snapshot()) == []
    # Plafond de puissance en pleine charge : normal, pas une alerte.
    assert _codes(_snapshot(throttle_reasons=["power_cap"], temperature_c=85)) == []
    assert _codes(_snapshot(temperature_c=86)) == [("gpu_hot", "warning")]
    assert _codes(_snapshot(temperature_c=91, temperature_limit_c=90)) == [("gpu_hot", "critical")]
    for reason in ("thermal", "power_brake", "hw_slowdown"):
        assert _codes(_snapshot(throttle_reasons=[reason])) == [("gpu_throttled", "critical")]
    assert _codes(_snapshot(visible=False, temperature_c=99)) == []
    # Télémétrie : muette au démarrage ou si elle est désactivée, signalée sinon.
    assert _codes(None, expected=False) == [] and _codes(None, expected=True) == [("telemetry_stale", "warning")]
    assert _codes(_snapshot(stale=True), expected=True) == [("telemetry_stale", "warning")]


@pytest.mark.anyio
async def test_attention_counts_a_shared_disk_once(base):
    for free, expected in ((11, []), (9, [("disk_low", "warning")]), (4, [("disk_low", "critical")])):
        assert _codes(_snapshot(disks=(("models", 100, free),))) == expected
    shared = _snapshot(disks=(("models", 10**12, 80 * 10**9), ("database", 10**12, 80 * 10**9 - 4096),
                              ("logs", 5 * 10**11, 10**10)))
    items = insights_overview.overview(FLEET, shared, True, NOW)["attention"]
    assert [(i["severity"], i["detail"]) for i in items] == [
        ("critical", "Il reste 10 Go pour : journaux."), ("warning", "Il reste 80 Go pour : modèles, base."),
    ]


# ── Requêtes ──────────────────────────────────────────────────────────────────

def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.admin_secret}"}


@pytest.fixture
async def client(base):
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw", headers=_headers()) as c:
        yield c


def _ago(**delta) -> str:
    return (datetime.now(timezone.utc) - timedelta(**delta)).strftime("%Y-%m-%d %H:%M:%S")


@pytest.mark.anyio
async def test_requests_filters_sort_and_pagination(base, client):
    a, b = base["alice"], base["bob"]
    url = "/admin/insights/requests"
    stamp = _ago(hours=1)
    _log(a, stamp, prompt=100, completion=20, duration=5000, prompt_ms=1000, predicted_ms=2000, cached_tokens=20,
         admission_ms=500, api_key_id=base["key"], request_id="req-abc", endpoint="chat", stream=1,
         finish_reason="stop", ttft_ms=3100)
    _log(b, _ago(hours=2), status=499, duration=900, request_id="req-a%c")
    _log(b, _ago(hours=3), status=503, duration=20, model="m2")
    _log(b, _ago(hours=30), duration=70_000)

    body = (await client.get(url)).json()
    assert (body["total"], body["offset"], body["limit"], len(body["items"])) == (3, 0, 50, 3)
    row = body["items"][0]
    ended = _ms(stamp)
    assert (row["ended_at"], row["started_at"]) == (ended, ended - 5500)
    assert (row["slot_wait_ms"], row["decode_tps"], row["prefill_tps"]) == (2000, 10, 80)
    assert (row["username"], row["key_prefix"]) == ("alice", base["prefix"])
    assert (row["stream"], row["has_tools"]) == (True, None)
    assert body["items"][1]["slot_wait_ms"] is None and body["items"][1]["decode_tps"] is None

    async def ids(**params) -> tuple[int, list[str]]:
        data = (await client.get(url, params=params)).json()
        return data["total"], [(r["username"], r["duration_ms"]) for r in data["items"]]

    assert await ids(status="ok") == (1, [("alice", 5000)])
    assert await ids(status="error") == (1, [("bob", 20)])
    assert await ids(status="aborted") == (1, [("bob", 900)])
    assert await ids(status="server_error") == (1, [("bob", 20)])
    assert await ids(username="bob", model="m2") == (1, [("bob", 20)])
    assert await ids(period="7d", sort="duration", limit=2) == (4, [("bob", 70_000), ("alice", 5000)])
    assert await ids(period="7d", sort="duration", limit=2, offset=2) == (4, [("bob", 900), ("bob", 20)])
    assert await ids(min_duration_ms=900, sort="recent") == (2, [("alice", 5000), ("bob", 900)])
    assert await ids(finish="stop", endpoint="chat") == (1, [("alice", 5000)])
    assert (await ids(q="req-a"))[0] == 2 and await ids(q="req-a%") == (1, [("bob", 900)])
    assert (await ids(offset=10)) == (3, [])
    # Bornes explicites, prioritaires sur la période.
    bounds = {"from": _ago(hours=2, minutes=30).replace(" ", "T"), "to": _ago(minutes=90).replace(" ", "T") + "Z"}
    assert await ids(**bounds) == (1, [("bob", 900)])
    # 4xx et 5xx se filtrent séparément ou ensemble (`limit` évite la page en cache).
    _log(a, _ago(hours=4), status=400, duration=7)
    assert await ids(status="client_error") == (1, [("alice", 7)])
    assert await ids(status="error", limit=9) == (2, [("bob", 20), ("alice", 7)])


@pytest.mark.anyio
async def test_hostile_filters_are_values_not_sql(base, client):
    _log(base["alice"], _ago(hours=1), request_id="req-1")
    url = "/admin/insights/requests"
    for hostile in ("' OR 1=1 --", "x'; DROP TABLE usage_log; --", "%", "_", '" OR ""="'):
        for name in ("model", "username", "endpoint", "finish", "q"):
            response = await client.get(url, params={name: hostile})
            assert (response.status_code, response.json()["total"]) == (200, 0), (name, hostile)
        for route in ("performance", "capacity", "reliability", "events"):
            assert (await client.get(f"/admin/insights/{route}", params={"model": hostile})).status_code == 200
    assert (await client.get(url)).json()["total"] == 1                # contrôle positif, table intacte
    for bad in ({"sort": "l.id; --"}, {"status": "x"}, {"limit": 201}, {"limit": 0}, {"offset": -1},
                {"min_duration_ms": -1}, {"period": "90d"}, {"from": "hier"}, {"offset": 2**70},
                {"from": "2026-03-02T00:00:00Z", "to": "2026-03-01T00:00:00Z"}):
        assert (await client.get(url, params=bad)).status_code == 422, bad
    for tz in (-841, 841, "Europe/Paris"):
        assert (await client.get("/admin/insights/capacity", params={"tz": tz})).status_code == 422
    assert (await client.get("/admin/insights/events", params={"kind": "x' --"})).status_code == 422


@pytest.mark.anyio
async def test_requests_extreme_dates_return_422_not_500(base, client):
    url = "/admin/insights/requests"
    for bad in (
        {"to": "9999-12-31T23:59:59.5Z"},
        {"to": "1970-01-01T00:00:00Z"},
        {"from": "0001-01-01T00:00:00Z", "to": "2026-03-11T00:00:00Z"},
        {"from": "1969-12-31T23:59:59Z", "to": "1970-01-02T00:00:00Z"},
    ):
        response = await client.get(url, params=bad)
        assert response.status_code == 422, (bad, response.text)


def test_sql_time_zero_pads_years_below_1000():
    ep_500 = int(datetime(500, 1, 2, 3, 4, 5, tzinfo=timezone.utc).timestamp())
    ep_7 = int(datetime(7, 9, 8, 7, 6, 5, tzinfo=timezone.utc).timestamp())
    assert insights_data.sql_time(ep_500) == "0500-01-02 03:04:05"
    assert insights_data.sql_time(ep_7) == "0007-09-08 07:06:05"


@pytest.mark.anyio
async def test_requests_list_hits_cache_when_to_omitted_and_404_not_cached(base, client, monkeypatch):
    _log(base["alice"], _ago(hours=1), duration=100)
    list_calls = 0
    real_list = insights_requests.list_requests

    def counting_list(*args, **kwargs):
        nonlocal list_calls
        list_calls += 1
        return real_list(*args, **kwargs)

    monkeypatch.setattr(insights_requests, "list_requests", counting_list)
    # Deux appels à 1 s d'écart dans la même tranche TTL de 2 s partagent le cache.
    now = [1_773_223_200.1]
    monkeypatch.setattr(insights_api.time, "time", lambda: now[0])
    assert (await client.get("/admin/insights/requests")).status_code == 200
    now[0] += 1.0
    assert (await client.get("/admin/insights/requests")).status_code == 200
    assert list_calls == 1

    # Un 404 sur /requests/{id} ne doit jamais être mis en cache négatif.
    assert (await client.get("/admin/insights/requests/2")).status_code == 404
    _log(base["alice"], _ago(minutes=5), duration=120)
    assert (await client.get("/admin/insights/requests/2")).status_code == 200


@pytest.mark.anyio
async def test_request_detail_lists_anonymous_concurrent_requests(base, client):
    a, b = base["alice"], base["bob"]
    now = datetime.now(timezone.utc).replace(microsecond=0)

    def at(seconds: int) -> str:
        return (now - timedelta(hours=1) + timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")

    # Examinée : arrivée à 0 s, prête à 10 s, finie à 40 s.
    _log(a, at(40), duration=30_000, admission_ms=10_000, prompt_ms=5000, predicted_ms=5000, completion=50, ttft_ms=900)
    _log(b, at(5), duration=60_000, prompt_ms=5000, predicted_ms=5000)       # active de -5 à 5 s : oui
    _log(b, at(100), duration=70_000)                                        # commencée à 30 s : oui
    _log(b, at(100), duration=95_000, prompt_ms=1000, predicted_ms=1000)     # n'a fait qu'attendre : non
    _log(b, at(20), duration=1000, model="m2")                               # autre modèle : non
    _log(b, at(200), duration=1000)                                          # après : non

    body = (await client.get("/admin/insights/requests/1")).json()
    zero = int((now - timedelta(hours=1)).timestamp() * 1000)
    assert [(c["id"], c["started_at"] - zero, c["ended_at"] - zero) for c in body["concurrent"]] == [
        (2, -5000, 5000), (3, 30_000, 100_000),
    ]
    assert all(set(c) == {"id", "started_at", "ended_at"} for c in body["concurrent"])
    assert "bob" not in json.dumps(body)
    assert body["request"]["started_at"] == zero
    # m1 : durées 1, 30, 60, 70 et 95 s ; une seule vitesse, 50 tokens en 5 s.
    assert (body["typical"]["duration_ms"], body["typical"]["decode_tps"]) == (60_000, 10)
    assert (await client.get("/admin/insights/requests/999")).status_code == 404
    assert (await client.get(f"/admin/insights/requests/{2**70}")).status_code == 422


@pytest.mark.anyio
async def test_request_detail_excludes_zero_and_null_active_ms(base, client):
    """Les lignes à active_ms nul ou NULL ne sont pas comptées comme simultanées."""
    a, b = base["alice"], base["bob"]
    now = datetime.now(timezone.utc).replace(microsecond=0)

    def at(seconds: int) -> str:
        return (now - timedelta(hours=1) + timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")

    _log(a, at(40), duration=30_000)
    _log(b, at(20), duration=0)
    _log(b, at(25), duration=None)
    _log(b, at(30), duration=5_000)  # contrôle positif : réellement active de 25 s à 30 s
    body = (await client.get("/admin/insights/requests/1")).json()
    assert [c["id"] for c in body["concurrent"]] == [4]


@pytest.mark.anyio
async def test_events_paginate_and_filter(base, client):
    for i in range(5):
        _event(f"2026-03-11T09:0{i}:00", "crashed" if i % 2 else "load_ok", model="m1" if i < 4 else "m2", returncode=i)
    url = "/admin/insights/events"
    first = (await client.get(url, params={"limit": 2})).json()
    assert [e["id"] for e in first["items"]] == [5, 4] and first["next_before"] == 4
    last = (await client.get(url, params={"limit": 3, "before": 4})).json()
    assert [e["id"] for e in last["items"]] == [3, 2, 1] and last["next_before"] is None
    crashed = (await client.get(url, params={"kind": "crashed", "model": "m1"})).json()["items"]
    assert [(e["id"], e["data"]) for e in crashed] == [(4, {"returncode": 3}), (2, {"returncode": 1})]


# ── État de la gateway ────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_posture_classifies_keys_and_projects_quotas(base):
    a = base["alice"]
    _write("DELETE FROM api_keys", [()])
    keys = [
        # préfixe, expire, dernière utilisation, créée, active
        ("expiree", "2026-03-01", "2026-02-01 00:00:00", "2026-01-01 00:00:00", 1),
        ("bientot", "2026-04-01T00:00:00+00:00", None, "2026-01-01 00:00:00", 1),
        ("jamais", None, None, "2026-01-01 00:00:00", 1),
        ("neuve", None, None, "2026-03-10 00:00:00", 1),
        ("dormante", None, "2025-11-01 00:00:00", "2025-10-01 00:00:00", 1),
        ("vivante", "2027-01-01", "2026-03-11 09:00:00", "2025-10-01 00:00:00", 1),
        ("revoquee", "2026-03-01", None, "2025-10-01 00:00:00", 0),
    ]
    _write("INSERT INTO api_keys (user_id, key_hash, key_prefix, expires_at, last_used, created_at, is_active) "
           "VALUES (?, ?, ?, ?, ?, ?, ?)", [(a, p, p, e, u, c, on) for p, e, u, c, on in keys])
    _log(a, "2026-03-10 09:00:00", completion=70)                      # 7 derniers jours
    _log(a, "2026-02-20 09:00:00", completion=30)
    _log(a, "2026-01-01 09:00:00", completion=999)                     # hors des 30 jours

    out = insights_posture.posture(FLEET, NOW - 90, NOW)
    state = out["keys"]
    assert {k: state[k] for k in ("active", "expired", "expires_soon", "never_used", "dormant")} == {
        "active": 5, "expired": 1, "expires_soon": 1, "never_used": 1, "dormant": 1,
    }
    assert [(k["key_prefix"], k["reason"]) for k in state["attention"]] == [
        ("expiree", "expired"), ("bientot", "expires_soon"), ("jamais", "never_used"), ("dormante", "dormant"),
    ]
    # 100 tokens sur 1000 ; au rythme de 70 en 7 jours, 300 en 30 jours. bob n'a pas de quota.
    assert out["quotas"] == [{"username": "alice", "used": 100, "limit": 1000, "ratio": 0.1, "projected_ratio": 0.3}]
    assert out["integrity"] == [
        {"model": "m1", "enabled": True, "sha256": "configured"},
        {"model": "m2", "enabled": True, "sha256": "missing"},
    ]
    assert out["gateway"]["uptime_seconds"] == 90 and out["gateway"]["schema_version"] == db.SCHEMA_VERSION
    tables = {t["name"]: t["rows"] for t in out["storage"]["tables"]}
    assert (tables["usage_log"], tables["api_keys"], tables["users"]) == (3, 7, 2)
    assert out["storage"]["database_bytes"] > 0 and out["storage"]["oldest_usage"] == _ms("2026-01-01 09:00:00")
    assert str(settings.db_path) not in json.dumps(out)


# ── Fiche d'un utilisateur ────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_user_insights_compare_one_user_to_everyone(base):
    a, b = base["alice"], base["bob"]
    timed = {"duration": 2000, "prompt_ms": 0, "predicted_ms": 1000}
    _log(a, "2026-03-11 08:00:00", completion=10, ttft_ms=900, endpoint="chat", **timed)
    _log(b, "2026-03-11 08:10:00", completion=30, ttft_ms=100, endpoint="embeddings", **timed)
    _log(b, "2026-03-11 08:20:00", completion=50, ttft_ms=200, endpoint="embeddings", **timed)
    _refuse("2026-03-11 07:59", "quota", 3, user=a)
    _refuse("2026-03-11 08:01", "quota", 1, user=a)
    _refuse("2026-03-11 08:01", "quota", 50, user=b)
    _refuse("2026-03-10 23:59", "quota", 7, user=a)                    # la veille

    mine = (await user_usage.get_user_usage(a, NOW_DT.date(), now=NOW_DT))["insights"]
    assert mine["decode_tps"]["p50"] == 10 and mine["fleet"]["decode_tps_p50"] == 30
    assert mine["fleet"]["ttft_p50"] == 200 and mine["wait_ms"]["n"] == 1
    assert mine["refusals"] == [
        {"reason": "quota", "status": 429, "count": 4, "last_at": _ms("2026-03-11 08:01:00")},
    ]
    # L'heure où tout a été refusé apparaît, sans mesure de latence.
    assert [(p["bucket"], p["refused"], p["ttft_p50"]) for p in mine["series"]] == [
        ("2026-03-11 07:00", 3, None), ("2026-03-11 08:00", 1, 900),
    ]
    assert mine["endpoints"] == [{"endpoint": "chat", "requests": 1}]
    daily = (await user_usage.get_user_usage(a, now=NOW_DT))["insights"]["series"]
    assert [(p["bucket"], p["refused"]) for p in daily] == [("2026-03-10", 7), ("2026-03-11", 4)]


# ── Routes ────────────────────────────────────────────────────────────────────

_ROUTES = ("overview", "performance", "capacity", "reliability", "traffic", "models", "requests",
           "requests/1", "events", "posture")


@pytest.mark.anyio
async def test_every_route_requires_the_admin_secret_and_matches_its_schema(base, client, monkeypatch):
    _log(base["alice"], _ago(hours=1), duration=100, prompt=5, completion=5)
    secret_model = SimpleNamespace(
        id="secret-model",
        path=Path("/srv/models/secret-weights.gguf"),
        enabled=True,
        llama_params=SimpleNamespace(ctx_size=4096, parallel=2),
        sha256="deadbeef",
    )
    fake_manager = SimpleNamespace(
        status=lambda: {"models": [{"id": "secret-model", "state": "ready"}]},
        registry=SimpleNamespace(list_all=lambda: [secret_model]),
    )
    monkeypatch.setattr(insights_api, "model_manager", fake_manager)
    # Contrôle : la liste ci-dessus est bien celle du routeur.
    paths = (route.path.replace("{request_id}", "1") for route in insights_api.router.routes)
    declared = {path.removeprefix("/admin/insights/") for path in paths}
    assert declared == set(_ROUTES)
    seen_model_id = False
    for route in _ROUTES:
        url = f"/admin/insights/{route}"
        assert (await client.get(url, headers={"Authorization": ""})).status_code in (401, 403), route
        assert (await client.get(url, headers={"Authorization": "Bearer nope"})).status_code in (401, 403), route
        response = await client.get(url)
        assert response.status_code == 200, (route, response.text)
        text = response.text
        if route in ("models", "posture"):
            assert "secret-model" in text, route  # contrôle positif : le modèle est bien servi
            seen_model_id = True
        assert str(settings.db_path.parent) not in text and "key_hash" not in text
        assert ".gguf" not in text and "/srv/models" not in text
    assert seen_model_id
    window = (await client.get("/admin/insights/performance?period=30d")).json()
    assert window["to"] - window["from"] == 30 * 86_400_000 and len(window["series"]) == 120


@pytest.mark.anyio
async def test_traffic_30d_and_overview_do_not_fan_out_sql_queries(base, monkeypatch):
    """30 jours de trafic et l'aperçu 24 h tiennent en quelques requêtes SQL, pas ~844."""
    _reference(base["alice"])
    executed: list[str] = []
    real_reader = insights_data.reader

    from contextlib import contextmanager

    @contextmanager
    def tracing_reader():
        with real_reader() as conn:
            conn.set_trace_callback(executed.append)
            yield conn

    monkeypatch.setattr(insights_data, "reader", tracing_reader)
    insights.traffic("30d", None, 60, NOW)
    assert len(executed) <= 12, f"trop de requêtes SQL pour traffic(30d) : {len(executed)}"

    executed.clear()
    insights_overview.overview(FLEET, None, False, NOW)
    assert len(executed) <= 20, f"trop de requêtes SQL pour overview : {len(executed)}"


@pytest.mark.anyio
async def test_metrics_overview_keeps_its_keys_and_measures_successes(base, client):
    a = base["alice"]
    for i in range(1, 21):
        _log(a, _ago(minutes=i), duration=i * 100, prompt=10, completion=1)
    _log(a, _ago(minutes=30), status=499, duration=900_000)
    _log(a, _ago(hours=30), duration=900_000)                          # hors des 24 h
    _refuse(_ago(minutes=5)[:16], "quota", 2)
    body = (await client.get("/admin/metrics/overview")).json()
    assert {"requests_today", "tokens_24h", "errors_24h", "avg_latency_24h_ms", "active_users_7d",
            "total_users", "error_rate_24h", "models"} <= set(body)
    # 100, 200 … 2000 ms : rangs 10, 19 et 20.
    assert (body["latency_p50_ms"], body["latency_p95_ms"], body["latency_p99_ms"]) == (1000, 1900, 2000)
    assert body["avg_latency_24h_ms"] == 1050
    assert (body["prompt_tokens_24h"], body["completion_tokens_24h"]) == (200, 20)
    assert (body["requests_24h"], body["errors_24h"], body["aborted_24h"], body["refused_24h"]) == (21, 0, 1, 2)


# ── Cache ─────────────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_cache_shares_running_and_recent_computations(base):
    calls: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def slow() -> int:
        calls.append(1)
        started.set()
        release.wait(timeout=5)
        return len(calls)

    tasks = [asyncio.create_task(insights_cache.cached(("k",), slow)) for _ in range(5)]
    await asyncio.to_thread(started.wait, 5)
    release.set()
    assert await asyncio.gather(*tasks) == [1] * 5
    assert await insights_cache.cached(("k",), slow) == 1
    assert await insights_cache.cached(("autre",), slow) == 2
    assert await insights_cache.cached(("bref",), slow, ttl=0) == 3
    assert await insights_cache.cached(("bref",), slow, ttl=0) == 4    # expiré
    insights_cache.reset()
    assert await insights_cache.cached(("k",), slow) == 5
    for i in range(insights_cache.MAX_ENTRIES + 10):
        await insights_cache.cached(("n", i), lambda: 0)
    assert len(insights_cache._results) == insights_cache.MAX_ENTRIES


@pytest.mark.anyio
async def test_cache_is_true_lru_purges_expired_and_bounds_in_flight(base, monkeypatch):
    # Vrai LRU : relire la plus ancienne entrée la préserve de l'éviction.
    monkeypatch.setattr(insights_cache, "MAX_ENTRIES", 2)
    await insights_cache.cached(("a",), lambda: "A")
    await insights_cache.cached(("b",), lambda: "B")
    assert await insights_cache.cached(("a",), lambda: "A2") == "A"    # rafraîchit ("a",)
    await insights_cache.cached(("c",), lambda: "C")
    assert (str(settings.db_path), "a") in insights_cache._results
    assert (str(settings.db_path), "b") not in insights_cache._results

    # Purge des entrées expirées en RAM dès l'accès suivant.
    now = [1000.0]
    monkeypatch.setattr(insights_cache.time, "monotonic", lambda: now[0])
    insights_cache.reset()
    await insights_cache.cached(("pii",), lambda: {"username": "alice"}, ttl=5.0)
    assert len(insights_cache._results) == 1
    now[0] += 10.0
    await insights_cache.cached(("other",), lambda: {"ok": True}, ttl=5.0)
    assert (str(settings.db_path), "pii") not in insights_cache._results

    # File d'exécution bornée : au-delà de MAX_IN_FLIGHT, rejet propre en 503.
    monkeypatch.setattr(insights_cache, "MAX_IN_FLIGHT", 2)
    started = [threading.Event(), threading.Event()]
    release = threading.Event()

    def blocker(idx: int) -> int:
        started[idx].set()
        release.wait(timeout=5)
        return idx

    t0 = asyncio.create_task(insights_cache.cached(("busy", 0), lambda: blocker(0)))
    t1 = asyncio.create_task(insights_cache.cached(("busy", 1), lambda: blocker(1)))
    await asyncio.to_thread(started[0].wait, 5)
    await asyncio.to_thread(started[1].wait, 5)
    try:
        with pytest.raises(HTTPException) as exc:
            await insights_cache.cached(("busy", 2), lambda: 2)
        assert exc.value.status_code == 503
    finally:
        release.set()
    assert await asyncio.gather(t0, t1) == [0, 1]
    assert await insights_cache.cached(("busy", 2), lambda: 2) == 2


@pytest.mark.anyio
async def test_cache_survives_failures_and_departed_clients(base):
    started = threading.Event()
    release = threading.Event()
    outcomes: list[object] = [RuntimeError("base illisible"), "ok"]

    def flaky() -> str:
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        started.set()
        release.wait(timeout=5)
        return str(result)

    with pytest.raises(RuntimeError):
        await insights_cache.cached(("f",), flaky)
    # Le premier client part : le calcul continue pour le second (sans sleep fragile).
    first = asyncio.create_task(insights_cache.cached(("f",), flaky))
    await asyncio.to_thread(started.wait, 5)
    second = asyncio.create_task(insights_cache.cached(("f",), flaky))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert await second == "ok"
    assert outcomes == []


@pytest.mark.anyio
async def test_rgpd_anonymization_immediately_invalidates_insights_cache(base, client):
    """DEC-001 : une vue mise en cache ne sert plus l'ancien nom après anonymisation."""
    _log(base["alice"], _ago(hours=1), prompt=50, completion=10, duration=100)
    before = (await client.get("/admin/insights/traffic")).json()
    # Contrôle positif : le nom est bien servi et présent dans le cache.
    assert [u["username"] for u in before["top_users"]] == ["alice"]
    assert insights_cache._results

    assert (await client.delete("/admin/users/alice")).status_code == 200
    assert not insights_cache._results

    after = (await client.get("/admin/insights/traffic")).json()
    assert "alice" not in json.dumps(after)
    assert after["top_users"][0]["username"] == f"{db.ANONYMIZED_USERNAME_PREFIX}{base['alice']}"


@pytest.mark.anyio
async def test_admin_mutations_and_event_ack_invalidate_insights_cache(base, client, monkeypatch):
    """Création/modification d'utilisateur, de clé et acquittement vident le cache."""
    import events_api

    async def _seed_cache() -> None:
        await insights_cache.cached(("probe",), lambda: {"v": 1})
        assert insights_cache._results

    await _seed_cache()
    assert (await client.post("/admin/users", json={"username": "charlie"})).status_code == 201
    assert not insights_cache._results

    await _seed_cache()
    assert (await client.patch("/admin/users/charlie", json={"rpm_limit": 5})).status_code == 200
    assert not insights_cache._results

    await _seed_cache()
    created = await client.post("/admin/users/charlie/keys", json={"name": "tmp"})
    assert created.status_code == 201
    assert not insights_cache._results

    await _seed_cache()
    prefix = created.json()["key_prefix"]
    assert (await client.delete(f"/admin/keys/{prefix}")).status_code == 200
    assert not insights_cache._results

    await _seed_cache()
    monkeypatch.setattr(
        events_api,
        "model_manager",
        SimpleNamespace(registry=SimpleNamespace(get=lambda mid: object() if mid == "m1" else None)),
    )
    assert (await client.post("/admin/models/m1/events/ack")).status_code == 200
    assert not insights_cache._results


@pytest.mark.anyio
async def test_invalidation_blocks_stale_in_flight_compute_from_repopulating_cache(base):
    """Un calcul lancé avant `invalidate()` ne peut pas réinjecter son résultat périmé."""
    started = threading.Event()
    release = threading.Event()

    def stale_compute() -> str:
        started.set()
        release.wait(timeout=5)
        return "alice-avant-effacement"

    running = asyncio.create_task(insights_cache.cached(("race",), stale_compute))
    await asyncio.to_thread(started.wait, 5)
    insights_cache.invalidate()
    release.set()
    assert await running == "alice-avant-effacement"
    # La photo périmée n'a pas été stockée dans le cache.
    assert not insights_cache._results
    assert await insights_cache.cached(("race",), lambda: "anonymized") == "anonymized"


def test_requests_sorts_and_routes_agree():
    """La liste blanche des tris est celle que la route annonce."""
    declared = main.app.openapi()["paths"]["/admin/insights/requests"]["get"]["parameters"]
    assert set(next(p for p in declared if p["name"] == "sort")["schema"]["enum"]) == set(insights_requests.SORTS)


# ── Calculs purs des analyses ────────────────────────────────────────────────

def test_percentile_is_an_observed_value_at_the_nearest_rank():
    assert stats.percentile([], 50) is None
    assert stats.percentile([7], 10) == stats.percentile([7], 99) == 7
    # Dix valeurs : rang 5 pour p50, 9 pour p90, 10 pour p95 (9,5 arrondi au-dessus).
    ten = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert [stats.percentile(ten, p) for p in (10, 50, 90, 95)] == [10, 50, 90, 100]
    assert stats.percentiles([])["n"] == 0


def test_unmeasured_values_are_dropped_but_zero_is_a_measure():
    assert stats.measured([3, -1, 0, -1, 2]) == [0, 2, 3]
    assert stats.ratio(0, 10) == 0 and stats.ratio(0, 0) is None and stats.ratio(None, 4) == 0


def test_histogram_bounds_are_half_open_and_the_last_bin_is_open():
    bins = stats.histogram([5, 10, 10, 19, 500], (0, 10, 20, 100))
    assert bins == [
        {"from": 0, "to": 10, "count": 1},
        {"from": 10, "to": 20, "count": 3},
        {"from": 20, "to": 100, "count": 0},     # vide, mais au milieu : gardé
        {"from": 100, "to": None, "count": 1},
    ]
    assert stats.histogram([12], (0, 10, 20, 100)) == [{"from": 10, "to": 20, "count": 1}]
    assert stats.histogram([], (0, 10)) == []


def test_linear_edges_are_round_and_ignore_an_outlier():
    speeds = sorted([*range(1, 100), *range(1, 100), 5000])   # p99 = 99
    edges = stats.linear_edges(speeds)
    assert edges[:3] == [0, 5, 10] and edges[-1] == 100
    assert stats.histogram(speeds, edges)[-1] == {"from": 100, "to": None, "count": 1}
    assert stats.linear_edges([]) == [0]
    assert stats.linear_edges([0.4])[:2] == [0, 0.02]


def test_concurrency_sweep():
    #  0────10        [0, 10[
    #     5────15     [5, 15[
    #             20────30
    usage = stats.Concurrency([0, 5, 20], [10, 15, 30], 0, 40)
    assert usage.occupancy_ms() == [15, 20, 5]
    assert usage.peak() == 2 and usage.peak(10, 40) == 1 and usage.peak(15, 20) == 0
    assert usage.average(0, 10) == 1.5        # 5 ms à 1, 5 ms à 2
    assert usage.average(0, 40) == 30 / 40
    assert usage.averages([0, 5, 20], [10, 15, 30]) == [1.5, 1.5, 1.0]
    # Une partie de l'intervalle hors de l'observation ne dilue pas la moyenne.
    assert usage.average(20, 60) == 0.5


def test_back_to_back_and_clipped_intervals_do_not_overlap():
    assert stats.Concurrency([0, 10], [10, 20], 0, 20).occupancy_ms() == [0, 20]
    # Commencé avant la fenêtre, fini après, durée nulle, entièrement dehors.
    clipped = stats.Concurrency([-50, 90, 40, 200], [10, 150, 40, 300], 0, 100)
    assert clipped.occupancy_ms() == [80, 20]
    empty = stats.Concurrency([], [], 0, 100)
    assert (empty.occupancy_ms(), empty.peak(), empty.average(0, 100)) == ([100], 0, 0)


def test_ends_in_the_same_second_are_spread_per_model():
    # Quatre fins du modèle 0 dans la seconde 7, une du modèle 1.
    ends = stats.spread_ends_ms([5, 7, 7, 7, 7, 7, 9], [0, 0, 0, 1, 0, 0, 0])
    assert ends == [5500, 7125, 7375, 7500, 7625, 7875, 9500]
    # Quatre embeddings de 50 ms servis dans la même seconde : jamais simultanés.
    assert stats.Concurrency([e - 50 for e in ends[1:3]], ends[1:3], 0, 10_000).peak() == 1


def test_active_time_p95_and_saturation_ignore_idle_time():
    occupancy = [1_000_000, 94, 1, 5]         # 100 ms d'activité
    assert stats.active_time_p95(occupancy) == 2
    assert stats.saturated_ratio(occupancy, 2) == 0.06
    assert stats.saturated_ratio(occupancy, 9) == 0
    assert stats.saturated_ratio(occupancy, None) is None      # slots inconnus
    assert stats.active_time_p95([500]) == 0 and stats.saturated_ratio([500], 2) is None


def test_local_hours_follow_the_offset_added_to_utc():
    # 2026-03-10 23:30 → 2026-03-11 00:30 UTC (mardi → mercredi).
    lo = 1_773_185_400_000
    utc = list(stats.local_hours(lo, lo + stats.HOUR_MS, 0))
    assert [(w, h) for w, h, _, _ in utc] == [(1, 23), (2, 0)]
    assert [(w, h) for w, h, _, _ in stats.local_hours(lo, lo + stats.HOUR_MS, 60)] == [(2, 0), (2, 1)]
    assert [(w, h) for w, h, _, _ in stats.local_hours(lo, lo + stats.HOUR_MS, -300)] == [(1, 18), (1, 19)]
    # Un fuseau à la demi-heure (Inde, +330) : 05:00 → 06:00, une seule heure locale.
    assert [(w, h) for w, h, _, _ in stats.local_hours(lo, lo + stats.HOUR_MS, 330)] == [(2, 5)]
    # Les heures recouvrent exactement l'intervalle demandé.
    assert utc[0][2] == lo and utc[-1][3] == lo + stats.HOUR_MS and utc[0][3] == utc[1][2]
    assert list(stats.local_hours(lo, lo, 0)) == []


def test_peak_per_minute_is_a_sliding_window():
    # 0, 59 : même fenêtre de 60 s ; 60 : plus celle de 0.
    assert stats.peak_per_minute([60, 0, 59]) == (2, 59)
    assert stats.peak_per_minute([]) == (0, None)


def test_merge_segments():
    assert stats.merge_segments([(120, 180), (0, 60), (60, 90), (150, 200)]) == [(0, 90), (120, 200)]

