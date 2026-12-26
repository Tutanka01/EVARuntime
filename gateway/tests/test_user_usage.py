"""Statistiques d'un utilisateur (`GET /admin/users/{username}/usage`)."""
from __future__ import annotations

from datetime import date, datetime, timezone

import httpx
import pytest

import database as db
import main
import rate_limiter
import user_usage
from config import settings

NOW = datetime(2026, 3, 11, 10, 0, 0, tzinfo=timezone.utc)  # mercredi


@pytest.fixture
async def users(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "user_usage.db")
    await db.init_db()
    alice = await db.create_user(username="alice", rpm_limit=30, monthly_token_limit=1000)
    bob = await db.create_user(username="bob")
    _, laptop = await db.create_api_key(alice["id"], name="laptop")
    _, ci = await db.create_api_key(alice["id"], name="ci")
    _, other = await db.create_api_key(bob["id"], name="k")
    return {"alice": alice["id"], "bob": bob["id"],
            "laptop": laptop["id"], "ci": ci["id"], "other": other["id"]}


async def _log(user: int, key: int | None, stamp: str, *, model: str = "m1", status: int | None = 200,
               prompt: int = 10, completion: int = 5, duration: int = 0, **shape) -> None:
    async with db.get_db() as conn:
        values = {
            "user_id": user, "api_key_id": key, "timestamp": stamp, "model": model,
            "prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion, "duration_ms": duration,
            "status_code": status, **shape,
        }
        await conn.execute(
            f"INSERT INTO usage_log ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
            list(values.values()),
        )
        await conn.commit()


@pytest.mark.anyio
async def test_every_breakdown_adds_up_and_ignores_other_users(users):
    a, laptop, ci = users["alice"], users["laptop"], users["ci"]
    await _log(a, laptop, "2026-03-09 00:00:00")
    await _log(a, laptop, "2026-03-09 14:30:00", model="m2", prompt=100)
    await _log(a, ci, "2026-03-10 23:59:59", status=502, completion=0)
    await _log(a, None, "2026-03-10 08:00:00", status=None)
    await _log(users["bob"], users["other"], "2026-03-10 08:00:00", prompt=9999)
    # Hors période, de part et d'autre.
    await _log(a, laptop, "2026-03-08 23:59:59")
    await _log(a, laptop, "2026-03-11 00:00:00")

    stats = await user_usage.get_user_usage(a, date(2026, 3, 9), date(2026, 3, 10), now=NOW)

    totals = stats["totals"]
    assert (totals["request_count"], totals["error_count"], totals["active_days"]) == (4, 1, 2)
    assert totals["total_tokens"] == 15 + 105 + 10 + 15
    for part in ("series", "by_model", "by_key"):
        for field in ("request_count", "error_count", "total_tokens"):
            assert sum(r[field] for r in stats[part]) == totals[field], (part, field)
    for part in ("status_codes", "heatmap"):
        assert sum(r["request_count"] for r in stats[part]) == totals["request_count"], part

    assert [m["model"] for m in stats["by_model"]] == ["m2", "m1"]
    assert {k["name"] for k in stats["by_key"]} == {"laptop", "ci", None}
    # 9 mars 2026 = lundi (0) ; 10 mars = mardi (1).
    assert {(c["weekday"], c["hour"]) for c in stats["heatmap"]} == {(0, 0), (0, 14), (1, 8), (1, 23)}


@pytest.mark.anyio
async def test_series_is_hourly_up_to_two_days_then_daily(users):
    await _log(users["alice"], users["laptop"], "2026-03-10 14:30:00")
    short = await user_usage.get_user_usage(
        users["alice"], date(2026, 3, 9), date(2026, 3, 10), now=NOW
    )
    assert (short["bucket"], short["series"][0]["bucket"]) == ("hour", "2026-03-10 14:00")
    for start in (date(2026, 3, 8), None):
        longer = await user_usage.get_user_usage(users["alice"], start, date(2026, 3, 10), now=NOW)
        assert (longer["bucket"], longer["series"][0]["bucket"]) == ("day", "2026-03-10")


@pytest.mark.anyio
async def test_previous_period_covers_the_same_elapsed_time(users):
    a, k = users["alice"], users["laptop"]
    await _log(a, k, "2026-03-11 09:00:00")
    await _log(a, k, "2026-03-10 09:59:59")
    await _log(a, k, "2026-03-10 10:00:00")  # hier, mais plus tard que « maintenant »

    today = await user_usage.get_user_usage(a, date(2026, 3, 11), now=NOW)
    assert today["totals"]["request_count"] == 1
    assert today["previous"]["request_count"] == 1
    assert today["previous"]["to_time"] == "2026-03-10 10:00:00"

    # Une période close se compare à la période pleine qui la précède.
    closed = await user_usage.get_user_usage(a, date(2026, 3, 11), date(2026, 3, 11),
                                             now=NOW.replace(day=20))
    assert closed["previous"]["request_count"] == 2


@pytest.mark.anyio
async def test_no_comparison_when_unbounded_or_already_purged(users):
    a = users["alice"]
    assert (await user_usage.get_user_usage(a, now=NOW))["previous"] is None
    start = date(2026, 3, 5)
    purged = await user_usage.get_user_usage(a, start, retention_days=10, now=NOW)
    assert purged["previous"] is None
    # Contrôle positif : la même période est comparée quand la rétention la couvre.
    kept = await user_usage.get_user_usage(a, start, retention_days=30, now=NOW)
    assert kept["previous"] is not None


@pytest.mark.anyio
async def test_peak_rpm_is_a_sliding_window_on_arrival_time(users):
    a, k = users["alice"], users["laptop"]
    # Arrivées à 08:00:40, 08:00:50, 08:01:10 : jamais plus de 2 par minute
    # d'horloge, mais 3 sur 60 s glissantes. La dernière finit bien plus tard.
    await _log(a, k, "2026-03-10 08:00:40")
    await _log(a, k, "2026-03-10 08:00:50")
    await _log(a, k, "2026-03-10 08:06:10", duration=300_000)
    # Exactement 60 s après la première : hors de sa fenêtre.
    await _log(a, k, "2026-03-10 08:01:40")

    stats = await user_usage.get_user_usage(a, date(2026, 3, 1), now=NOW)
    assert stats["peak_rpm"] == 3
    assert stats["series"][0]["peak_rpm"] == 3
    assert stats["peak_rpm_at"].startswith("2026-03-10 08:01:")


@pytest.mark.anyio
async def test_latency_ignores_failures_and_uses_nearest_rank(users):
    a, k = users["alice"], users["laptop"]
    for i in range(1, 101):
        await _log(a, k, "2026-03-10 08:00:00", duration=i, ttft_ms=i * 2)
    for _ in range(50):
        await _log(a, k, "2026-03-10 09:00:00", duration=0, status=429)

    stats = await user_usage.get_user_usage(a, now=NOW)
    assert stats["duration_ms"] == {"p50": 50, "p95": 95, "p99": 99}
    assert stats["ttft_ms"]["p95"] == 190


@pytest.mark.anyio
async def test_speed_and_cache_only_count_measured_requests(users):
    a, k = users["alice"], users["laptop"]
    await _log(a, k, "2026-03-10 08:00:00", prompt=100, completion=50,
               predicted_ms=1000, cached_tokens=25)
    await _log(a, k, "2026-03-10 08:01:00", prompt=900, completion=900)  # runtime muet
    totals = (await user_usage.get_user_usage(a, now=NOW))["totals"]
    assert totals["tokens_per_second"] == 50
    assert totals["cache_hit_ratio"] == 0.25


@pytest.mark.anyio
async def test_empty_account_returns_zeros_not_an_error(users):
    stats = await user_usage.get_user_usage(users["alice"], date(2026, 3, 1), now=NOW)
    assert stats["totals"]["request_count"] == 0 and stats["totals"]["total_tokens"] == 0
    assert stats["duration_ms"] == {"p50": None, "p95": None, "p99": None}
    assert (stats["peak_rpm"], stats["peak_rpm_at"], stats["series"]) == (0, None, [])


@pytest.mark.anyio
async def test_quota_window_does_not_follow_the_requested_period(users):
    a, k = users["alice"], users["laptop"]
    await _log(a, k, "2026-03-10 08:00:00", prompt=1, completion=0)
    await _log(a, k, "2026-02-20 08:00:00", prompt=10, completion=0)
    await _log(a, k, "2026-01-01 08:00:00", prompt=100, completion=0)
    stats = await user_usage.get_user_usage(a, date(2026, 1, 1), date(2026, 1, 1), now=NOW)
    assert stats["totals"]["total_tokens"] == 100
    assert stats["quota"] == {"used_30d": 11, "used_7d": 1}


@pytest.mark.anyio
async def test_route_auth_validation_and_live_limits(users, monkeypatch):
    limiter = rate_limiter.SlidingWindowRateLimiter()
    monkeypatch.setattr(rate_limiter, "_limiter", limiter)
    monkeypatch.setattr(rate_limiter, "_in_flight_tokens", {users["alice"]: 42})
    await limiter.is_allowed(users["alice"], 30)
    await limiter.is_allowed(users["bob"], 30)
    await _log(users["alice"], users["laptop"], "2026-03-10 08:00:00")

    headers = {"Authorization": f"Bearer {settings.admin_secret}"}
    transport = httpx.ASGITransport(app=main.app)
    url = "/admin/users/alice/usage"
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        assert (await client.get(url)).status_code in (401, 403)
        assert (await client.get("/admin/users/ghost/usage", headers=headers)).status_code == 404
        for bad in ("?from_date=hier", "?from_date=2026-03-10&to_date=2026-03-01"):
            assert (await client.get(url + bad, headers=headers)).status_code == 422

        body = (await client.get(url, headers=headers)).json()

    assert body["rate"] == {"rpm_limit": 30, "current_rpm": 1, "peak_rpm": 1,
                            "peak_rpm_at": "2026-03-10 08:00:00"}
    assert body["quota"]["monthly_token_limit"] == 1000
    assert body["quota"]["in_flight_tokens"] == 42
    # Le préfixe identifie la clé ; ni le hash ni la clé brute ne sortent.
    assert body["by_key"][0]["key_prefix"].startswith("llmgw-")
    assert "key_hash" not in body["by_key"][0]
    # Consulter les statistiques ne consomme pas le débit de l'utilisateur.
    assert limiter.current_count(users["alice"]) == 1


@pytest.mark.anyio
async def test_unbounded_fleet_reference_is_capped_to_recent_window(users):
    """Sans `from_date`, la référence de flotte se limite aux 90 derniers jours."""
    import insights_cache

    insights_cache.reset()
    a, b = users["alice"], users["bob"]
    # Deux lignes anciennes chez bob (> 90 j avant NOW) et une ligne récente chez alice.
    await _log(b, users["other"], "2025-10-01 08:00:00", ttft_ms=9999, duration=10_000)
    await _log(b, users["other"], "2025-10-02 08:00:00", ttft_ms=9999, duration=10_000)
    await _log(a, users["laptop"], "2026-03-10 08:00:00", ttft_ms=100, duration=500)

    all_time = await user_usage.get_user_usage(a, now=NOW)
    assert all_time["insights"]["fleet"]["ttft_p50"] == 100

    # Contrôle positif : une borne `from_date` explicite couvre bien les anciennes lignes.
    explicit = await user_usage.get_user_usage(a, date(2025, 9, 1), date(2026, 3, 11), now=NOW)
    assert explicit["insights"]["fleet"]["ttft_p50"] == 9999
