"""
Bornes de date des rapports d'usage (`/admin/usage`, `/admin/usage/summary`,
`/admin/usage/daily`).

Défaut corrigé : `to_date=2025-01-31` était comparé tel quel aux horodatages
« 2025-01-31 10:00:00 » (comparaison de chaînes), si bien que toute la journée
de fin était exclue — un export mensuel du 1er au 31 perdait le 31.
"""
from __future__ import annotations

import pytest

import database as db
from config import settings


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "usage_dates.db")


async def _seed() -> None:
    await db.init_db()
    user = await db.create_user(username="alice")
    _, key = await db.create_api_key(user["id"], name="k")
    for i, stamp in enumerate(
        ("2025-01-30 23:59:59", "2025-01-31 00:00:00", "2025-01-31 18:30:00", "2025-02-01 00:00:00")
    ):
        await db.log_usage(user["id"], key["id"], "m", 10, 5, 1, 200, f"req-{i}")
        async with db.get_db() as conn:
            await conn.execute(
                "UPDATE usage_log SET timestamp = ? WHERE request_id = ?", (stamp, f"req-{i}")
            )
            await conn.commit()


@pytest.mark.anyio
async def test_bare_end_date_includes_the_whole_day(temp_db):
    await _seed()
    rows = await db.get_usage_report(from_date="2025-01-31", to_date="2025-01-31")
    assert sorted(r["timestamp"] for r in rows) == ["2025-01-31 00:00:00", "2025-01-31 18:30:00"]
    summary = await db.get_usage_summary(from_date="2025-01-31", to_date="2025-01-31")
    assert [s["request_count"] for s in summary] == [2]


@pytest.mark.anyio
async def test_end_datetime_stays_an_exact_bound(temp_db):
    await _seed()
    rows = await db.get_usage_report(to_date="2025-01-31 00:00:00")
    # Contrôle positif : la borne précise garde la ligne égale, exclut la suivante.
    assert sorted(r["timestamp"] for r in rows) == ["2025-01-30 23:59:59", "2025-01-31 00:00:00"]


async def _log(user_id: int, key_id: int, model: str, stamp: str, rid: str, status: int = 200) -> None:
    await db.log_usage(user_id, key_id, model, 10, 5, 1, status, rid)
    async with db.get_db() as conn:
        await conn.execute("UPDATE usage_log SET timestamp = ? WHERE request_id = ?", (stamp, rid))
        await conn.commit()


@pytest.mark.anyio
async def test_daily_groups_by_day_and_model_with_filters(temp_db):
    await db.init_db()
    alice = await db.create_user(username="alice")
    bob = await db.create_user(username="bob")
    _, ka = await db.create_api_key(alice["id"], name="k")
    _, kb = await db.create_api_key(bob["id"], name="k")
    await _log(alice["id"], ka["id"], "m1", "2025-01-31 08:00:00", "a1")
    await _log(alice["id"], ka["id"], "m1", "2025-01-31 23:59:59", "a2", status=500)
    await _log(alice["id"], ka["id"], "m2", "2025-01-31 12:00:00", "a3")
    await _log(alice["id"], ka["id"], "m1", "2025-02-01 00:00:00", "a4")
    await _log(bob["id"], kb["id"], "m1", "2025-01-31 09:00:00", "b1")

    rows = await db.get_usage_daily(user_id=alice["id"], to_date="2025-01-31")
    assert [(r["day"], r["model"], r["request_count"], r["error_count"]) for r in rows] == [
        ("2025-01-31", "m1", 2, 1),
        ("2025-01-31", "m2", 1, 0),
    ]
    assert rows[0]["prompt_tokens"] == 20 and rows[0]["completion_tokens"] == 10
    assert rows[0]["total_tokens"] == 30

    # Contrôle positif : sans filtre utilisateur, bob et le 1er février reviennent.
    everyone = await db.get_usage_daily()
    assert sum(r["request_count"] for r in everyone) == 5
    assert {r["day"] for r in everyone} == {"2025-01-31", "2025-02-01"}


@pytest.mark.anyio
async def test_daily_route_requires_admin_and_known_user(temp_db):
    import httpx

    import main

    await db.init_db()
    headers = {"Authorization": f"Bearer {settings.admin_secret}"}
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        assert (await client.get("/admin/usage/daily")).status_code in (401, 403)
        assert (await client.get("/admin/usage/daily", headers=headers)).json() == []
        unknown = await client.get("/admin/usage/daily?username=ghost", headers=headers)
        assert unknown.status_code == 404
