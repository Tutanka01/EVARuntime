"""
Bornes de date des rapports d'usage (`/admin/usage`, `/admin/usage/summary`).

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
