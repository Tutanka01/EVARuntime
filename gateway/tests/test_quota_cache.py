"""
Total de quota en mémoire (`database.tokens_used_for_quota`).

Le contrôle de quota sommait 30 jours d'usage dans SQLite à CHAQUE requête
d'un compte limité, avant l'appel au modèle (14 ms pour 800 000 lignes). Le
total est désormais relu au plus une fois par TTL et augmenté par chaque
`log_usage`. Ces tests vérifient qu'il ne peut jamais sous-estimer la
consommation — le quota n'est jamais assoupli — et qu'il se réaligne sur la
base à l'échéance.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

import database as db
import rate_limiter
from config import settings


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "quota.db")
    db.reset_quota_cache()
    yield
    db.reset_quota_cache()


@pytest.fixture
def sum_calls(monkeypatch) -> list[int]:
    """Compte les sommes SQLite réellement exécutées."""
    calls: list[int] = []
    real = db.tokens_used_last_30_days

    async def _counting(user_id: int) -> int:
        calls.append(user_id)
        return await real(user_id)

    monkeypatch.setattr(db, "tokens_used_last_30_days", _counting)
    return calls


async def _user(limit: int = 1000) -> tuple[dict, dict]:
    await db.init_db()
    user = await db.create_user("quota", monthly_token_limit=limit)
    _raw, key = await db.create_api_key(user["id"])
    return user, key


@pytest.mark.anyio
async def test_quota_is_read_once_then_served_from_memory(temp_db, sum_calls) -> None:
    user, key = await _user()
    await db.log_usage(user["id"], key["id"], "m", 10, 5, 1, 200, "r0")

    assert await db.tokens_used_for_quota(user["id"]) == 15
    assert await db.tokens_used_for_quota(user["id"]) == 15
    assert sum_calls == [user["id"]], "une seule somme SQLite"


@pytest.mark.anyio
async def test_logged_usage_is_added_without_rereading(temp_db, sum_calls) -> None:
    user, key = await _user()
    assert await db.tokens_used_for_quota(user["id"]) == 0

    await db.log_usage(user["id"], key["id"], "m", 100, 20, 1, 200, "r1")
    await db.log_usage(user["id"], key["id"], "m", 3, 0, 1, 200, "r2")

    assert await db.tokens_used_for_quota(user["id"]) == 123
    assert len(sum_calls) == 1
    # Contrôle : la base dit la même chose.
    assert await db.tokens_used_last_30_days(user["id"]) == 123


@pytest.mark.anyio
async def test_total_is_reread_after_ttl(temp_db, sum_calls, monkeypatch) -> None:
    user, key = await _user()
    assert await db.tokens_used_for_quota(user["id"]) == 0
    # Écriture hors de ce processus (CLI) : invisible jusqu'à l'échéance.
    async with db.get_db() as conn:
        await conn.execute(
            "INSERT INTO usage_log (user_id, api_key_id, model, prompt_tokens, "
            "completion_tokens, total_tokens, duration_ms, status_code) "
            "VALUES (?, ?, 'm', 40, 0, 40, 1, 200)",
            (user["id"], key["id"]),
        )
        await conn.commit()
    assert await db.tokens_used_for_quota(user["id"]) == 0

    monkeypatch.setattr(db, "QUOTA_CACHE_TTL_SECONDS", 0.0)
    assert await db.tokens_used_for_quota(user["id"]) == 40
    assert len(sum_calls) == 2


@pytest.mark.anyio
async def test_usage_written_during_a_reread_is_never_lost(temp_db, monkeypatch) -> None:
    """
    Une ligne écrite pendant la relecture peut manquer à la somme : elle est
    rajoutée. Ici la somme est figée AVANT l'écriture, le total doit l'inclure.
    """
    user, key = await _user()
    real = db.tokens_used_last_30_days
    reading = asyncio.Event()
    release = asyncio.Event()

    async def _slow_sum(user_id: int) -> int:
        total = await real(user_id)
        reading.set()
        await release.wait()
        return total

    monkeypatch.setattr(db, "tokens_used_last_30_days", _slow_sum)
    reader = asyncio.create_task(db.tokens_used_for_quota(user["id"]))
    await reading.wait()
    await db.log_usage(user["id"], key["id"], "m", 50, 0, 1, 200, "r3")
    release.set()

    assert await reader == 50
    assert await db.tokens_used_for_quota(user["id"]) == 50


@pytest.mark.anyio
async def test_rate_limiter_blocks_as_soon_as_logged_usage_exceeds_limit(
    temp_db, sum_calls,
) -> None:
    """Le quota tombe dès la ligne qui le dépasse, sans attendre une relecture."""
    user, key = await _user(limit=100)
    principal = {
        "user_id": user["id"], "key_id": key["id"], "username": "quota",
        "rpm_limit": 0, "monthly_token_limit": 100,
    }
    assert await rate_limiter.check_rate_limit(user=principal) is principal

    await db.log_usage(user["id"], key["id"], "m", 90, 10, 1, 200, "r4")

    with pytest.raises(HTTPException) as exc_info:
        await rate_limiter.check_rate_limit(user=principal)
    assert exc_info.value.status_code == 429
    assert len(sum_calls) == 1


@pytest.mark.anyio
async def test_retention_deletion_forgets_totals(temp_db) -> None:
    user, key = await _user()
    await db.log_usage(user["id"], key["id"], "m", 7, 0, 1, 200, "r5")
    assert await db.tokens_used_for_quota(user["id"]) == 7
    async with db.get_db() as conn:
        await conn.execute(
            "UPDATE usage_log SET timestamp = datetime('now', '-400 days')"
        )
        await conn.commit()

    assert await db.delete_usage_older_than(365) == 1
    assert await db.tokens_used_for_quota(user["id"]) == 0


@pytest.mark.anyio
async def test_retention_during_a_reread_never_underestimates(temp_db, monkeypatch) -> None:
    """
    La rétention supprime des lignes pendant qu'une relecture attend sa somme.
    Le rattrapage des écritures concurrentes ne doit pas devenir négatif.
    """
    user, key = await _user()
    for i in range(3):
        await db.log_usage(user["id"], key["id"], "m", 500, 0, 1, 200, f"r{i}")
    async with db.get_db() as conn:
        await conn.execute(
            "INSERT INTO usage_log (user_id, api_key_id, model, prompt_tokens, "
            "completion_tokens, total_tokens, duration_ms, status_code, timestamp) "
            "VALUES (?, ?, 'm', 9, 0, 9, 1, 200, datetime('now', '-400 days'))",
            (user["id"], key["id"]),
        )
        await conn.commit()

    real = db.tokens_used_last_30_days
    reading = asyncio.Event()
    release = asyncio.Event()

    async def _slow_sum(user_id: int) -> int:
        total = await real(user_id)
        reading.set()
        await release.wait()
        return total

    monkeypatch.setattr(db, "tokens_used_last_30_days", _slow_sum)
    reader = asyncio.create_task(db.tokens_used_for_quota(user["id"]))
    await reading.wait()
    assert await db.delete_usage_older_than(365) == 1
    release.set()

    assert await reader == 1500
    assert await db.tokens_used_for_quota(user["id"]) == 1500
