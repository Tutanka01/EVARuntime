"""
`live_stats` : refus agrégés en mémoire puis en base, compteurs instantanés.

Couvre l'agrégation d'une rafale en une ligne, le vocabulaire fermé, la borne
mémoire sans perte de compte, l'échec d'écriture (rien de perdu, rien de compté
deux fois), le cycle start/stop sur plusieurs boucles, et les fenêtres
glissantes.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time

import pytest

import background
import database as db
import live_stats
import rate_limiter
from config import Settings, settings


@pytest.fixture
async def stats_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "live-stats.db")
    await db.init_db()
    return settings.db_path


@pytest.fixture
def clock(monkeypatch):
    """Horloges pilotées : `clock[0]` monotone, `clock[1]` murale (UTC)."""
    now = [10_000.0, 1_766_750_400.0]  # 2025-12-26 12:00:00 UTC
    monkeypatch.setattr(live_stats, "_clock", lambda: now[0])
    monkeypatch.setattr(live_stats, "_wall_clock", lambda: now[1])
    return now


def _rows() -> list[tuple]:
    conn = sqlite3.connect(settings.db_path)
    try:
        return conn.execute(
            "SELECT minute, reason, status, model, endpoint, user_id, count "
            "FROM refusals ORDER BY 1, 2, 3, 4, 5, 6"
        ).fetchall()
    finally:
        conn.close()


# ── Agrégation et écriture ────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_burst_of_refusals_is_one_row(stats_db, clock):
    for _ in range(5_000):
        live_stats.record_refusal("auth_invalid", 401, endpoint="chat")
    assert await live_stats.flush()
    assert _rows() == [("2025-12-26 12:00", "auth_invalid", 401, "", "chat", 0, 5_000)]


@pytest.mark.anyio
async def test_second_flush_adds_to_the_same_minute(stats_db, clock):
    live_stats.record_refusal("quota", 429, endpoint="chat", user_id=7)
    await live_stats.flush()
    live_stats.record_refusal("quota", 429, endpoint="chat", user_id=7)
    live_stats.record_refusal("quota", 429, endpoint="chat", user_id=7)
    await live_stats.flush()
    await live_stats.flush()  # rien en attente : aucun effet
    clock[1] += 60
    live_stats.record_refusal("quota", 429, endpoint="chat", user_id=7)
    await live_stats.flush()
    assert [(r[0], r[6]) for r in _rows()] == [
        ("2025-12-26 12:00", 3), ("2025-12-26 12:01", 1),
    ]


@pytest.mark.anyio
async def test_vocabulary_is_closed(stats_db, clock):
    live_stats.record_refusal("inventée", 500, endpoint="/admin/x", user_id="u1")  # type: ignore[arg-type]
    live_stats.record_refusal("queue_full", 503, endpoint="chat", user_id=True)
    await live_stats.flush()
    assert _rows() == [
        ("2025-12-26 12:00", "internal", 500, "", "", 0, 1),
        ("2025-12-26 12:00", "queue_full", 503, "", "chat", 0, 1),
    ]


@pytest.mark.anyio
async def test_failed_write_keeps_counts_and_never_doubles(
    stats_db, clock, monkeypatch, caplog,
):
    """Échec au COMMIT, après les INSERT : la transaction est annulée, le lot remis en mémoire."""
    real_get_db = db.get_db
    failing = [True]

    class _Broken:
        def __init__(self) -> None:
            self._ctx = real_get_db()

        async def __aenter__(self):
            conn = await self._ctx.__aenter__()
            if failing[0]:
                async def _refuse() -> None:
                    raise sqlite3.OperationalError("database is locked")

                conn.commit = _refuse
            return conn

        async def __aexit__(self, *exc):
            return await self._ctx.__aexit__(*exc)

    monkeypatch.setattr(live_stats.db, "get_db", _Broken)
    caplog.set_level(logging.WARNING, logger="live_stats")

    live_stats.record_refusal("rate_limit", 429, endpoint="chat", user_id=3)
    assert not await live_stats.flush()
    live_stats.record_refusal("rate_limit", 429, endpoint="chat", user_id=3)
    assert not await live_stats.flush()
    assert _rows() == []
    assert len(caplog.records) == 1, "une ligne par panne, pas une par tentative"

    failing[0] = False
    assert await live_stats.flush()
    assert [r[6] for r in _rows()] == [2]


@pytest.mark.anyio
async def test_refusal_recorded_during_a_write_is_kept(stats_db, clock, monkeypatch):
    """Un refus compté pendant l'écriture du lot n'est ni perdu ni écrasé par la remise en mémoire."""
    class _FailLate:
        async def __aenter__(self):
            live_stats.record_refusal("quota", 429, endpoint="chat", user_id=1)
            raise sqlite3.OperationalError("disk I/O error")

        async def __aexit__(self, *exc):
            return False

    live_stats.record_refusal("quota", 429, endpoint="chat", user_id=1)
    with monkeypatch.context() as patch:
        patch.setattr(live_stats.db, "get_db", _FailLate)
        assert not await live_stats.flush()
    assert await live_stats.flush()
    assert [r[6] for r in _rows()] == [2]


@pytest.mark.anyio
async def test_key_count_is_bounded_and_nothing_is_lost(stats_db, clock, monkeypatch):
    monkeypatch.setattr(live_stats, "_MAX_PENDING_KEYS", 10)
    monkeypatch.setattr(live_stats, "_MAX_FOLDED_KEYS", 3)
    total = 0
    for minute in range(20):
        for user_id in range(1, 21):
            live_stats.record_refusal("rate_limit", 429, endpoint="chat", user_id=user_id)
            total += 1
        clock[1] += 60
    pending = live_stats._stats.pending
    assert len(pending) <= 10 + 3 + 1  # + une clé de dernier recours par (raison, statut)
    assert sum(pending.values()) == total
    # Repli : le détail disparaît, la raison et le statut restent.
    assert any(key[1:] == ("rate_limit", 429, "", "", 0) for key in pending)

    # La remise en mémoire d'un lot respecte la même borne.
    batch = live_stats._stats.take_pending()
    live_stats._stats.restore(batch)
    assert sum(live_stats._stats.pending.values()) == total
    assert len(live_stats._stats.pending) <= 10 + 3 + 1

    await live_stats.flush()
    assert sum(r[6] for r in _rows()) == total


# ── Cycle de vie ──────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_periodic_flush_then_final_flush_on_stop(stats_db, monkeypatch):
    monkeypatch.setattr(live_stats, "FLUSH_INTERVAL_SECONDS", 0.02)
    live_stats.start()
    first = live_stats._flusher
    live_stats.start()
    assert live_stats._flusher is first, "start() est idempotent sur une même boucle"

    live_stats.record_refusal("bad_request", 400, endpoint="chat")
    for _ in range(200):
        if _rows():
            break
        await asyncio.sleep(0.01)
    assert [r[6] for r in _rows()] == [1], "écrit par la boucle, sans stop()"

    monkeypatch.setattr(live_stats, "FLUSH_INTERVAL_SECONDS", 60)
    live_stats.record_refusal("quota", 429, endpoint="chat")
    await live_stats.stop()
    assert sum(r[6] for r in _rows()) == 2
    assert first.task.done() and not first.task.cancelled()
    await live_stats.stop()  # idempotent


def test_lifespan_can_restart_on_another_loop(tmp_path, monkeypatch):
    """TestClient relance le lifespan sur une boucle neuve, parfois sans stop()."""
    monkeypatch.setattr(settings, "db_path", tmp_path / "loops.db")
    asyncio.run(db.init_db())

    async def _abandoned() -> None:
        live_stats.start()
        live_stats.record_refusal("quota", 429)

    async def _full() -> None:
        live_stats.start()
        assert live_stats._flusher.loop is asyncio.get_running_loop()
        live_stats.record_refusal("quota", 429)
        await live_stats.stop()

    asyncio.run(_abandoned())
    asyncio.run(_full())
    asyncio.run(_full())
    assert sum(r[6] for r in _rows()) == 3


@pytest.mark.anyio
async def test_stop_survives_an_unavailable_database(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "absent" / "x.db")
    live_stats.start()
    live_stats.record_refusal("quota", 429)
    await live_stats.stop()
    assert sum(live_stats._stats.pending.values()) == 1


# ── Compteurs instantanés ─────────────────────────────────────────────────────

def test_rates_slide_over_sixty_seconds(clock):
    for _ in range(3):
        live_stats.note_arrival()
    live_stats.record_refusal("quota", 429)
    clock[0] += 30
    live_stats.note_arrival()
    snap = live_stats.snapshot()
    assert (snap["requests_per_minute"], snap["refusals_per_minute"]) == (4, 1)
    clock[0] += 30  # les premières arrivées ont 60 s
    snap = live_stats.snapshot()
    assert (snap["requests_per_minute"], snap["refusals_per_minute"]) == (1, 0)
    clock[0] += 3_600
    assert live_stats.snapshot()["requests_per_minute"] == 0


def test_in_flight_ticket_is_idempotent_and_survives_reset():
    ticket = live_stats.track(1)
    other = live_stats.track(1)
    ticket.mark_streaming()
    ticket.mark_streaming()
    snap = live_stats.snapshot()
    assert (snap["in_flight"], snap["streaming"], snap["active_users_5m"]) == (2, 1, 1)
    ticket.close()
    ticket.close()
    ticket.mark_streaming()  # trop tard : sans effet
    snap = live_stats.snapshot()
    assert (snap["in_flight"], snap["streaming"]) == (1, 0)

    live_stats.reset()
    other.close()
    assert live_stats.snapshot()["in_flight"] == 0


def test_active_users_window_and_long_streams(clock, monkeypatch):
    live_stats.track(1).close()
    long_stream = live_stats.track(2)
    clock[0] += 301
    assert live_stats.snapshot()["active_users_5m"] == 1, "seul le stream en cours reste actif"
    long_stream.close()
    assert live_stats.snapshot()["active_users_5m"] == 1, "sa fin vaut activité"
    clock[0] += 301
    assert live_stats.snapshot()["active_users_5m"] == 0

    monkeypatch.setattr(live_stats, "_MAX_ACTIVE_USERS", 5)
    for user_id in range(50):
        live_stats.track(user_id).close()
    assert len(live_stats._stats.recent_users) == 5


def test_reserved_tokens_come_from_the_rate_limiter():
    lease = rate_limiter.QuotaLease(
        user_id=1, monthly_limit=100, base_used=0, base_logged=0,
        prompt_estimate=10, initial_reserved=40,
    )
    assert live_stats.snapshot()["reserved_tokens"] == 40
    lease.release()
    assert live_stats.snapshot()["reserved_tokens"] == 0


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        ({"path": "/v1/chat/completions"}, "chat"),
        ({"path": "/llm/v1/chat/completions", "root_path": "/llm"}, "chat"),
        ({"path": "/llm/v1/chat/completions", "root_path": "/llm/"}, "chat"),
        ({"path": "/v1/chat/completions", "root_path": "/llm"}, "chat"),
        ({"path": "/v1/embeddings", "root_path": "/"}, "embeddings"),
        ({"path": "/llm-other/v1/chat/completions", "root_path": "/llm"}, ""),
        ({"path": "/llm/v1/models", "root_path": "/llm"}, ""),
        ({}, ""),
    ],
)
def test_endpoint_for_scope_strips_root_path(scope, expected):
    assert live_stats.endpoint_for_scope(scope) == expected


# ── Drain borné des tâches fire-and-forget (`background.drain_pending`) ──────

# ACC-002 : les lignes d'usage planifiées en fire-and-forget juste avant le
# SIGTERM pouvaient être perdues au redémarrage — rien ne drainait `_tasks`.
# Le lifespan attend maintenant (borné) leur achèvement après le déchargement
# des modèles et avant la fermeture du client HTTP/DB :
#   - tâches déjà terminées → retour 0 ;
#   - tâche bloquée → attente bornée par le deadline, tâche NON annulée ;
#   - deadline 0 ou registre vide → retour immédiat.
# Le bloc porte aussi la validation du réglage `SHUTDOWN_BACKGROUND_FLUSH_SECONDS`.

@pytest.fixture
def _isolate_task_registry():
    """Isole le registre global `_tasks` entre les tests."""
    background._tasks.clear()
    yield
    background._tasks.clear()


@pytest.mark.anyio
async def test_drain_returns_zero_when_pending_tasks_complete(_isolate_task_registry):
    """Les tâches en vol s'achèvent dans le délai → drain retourne 0."""

    async def rapide() -> None:
        await asyncio.sleep(0)

    background.fire_and_forget(rapide(), name="usage-rapide")

    assert await background.drain_pending(1.0) == 0


@pytest.mark.anyio
async def test_drain_is_bounded_when_a_task_never_completes(_isolate_task_registry):
    """
    Une tâche bloquée au-delà du deadline borne l'attente : drain retourne 1
    (tâche toujours en cours, NON annulée), en nettement moins que
    deadline + 1 s — le flush ne doit jamais bloquer un arrêt.
    """
    event = asyncio.Event()  # jamais levé

    async def bloquee() -> None:
        await event.wait()

    task = background.fire_and_forget(bloquee(), name="usage-bloquee")
    try:
        start = time.monotonic()
        remaining = await background.drain_pending(0.2)
        elapsed = time.monotonic() - start

        assert remaining == 1
        assert elapsed < 0.2 + 1.0
        assert not task.done(), "le drain ne doit pas annuler les tâches restantes"
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.anyio
async def test_drain_with_zero_deadline_returns_immediately(_isolate_task_registry):
    """`0` = pas d'attente : retour immédiat avec le compte des tâches en vol."""
    event = asyncio.Event()  # jamais levé

    async def bloquee() -> None:
        await event.wait()

    task = background.fire_and_forget(bloquee(), name="usage-bloquee")
    try:
        start = time.monotonic()
        remaining = await background.drain_pending(0)
        elapsed = time.monotonic() - start

        assert remaining == 1
        assert elapsed < 0.5
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.anyio
async def test_drain_empty_registry_returns_zero(_isolate_task_registry):
    """Aucune tâche en vol → 0, quel que soit le deadline."""
    assert await background.drain_pending(1.0) == 0


def _settings(monkeypatch, **env: str) -> Settings:
    """Construit un Settings depuis de vraies variables d'environnement."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)


def test_shutdown_background_flush_negatif_refuse(monkeypatch):
    with pytest.raises(Exception, match="shutdown_background_flush_seconds"):
        _settings(monkeypatch, SHUTDOWN_BACKGROUND_FLUSH_SECONDS="-1")


def test_shutdown_background_flush_default_et_zero_legaux(monkeypatch):
    # Défaut 5.0 ; 0 = pas d'attente, valeur légale.
    assert Settings(_env_file=None).shutdown_background_flush_seconds == 5.0
    assert _settings(monkeypatch, SHUTDOWN_BACKGROUND_FLUSH_SECONDS="0") \
        .shutdown_background_flush_seconds == 0.0

