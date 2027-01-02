"""
Tests des durcissements sécurité :
  - require_admin : fail-closed sur secret placeholder, comparaison correcte
  - quota mensuel de tokens (monthly_token_limit) appliqué à la requête
  - lookup_key : expiration parsée en datetime (formats ISO variés, fail-closed)
  - validation du body JSON dans proxy_request
  - le moniteur d'inactivité ne décharge jamais un modèle pinné
"""
from __future__ import annotations

import asyncio
import time

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient

import auth
import database as db
import main
import rate_limiter
from config import settings
from rate_limiter import check_rate_limit
from server_manager import ModelState, ServerManager


# ── require_admin ─────────────────────────────────────────────────────────────

def test_admin_route_rejects_wrong_secret():
    client = TestClient(main.app)
    response = client.get(
        "/admin/cluster", headers={"Authorization": "Bearer mauvais-secret"}
    )
    assert response.status_code == 403


def test_admin_route_accepts_correct_secret():
    client = TestClient(main.app)
    response = client.get(
        "/admin/cluster",
        headers={"Authorization": f"Bearer {settings.admin_secret}"},
    )
    assert response.status_code == 200


def test_admin_routes_disabled_with_placeholder_secret(monkeypatch):
    """Fail-closed : un ADMIN_SECRET laissé à sa valeur d'exemple désactive /admin."""
    monkeypatch.setattr(settings, "admin_secret", "CHANGE_ME_ADMIN_SECRET")
    client = TestClient(main.app)
    # Même en présentant la valeur placeholder « correcte », l'accès est refusé.
    response = client.get(
        "/admin/cluster",
        headers={"Authorization": "Bearer CHANGE_ME_ADMIN_SECRET"},
    )
    assert response.status_code == 503


def test_admin_routes_disabled_with_empty_secret(monkeypatch):
    monkeypatch.setattr(settings, "admin_secret", "")
    client = TestClient(main.app)
    response = client.get("/admin/cluster", headers={"Authorization": "Bearer "})
    assert response.status_code in (403, 503)


@pytest.mark.parametrize(
    "secret_faible", ["password", "12345678", "a" * 31]
)
def test_admin_routes_disabled_with_weak_secret(monkeypatch, secret_faible):
    """
    Fail-closed : un ADMIN_SECRET trivial ou trop court désactive /admin, comme
    un placeholder. « password » n'est pas un CHANGE_ME : il passait avant le
    durcissement (audit 2026-08-28, ISSUE 2).
    """
    monkeypatch.setattr(settings, "admin_secret", secret_faible)
    client = TestClient(main.app)
    # Même en présentant la valeur faible « correcte », l'accès est refusé.
    response = client.get(
        "/admin/cluster",
        headers={"Authorization": f"Bearer {secret_faible}"},
    )
    assert response.status_code == 503


def test_admin_secret_exactly_32_chars_is_accepted(monkeypatch):
    """
    Contrôle positif : le garde porte bien sur la longueur et pas au-delà —
    32 caractères exactement suffisent et la route redevient accessible.
    """
    secret = "a" * 32
    monkeypatch.setattr(settings, "admin_secret", secret)
    client = TestClient(main.app)
    response = client.get(
        "/admin/cluster", headers={"Authorization": f"Bearer {secret}"}
    )
    assert response.status_code == 200


# ── Quota mensuel ─────────────────────────────────────────────────────────────

def _user(monthly_limit: int) -> dict:
    return {
        "user_id": 42,
        "key_id": 1,
        "username": "test",
        "rpm_limit": 1000,
        "monthly_token_limit": monthly_limit,
    }


@pytest.mark.anyio
async def test_monthly_quota_blocks_when_exhausted(monkeypatch):
    async def fake_usage(user_id: int) -> int:
        return 500_000

    monkeypatch.setattr(rate_limiter.db, "tokens_used_for_quota", fake_usage)

    with pytest.raises(HTTPException) as exc_info:
        await check_rate_limit(user=_user(monthly_limit=100_000))

    assert exc_info.value.status_code == 429
    assert "Quota de tokens" in exc_info.value.detail["error"]["message"]
    assert "Retry-After" not in (exc_info.value.headers or {})


@pytest.mark.anyio
async def test_monthly_quota_allows_under_limit(monkeypatch):
    async def fake_usage(user_id: int) -> int:
        return 50_000

    monkeypatch.setattr(rate_limiter.db, "tokens_used_for_quota", fake_usage)

    user = await check_rate_limit(user=_user(monthly_limit=100_000))
    assert user["user_id"] == 42


@pytest.mark.anyio
async def test_monthly_quota_zero_means_unlimited(monkeypatch):
    async def fail_if_called(user_id: int) -> int:
        raise AssertionError("ne doit pas interroger la DB quand le quota est illimité")

    monkeypatch.setattr(rate_limiter.db, "tokens_used_for_quota", fail_if_called)

    user = await check_rate_limit(user=_user(monthly_limit=0))
    assert user["user_id"] == 42


# ── lookup_key : expiration ───────────────────────────────────────────────────

@pytest.fixture
def file_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "test.db")


async def _create_user_with_key(expires_at: str | None) -> str:
    await db.init_db()
    user = await db.create_user(username=f"u-{time.monotonic_ns()}")
    raw_key, _ = await db.create_api_key(user["id"], name="t", expires_at=expires_at)
    return raw_key


@pytest.mark.anyio
async def test_lookup_key_accepts_future_expiry(file_db):
    raw = await _create_user_with_key("2099-01-01T00:00:00+00:00")
    assert await db.lookup_key(raw) is not None


@pytest.mark.anyio
async def test_lookup_key_rejects_past_expiry_date_only_format(file_db):
    """Format « date seule » (2020-01-01) — la comparaison lexicale échouait ici."""
    raw = await _create_user_with_key("2020-01-01")
    assert await db.lookup_key(raw) is None


@pytest.mark.anyio
async def test_lookup_key_rejects_invalid_expiry_format(file_db):
    """Fail-closed : format invalide → clé considérée expirée."""
    raw = await _create_user_with_key("pas-une-date")
    assert await db.lookup_key(raw) is None


@pytest.mark.anyio
async def test_lookup_key_no_expiry_is_valid(file_db):
    raw = await _create_user_with_key(None)
    assert await db.lookup_key(raw) is not None


# ── proxy_request : validation du body ────────────────────────────────────────

async def _fake_user() -> dict:
    return {"user_id": 1, "key_id": 1, "username": "test", "rpm_limit": 0,
            "monthly_token_limit": 0}


def test_proxy_rejects_non_object_body():
    main.app.dependency_overrides[check_rate_limit] = _fake_user
    try:
        client = TestClient(main.app)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer x", "Content-Type": "application/json"},
            content=b'["pas", "un", "objet"]',
        )
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_proxy_rejects_non_string_model_field():
    main.app.dependency_overrides[check_rate_limit] = _fake_user
    try:
        client = TestClient(main.app)
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer x", "Content-Type": "application/json"},
            content=b'{"model": {"id": "x"}, "messages": []}',
        )
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 400


# ── Moniteur d'inactivité vs pin ──────────────────────────────────────────────

class _FakeModel:
    id = "m"
    description = ""
    enabled = True
    vram_gb = 1.0
    capabilities = ["text_generation"]
    path = "/models/m.gguf"
    load_timeout_seconds = None
    speculative = None


@pytest.mark.anyio
async def test_idle_monitor_never_unloads_pinned_model(monkeypatch):
    monkeypatch.setattr(settings, "idle_check_interval_seconds", 0)
    monkeypatch.setattr(settings, "idle_timeout_seconds", 0)

    manager = ServerManager(model=_FakeModel(), port=18099)
    manager._state = ModelState.READY
    manager._last_request_time = time.monotonic() - 3600  # largement idle

    unload_calls = []

    async def fake_unload(reason: str = "") -> None:
        unload_calls.append(reason)
        manager._state = ModelState.UNLOADED

    monkeypatch.setattr(manager, "unload", fake_unload)

    manager.pin()
    monitor = asyncio.create_task(manager._idle_monitor())
    await asyncio.sleep(0.05)
    assert unload_calls == [], "un modèle pinné ne doit jamais être déchargé pour inactivité"

    # Fin de la requête : unpin rafraîchit la fenêtre idle. On simule à nouveau
    # une longue inactivité pour vérifier que le déchargement reprend.
    manager.unpin()
    manager._last_request_time = time.monotonic() - 3600
    await asyncio.sleep(0.05)
    assert len(unload_calls) == 1

    monitor.cancel()
    try:
        await monitor
    except asyncio.CancelledError:
        pass


@pytest.mark.anyio
async def test_unpin_refreshes_idle_window():
    manager = ServerManager(model=_FakeModel(), port=18098)
    manager._state = ModelState.READY
    manager._last_request_time = time.monotonic() - 3600

    manager.pin()
    manager.unpin()

    assert manager.idle_seconds < 1.0


# ── last_used : réécrit au plus une fois par clé et par minute ───────────────

# Avant : chaque requête authentifiée planifiait un `UPDATE api_keys`, soit une
# transaction SQLite par appel en concurrence avec `log_usage` pour l'unique
# verrou d'écriture. L'authentification elle-même interroge toujours la base
# (aucun cache) : une révocation reste effective à la requête suivante.

@pytest.fixture
def harness(monkeypatch):
    """Base simulée : compte les lookups et les écritures de last_used."""
    state = {"now": 1000.0, "lookups": 0, "touches": [], "revoked": set()}

    async def _lookup(raw_key: str):
        state["lookups"] += 1
        key_id = int(raw_key.rsplit("-", 1)[1])
        if key_id in state["revoked"]:
            return None
        return {"user_id": 1, "key_id": key_id}

    async def _touch(key_id: int) -> None:
        state["touches"].append(key_id)

    def _fire_and_forget(coro, name=None):
        # Exécution immédiate et déterministe de la coroutine de touch.
        try:
            coro.send(None)
        except StopIteration:
            pass

    monkeypatch.setattr(auth.db, "lookup_key", _lookup)
    monkeypatch.setattr(auth.db, "touch_key_last_used", _touch)
    monkeypatch.setattr(auth, "fire_and_forget", _fire_and_forget)
    # Horloge propre au module : `time.monotonic` du processus (horloge de la
    # boucle asyncio) reste intacte. La table est vidée par conftest.py.
    monkeypatch.setattr(auth, "_clock", lambda: state["now"])
    return state


def _creds(key_id: int) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=f"llmgw-test-{key_id}")


@pytest.mark.anyio
async def test_last_used_written_once_per_key_per_window(harness) -> None:
    for _ in range(5):
        await auth.get_current_user(_creds(7))
    assert harness["touches"] == [7]
    assert harness["lookups"] == 5, "chaque requête interroge la base"

    await auth.get_current_user(_creds(8))
    assert harness["touches"] == [7, 8], "fenêtre indépendante par clé"

    harness["now"] += auth.LAST_USED_DEBOUNCE_SECONDS - 0.1
    await auth.get_current_user(_creds(7))
    assert harness["touches"] == [7, 8]

    harness["now"] += 0.2
    await auth.get_current_user(_creds(7))
    assert harness["touches"] == [7, 8, 7]


@pytest.mark.anyio
async def test_revocation_is_not_hidden_by_debounce(harness) -> None:
    await auth.get_current_user(_creds(9))
    harness["revoked"].add(9)
    with pytest.raises(HTTPException) as excinfo:
        await auth.get_current_user(_creds(9))
    assert excinfo.value.status_code == 401


def test_debounce_table_purges_expired_keys(harness, monkeypatch) -> None:
    monkeypatch.setattr(auth, "_LAST_USED_MAX_ENTRIES", 3)
    for key_id in range(3):
        assert auth._should_touch_last_used(key_id)
    harness["now"] += auth.LAST_USED_DEBOUNCE_SECONDS + 1
    assert auth._should_touch_last_used(99)
    assert list(auth._last_used_written) == [99]


def test_debounce_table_bound_holds_when_every_key_is_recent(harness, monkeypatch) -> None:
    """
    Toutes les clés récentes : la borne tient quand même, en évincant la plus
    ancienne. Avant : rien n'était purgé, la table dépassait sa borne, et
    chaque nouvelle clé déclenchait un parcours complet.
    """
    monkeypatch.setattr(auth, "_LAST_USED_MAX_ENTRIES", 100)
    for key_id in range(1000):
        harness["now"] += 0.001
        assert auth._should_touch_last_used(key_id)
        assert len(auth._last_used_written) <= 100
    assert list(auth._last_used_written) == list(range(900, 1000))
    # Une clé évincée encore récente est réécrite une fois de plus : sans risque.
    assert auth._should_touch_last_used(0)


def test_debounce_eviction_is_constant_time(harness, monkeypatch) -> None:
    """L'éviction ne parcourt pas la table : seules les têtes retirées sont visitées."""
    monkeypatch.setattr(auth, "_LAST_USED_MAX_ENTRIES", 50_000)
    visited = 0
    table = auth._last_used_written

    class _CountingTable(type(table)):
        def __iter__(self):
            nonlocal visited
            for key in super().__iter__():
                visited += 1
                yield key

    counting = _CountingTable()
    monkeypatch.setattr(auth, "_last_used_written", counting)
    for key_id in range(60_000):
        harness["now"] += 0.0001
        auth._should_touch_last_used(key_id)
    assert len(counting) == 50_000
    # Une visite par appel (tête conservée) + une par éviction : linéaire, pas quadratique.
    assert visited <= 2 * 60_000

