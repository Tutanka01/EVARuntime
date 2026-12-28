"""
Contrat d'erreur HTTP /v1 : enveloppe OpenAI `{"error": ...}` sur 401, 404,
429 (RPM et quota) et 500, avec les en-têtes associés ; /admin garde le
`{"detail": ...}` FastAPI par défaut.
"""
from __future__ import annotations

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import main
import rate_limiter
from auth import get_current_user
from rate_limiter import check_rate_limit

CHAT = "/v1/chat/completions"


@pytest.fixture(autouse=True)
def _clean_app(monkeypatch):
    main.app.dependency_overrides.clear()
    monkeypatch.setattr(rate_limiter, "_limiter", rate_limiter.SlidingWindowRateLimiter())
    rate_limiter.reset_in_flight_quotas()
    yield
    main.app.dependency_overrides.clear()


async def _default_user() -> dict:
    return {
        "user_id": 101, "key_id": 1, "username": "contract",
        "rpm_limit": 0, "monthly_token_limit": 0,
    }


async def _ok_proxy(*args, **kwargs) -> JSONResponse:
    return JSONResponse({"ok": True})


class _MissingManager:
    class _Registry:
        def get(self, model_id: str):
            return None

        def first_enabled_id(self) -> str | None:
            return None

    registry = _Registry()

    async def ensure_model_loaded(self, model_id: str):
        raise LookupError(f"Modèle '{model_id}' introuvable (/admin/models/x)")


def test_401_auth_uses_error_envelope():
    response = TestClient(main.app).post(
        CHAT, json={"model": "x", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert response.status_code == 401
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "authentication_error"
    assert response.headers.get("WWW-Authenticate") == "Bearer"


def test_404_unknown_model_uses_error_envelope(monkeypatch):
    main.app.dependency_overrides[check_rate_limit] = _default_user
    monkeypatch.setattr(main, "model_manager", _MissingManager())
    response = TestClient(main.app).post(
        CHAT,
        json={"model": "inconnu", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer test"},
    )
    assert response.status_code == 404
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "model_not_found"
    assert "/admin" not in response.text


def test_429_rpm_has_retry_after_60_and_error_envelope(monkeypatch):
    async def rpm_user() -> dict:
        return {**(await _default_user()), "rpm_limit": 1}

    main.app.dependency_overrides[get_current_user] = rpm_user
    monkeypatch.setattr(main, "proxy_request", _ok_proxy)
    client = TestClient(main.app)
    headers = {"Authorization": "Bearer test"}
    payload = {"model": "x", "messages": [{"role": "user", "content": "hi"}]}

    assert client.post(CHAT, json=payload, headers=headers).status_code == 200
    response = client.post(CHAT, json=payload, headers=headers)

    assert response.status_code == 429
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "rate_limit_error"
    assert response.headers.get("Retry-After") == "60"
    assert response.headers.get("X-RateLimit-Limit") == "1"
    assert response.headers.get("X-RateLimit-Reset") == "60"


def test_429_quota_has_error_envelope_without_retry_after(monkeypatch):
    async def quota_user() -> dict:
        return {**(await _default_user()), "monthly_token_limit": 5}

    async def used(_user_id: int) -> int:
        return 10

    main.app.dependency_overrides[get_current_user] = quota_user
    monkeypatch.setattr(rate_limiter.db, "tokens_used_for_quota", used)
    response = TestClient(main.app).post(
        CHAT,
        json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer test"},
    )

    assert response.status_code == 429
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "rate_limit_error"
    assert "Retry-After" not in response.headers


def test_500_uses_error_envelope(monkeypatch):
    async def explode(*args, **kwargs):
        raise RuntimeError("boom")

    main.app.dependency_overrides[check_rate_limit] = _default_user
    monkeypatch.setattr(main, "proxy_request", explode)
    response = TestClient(main.app, raise_server_exceptions=False).post(
        CHAT,
        json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer test"},
    )

    assert response.status_code == 500
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "server_error"


def test_admin_http_exception_keeps_detail_envelope():
    response = TestClient(main.app).get(
        "/admin/cluster", headers={"Authorization": "Bearer mauvais-secret"}
    )
    assert response.status_code in (403, 503)
    assert set(response.json().keys()) == {"detail"}
