"""
Contrats HTTP de la gateway : enveloppe d'erreur /v1 et schéma OpenAPI versionné.

/v1 : enveloppe OpenAI `{"error": ...}` sur 401, 404, 429 (RPM et quota) et
500, avec les en-têtes associés ; /admin garde le `{"detail": ...}` FastAPI
par défaut.

OpenAPI : la gateway promet une API compatible OpenAI mais ne sert pas son
schéma (`openapi_url=None`). Sans fichier de référence, un changement de route,
de champ obligatoire ou de code d'erreur passait sans qu'aucun test ne le voie.
Ce module échoue dès que l'application et le fichier versionné divergent. Le
message dit quoi lancer : la régénération fait partie du commit qui modifie la
route, pour que la revue voie le changement de contrat.

Chaque assertion d'absence porte ici un contrôle positif (cf. AGENTS.md) :
sans lui, un schéma vide ou une lecture ratée rendrait les tests silencieux.
"""
from __future__ import annotations

import json

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import main
import rate_limiter
from auth import get_current_user
from openapi_contract import SPEC_PATH, read_committed_spec, render_current_spec
from rate_limiter import check_rate_limit

CHAT = "/v1/chat/completions"
_REGENERATE = "python scripts/export_openapi.py"


@pytest.fixture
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


def test_401_auth_uses_error_envelope(_clean_app):
    response = TestClient(main.app).post(
        CHAT, json={"model": "x", "messages": [{"role": "user", "content": "hi"}]}
    )
    assert response.status_code == 401
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "authentication_error"
    assert response.headers.get("WWW-Authenticate") == "Bearer"


def test_404_unknown_model_uses_error_envelope(monkeypatch, _clean_app):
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


def test_429_rpm_has_retry_after_60_and_error_envelope(monkeypatch, _clean_app):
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


def test_429_quota_has_error_envelope_without_retry_after(monkeypatch, _clean_app):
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


def test_404_unknown_v1_route_uses_error_envelope(_clean_app):
    response = TestClient(main.app).get("/v1/inexistant")
    assert response.status_code == 404
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["code"] == "404"
    assert "detail" not in response.json()


def test_405_v1_route_uses_error_envelope_and_keeps_allow(_clean_app):
    response = TestClient(main.app).get(CHAT)
    assert response.status_code == 405
    assert set(response.json().keys()) == {"error"}
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["code"] == "405"
    assert "POST" in response.headers["allow"]


def test_500_uses_error_envelope(monkeypatch, _clean_app):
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


def test_admin_http_exception_keeps_detail_envelope(_clean_app):
    response = TestClient(main.app).get(
        "/admin/cluster", headers={"Authorization": "Bearer mauvais-secret"}
    )
    assert response.status_code in (403, 503)
    assert set(response.json().keys()) == {"detail"}


def test_le_contrat_versionne_existe():
    assert read_committed_spec() is not None, (
        f"{SPEC_PATH} est absent. Lancez : {_REGENERATE}"
    )


def test_le_contrat_versionne_correspond_a_l_application():
    committed = read_committed_spec()
    assert committed is not None, f"{SPEC_PATH} est absent. Lancez : {_REGENERATE}"

    current = render_current_spec()
    if committed == current:
        return

    anciennes = set(json.loads(committed).get("paths", {}))
    nouvelles = set(json.loads(current).get("paths", {}))
    ajoutees = sorted(nouvelles - anciennes)
    retirees = sorted(anciennes - nouvelles)

    raise AssertionError(
        "Le contrat OpenAPI versionné ne correspond plus aux routes de la "
        f"gateway.\nRoutes ajoutées : {ajoutees or 'aucune'}\n"
        f"Routes retirées : {retirees or 'aucune'}\n"
        "Si le changement est voulu, régénérez le fichier dans le même "
        f"commit :\n  {_REGENERATE}"
    )


def test_le_contrat_decrit_bien_les_routes_attendues():
    """
    Contrôle positif du test de correspondance : il doit comparer un schéma
    réellement peuplé. Un `app.openapi()` qui ne verrait plus les routes
    incluses — le piège `_IncludedRouter` de FastAPI ≥ 0.141 décrit dans
    AGENTS.md — rendrait la comparaison verte et vide.
    """
    spec = json.loads(render_current_spec())
    paths = spec.get("paths", {})

    assert spec.get("openapi", "").startswith("3."), spec.get("openapi")
    assert "/v1/chat/completions" in paths
    assert "/v1/models" in paths
    # Route montée par `include_router` : la preuve que le schéma traverse
    # bien les routeurs inclus.
    assert "/admin/status" in paths
    assert len(paths) > 20, sorted(paths)


def test_le_contrat_ne_contient_aucun_secret_ni_chemin_hote():
    """
    Le fichier est versionné dans un dépôt public : il ne doit transporter ni
    valeur de secret ni chemin absolu de l'hôte qui l'a généré.
    """
    rendu = render_current_spec()

    # Contrôle positif : la recherche voit bien le contenu du schéma.
    assert "chat/completions" in rendu

    from config import settings

    interdits = [
        settings.internal_api_key,
        settings.admin_secret,
        settings.agent_secret,
        "/Users/",
        "/home/",
        "/var/log/",
    ]
    for interdit in interdits:
        assert interdit not in rendu, f"valeur sensible exposée : {interdit!r}"


def test_la_serialisation_est_stable():
    """
    Deux rendus successifs doivent être identiques, sinon la garde produirait
    des diffs fantômes à chaque exécution (ordre des clés, cache de schéma).
    """
    assert render_current_spec() == render_current_spec()
