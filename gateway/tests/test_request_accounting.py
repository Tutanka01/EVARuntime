"""
Comptabilité d'une requête d'inférence, de l'arrivée à son issue.

Invariant vérifié partout : une requête laisse UNE trace, soit une ligne
`usage_log`, soit un refus agrégé, jamais les deux ; et les compteurs en vol
reviennent à zéro quelle que soit l'issue.

Le premier bloc passe par la vraie application (Bearer → débit → quota →
proxy) et une vraie base ; seul le backend HTTP est simulé.
"""
from __future__ import annotations

import asyncio
import json
import socket
import sqlite3
import time
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect

import auth
import database as db
import live_stats
import main
import proxy
import rate_limiter
from background import drain_pending
from cluster.scheduler import NoPlacementError
from config import settings
from model_manager import (
    CapacityQueueFull,
    CapacityQueueTimeout,
    ModelDrainingError,
    ModelReservedError,
)

MODEL = "test-model"
CHAT = "/v1/chat/completions"


# ── Doubles ───────────────────────────────────────────────────────────────────

class Handle:
    def __init__(self, node: str | None = None, port: int = 8081) -> None:
        self.model = SimpleNamespace(id=MODEL)
        self.port = port
        self.pins = 0
        if node is not None:
            self.telemetry_node = node

    def pin(self) -> None:
        self.pins += 1

    def unpin(self) -> None:
        self.pins -= 1

    def llama_url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def auth_headers(self) -> dict[str, str]:
        return {}

    async def report_backend_failure(self) -> None:
        pass


class Registry:
    def __init__(self) -> None:
        self.models = {
            MODEL: SimpleNamespace(
                id=MODEL, enabled=True, ctx_size=4096, capabilities=("chat",), description="",
            ),
        }

    def get(self, model_id: str):
        return self.models.get(model_id)

    def list_enabled(self) -> list:
        return list(self.models.values())

    def first_enabled_id(self) -> str | None:
        return next(iter(self.models), None)


class Manager:
    """`outcomes` : handle ou exception rendus par chaque chargement, le dernier répété."""

    def __init__(self, *outcomes, delay: float = 0.0) -> None:
        self.registry = Registry()
        self.outcomes = list(outcomes) or [Handle()]
        self.delay = delay

    async def ensure_model_loaded(self, model_id: str):
        await asyncio.sleep(self.delay)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
async def env(tmp_path, monkeypatch):
    """Vraie base, vrai proxy ; rend un accès aux deux tables et au client HTTP."""
    monkeypatch.setattr(settings, "db_path", tmp_path / "accounting.db")
    monkeypatch.setattr(settings, "cluster_mode", "local")
    monkeypatch.setattr(settings, "default_model_id", "")
    monkeypatch.setattr(rate_limiter, "_limiter", rate_limiter.SlidingWindowRateLimiter())
    db.reset_quota_cache()
    rate_limiter.reset_in_flight_quotas()
    await db.init_db()
    await db.open_shared_db()
    saved = proxy._http_client
    row = await db.create_user("compta", rpm_limit=0, monthly_token_limit=0)
    raw, key = await db.create_api_key(row["id"])

    class Env:
        user = {"user_id": row["id"], "key_id": key["id"], "monthly_token_limit": 0}
        user_id = row["id"]
        headers = {"Authorization": f"Bearer {raw}"}

        @staticmethod
        def backend(handler) -> None:
            proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

        @staticmethod
        def serve(manager: Manager) -> httpx.AsyncClient:
            monkeypatch.setattr(main, "model_manager", manager)
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=main.app, raise_app_exceptions=False),
                base_url="http://testserver",
            )

        @staticmethod
        async def usage() -> list[dict]:
            await drain_pending(2.0)
            return _query("SELECT * FROM usage_log ORDER BY id")

        @staticmethod
        async def refusals() -> list[tuple]:
            await live_stats.flush()
            return [
                (r["reason"], r["status"], r["model"], r["endpoint"], r["user_id"], r["count"])
                for r in _query("SELECT * FROM refusals ORDER BY reason")
            ]

    yield Env
    await drain_pending(2.0)
    proxy.set_http_client(saved)
    await db.close_shared_db()
    db.reset_quota_cache()
    rate_limiter.reset_in_flight_quotas()


def _query(sql: str) -> list[dict]:
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(sql)]
    finally:
        conn.close()


def _idle() -> bool:
    snap = live_stats.snapshot()
    return (snap["in_flight"], snap["streaming"], snap["reserved_tokens"]) == (0, 0, 0)


def _chat(**extra) -> dict:
    return {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **extra}


def _reply(finish: str = "stop", **extra) -> dict:
    return {
        "choices": [{"finish_reason": finish, "index": 0, "message": {"content": "ok"}}],
        "model": MODEL, "usage": {"prompt_tokens": 3, "completion_tokens": 4}, **extra,
    }


# ── 1. Chaque refus est compté une fois, sous sa raison ───────────────────────

@pytest.mark.anyio
async def test_auth_refusals_burst_is_one_row_per_reason(env):
    async with env.serve(Manager()) as client:
        for _ in range(20):
            assert (await client.post(CHAT, json=_chat())).status_code == 401
            bad = await client.post(CHAT, json=_chat(), headers={"Authorization": "Bearer x"})
            assert bad.status_code == 401
    assert await env.refusals() == [
        ("auth_invalid", 401, "", "chat", 0, 20),
        ("auth_missing", 401, "", "chat", 0, 20),
    ]
    snap = live_stats.snapshot()
    assert (snap["requests_per_minute"], snap["refusals_per_minute"]) == (40, 40)
    assert await env.usage() == [] and _idle()


@pytest.mark.anyio
async def test_model_listing_is_not_an_inference_request(env):
    async with env.serve(Manager()) as client:
        assert (await client.get("/v1/models")).status_code == 401
        assert (await client.get("/v1/models", headers=env.headers)).status_code == 200
        assert (await client.get("/v1/models/inconnu", headers=env.headers)).status_code == 404
        assert await env.refusals() == []
        assert live_stats.snapshot()["requests_per_minute"] == 0
        # Contrôle positif : la même clé absente compte sur une route d'inférence.
        assert (await client.post("/v1/tokenize", json={})).status_code == 401
    assert await env.refusals() == [("auth_missing", 401, "", "tokenize", 0, 1)]


@pytest.mark.anyio
async def test_rate_limit_and_quota_refusals_name_the_user(env):
    conn = sqlite3.connect(settings.db_path)
    conn.execute("UPDATE users SET rpm_limit = 1")
    conn.commit()
    env.backend(lambda request: httpx.Response(200, json=_reply()))
    async with env.serve(Manager()) as client:
        assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 200
        for _ in range(3):
            assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 429
        assert await env.refusals() == [("rate_limit", 429, "", "chat", env.user_id, 3)]
        assert len(await env.usage()) == 1

        # Quota déjà consommé : refus dans check_rate_limit.
        conn.execute("UPDATE users SET rpm_limit = 0, monthly_token_limit = 5")
        conn.commit()
        db.reset_quota_cache()
        assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 429
        # Quota restant trop petit pour ce prompt : refus dans le proxy, modèle connu.
        conn.execute("UPDATE users SET monthly_token_limit = 20")
        conn.commit()
        big = _chat(messages=[{"role": "user", "content": "x" * 400}])
        assert (await client.post(CHAT, json=big, headers=env.headers)).status_code == 429
    conn.close()
    assert [r for r in await env.refusals() if r[0] == "quota"] == [
        ("quota", 429, "", "chat", env.user_id, 1),
        ("quota", 429, MODEL, "chat", env.user_id, 1),
    ]
    assert len(await env.usage()) == 1 and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "content", "model"),
    [
        (CHAT, b"{pas du json", ""),
        (CHAT, b'{"model": "\xff\xfe"}', ""),
        (CHAT, b"[" * 200_000, ""),
        (CHAT, b"[1, 2]", ""),
        (CHAT, b'{"model": 12}', ""),
        (CHAT, json.dumps(_chat(max_tokens=-1)).encode(), MODEL),
        (CHAT, json.dumps({"model": "secret du client", "max_tokens": -1}).encode(), ""),
    ],
)
async def test_bad_requests_are_400_and_counted(env, path, content, model):
    async with env.serve(Manager()) as client:
        response = await client.post(path, content=content, headers=env.headers)
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert await env.refusals() == [("bad_request", 400, model, "chat", env.user_id, 1)]
    assert await env.usage() == [] and _idle()


@pytest.mark.anyio
async def test_capability_refusal(env):
    async with env.serve(Manager()) as client:
        response = await client.post(
            "/v1/embeddings", json={"model": MODEL, "input": "x"}, headers=env.headers,
        )
    assert response.status_code == 400
    assert await env.refusals() == [("capability", 400, MODEL, "embeddings", env.user_id, 1)]


def _no_placement() -> RuntimeError:
    try:
        raise RuntimeError("aucun nœud") from NoPlacementError("aucun nœud")
    except RuntimeError as exc:
        return exc


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("exc", "reason", "status"),
    [
        (LookupError("inconnu"), "model_unknown", 404),
        (PermissionError("désactivé"), "model_disabled", 404),
        (CapacityQueueFull("pleine"), "queue_full", 503),
        (CapacityQueueTimeout("trop long"), "queue_timeout", 503),
        (ModelReservedError("mesure"), "model_reserved", 503),
        (ModelDrainingError("transition"), "model_reserved", 503),
        (NoPlacementError("aucun nœud"), "no_capacity", 503),
        (_no_placement(), "no_capacity", 503),
        (TimeoutError("trop lent"), "load_failed", 503),
        (RuntimeError("crash au chargement"), "load_failed", 503),
        (ZeroDivisionError("bug"), "internal", 500),
    ],
)
async def test_load_refusals(env, exc, reason, status, stream):
    async with env.serve(Manager(exc)) as client:
        response = await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    assert response.status_code == status
    assert await env.refusals() == [(reason, status, MODEL, "chat", env.user_id, 1)]
    assert await env.usage() == [] and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (CHAT, {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/embeddings", {"model": MODEL, "input": "x"}),
    ],
)
async def test_unknown_and_disabled_models_share_generic_404(env, path, payload):
    """
    Oracle L0-08 : inconnu et désactivé renvoient des octets identiques, sans
    révéler la route admin ni l'existence du modèle désactivé.
    """
    unknown_manager = Manager(LookupError("introuvable (/admin/models/x)"))
    unknown_manager.registry.models.clear()
    async with env.serve(unknown_manager) as client:
        unknown = await client.post(path, json=payload, headers=env.headers)

    disabled_manager = Manager(PermissionError("désactivé (/admin/models/x)"))
    disabled_manager.registry.models[MODEL].enabled = False
    disabled_manager.registry.models[MODEL].capabilities = ("chat",)
    async with env.serve(disabled_manager) as client:
        disabled = await client.post(path, json=payload, headers=env.headers)

    assert unknown.status_code == disabled.status_code == 404
    assert unknown.content == disabled.content
    assert unknown.json() == {
        "error": {
            "message": f"Modèle '{MODEL}' introuvable ou désactivé.",
            "type": "model_not_found",
            "code": "404",
        }
    }
    assert "/admin" not in unknown.text
    assert await env.usage() == [] and _idle()


@pytest.mark.anyio
async def test_client_supplied_model_name_never_reaches_the_table(env):
    async with env.serve(Manager(LookupError("inconnu"))) as client:
        await client.post(
            CHAT, json={**_chat(), "model": "alice@example.org"}, headers=env.headers,
        )
    assert await env.refusals() == [("model_unknown", 404, "", "chat", env.user_id, 1)]


@pytest.mark.anyio
async def test_gateway_faults_are_internal(env, monkeypatch):
    """Panne de la base, à l'authentification puis au quota ; panne inattendue dans le proxy."""
    async def _broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    async with env.serve(Manager()) as client:
        with monkeypatch.context() as patch:
            patch.setattr(auth.db, "lookup_key", _broken)
            assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 500
        with monkeypatch.context() as patch:
            patch.setattr(proxy, "_apply_generation_cap", lambda body, path: 1 / 0)
            assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 500
        conn = sqlite3.connect(settings.db_path)
        conn.execute("UPDATE users SET monthly_token_limit = 100")
        conn.commit()
        conn.close()
        with monkeypatch.context() as patch:
            patch.setattr(rate_limiter.db, "tokens_used_for_quota", _broken)
            assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 500
    assert await env.refusals() == [
        ("internal", 500, "", "chat", 0, 1),
        ("internal", 500, "", "chat", env.user_id, 2),
    ]
    assert await env.usage() == [] and _idle()


def _inference_routes(router):
    for route in getattr(router, "routes", None) or []:
        original = getattr(route, "original_router", None)
        if original is not None:
            yield from _inference_routes(original)
        elif any(
            dep.call is rate_limiter.check_rate_limit
            for dep in getattr(getattr(route, "dependant", None), "dependencies", ())
        ):
            yield route.path


def test_every_inference_route_has_an_endpoint_label():
    """Une route ajoutée demain sans étiquette ne compterait ni arrivée ni refus."""
    paths = set(_inference_routes(main.app))
    assert {CHAT, "/completion", "/v1/embeddings"} <= paths
    assert {path for path in paths if not live_stats.endpoint_for(path)} == set()


# ── 2. Une requête journalisée n'est jamais aussi un refus ────────────────────

def _dead_then(handler):
    def _handle(request: httpx.Request) -> httpx.Response:
        if request.url.port == 9001:
            raise httpx.ConnectError("refusé", request=request)
        return handler(request)
    return _handle


def _resetting_then(handler):
    def _handle(request: httpx.Request) -> httpx.Response:
        if request.url.port == 9001:
            raise httpx.ReadError("coupé", request=request)
        return handler(request)
    return _handle


def _mixed_retry_then(handler):
    def _handle(request: httpx.Request) -> httpx.Response:
        if request.url.port == 9001:
            raise httpx.ReadError("coupé", request=request)
        if request.url.port == 9002:
            raise httpx.ConnectError("refusé", request=request)
        return handler(request)
    return _handle


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_cluster_retry_failure_is_usage_not_refusal(env, monkeypatch, stream):
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    env.backend(_dead_then(lambda request: httpx.Response(200, json=_reply())))
    manager = Manager(Handle("node-a", 9001), CapacityQueueFull("pleine"))
    async with env.serve(manager) as client:
        response = await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    assert response.status_code == 503
    [row] = await env.usage()
    assert (row["status_code"], row["node"]) == (503, "node-a")
    assert (row["prompt_tokens"], row["usage_estimated"]) == (0, 0)
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_cluster_retry_failure_after_dispatch_keeps_prompt_estimate(env, monkeypatch, stream):
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    env.backend(_resetting_then(lambda request: httpx.Response(200, json=_reply())))
    manager = Manager(Handle("node-a", 9001), CapacityQueueFull("pleine"))
    async with env.serve(manager) as client:
        response = await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    assert response.status_code == 503
    [row] = await env.usage()
    assert (row["status_code"], row["node"]) == (503, "node-a")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1, 0)
    assert row["usage_estimated"] == 1
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_cluster_retry_pre_dispatch_failure_keeps_prior_prompt_charge(
    env, monkeypatch, stream
):
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    env.backend(_mixed_retry_then(lambda request: httpx.Response(200, json=_reply())))
    manager = Manager(Handle("node-a", 9001), Handle("node-b", 9002))
    async with env.serve(manager) as client:
        response = await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    assert response.status_code == 502
    [row] = await env.usage()
    assert (row["status_code"], row["node"]) == (502, "node-b")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1, 0)
    assert row["usage_estimated"] == 1
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
async def test_cluster_retry_success_records_the_serving_node(env, monkeypatch):
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    env.backend(_dead_then(lambda request: httpx.Response(200, json=_reply())))
    manager = Manager(Handle("node-a", 9001), Handle("node-b", 9002))
    async with env.serve(manager) as client:
        assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 200
    [row] = await env.usage()
    assert (row["status_code"], row["node"]) == (200, "node-b")
    assert await env.refusals() == []


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_cluster_retry_after_dispatch_success_counts_only_once(
    env, monkeypatch, stream
):
    """ReadError après envoi puis 200 sur l'autre nœud : seule la réponse compte."""
    monkeypatch.setattr(settings, "cluster_mode", "cluster")

    def handler(request: httpx.Request) -> httpx.Response:
        if stream:
            return httpx.Response(200, content=_llama_stream(1, "stop"))
        return httpx.Response(200, json=_reply())

    env.backend(_resetting_then(handler))
    manager = Manager(Handle("node-a", 9001), Handle("node-b", 9002))
    async with env.serve(manager) as client:
        response = await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    assert response.status_code == 200
    [row] = await env.usage()
    assert (row["status_code"], row["node"]) == (200, "node-b")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (
        (2, 9) if stream else (3, 4)
    )
    assert row["usage_estimated"] == 0
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_cluster_retry_json_error_keeps_prior_prompt_charge(
    env, monkeypatch, stream
):
    """ReadError après envoi puis 400 JSON sans usage : la 1re tentative reste due."""
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    env.backend(_resetting_then(
        lambda request: httpx.Response(400, json={"error": {"message": "contexte"}})
    ))
    manager = Manager(Handle("node-a", 9001), Handle("node-b", 9002))
    async with env.serve(manager) as client:
        response = await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    assert response.status_code == 400
    [row] = await env.usage()
    assert (row["status_code"], row["node"]) == (400, "node-b")
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1, 0)
    assert row["usage_estimated"] == 1
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"error": {"message": "contexte"},
             "usage": {"prompt_tokens": 4, "completion_tokens": 2}},
            (4, 2),
        ),
        (
            {"error": {"message": "contexte"},
             "tokens_evaluated": 6, "tokens_predicted": 1},
            (6, 1),
        ),
    ],
)
async def test_cluster_retry_json_error_reads_reported_counters(
    env, monkeypatch, payload, expected
):
    """Erreur JSON avec compteurs après retry : les chiffres rapportés gagnent."""
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    env.backend(_resetting_then(lambda request: httpx.Response(400, json=payload)))
    manager = Manager(Handle("node-a", 9001), Handle("node-b", 9002))
    async with env.serve(manager) as client:
        response = await client.post(CHAT, json=_chat(stream=True), headers=env.headers)
    assert response.status_code == 400
    [row] = await env.usage()
    assert (row["status_code"], row["node"]) == (400, "node-b")
    assert (row["prompt_tokens"], row["completion_tokens"]) == expected
    assert row["usage_estimated"] == 0
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("backend", "status", "tokens", "estimated"),
    [
        (httpx.Response(400, json={"error": {"message": "contexte"}}), 400, 0, 0),
        (httpx.Response(500, content=b"pas du json"), 502, 1, 1),
        (httpx.ConnectError("refusé"), 502, 0, 0),
        (httpx.ReadTimeout("lent"), 504, 1, 1),
    ],
)
async def test_backend_errors_are_usage_not_refusals(
    env, backend, status, tokens, estimated, stream
):
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(backend, Exception):
            raise backend
        return httpx.Response(backend.status_code, content=backend.content)

    env.backend(handler)
    async with env.serve(Manager()) as client:
        response = await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    assert response.status_code == status
    [row] = await env.usage()
    assert (row["status_code"], row["finish_reason"], row["stream"]) == (status, None, int(stream))
    assert (row["prompt_tokens"], row["completion_tokens"]) == (tokens, 0)
    assert row["usage_estimated"] == estimated
    assert row["admission_ms"] is not None and row["node"] == "local"
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
async def test_exception_after_the_usage_row_is_not_a_refusal(env):
    """Corps non sérialisable (`NaN`) : 500 au client, mais la ligne d'usage existe déjà."""
    env.backend(lambda request: httpx.Response(
        200, content=b'{"model":"autre","choices":[],"x":NaN}',
    ))
    async with env.serve(Manager()) as client:
        assert (await client.post(CHAT, json=_chat(), headers=env.headers)).status_code == 500
    assert len(await env.usage()) == 1
    assert await env.refusals() == [] and _idle()


# ── 3. Colonnes de contexte de usage_log ──────────────────────────────────────

@pytest.mark.anyio
async def test_usage_row_carries_the_request_context(env):
    env.backend(lambda request: httpx.Response(200, json=_reply("tool_calls", timings={
        "cache_n": 1, "prompt_ms": 5, "predicted_ms": 50, "draft_n": 30, "draft_n_accepted": 21,
    })))
    body = _chat(
        tools=[{"type": "function", "function": {"name": "f"}}],
        messages=[
            {"role": "user", "content": [
                {"type": "text", "text": "?"}, {"type": "image_url", "image_url": {"url": "data:"}},
            ]},
            {"role": "user", "content": "suite"},
        ],
    )
    async with env.serve(Manager(delay=0.05)) as client:
        await client.post(CHAT, json=body, headers=env.headers)
        await client.post(CHAT, json=_chat(), headers=env.headers)
    rich, plain = await env.usage()
    assert (rich["endpoint"], rich["stream"], rich["finish_reason"], rich["node"]) == (
        "chat", 0, "tool_calls", "local",
    )
    assert (rich["draft_tokens"], rich["draft_accepted"]) == (30, 21)
    assert (rich["has_tools"], rich["has_images"]) == (1, 1)
    assert (plain["has_tools"], plain["has_images"]) == (0, 0)
    # L'attente du chargement est dans l'admission, pas dans la durée.
    assert rich["admission_ms"] >= 45
    assert rich["duration_ms"] < 45


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_error_duration_excludes_the_admission(env, stream):
    env.backend(lambda request: httpx.Response(500, json={"error": {}}))
    async with env.serve(Manager(delay=0.08)) as client:
        await client.post(CHAT, json=_chat(stream=stream), headers=env.headers)
    [row] = await env.usage()
    assert row["admission_ms"] >= 75
    assert row["duration_ms"] < 75


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "endpoint"),
    [
        (CHAT, "chat"), ("/v1/completions", "completions"),
        ("/v1/completion", "completion"), ("/completion", "completion"),
        ("/v1/embeddings", "embeddings"),
        ("/v1/tokenize", "tokenize"), ("/v1/detokenize", "detokenize"),
    ],
)
async def test_endpoint_labels(env, path, endpoint):
    env.backend(lambda request: httpx.Response(200, json={"tokens": [1]}))
    manager = Manager()
    manager.registry.models[MODEL].capabilities = ("chat", "embeddings")
    async with env.serve(manager) as client:
        response = await client.post(path, json={"model": MODEL}, headers=env.headers)
    assert response.status_code == 200
    [row] = await env.usage()
    assert (row["endpoint"], row["finish_reason"]) == (endpoint, None)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"choices": [{"finish_reason": "stop"}]}, "stop"),
        ({"choices": [{"finish_reason": "length"}]}, "length"),
        ({"choices": [{"finish_reason": "function_call"}]}, "tool_calls"),
        ({"choices": [{"finish_reason": "content_filter"}]}, "content_filter"),
        ({"choices": [{"finish_reason": "texte libre"}]}, "other"),
        ({"choices": [{"finish_reason": ["x"]}]}, "other"),
        ({"choices": [{"finish_reason": None}, {"finish_reason": "length"}]}, "length"),
        ({"choices": [None, "x", {}]}, None),
        ({"choices": []}, None),
        ({"stop_type": "eos"}, "stop"),
        ({"stop_type": "word"}, "stop"),
        ({"stop_type": "limit"}, "length"),
        ({"stop_type": "none"}, None),
        ({"stop_type": {}}, "other"),
        ({}, None),
    ],
)
def test_finish_reason_vocabulary(data, expected):
    assert proxy._finish_reason(data) == expected


def test_image_detection_is_bounded(monkeypatch):
    image = {"role": "user", "content": [{"type": "image_url"}]}
    text = {"role": "user", "content": "x"}
    assert proxy._has_images({"messages": [image, text]}) is True
    assert proxy._has_images({"messages": [text, None, 3, {"content": [None, "x"]}]}) is False
    assert proxy._has_images({"prompt": "image_url"}) is False
    monkeypatch.setattr(proxy, "_IMAGE_SCAN_MAX_ITEMS", 10)
    assert proxy._has_images({"messages": [image] + [text] * 50}) is None
    assert proxy._has_images({"messages": [{"content": [{"type": "text"}] * 50}]}) is None


# ── 4. Raison de fin en streaming, octets inchangés ───────────────────────────

_TAIL = (
    f'"created":1,"id":"chatcmpl-1","model":"{MODEL}",'
    '"system_fingerprint":"b13468","object":"chat.completion.chunk"'
)


def _chunk(delta: str, finish: str = "null") -> str:
    return (
        f'data: {{"choices":[{{"finish_reason":{finish},"index":0,"delta":{delta}}}],{_TAIL}}}\n\n'
    )


def _llama_stream(tokens: int, finish: str) -> bytes:
    """Flux chat de llama-server : raison de fin seule, puis usage et timings à part."""
    return "".join([
        _chunk('{"role":"assistant","content":null}'),
        *(_chunk(f'{{"content":"t{i}"}}') for i in range(tokens)),
        # Le mot dans le texte généré est échappé : il ne trompe pas la détection.
        _chunk('{"content":"\\"finish_reason\\":\\"length\\""}'),
        _chunk("{}", f'"{finish}"'),
        f'data: {{"choices":[],{_TAIL},"usage":{{"completion_tokens":9,"prompt_tokens":2}},'
        '"timings":{"draft_n":8,"draft_n_accepted":5}}\n\n',
        "data: [DONE]\n\n",
    ]).encode()


@pytest.mark.anyio
@pytest.mark.parametrize("finish", ["stop", "length", "tool_calls"])
async def test_stream_finish_reason_without_decoding_every_token(env, monkeypatch, finish):
    body = _llama_stream(50, finish)
    env.backend(lambda request: httpx.Response(200, content=body))
    decoded: list = []
    real_loads = json.loads

    async with env.serve(Manager()) as client:
        with monkeypatch.context() as patch:
            patch.setattr(
                proxy.json, "loads", lambda s, *a, **k: decoded.append(s) or real_loads(s, *a, **k),
            )
            response = await client.post(CHAT, json=_chat(stream=True), headers=env.headers)
    assert response.content == body
    chunks = [text for text in decoded if isinstance(text, str) and '"chat.completion.chunk"' in text]
    assert len(chunks) == 4, "rôle, premier token, raison de fin, usage"
    [row] = await env.usage()
    assert (row["finish_reason"], row["stream"], row["status_code"]) == (finish, 1, 200)
    assert (row["draft_tokens"], row["draft_accepted"], row["completion_tokens"]) == (8, 5, 9)
    assert row["usage_estimated"] == 0
    assert _idle()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "last",
    [
        # Clés espacées, sans `model` : aucun autre motif ne mène au décodage.
        'data: {"choices": [{"finish_reason": "length", "index": 0, "delta": {}}]}\n\n',
        # Deux choix, un seul terminé.
        'data: {"choices":[{"finish_reason":null,"index":0,"delta":{}},'
        '{"finish_reason":"length","index":1,"delta":{}}]}\n\n',
    ],
)
async def test_stream_finish_reason_in_other_shapes(env, last):
    body = (_chunk('{"content":"a"}') + last + "data: [DONE]\n\n").encode()
    env.backend(lambda request: httpx.Response(200, content=body))
    async with env.serve(Manager()) as client:
        response = await client.post(CHAT, json=_chat(stream=True), headers=env.headers)
    assert response.content == body
    assert [row["finish_reason"] for row in await env.usage()] == ["length"]


@pytest.mark.anyio
async def test_native_stream_finish_reason(env):
    body = (
        'data: {"index":0,"content":"a","stop":false,"tokens_predicted":1,"tokens_evaluated":3}\n\n'
        f'data: {{"index":0,"content":"","stop":true,"model":"{MODEL}","tokens_predicted":2,'
        '"tokens_evaluated":3,"stop_type":"limit","timings":{"predicted_ms":10}}\n\n'
    ).encode()
    env.backend(lambda request: httpx.Response(200, content=body))
    async with env.serve(Manager()) as client:
        response = await client.post(
            "/completion", json={"model": MODEL, "prompt": "x", "stream": True}, headers=env.headers,
        )
    assert response.content == body
    [row] = await env.usage()
    assert (row["endpoint"], row["finish_reason"], row["completion_tokens"]) == (
        "completion", "length", 2,
    )


# ── 5. Compteurs en vol ───────────────────────────────────────────────────────

class _Body:
    """Request minimal pour appeler `proxy_request` sans serveur."""

    def __init__(self, **extra) -> None:
        self._raw = json.dumps(_chat(**extra)).encode()

    async def body(self) -> bytes:
        return self._raw


class GatedStream(httpx.AsyncByteStream):
    def __init__(self, error: Exception | None = None) -> None:
        self.release = asyncio.Event()
        self.error = error
        self.closed = False

    async def __aiter__(self):
        yield _chunk('{"content":"a"}').encode()
        await self.release.wait()
        if self.error is not None:
            raise self.error
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.closed = True


def _counts() -> tuple[int, int]:
    snap = live_stats.snapshot()
    return snap["in_flight"], snap["streaming"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "status"), [(None, 200), (httpx.ReadError("coupé"), 502), (ValueError("bug"), 500)],
)
async def test_stream_counts_until_its_last_byte(env, error, status):
    upstream = GatedStream(error)
    env.backend(lambda request: httpx.Response(200, stream=upstream))
    handle = Handle()
    response = await proxy.proxy_request(_Body(stream=True), CHAT, env.user, Manager(handle))
    assert _counts() == (1, 1)
    iterator = response.body_iterator
    await anext(iterator)
    assert _counts() == (1, 1)
    upstream.release.set()
    try:
        async for _ in iterator:
            pass
    except ValueError:
        assert status == 500
    assert _counts() == (0, 0) and handle.pins == 0
    [row] = await env.usage()
    assert row["status_code"] == status
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1, 1)
    assert row["usage_estimated"] == 1
    assert await env.refusals() == []


@pytest.mark.anyio
async def test_stream_closed_by_the_client(env):
    env.backend(lambda request: httpx.Response(200, stream=GatedStream()))
    response = await proxy.proxy_request(_Body(stream=True), CHAT, env.user, Manager())
    await anext(response.body_iterator)
    await response.body_iterator.aclose()
    assert _counts() == (0, 0)
    [row] = await env.usage()
    assert row["status_code"] == 499
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1, 1)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_stream_never_started_is_released_and_logged_once(env, monkeypatch):
    """Client parti avant l'itération : le garde ferme tout et écrit la ligne 499."""
    monkeypatch.setattr(proxy, "_STREAM_GUARD_SECONDS", 0.05)
    upstream = GatedStream()
    env.backend(lambda request: httpx.Response(200, stream=upstream))
    handle = Handle()
    user = {**env.user, "monthly_token_limit": 1000}
    response = await proxy.proxy_request(_Body(stream=True), CHAT, user, Manager(handle))
    assert isinstance(response, StreamingResponse)
    assert _counts() == (1, 1)
    await asyncio.sleep(0.15)
    [row] = await env.usage()
    assert (row["status_code"], row["endpoint"], row["total_tokens"]) == (499, "chat", 1)
    assert row["usage_estimated"] == 1
    assert upstream.closed and handle.pins == 0 and _idle()

    # Démarrage tardif, après le garde : aucune seconde ligne, aucun décompte de trop.
    try:
        async for _ in response.body_iterator:
            break
        await response.body_iterator.aclose()
    except Exception:
        pass
    assert len(await env.usage()) == 1
    assert handle.pins == 0 and _idle()


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["load", "preflight", "non_stream"])
async def test_cancellation_releases_the_counters(env, stage):
    entered = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.sleep(30)
        raise AssertionError("jamais atteint")

    env.backend(handler)
    handle = Handle()
    manager = Manager(handle, delay=30 if stage == "load" else 0)
    task = asyncio.ensure_future(proxy.proxy_request(
        _Body(stream=stage != "non_stream"), CHAT, env.user, manager,
    ))
    if stage == "load":
        await asyncio.sleep(0.02)
    else:
        await asyncio.wait_for(entered.wait(), 5)
    assert _counts() == (1, 0), "en vol, mais aucun stream ouvert"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _counts() == (0, 0) and handle.pins == 0
    assert await env.refusals() == []


@pytest.mark.anyio
async def test_client_leaving_during_upload_is_not_a_refusal(env):
    class _Gone:
        async def body(self) -> bytes:
            raise ClientDisconnect

    with pytest.raises(ClientDisconnect):
        await proxy.proxy_request(_Gone(), CHAT, env.user, Manager())
    assert await env.refusals() == [] and _idle()


@pytest.mark.anyio
async def test_auth_and_rate_limit_honor_asgi_root_path(env):
    """Un `root_path` ASGI non vide identifie toujours la route d'inférence."""
    req_chat = SimpleNamespace(scope={"path": "/llm/v1/chat/completions", "root_path": "/llm"})
    req_models = SimpleNamespace(scope={"path": "/llm/v1/models", "root_path": "/llm"})
    with pytest.raises(Exception):
        await auth.get_current_user(credentials=None, request=req_chat)
    with pytest.raises(Exception):
        await auth.get_current_user(credentials=None, request=req_models)
    # Limiteur : enregistre le refus sur une route d'inférence préfixée, ignore une non-inférence.
    limited_user = {**env.user, "rpm_limit": 1, "monthly_token_limit": 0}
    await rate_limiter.check_rate_limit(user=limited_user, request=req_chat)
    with pytest.raises(Exception):
        await rate_limiter.check_rate_limit(user=limited_user, request=req_chat)
    with pytest.raises(Exception):
        await rate_limiter.check_rate_limit(user=limited_user, request=req_models)
    assert await env.refusals() == [
        ("auth_missing", 401, "", "chat", 0, 1),
        ("rate_limit", 429, "", "chat", env.user_id, 1),
    ]


@pytest.mark.anyio
async def test_stream_guard_releases_quota_lease_if_on_unclaimed_raises(env):
    handle = Handle()
    lease = rate_limiter.QuotaLease(
        user_id=env.user_id, monthly_limit=100, base_used=0, base_logged=0,
        prompt_estimate=25, initial_reserved=25,
    )
    guard = proxy._StreamGuard(handle)
    guard._quota_lease = lease

    def _boom() -> None:
        raise RuntimeError("panne de nettoyage")

    guard._on_unclaimed = _boom
    guard._close_unclaimed()
    assert handle.pins == 0
    assert live_stats.snapshot()["reserved_tokens"] == 0


@pytest.mark.anyio
@pytest.mark.parametrize("http", ["h11", "httptools"])
async def test_real_uvicorn_stream_disconnect(env, http):
    """Socket fermée par le client en plein stream : compteurs à zéro, une ligne 499."""
    env.backend(lambda request: httpx.Response(200, stream=GatedStream()))
    handle = Handle()
    app = FastAPI()
    app.add_middleware(main.RequestLogMiddleware)

    @app.post(CHAT)
    async def chat(request: Request):
        return await proxy.proxy_request(request, CHAT, env.user, Manager(handle))

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(
        app, log_level="warning", lifespan="off", access_log=False, ws="none", http=http,
    ))
    task = asyncio.ensure_future(server.serve(sockets=[sock]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection("127.0.0.1", sock.getsockname()[1])
        body = json.dumps(_chat(stream=True)).encode()
        writer.write(
            f"POST {CHAT} HTTP/1.1\r\nHost: t\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
        )
        await asyncio.wait_for(reader.readuntil(b'"content":"a"'), 5)
        assert _counts() == (1, 1)
        writer.close()
        deadline = time.monotonic() + 5
        while _counts() != (0, 0) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert _counts() == (0, 0) and handle.pins == 0
        [row] = await env.usage()
        assert row["status_code"] == 499
        assert (row["prompt_tokens"], row["completion_tokens"]) == (1, 1)
        assert row["usage_estimated"] == 1
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 10)
