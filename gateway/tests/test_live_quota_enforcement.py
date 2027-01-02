"""
Tests du quota mensuel strict en temps réel :
  - rejet 429 avant chargement du modèle si le prompt dépasse le budget restant ;
  - plafonnement de `max_tokens` / `n_predict` / `max_completion_tokens` ;
  - comptage token par token avant envoi en streaming et coupure nette SSE ;
  - partage du budget entre requêtes concurrentes (streaming et non-streaming) ;
  - comptabilisation des tokens déjà streamés en cas de déconnexion client (499) ;
  - libération du bail sur erreur de chargement, pré-flight ou stream orphelin.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

import database as db
import proxy
import rate_limiter
from background import drain_pending
from config import settings


@pytest.fixture
async def quota_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "live-quota.db")
    monkeypatch.setattr(settings, "max_new_tokens_per_request", 0)
    db.reset_quota_cache()
    rate_limiter.reset_in_flight_quotas()
    await db.init_db()
    await db.open_shared_db()
    saved_client = proxy._http_client
    proxy.set_http_client(None)
    yield
    await drain_pending(2.0)
    proxy.set_http_client(saved_client)
    await db.close_shared_db()
    db.reset_quota_cache()
    rate_limiter.reset_in_flight_quotas()


async def _make_user(limit: int, username: str = "u-quota") -> dict:
    user = await db.create_user(username, rpm_limit=0, monthly_token_limit=limit)
    _raw, key = await db.create_api_key(user["id"])
    return {
        "user_id": user["id"],
        "key_id": key["id"],
        "username": username,
        "rpm_limit": 0,
        "monthly_token_limit": limit,
    }


class _FakeModel:
    def __init__(self, mid: str = "test-model", ctx_size: int = 4096) -> None:
        self.id = mid
        # Miroir de ModelDefinition : ctx_size vit dans llama_params.
        self.llama_params = SimpleNamespace(ctx_size=ctx_size)
        self.capabilities = ("chat", "embeddings")


class _FakeManager:
    def __init__(self, mid: str = "test-model") -> None:
        self.model = _FakeModel(mid)
        self.pin_calls = 0
        self.unpin_calls = 0

    def pin(self) -> None:
        self.pin_calls += 1

    def unpin(self) -> None:
        self.unpin_calls += 1

    def llama_url(self, path: str) -> str:
        return f"http://127.0.0.1:8081{path}"

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer test-internal"}


class _FakeRegistry:
    def __init__(self, model: _FakeModel) -> None:
        self._model = model

    def get(self, model_id: str) -> _FakeModel | None:
        return self._model if model_id == self._model.id else None


class _ModelManagerStub:
    def __init__(self, manager: _FakeManager | None = None, *, fail_load: Exception | None = None) -> None:
        self._manager = manager or _FakeManager()
        self.registry = _FakeRegistry(self._manager.model)
        self.load_calls = 0
        self._fail_load = fail_load

    async def ensure_model_loaded(self, model_id: str) -> _FakeManager:
        self.load_calls += 1
        if self._fail_load is not None:
            raise self._fail_load
        return self._manager


class _FakeRequest:
    def __init__(self, payload: dict, receive=None) -> None:
        self._body = json.dumps(payload).encode()
        if receive is not None:
            self.receive = receive

    async def body(self) -> bytes:
        return self._body


def _sse_token_bytes(token: str, *, model: str = "test-model") -> bytes:
    payload = {"model": model, "choices": [{"delta": {"content": token}, "index": 0}]}
    return f"data: {json.dumps(payload)}\n\n".encode()


class _ControlledSSEStream(httpx.AsyncByteStream):
    """Stream SSE pilotable chunk par chunk, qui note sa fermeture upstream."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        on_yield: asyncio.Event | None = None,
        gate: asyncio.Event | None = None,
    ) -> None:
        self._chunks = chunks
        self._on_yield = on_yield
        self._gate = gate
        self.closed = False
        self.emitted = 0

    async def __aiter__(self):
        try:
            for chunk in self._chunks:
                if self._gate is not None:
                    await self._gate.wait()
                self.emitted += 1
                yield chunk
                if self._on_yield is not None:
                    self._on_yield.set()
                await asyncio.sleep(0)
        finally:
            self.closed = True

    async def aclose(self) -> None:
        self.closed = True


async def _collect_stream(response: StreamingResponse) -> list[str]:
    out: list[str] = []
    async for chunk in response.body_iterator:
        out.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
    return out


async def _usage_rows() -> list[dict]:
    async with db.get_db() as conn:
        rows = await (await conn.execute(
            "SELECT status_code, prompt_tokens, completion_tokens, usage_estimated "
            "FROM usage_log ORDER BY id"
        )).fetchall()
    return [dict(row) for row in rows]


# ── 1. Coupure nette en plein stream avant envoi du token excédentaire ────────

@pytest.mark.anyio
async def test_stream_cuts_off_mid_flight_before_yielding_over_quota_token(quota_env) -> None:
    user = await _make_user(limit=6)
    manager = _FakeManager()
    mm = _ModelManagerStub(manager)
    # Prompt "hi" -> estimation 1 token ; il reste 5 tokens de sortie max.
    # Le backend ignore max_tokens et tente d'envoyer 15 tokens.
    upstream = _ControlledSSEStream(
        [_sse_token_bytes(f"t{i}") for i in range(15)] + [b"data: [DONE]\n\n"]
    )
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=upstream,
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    assert isinstance(resp, StreamingResponse)
    # Le corps envoyé au backend a déjà été borné au budget de sortie (6 - 1 = 5).
    assert seen_bodies[0]["max_tokens"] == 5

    frames = await _collect_stream(resp)
    await drain_pending(2.0)

    # Exactement 5 tokens livrés (jamais le 6e), puis erreur SSE 429 + [DONE].
    content_tokens = []
    error_frames = []
    for frame in frames:
        for line in frame.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if "error" in obj:
                error_frames.append(obj["error"])
            elif obj.get("choices"):
                tok = obj["choices"][0]["delta"].get("content")
                if tok:
                    content_tokens.append(tok)

    assert content_tokens == ["t0", "t1", "t2", "t3", "t4"]
    assert len(error_frames) == 1
    assert error_frames[0]["type"] == "rate_limit_error"
    assert error_frames[0]["code"] == "429"
    assert frames[-1].endswith("data: [DONE]\n\n")
    # Connexion upstream fermée (llama-server interrompu) et pin équilibré.
    assert upstream.closed is True
    assert manager.pin_calls == manager.unpin_calls
    # Budget en vol retombé à 0, consommation persistée = 6 (1 prompt + 5 sortie).
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 6

    # La requête suivante est immédiatement refusée 429 par check_rate_limit.
    with pytest.raises(HTTPException) as exc_info:
        await rate_limiter.check_rate_limit(user=user)
    assert exc_info.value.status_code == 429


# ── 2. Deux streams concurrents partagent le même budget sans dépassement ─────

@pytest.mark.anyio
async def test_concurrent_streams_share_budget_without_overrun(quota_env) -> None:
    user = await _make_user(limit=10, username="u-conc-stream")
    mm = _ModelManagerStub()
    streams: list[_ControlledSSEStream] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # 20 tokens chacun, entrelacés via asyncio.sleep(0).
        s = _ControlledSSEStream(
            [_sse_token_bytes(f"w{i}") for i in range(20)] + [b"data: [DONE]\n\n"]
        )
        streams.append(s)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=s
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    # Chaque requête a un prompt de 4 car. (estimation = 1 token chacune -> 2 au total).
    # Il reste exactement 8 tokens de sortie à partager entre les deux streams.
    req1 = _FakeRequest({"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "abcd"}]})
    req2 = _FakeRequest({"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "efgh"}]})
    resp1, resp2 = await asyncio.gather(
        proxy.proxy_request(req1, "/v1/chat/completions", user, mm),
        proxy.proxy_request(req2, "/v1/chat/completions", user, mm),
    )
    assert isinstance(resp1, StreamingResponse)
    assert isinstance(resp2, StreamingResponse)

    frames1, frames2 = await asyncio.gather(
        _collect_stream(resp1),
        _collect_stream(resp2),
    )
    await drain_pending(2.0)

    def _count_content(frames: list[str]) -> int:
        count = 0
        for frame in frames:
            for line in frame.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    obj = json.loads(line[6:])
                    if obj.get("choices") and obj["choices"][0]["delta"].get("content"):
                        count += 1
        return count

    delivered = _count_content(frames1) + _count_content(frames2)
    assert delivered == 8
    assert all(s.closed for s in streams)
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 10


# ── 3. Prompt trop gros refusé 429 AVANT tout chargement de modèle ────────────

@pytest.mark.anyio
async def test_oversized_prompt_rejected_before_model_load(quota_env) -> None:
    user = await _make_user(limit=50, username="u-big-prompt")
    await db.log_usage(user["user_id"], user["key_id"], "test-model", 30, 0, 1, 200, "r0")
    mm = _ModelManagerStub()

    # Reste 20 tokens ; prompt de 200 caractères (~50 tokens) -> 429 avant chargement.
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "stream": True,
            "messages": [{"role": "user", "content": "a" * 200}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    assert resp.status_code == 429
    assert "Retry-After" not in resp.headers
    assert mm.load_calls == 0, "le modèle ne doit jamais être chargé si le prompt dépasse le quota"
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0


@pytest.mark.anyio
async def test_embeddings_oversized_input_rejected_before_model_load(quota_env) -> None:
    user = await _make_user(limit=20, username="u-emb")
    mm = _ModelManagerStub()

    resp = await proxy.proxy_request(
        _FakeRequest({"model": "test-model", "input": "x" * 200}),
        "/v1/embeddings",
        user,
        mm,
        required_capability="embeddings",
        allow_streaming=False,
    )
    assert resp.status_code == 429
    assert mm.load_calls == 0
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0


# ── 4. Plafonnement de max_tokens / n_predict / max_completion_tokens ─────────

@pytest.mark.anyio
@pytest.mark.parametrize(
    ("extra", "expected_field", "expected_value"),
    [
        ({}, "max_tokens", 18),
        ({"max_tokens": 100}, "max_tokens", 18),
        ({"max_tokens": 7}, "max_tokens", 7),
        ({"n_predict": 100}, "n_predict", 18),
        ({"max_completion_tokens": 100}, "max_tokens", 18),
    ],
)
async def test_generation_bounds_capped_to_remaining_quota(
    quota_env, extra: dict, expected_field: str, expected_value: int,
) -> None:
    user = await _make_user(limit=20, username=f"u-cap-{expected_field}-{expected_value}-{len(extra)}")
    mm = _ModelManagerStub()
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    # Prompt "hello" -> 5 chars -> estimation 2 tokens -> output_budget = 20 - 2 = 18.
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            **extra,
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    assert resp.status_code == 200
    assert captured[0][expected_field] == expected_value
    await drain_pending(2.0)
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 3


# ── 5. Non-streaming concurrent : réservation atomique et libération au réel ──

@pytest.mark.anyio
async def test_non_stream_concurrent_reservation_and_settlement(quota_env) -> None:
    user = await _make_user(limit=100, username="u-ns-conc")
    mm = _ModelManagerStub()
    r1_entered = asyncio.Event()
    release_r1 = asyncio.Event()
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured.append(payload)
        if len(captured) == 1:
            r1_entered.set()
            await release_r1.wait()
            return httpx.Response(
                200,
                json={
                    "model": "test-model",
                    "choices": [{"message": {"content": "short"}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 5},
            },
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    # Requête 1 : prompt "hi" (1) + max_tokens 80 -> réserve 81 tokens en vol.
    t1 = asyncio.create_task(
        proxy.proxy_request(
            _FakeRequest({"model": "test-model", "max_tokens": 80, "messages": [{"role": "user", "content": "hi"}]}),
            "/v1/chat/completions",
            user,
            mm,
        )
    )
    await r1_entered.wait()
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 81

    # Requête 2 en parallèle : demande max_tokens=50 mais il ne reste que 19 - 1 = 18.
    resp2 = await proxy.proxy_request(
        _FakeRequest({"model": "test-model", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}),
        "/v1/chat/completions",
        user,
        mm,
    )
    assert resp2.status_code == 200
    assert captured[1]["max_tokens"] == 18

    # Libérer Requête 1 : elle n'a consommé que 12 tokens réels au lieu des 81 réservés.
    release_r1.set()
    resp1 = await t1
    assert resp1.status_code == 200
    await drain_pending(2.0)

    # Total persisté = 12 + 7 = 19, en vol = 0 -> le reliquat de 81 est de nouveau disponible !
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 19


# ── 6. Déconnexion client en plein stream (499) : tokens livrés comptabilisés ─

@pytest.mark.anyio
async def test_client_disconnect_mid_stream_logs_emitted_tokens(quota_env) -> None:
    user = await _make_user(limit=50, username="u-499")
    manager = _FakeManager()
    mm = _ModelManagerStub(manager)
    upstream = _ControlledSSEStream(
        [_sse_token_bytes(f"p{i}") for i in range(20)] + [b"data: [DONE]\n\n"]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=upstream
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    resp = await proxy.proxy_request(
        _FakeRequest({"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "abcd"}]}),
        "/v1/chat/completions",
        user,
        mm,
    )
    assert isinstance(resp, StreamingResponse)

    # Le client lit 4 tokens puis raccroche avant [DONE].
    iterator = resp.body_iterator.__aiter__()
    for _ in range(4):
        await iterator.__anext__()
    await resp.body_iterator.aclose()
    await drain_pending(2.0)

    assert upstream.closed is True
    assert manager.pin_calls == manager.unpin_calls
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    # 1 token prompt estimé + 4 tokens déjà livrés = 5 tokens débités du quota.
    assert await db.tokens_used_for_quota(user["user_id"]) == 5
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (499, 1, 4)
    assert row["usage_estimated"] == 1


# ── 6 bis. Échecs après envoi : le prompt estimé reste dû, avant envoi = 0 ────

@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exc_type", "status", "charged"),
    [
        (httpx.ConnectError, 502, False),
        (httpx.ConnectTimeout, 504, False),
        (httpx.PoolTimeout, 504, False),
        (httpx.ReadTimeout, 504, True),
        (httpx.ReadError, 502, True),
    ],
)
async def test_non_stream_failure_keeps_prompt_estimate_only_after_dispatch(
    quota_env, exc_type, status, charged,
) -> None:
    user = await _make_user(limit=100, username=f"u-ns-{exc_type.__name__}")
    mm = _ModelManagerStub()

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("panne simulée", request=request)

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 20,
            "messages": [{"role": "user", "content": "x" * 40}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == status
    expected = 30 if charged else 0
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == expected
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (
        status,
        10 if charged else 0,
        20 if charged else 0,
    )
    assert row["usage_estimated"] == int(charged)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exc_type", "status", "charged"),
    [
        (httpx.ConnectError, 502, False),
        (httpx.ConnectTimeout, 504, False),
        (httpx.PoolTimeout, 504, False),
        (httpx.ReadTimeout, 504, True),
        (httpx.ReadError, 502, True),
        (httpx.WriteError, 502, True),
        (httpx.RemoteProtocolError, 502, True),
    ],
)
async def test_stream_preflight_failure_keeps_prompt_estimate_only_after_dispatch(
    quota_env, exc_type, status, charged,
) -> None:
    user = await _make_user(limit=100, username=f"u-sp-{exc_type.__name__}")
    mm = _ModelManagerStub()

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("panne simulée", request=request)

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "stream": True,
            "messages": [{"role": "user", "content": "x" * 40}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == status
    expected = 10 if charged else 0
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == expected
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (
        status, expected, 0,
    )
    assert row["usage_estimated"] == int(charged)


@pytest.mark.anyio
async def test_non_stream_disconnect_499_keeps_prompt_estimate(quota_env) -> None:
    user = await _make_user(limit=100, username="u-ns-499")
    mm = _ModelManagerStub()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return httpx.Response(200, json={"choices": []})

    async def receive():
        await started.wait()
        await asyncio.sleep(0)
        return {"type": "http.disconnect"}

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 20,
            "messages": [{"role": "user", "content": "x" * 40}],
        }, receive=receive),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == 499
    assert cancelled.is_set()
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 30
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (499, 10, 20)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_non_stream_non_json_502_keeps_prompt_and_reserved_output(quota_env) -> None:
    user = await _make_user(limit=100, username="u-ns-nonjson")
    mm = _ModelManagerStub()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not json")

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 20,
            "messages": [{"role": "user", "content": "x" * 40}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == 502
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 30
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (502, 10, 20)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_cluster_retry_json_error_keeps_prompt_and_reserved_output(
    quota_env, monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    user = await _make_user(limit=100, username="u-retry-json")
    mm = _ModelManagerStub()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadError("coupé", request=request)
        return httpx.Response(400, json={"error": {"message": "contexte"}})

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 20,
            "messages": [{"role": "user", "content": "x" * 40}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == 400
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 30
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (400, 10, 20)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_cluster_retry_after_dispatch_success_does_not_double_charge(
    quota_env, monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    user = await _make_user(limit=100, username="u-retry-ok")
    mm = _ModelManagerStub()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadError("coupé", request=request)
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
            },
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 20,
            "messages": [{"role": "user", "content": "x" * 40}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == 200
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 5
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (200, 2, 3)
    assert row["usage_estimated"] == 0


@pytest.mark.anyio
async def test_cluster_retry_reload_refusal_keeps_prompt_and_reserved_output(
    quota_env, monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    user = await _make_user(limit=100, username="u-retry-refusal")

    class _ReloadRefusalManager(_ModelManagerStub):
        def __init__(self) -> None:
            super().__init__()
            self.loads = 0

        async def ensure_model_loaded(self, model_id: str) -> _FakeManager:
            self.loads += 1
            if self.loads > 1:
                raise LookupError("inconnu")
            return self._manager

    mm = _ReloadRefusalManager()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError("coupé", request=request)

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 20,
            "messages": [{"role": "user", "content": "x" * 40}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == 404
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 30
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (404, 10, 20)
    assert row["usage_estimated"] == 1


# ── 7. Aucune fuite de réservation sur échec chargement / pré-flight / orphelin

@pytest.mark.anyio
async def test_reservation_released_on_load_failure_and_unclaimed_stream(quota_env) -> None:
    user = await _make_user(limit=100, username="u-cleanup")
    mm_fail = _ModelManagerStub(fail_load=LookupError("inconnu"))

    resp = await proxy.proxy_request(
        _FakeRequest({"model": "test-model", "max_tokens": 50, "messages": [{"role": "user", "content": "hello"}]}),
        "/v1/chat/completions",
        user,
        mm_fail,
    )
    assert resp.status_code == 404
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0

    # Stream pré-ouvert jamais itéré -> _StreamGuard._close_unclaimed libère le bail.
    manager = _FakeManager()
    mm_ok = _ModelManagerStub(manager)
    upstream = _ControlledSSEStream([_sse_token_bytes("x")])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=upstream
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    guard_orig = proxy._STREAM_GUARD_SECONDS
    proxy._STREAM_GUARD_SECONDS = 0.05
    try:
        resp_stream = await proxy.proxy_request(
            _FakeRequest({"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hello"}]}),
            "/v1/chat/completions",
            user,
            mm_ok,
        )
        assert isinstance(resp_stream, StreamingResponse)
        assert rate_limiter.in_flight_tokens(user["user_id"]) == 2  # prompt "hello"
        await asyncio.sleep(0.12)
        await drain_pending(2.0)
        assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
        assert await db.tokens_used_for_quota(user["user_id"]) == 2
        [row] = await _usage_rows()
        assert (row["status_code"], row["prompt_tokens"], row["usage_estimated"]) == (499, 2, 1)
        assert manager.pin_calls == manager.unpin_calls
    finally:
        proxy._STREAM_GUARD_SECONDS = guard_orig


# ── 8. Comptage sur chunks spéciaux (reasoning, tool_calls, /completion, images)

def test_chunk_and_prompt_helpers_cover_special_shapes() -> None:
    assert proxy._count_stream_chunk_tokens({"choices": [{"delta": {"role": "assistant"}}]}) == 0
    assert proxy._count_stream_chunk_tokens({"choices": [{"delta": {"content": ""}}]}) == 0
    assert proxy._count_stream_chunk_tokens({"choices": [{"delta": {"reasoning_content": "hmm"}}]}) == 1
    assert proxy._count_stream_chunk_tokens({
        "choices": [{"delta": {"tool_calls": [{"function": {"name": "search", "arguments": ""}}]}}]
    }) == 1
    assert proxy._count_stream_chunk_tokens({"choices": [{"text": "legacy"}]}) == 1
    assert proxy._count_stream_chunk_tokens({"content": "native", "stop": False}) == 1
    assert proxy._count_stream_chunk_tokens({"content": "", "stop": True}) == 0

    # Une image base64 énorme ne doit pas compter comme 250k tokens texte.
    img_body = {
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "décris"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 100_000}},
            ],
        }]
    }
    est = proxy._estimate_prompt_tokens(img_body, "/v1/chat/completions")
    assert 256 <= est <= 265

    # Prompt pré-tokenisé -> compte exact.
    assert proxy._estimate_prompt_tokens({"prompt": [1, 2, 3, 4, 5]}, "/completion") == 5


# ── 9. /completion natif avec tokens_evaluated=0 sur chunks intermédiaires ────

@pytest.mark.anyio
async def test_native_completion_zero_usage_on_intermediate_chunks_still_logs_on_cutoff(
    quota_env,
) -> None:
    """
    llama-server peut envoyer `tokens_evaluated: 0, tokens_predicted: 0` sur
    chaque chunk intermédiaire de `/completion` : cela ne doit pas neutraliser
    la comptabilisation de repli en cas de coupure quota en plein vol.
    """
    user = await _make_user(limit=4, username="u-native-comp")
    mm = _ModelManagerStub()
    chunks = [
        (
            "data: "
            + json.dumps({
                "content": f"w{i}",
                "stop": False,
                "tokens_evaluated": 0,
                "tokens_predicted": 0,
            })
            + "\n\n"
        ).encode()
        for i in range(10)
    ] + [b"data: [DONE]\n\n"]
    upstream = _ControlledSSEStream(chunks)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=upstream)

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    resp = await proxy.proxy_request(
        _FakeRequest({"model": "test-model", "stream": True, "prompt": "abcd"}),
        "/completion",
        user,
        mm,
    )
    assert isinstance(resp, StreamingResponse)
    await _collect_stream(resp)
    await drain_pending(2.0)

    # 1 prompt estimé + 3 tokens streamés = 4 (et pas 0 à cause des 0 intermédiaires).
    assert upstream.closed is True
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 4


# ── 10. Bout en bout via la vraie app FastAPI (Bearer → rate_limit → proxy) ──

@pytest.mark.anyio
async def test_end_to_end_fastapi_app_auth_quota_stream_cutoff_then_429(
    quota_env, monkeypatch,
) -> None:
    import main

    user_row = await db.create_user("e2e-quota", rpm_limit=0, monthly_token_limit=5)
    raw_key, _ = await db.create_api_key(user_row["id"])
    mm = _ModelManagerStub()
    monkeypatch.setattr(main, "model_manager", mm)

    def handler(request: httpx.Request) -> httpx.Response:
        stream = _ControlledSSEStream(
            [_sse_token_bytes(f"k{i}") for i in range(12)] + [b"data: [DONE]\n\n"]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    headers = {"Authorization": f"Bearer {raw_key}"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url="http://testserver",
    ) as client:
        # 1) Mauvaise clé -> 401 avant tout chargement de modèle.
        bad = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer llmgw-invalide"},
            json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert bad.status_code == 401
        assert mm.load_calls == 0

        # 2) Bonne clé, stream : prompt "hi" (1) + 4 tokens livrés = 5 -> coupure nette SSE.
        r1 = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r1.status_code == 200
        assert mm.load_calls == 1
        assert '"rate_limit_error"' in r1.text
        assert "data: [DONE]" in r1.text

        await drain_pending(2.0)
        assert rate_limiter.in_flight_tokens(user_row["id"]) == 0
        assert await db.tokens_used_for_quota(user_row["id"]) == 5

        # 3) Requête suivante -> 429 immédiat dans check_rate_limit, modèle non rechargé.
        r2 = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r2.status_code == 429
        assert mm.load_calls == 1


# ── 11. Retry-After : RPM 429 le porte, quota 429 non ─────────────────────────

@pytest.mark.anyio
async def test_rpm_429_has_retry_after_quota_429_does_not(quota_env) -> None:
    rpm_user = await _make_user(limit=100, username="u-rpm-retry")
    rpm_user["rpm_limit"] = 1
    await rate_limiter.check_rate_limit(user=rpm_user)
    with pytest.raises(HTTPException) as rpm_exc:
        await rate_limiter.check_rate_limit(user=rpm_user)
    assert rpm_exc.value.status_code == 429
    assert rpm_exc.value.headers["Retry-After"] == "60"
    assert rpm_exc.value.headers["X-RateLimit-Limit"] == "1"

    quota_user = await _make_user(limit=5, username="u-quota-retry")
    await db.log_usage(
        quota_user["user_id"], quota_user["key_id"], "test-model", 10, 0, 1, 200, "r0"
    )
    with pytest.raises(HTTPException) as quota_exc:
        await rate_limiter.check_rate_limit(user=quota_user)
    assert quota_exc.value.status_code == 429
    assert "Retry-After" not in (quota_exc.value.headers or {})


# ── 12. Sans max_tokens, la réservation non-streaming est bornée au ctx_size ──

@pytest.mark.anyio
async def test_non_stream_reserves_ctx_size_not_whole_remaining_budget(quota_env) -> None:
    user = await _make_user(limit=100_000, username="u-ctx")
    mm = _ModelManagerStub()
    r1_entered = asyncio.Event()
    release_r1 = asyncio.Event()
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured.append(payload)
        if len(captured) == 1:
            r1_entered.set()
            await release_r1.wait()
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    first = asyncio.create_task(proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    ))
    await r1_entered.wait()
    # Prompt "hi" (1) + ctx_size (4096) : pas les 99 999 tokens restants.
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 1 + 4096
    assert captured[0]["max_tokens"] == 4096

    second_resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    assert second_resp.status_code == 200
    assert captured[1]["max_tokens"] == 10

    release_r1.set()
    first_resp = await first
    assert first_resp.status_code == 200
    await drain_pending(2.0)
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
    assert await db.tokens_used_for_quota(user["user_id"]) == 6


@pytest.mark.anyio
async def test_requested_max_tokens_reserve_is_capped_to_ctx_size(quota_env) -> None:
    user = await _make_user(limit=100_000, username="u-ctx-max")
    mm = _ModelManagerStub()
    entered = asyncio.Event()
    release = asyncio.Event()
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        entered.set()
        await release.wait()
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    task = asyncio.create_task(proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 50_000,
            "messages": [{"role": "user", "content": "hi"}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    ))
    await entered.wait()
    # Prompt "hi" (1) + ctx_size (4096), pas max_tokens (50 000).
    assert captured[0]["max_tokens"] == 4096
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 1 + 4096

    release.set()
    resp = await task
    assert resp.status_code == 200
    await drain_pending(2.0)
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0


@pytest.mark.anyio
async def test_non_stream_failure_retains_output_capped_to_ctx_size(quota_env) -> None:
    user = await _make_user(limit=100_000, username="u-ctx-fail")
    mm = _ModelManagerStub()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("lent", request=request)

    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    resp = await proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "max_tokens": 50_000,
            "messages": [{"role": "user", "content": "x" * 40}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    )
    await drain_pending(2.0)

    assert resp.status_code == 504
    assert await db.tokens_used_for_quota(user["user_id"]) == 10 + 4096
    [row] = await _usage_rows()
    assert (row["status_code"], row["prompt_tokens"], row["completion_tokens"]) == (
        504, 10, 4096,
    )
    assert row["usage_estimated"] == 1
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0


@pytest.mark.anyio
async def test_disabled_model_reserves_like_unknown_not_ctx_size(quota_env) -> None:
    user = await _make_user(limit=100_000, username="u-disabled-ctx")

    class _BlockingDisabledManager(_ModelManagerStub):
        def __init__(self) -> None:
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()
            self._manager.model.enabled = False

        async def ensure_model_loaded(self, model_id: str) -> _FakeManager:
            self.load_calls += 1
            self.entered.set()
            await self.release.wait()
            raise PermissionError("désactivé")

    mm = _BlockingDisabledManager()
    task = asyncio.create_task(proxy.proxy_request(
        _FakeRequest({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
        }),
        "/v1/chat/completions",
        user,
        mm,
    ))
    await mm.entered.wait()
    # Même réservation que pour un modèle inconnu : pas de ctx_size (4096) qui
    # distinguerait le modèle désactivé.
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 100_000
    mm.release.set()
    resp = await task
    assert resp.status_code == 404
    assert rate_limiter.in_flight_tokens(user["user_id"]) == 0
