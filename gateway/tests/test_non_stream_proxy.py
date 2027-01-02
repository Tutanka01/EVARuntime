"""
Proxy non streamant (`proxy._non_stream_proxy`).

Couvre :
  - la déconnexion du client pendant la génération : uvicorn n'annule pas un
    handler non streamant, la génération continuait donc jusqu'à son terme
    (slot GPU occupé, modèle pinné). La requête upstream est désormais
    annulée, une ligne d'usage 499 écrite, et le pin relâché ;
  - le même scénario sous un VRAI uvicorn, avec le middleware HTTP de
    main.py (`RequestLogMiddleware`, ASGI pur ; l'ancien `BaseHTTPMiddleware`
    relayait `http.disconnect` différemment selon les versions de Starlette) ;
  - les grosses réponses JSON (embeddings) : parse/sérialisation par
    tranches, octets identiques à `JSONResponse`, boucle non gelée.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import socket
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import main
import proxy


class FakeModel:
    id = "public-model"


class FakeManager:
    def __init__(self) -> None:
        self.model = FakeModel()
        self.pin_calls = 0
        self.unpin_calls = 0
        self.backend_failure_calls = 0

    def pin(self) -> None:
        self.pin_calls += 1

    def unpin(self) -> None:
        self.unpin_calls += 1

    def llama_url(self, path: str) -> str:
        return f"http://127.0.0.1:8081{path}"

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer test-internal"}

    async def report_backend_failure(self) -> None:
        self.backend_failure_calls += 1


class _EnsureModelManager:
    def __init__(self, manager: FakeManager) -> None:
        self._manager = manager

    async def ensure_model_loaded(self, model_id: str) -> FakeManager:
        return self._manager


USER = {"user_id": 1, "key_id": 2}
BODY = json.dumps({"model": "public-model", "messages": [{"role": "user", "content": "x"}]})


class _Request:
    """Requête ASGI minimale : corps déjà lu, puis `receive` piloté par le test."""

    def __init__(self, receive) -> None:
        self._receive = receive

    async def body(self) -> bytes:
        return BODY.encode()

    @property
    def receive(self):
        return self._receive


@pytest.fixture
def usage_rows(monkeypatch) -> list[dict]:
    rows: list[dict] = []
    tasks: list[asyncio.Task] = []

    async def _log_usage(**kwargs) -> None:
        rows.append(kwargs)

    def _plan(coro, name=None):
        task = asyncio.get_running_loop().create_task(coro)
        tasks.append(task)
        return task

    monkeypatch.setattr(proxy.db, "log_usage", _log_usage)
    monkeypatch.setattr(proxy, "fire_and_forget", _plan)
    return rows


class SlowBackend:
    """Backend qui génère « longtemps » et note s'il a été annulé."""

    def __init__(self, delay: float = 10.0, payload: dict | None = None) -> None:
        self.delay = delay
        self.payload = payload or {
            "model": "upstream", "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.started.set()
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return httpx.Response(200, json=self.payload)


def _inject(handler) -> None:
    proxy.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


# ── Déconnexion client (unitaire) ─────────────────────────────────────────────

@pytest.mark.anyio
async def test_disconnect_cancels_upstream_and_logs_499(restore_http_client, usage_rows):
    backend = SlowBackend()
    _inject(backend)
    manager = FakeManager()

    async def receive():
        await backend.started.wait()
        await asyncio.sleep(0.05)
        return {"type": "http.disconnect"}

    started = time.monotonic()
    response = await proxy.proxy_request(
        _Request(receive), "/v1/chat/completions", USER, _EnsureModelManager(manager)
    )
    await _settle()

    assert time.monotonic() - started < 2.0, "la génération ne doit pas aller à son terme"
    assert backend.cancelled.is_set(), "la requête upstream doit être annulée"
    assert response.status_code == 499
    assert manager.pin_calls == manager.unpin_calls == 1
    assert [row["status_code"] for row in usage_rows] == [499]
    row = usage_rows[0]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1, 0)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_connected_client_gets_full_response(restore_http_client, usage_rows):
    """Client resté connecté : réponse intacte, surveillance annulée proprement."""
    backend = SlowBackend(delay=0.05)
    _inject(backend)
    manager = FakeManager()
    watched = asyncio.Event()
    watcher_cancelled = asyncio.Event()

    async def receive():
        watched.set()
        try:
            await asyncio.Event().wait()  # le client ne raccroche jamais
        except asyncio.CancelledError:
            watcher_cancelled.set()
            raise

    response = await proxy.proxy_request(
        _Request(receive), "/v1/chat/completions", USER, _EnsureModelManager(manager)
    )
    await _settle()

    assert response.status_code == 200
    assert json.loads(response.body)["model"] == "public-model"
    assert watched.is_set() and watcher_cancelled.is_set()
    assert not backend.cancelled.is_set()
    assert manager.pin_calls == manager.unpin_calls == 1
    assert [row["status_code"] for row in usage_rows] == [200]


@pytest.mark.anyio
async def test_unexpected_receive_message_never_cancels(restore_http_client, usage_rows):
    """Un message autre que `http.disconnect` (ou une erreur) n'annule rien."""
    backend = SlowBackend(delay=0.05)
    _inject(backend)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    response = await proxy.proxy_request(
        _Request(receive), "/v1/chat/completions", USER, _EnsureModelManager(FakeManager())
    )
    assert response.status_code == 200
    assert not backend.cancelled.is_set()

    async def broken_receive():
        raise RuntimeError("Receive channel has not been made available")

    response = await proxy.proxy_request(
        _Request(broken_receive), "/v1/chat/completions", USER,
        _EnsureModelManager(FakeManager()),
    )
    assert response.status_code == 200


# ── Forme de la requête (`timings` de llama-server) dans usage_log ────────────

async def _shape_row(payload: dict, usage_rows: list[dict]) -> tuple[dict, dict]:
    _inject(SlowBackend(delay=0.0, payload=payload))
    response = await proxy.proxy_request(
        _Request(None), "/v1/chat/completions", USER, _EnsureModelManager(FakeManager())
    )
    await _settle()
    assert response.status_code == 200 and len(usage_rows) == 1
    return usage_rows[0], json.loads(response.body)


_BASE_PAYLOAD = {
    "model": "upstream", "choices": [{"message": {"content": "ok"}}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
}


@pytest.mark.anyio
async def test_non_stream_records_request_shape(restore_http_client, usage_rows):
    timings = {"cache_n": 64, "prompt_n": 36, "prompt_ms": 80.2, "predicted_n": 20, "predicted_ms": 410.7}
    row, body = await _shape_row({**_BASE_PAYLOAD, "timings": timings}, usage_rows)
    assert (row["cached_tokens"], row["prompt_ms"], row["predicted_ms"]) == (64, 80, 411)
    assert row["prompt_tokens"] == 100
    # Positive control : le corps du client est inchangé (modèle réécrit, timings conservés).
    assert body == {**_BASE_PAYLOAD, "model": "public-model", "timings": timings}


@pytest.mark.anyio
async def test_non_stream_without_timings_records_none(restore_http_client, usage_rows):
    """Embeddings, runtime ancien : pas de `timings`, donc NULL (jamais zéro)."""
    row, body = await _shape_row(dict(_BASE_PAYLOAD), usage_rows)
    assert (row["cached_tokens"], row["prompt_ms"], row["predicted_ms"]) == (None, None, None)
    assert "timings" not in body


@pytest.mark.anyio
@pytest.mark.parametrize(
    "timings",
    [
        {"cache_n": -1, "prompt_ms": "abc", "predicted_ms": None},
        {"cache_n": True, "prompt_ms": [1], "predicted_ms": 1e99},
        [1, 2, 3],
        "texte",
        7,
    ],
)
async def test_non_stream_malformed_timings_become_none(restore_http_client, usage_rows, timings):
    row, body = await _shape_row({**_BASE_PAYLOAD, "timings": timings}, usage_rows)
    assert (row["cached_tokens"], row["prompt_ms"], row["predicted_ms"]) == (None, None, None)
    assert row["prompt_tokens"] == 100 and body["timings"] == timings


@pytest.mark.anyio
async def test_client_disconnect_row_carries_no_shape(restore_http_client, usage_rows):
    backend = SlowBackend()
    _inject(backend)

    async def receive():
        await backend.started.wait()
        return {"type": "http.disconnect"}

    await proxy.proxy_request(
        _Request(receive), "/v1/chat/completions", USER, _EnsureModelManager(FakeManager())
    )
    await _settle()
    assert [row["status_code"] for row in usage_rows] == [499]
    assert "cached_tokens" not in usage_rows[0] or usage_rows[0]["cached_tokens"] is None


# ── Déconnexion client sous un vrai uvicorn ───────────────────────────────────

def _real_app(manager: FakeManager) -> FastAPI:
    """Même forme que main.app : middleware HTTP de main.py + route proxifiée."""
    app = FastAPI()
    app.add_middleware(main.RequestLogMiddleware)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await proxy.proxy_request(
            request, "/v1/chat/completions", USER, _EnsureModelManager(manager)
        )

    return app


# Les deux implémentations HTTP d'uvicorn : la production prend httptools
# (`uvicorn[standard]`), h11 est le repli. Le relais de la déconnexion est
# propre à chacune.
HTTP_IMPLEMENTATIONS = ["h11", "httptools"]


async def _serve(app: FastAPI, http: str) -> tuple[uvicorn.Server, asyncio.Task, int]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        app, log_level="warning", lifespan="off", access_log=False, ws="none", http=http,
    ))
    task = asyncio.ensure_future(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    return server, task, port


@pytest.mark.anyio
@pytest.mark.parametrize("http", HTTP_IMPLEMENTATIONS)
async def test_real_uvicorn_disconnect_cancels_upstream(restore_http_client, usage_rows, http):
    backend = SlowBackend()
    _inject(backend)
    manager = FakeManager()
    server, task, port = await _serve(_real_app(manager), http)
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(BODY)}\r\n\r\n{BODY}".encode()
        )
        await writer.drain()
        await asyncio.wait_for(backend.started.wait(), timeout=5)
        writer.close()  # le client abandonne en pleine génération

        await asyncio.wait_for(backend.cancelled.wait(), timeout=5)
        deadline = time.monotonic() + 5
        while manager.unpin_calls < 1 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await _settle()
        assert manager.pin_calls == manager.unpin_calls == 1
        assert [row["status_code"] for row in usage_rows] == [499]
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=10)


@pytest.mark.anyio
@pytest.mark.parametrize("http", HTTP_IMPLEMENTATIONS)
async def test_real_uvicorn_connected_request_unchanged(restore_http_client, usage_rows, http):
    """Sous uvicorn + middleware, un client connecté reçoit sa réponse complète."""
    backend = SlowBackend(delay=0.2)
    _inject(backend)
    manager = FakeManager()
    server, task, port = await _serve(_real_app(manager), http)
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions", content=BODY,
                headers={"Content-Type": "application/json"},
            )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "ok"
        assert response.json()["model"] == "public-model"
        assert "x-request-id" in response.headers
        assert not backend.cancelled.is_set()
        await _settle()
        assert [row["status_code"] for row in usage_rows] == [200]
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=10)


# ── Grosses réponses JSON : parse/sérialisation par tranches ──────────────────

def _embeddings_payload(inputs: int, dims: int) -> dict:
    rng = random.Random(42)
    return {
        "object": "list",
        "model": "/srv/models/embed.gguf",
        "data": [
            {"object": "embedding", "index": i,
             "embedding": [rng.uniform(-1, 1) for _ in range(dims)]}
            for i in range(inputs)
        ],
        "usage": {"prompt_tokens": 12, "total_tokens": 12},
    }


async def _proxy_body(raw: bytes, status: int = 200):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=raw, headers={"content-type": "application/json"})

    _inject(handler)
    return await proxy._non_stream_proxy(
        "/v1/embeddings", {}, USER, "req-big", time.monotonic(), FakeManager()
    )


def _expected_body(raw: bytes) -> bytes:
    data = json.loads(raw)
    if isinstance(data, dict):
        data["model"] = "public-model"
    return JSONResponse(content=data).body


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw",
    [
        # Formatage du backend non compact, unicode, clé dupliquée, imbrication.
        json.dumps(_embeddings_payload(64, 1024), indent=2).encode(),
        (
            b'\xef\xbb\xbf  {"b": [1, 2.50, {"x": "\\u00e9t\\u00e9"}], "a": "\xc3\xa9", '
            b'"b": [ ], "nested": {"k": [1, [2, 3]]}, "model": null, "pad": "'
            + b"x" * 300_000 + b'"}  \n'
        ),
        # Premier niveau qui n'est pas un objet : relayé tel quel, sans réécriture.
        json.dumps([{"i": i} for i in range(40_000)]).encode(),
    ],
    ids=["embeddings-indented", "edge-cases", "top-level-list"],
)
async def test_large_non_stream_body_is_byte_identical_to_jsonresponse(
    restore_http_client, usage_rows, raw,
):
    assert len(raw) >= proxy._COOPERATIVE_JSON_MIN_BYTES
    response = await _proxy_body(raw)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.body == _expected_body(raw)
    assert int(response.headers["content-length"]) == len(response.body)


@pytest.mark.anyio
async def test_large_body_usage_and_status_are_relayed(restore_http_client, usage_rows):
    raw = json.dumps(_embeddings_payload(64, 1024)).encode()
    response = await _proxy_body(raw, status=207)
    await _settle()
    assert response.status_code == 207
    assert usage_rows[0]["prompt_tokens"] == 12
    assert usage_rows[0]["status_code"] == 207


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw",
    [
        b'{"data": [1, 2,], "pad": "' + b"x" * 300_000 + b'"}',
        b'{"data": [1, 2] "pad": "' + b"x" * 300_000 + b'"}',
        b'{"pad": "' + b"x" * 300_000 + b'"} trailing',
        b'{"pad": "' + b"x" * 300_000 + b'", }',
        b'{"pad": "' + b"x" * 300_000 + b'"',
        b"\xff\xfe" + b"x" * 300_000,
    ],
    ids=["trailing-comma", "missing-comma", "extra-data", "dangling-comma", "truncated", "binary"],
)
async def test_large_invalid_json_becomes_502_like_small_bodies(
    restore_http_client, usage_rows, raw,
):
    with pytest.raises(ValueError):
        json.loads(raw)
    response = await _proxy_body(raw)
    assert response.status_code == 502
    assert json.loads(response.body)["error"]["message"] == (
        "Réponse invalide du backend d'inférence."
    )


@pytest.mark.anyio
async def test_large_body_with_nan_fails_like_jsonresponse(restore_http_client, usage_rows):
    """NaN : `JSONResponse` refusait de sérialiser (500 global) — comportement conservé."""
    raw = b'{"data": [NaN], "pad": "' + b"x" * 300_000 + b'"}'
    with pytest.raises(ValueError):
        JSONResponse(content=json.loads(raw))
    with pytest.raises(ValueError):
        await _proxy_body(raw)


@pytest.mark.anyio
@pytest.mark.parametrize("inputs", [1, 64], ids=["small", "large"])
async def test_public_model_body_is_relayed_without_reencoding(
    restore_http_client, usage_rows, monkeypatch, inputs,
):
    """
    Backend lancé avec `--alias` : `model` vaut déjà l'id public, les octets
    du backend repartent tels quels et aucun réencodage n'a lieu.
    """
    payload = _embeddings_payload(inputs, 1024)
    payload["model"] = "public-model"
    raw = json.dumps(payload, separators=(",", ":")).encode()

    async def _no_dumps(*_args, **_kwargs):
        raise AssertionError("réencodage inattendu")

    monkeypatch.setattr(proxy, "_dumps_cooperative", _no_dumps)
    response = await _proxy_body(raw)
    await _settle()

    assert response.body == raw
    assert response.headers["content-type"] == "application/json"
    assert int(response.headers["content-length"]) == len(raw)
    assert usage_rows[0]["prompt_tokens"] == 12


@pytest.mark.anyio
async def test_other_model_name_is_still_rewritten(restore_http_client, usage_rows):
    """Contrôle négatif : un autre nom de modèle n'est jamais relayé tel quel."""
    raw = json.dumps(_embeddings_payload(1, 8)).encode()
    response = await _proxy_body(raw)
    assert b"/srv/models/embed.gguf" not in response.body
    assert json.loads(response.body)["model"] == "public-model"


@pytest.mark.anyio
async def test_public_model_body_with_nan_still_fails(restore_http_client, usage_rows):
    """NaN n'est pas du JSON : même sous l'id public, pas de relais brut."""
    raw = b'{"model": "public-model", "data": [NaN], "pad": "' + b"x" * 300_000 + b'"}'
    with pytest.raises(ValueError):
        await _proxy_body(raw)


@pytest.mark.anyio
async def test_large_body_does_not_freeze_the_event_loop(restore_http_client, usage_rows):
    """
    Pendant le traitement d'une grosse réponse, les autres tâches avancent.
    Avant : `response.json()` + `JSONResponse` d'un seul tenant (≈ 84 ms pour
    5,5 Mo), quasiment aucun tour de boucle pour les streams concurrents.
    """
    raw = json.dumps(_embeddings_payload(256, 1024)).encode()
    ticks = 0
    at_backend_reply = 0
    stop = asyncio.Event()

    async def _other_stream() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            await asyncio.sleep(0)

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal at_backend_reply
        at_backend_reply = ticks
        return httpx.Response(200, content=raw)

    _inject(handler)
    other = asyncio.ensure_future(_other_stream())
    await asyncio.sleep(0)
    try:
        response = await proxy._non_stream_proxy(
            "/v1/embeddings", {}, USER, "req-big", time.monotonic(), FakeManager()
        )
        during = ticks - at_backend_reply
    finally:
        stop.set()
        await other
    assert response.body == _expected_body(raw)
    assert during >= 15, f"boucle gelée pendant le traitement ({during} tours)"


# ── Coût CPU du chemin par tranches ───────────────────────────────────────────

def _tokenize_payload(n: int) -> dict:
    rng = random.Random(7)
    return {"tokens": [rng.randint(0, 150_000) for _ in range(n)]}


@pytest.mark.anyio
async def test_flat_scalar_array_is_processed_in_few_c_calls(monkeypatch) -> None:
    """
    `/v1/tokenize` : un tableau plat de 200 000 entiers (1,4 Mo). Décodé et
    encodé élément par élément, il coûtait 15 fois le codec C (un appel Python
    par token). On compte les appels aux codecs C — indépendant de la charge
    de la machine : quelques dizaines par fenêtre de ~64 Kio, pas un par token.
    """
    raw = json.dumps(_tokenize_payload(200_000)).encode()
    calls = {"scan": 0, "encode": 0}
    real_scan, real_encode = proxy._json_scan_once, proxy._json_encode

    def _scan(*args):
        calls["scan"] += 1
        return real_scan(*args)

    def _encode(value):
        calls["encode"] += 1
        return real_encode(value)

    monkeypatch.setattr(proxy, "_json_scan_once", _scan)
    monkeypatch.setattr(proxy, "_json_encode", _encode)

    data = await proxy._loads_cooperative(raw)
    data["model"] = "public-model"
    body = await proxy._dumps_cooperative(data)

    windows = len(raw) // proxy._ARRAY_WINDOW_CHARS + 1
    assert calls["scan"] <= 2 * windows + 10, calls
    assert calls["encode"] <= 2 * windows + 10, calls
    expected = json.loads(raw)
    expected["model"] = "public-model"
    assert body == JSONResponse(content=expected).body


@pytest.mark.anyio
async def test_flat_scalar_array_cpu_stays_close_to_plain_codecs() -> None:
    """
    Garde-fou en temps, volontairement large (×4, meilleur de 5 essais) pour
    ne pas dépendre d'une CI chargée : mesuré ×1,1 à ×1,2, contre ×15 avant.
    """
    raw = json.dumps(_tokenize_payload(200_000)).encode()

    def _plain() -> None:
        data = json.loads(raw)
        data["model"] = "public-model"
        JSONResponse(content=data)

    async def _cooperative() -> None:
        data = await proxy._loads_cooperative(raw)
        data["model"] = "public-model"
        await proxy._dumps_cooperative(data)

    plain = cooperative = float("inf")
    for _ in range(5):
        started = time.perf_counter()
        _plain()
        plain = min(plain, time.perf_counter() - started)
        started = time.perf_counter()
        await _cooperative()
        cooperative = min(cooperative, time.perf_counter() - started)
    assert cooperative <= 4 * plain, (cooperative, plain)


@pytest.mark.anyio
@pytest.mark.parametrize("window", [1, 7, 64, 65_536])
@pytest.mark.parametrize(
    "payload",
    [
        {"tokens": list(range(3000)), "model": "x"},
        {"tokens": [{"id": i, "piece": f"a,{i}]"} for i in range(800)], "n": [1]},
        {"pairs": [[i, [i, ","]] for i in range(800)], "tail": [], "s": ["x", "]"]},
        {"mixed": [1, "a,b", None, {"k": [1, 2]}, [3, [4]], 2.5, True] * 200},
    ],
    ids=["ints", "small-objects", "nested-arrays", "mixed"],
)
async def test_windowed_array_codec_matches_plain_json(monkeypatch, window, payload) -> None:
    """
    Fenêtres minuscules à larges : coupes dans des chaînes, dans des éléments
    imbriqués, après la fermeture du tableau — résultat identique à
    `json.loads` et aux octets de `JSONResponse`.
    """
    monkeypatch.setattr(proxy, "_ARRAY_WINDOW_CHARS", window)
    for indent in (None, 1):
        raw = json.dumps(payload, indent=indent).encode()
        data = await proxy._loads_cooperative(raw)
        assert data == json.loads(raw)
        data["model"] = "public-model"
        assert await proxy._dumps_cooperative(data) == JSONResponse(content=data).body


@pytest.mark.anyio
async def test_duplicate_model_key_is_never_relayed_raw(restore_http_client, usage_rows):
    """
    `json.loads` garde la DERNIÈRE clé en double : un corps dont le dernier
    `model` est public cacherait un premier `model` interne. Pas de relais brut.
    """
    raw = b'{"model":"/srv/models/secret.gguf","object":"list","model":"public-model","data":[]}'
    response = await _proxy_body(raw)
    assert b"secret.gguf" not in response.body
    assert json.loads(response.body)["model"] == "public-model"


# ── Échecs upstream : une ligne d'usage par requête ───────────────────────────

def _raising(exc: Exception):
    async def handler(request: httpx.Request) -> httpx.Response:
        raise exc
    return handler


@pytest.mark.anyio
@pytest.mark.parametrize(
    "handler, expected, tokens, estimated",
    [
        (_raising(httpx.ReadTimeout("timeout")), 504, 1, 1),
        (_raising(httpx.ReadError("reset")), 502, 1, 1),
        (_raising(httpx.ConnectError("refused")), 502, 0, 0),
        (_raising(httpx.ConnectTimeout("slow connect")), 504, 0, 0),
        (_raising(httpx.PoolTimeout("pool full")), 504, 0, 0),
        (lambda request: httpx.Response(200, content=b"<html>not json"), 502, 1, 1),
    ],
    ids=[
        "read-timeout-504",
        "read-error-502",
        "connect-error-502",
        "connect-timeout-504",
        "pool-timeout-504",
        "non-json-502",
    ],
)
async def test_non_stream_failures_log_one_usage_row(
    restore_http_client, usage_rows, handler, expected, tokens, estimated
):
    _inject(handler)
    manager = FakeManager()

    response = await proxy.proxy_request(
        _Request(None), "/v1/chat/completions", USER, _EnsureModelManager(manager)
    )
    await _settle()

    assert response.status_code == expected
    assert len(usage_rows) == 1
    row = usage_rows[0]
    assert row["status_code"] == expected
    assert (row["prompt_tokens"], row["completion_tokens"]) == (tokens, 0)
    assert row["usage_estimated"] == estimated
    assert row["model"] == "public-model"
    assert row["user_id"] == 1 and row["key_id"] == 2
    assert row["request_id"]
    assert manager.pin_calls == manager.unpin_calls == 1

# ── Erreurs upstream JSON : enveloppe sanitisée, journal complet ─────────────

@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "expected_message"),
    [
        (400, "Requête invalide refusée par le backend d'inférence."),
        (500, "Erreur du backend d'inférence."),
    ],
)
async def test_non_stream_upstream_error_is_sanitized_and_logged(
    restore_http_client, usage_rows, caplog, status, expected_message,
):
    """
    Le corps amont (chemin secret, message libre) n'est jamais renvoyé ; seuls
    `type`/`code` sûrs sont préservés. Le corps complet reste dans les logs.
    """
    upstream = {
        "error": {
            "message": "impossible de charger /models/secret.gguf",
            "type": "invalid_request_error",
            "code": "model_load_failed",
        },
        "model": "/srv/models/secret.gguf",
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }
    _inject(lambda request: httpx.Response(status, json=upstream))
    manager = FakeManager()
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy._non_stream_proxy(
            "/v1/chat/completions", {}, USER, "req-err", time.monotonic(), manager,
        )
    await _settle()

    assert response.status_code == status
    assert b"/models" not in response.body and b"secret.gguf" not in response.body
    # `type`/`code` sûrs sont préservés tels quels, même sur un 500.
    assert json.loads(response.body) == {
        "error": {
            "message": expected_message,
            "type": "invalid_request_error",
            "code": "model_load_failed",
        }
    }
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "secret.gguf" in logged and "req-err" in logged
    [row] = usage_rows
    assert row["status_code"] == status
    assert (row["prompt_tokens"], row["completion_tokens"]) == (7, 2)
    assert row["usage_estimated"] == 0


@pytest.mark.anyio
async def test_non_stream_upstream_error_unsafe_fields_and_missing_counters(
    restore_http_client, usage_rows,
):
    """Champs non sûrs → fallback ; compteurs absents → prior_prompt_charge gardé."""
    upstream = {
        "error": {
            "message": "boom",
            "type": "/srv/models/secret.gguf",
            "code": "code avec espace",
        },
    }
    _inject(lambda request: httpx.Response(500, json=upstream))
    manager = FakeManager()
    response = await proxy._non_stream_proxy(
        "/v1/chat/completions", {}, USER, "req-err2", time.monotonic(), manager,
        prompt_estimate=9, prior_prompt_charge=True,
    )
    await _settle()

    assert response.status_code == 500
    assert b"secret.gguf" not in response.body
    assert json.loads(response.body) == {
        "error": {
            "message": "Erreur du backend d'inférence.",
            "type": "server_error",
            "code": "500",
        }
    }
    [row] = usage_rows
    assert row["status_code"] == 500
    assert (row["prompt_tokens"], row["completion_tokens"]) == (9, 0)
    assert row["usage_estimated"] == 1


@pytest.mark.anyio
async def test_non_stream_success_is_still_relayed_verbatim(
    restore_http_client, usage_rows,
):
    """Contrôle positif : un 2xx avec `relay_raw` reste relayé à l'identique."""
    raw = (
        b'{"model":"public-model","error":{"message":"/models/secret.gguf"},'
        b'"usage":{"prompt_tokens":5,"completion_tokens":2}}'
    )
    _inject(lambda request: httpx.Response(
        200, content=raw, headers={"content-type": "application/json"},
    ))
    response = await proxy._non_stream_proxy(
        "/v1/chat/completions", {}, USER, "req-ok", time.monotonic(), FakeManager(),
    )
    await _settle()

    assert response.status_code == 200
    assert response.body == raw
    assert usage_rows[0]["status_code"] == 200


@pytest.mark.anyio
async def test_non_stream_error_log_is_truncated(restore_http_client, caplog):
    """Un corps d'erreur volumineux est tronqué dans le journal."""
    tail = b"TAIL_MARKER"
    body = b"x" * 3000 + tail
    _inject(lambda request: httpx.Response(
        500, content=body, headers={"content-type": "text/plain"},
    ))
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy._non_stream_proxy(
            "/v1/chat/completions", {}, USER, "req-big", time.monotonic(), FakeManager(),
        )
    await _settle()

    assert response.status_code == 502
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "tronqué" in logged and f"{len(body)} octets" in logged
    assert "TAIL_MARKER" not in logged
    assert "req-big" in logged


@pytest.mark.anyio
async def test_non_stream_invalid_json_200_does_not_log_body(
    restore_http_client, usage_rows, caplog,
):
    """HTTP 200 tronqué : le corps peut contenir une complétion, jamais loggué."""
    body = b'{"choices":[{"message":{"content":"SECRET_COMPLETION'
    _inject(lambda request: httpx.Response(
        200, content=body, headers={"content-type": "application/json"},
    ))
    with caplog.at_level(logging.ERROR, logger="proxy"):
        response = await proxy._non_stream_proxy(
            "/v1/chat/completions", {}, USER, "req-trunc", time.monotonic(), FakeManager(),
        )
    await _settle()

    assert response.status_code == 502
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "HTTP 200" in logged and "req-trunc" in logged
    assert f"{len(body)} octets" in logged
    assert "SECRET_COMPLETION" not in logged
    assert usage_rows[0]["status_code"] == 502


@pytest.mark.anyio
async def test_non_stream_non_json_error_logs_body_and_rid(
    restore_http_client, usage_rows, caplog,
):
    """Corps non-JSON : toujours 502, log enrichi du corps brut et du rid."""
    _inject(lambda request: httpx.Response(
        400, content=b"<html>/srv/models/secret.gguf</html>",
        headers={"content-type": "text/html"},
    ))
    with caplog.at_level(logging.ERROR, logger="proxy"):
        response = await proxy._non_stream_proxy(
            "/v1/chat/completions", {}, USER, "req-html", time.monotonic(), FakeManager(),
        )
    await _settle()

    assert response.status_code == 502
    assert b"secret.gguf" not in response.body
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")
    assert "secret.gguf" in logged and "req-html" in logged
