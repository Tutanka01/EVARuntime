"""
Résilience du data-plane côté proxy en mode cluster (CLU-007, SEC-022, COR-019).

- Keepalive TCP du client d'inférence partagé : un nœud disparu sans RST
  remonte en erreur de lecture en une trentaine de secondes, au lieu de laisser
  la requête pendue (modèle pinné) jusqu'au timeout de lecture de 600 s.
- Nouvelle tentative unique avant le premier octet, mode cluster seulement :
  un backend injoignable est signalé, le modèle replacé par un second
  `ensure_model_loaded`, la même requête rejouée UNE fois. Jamais sur un
  timeout de lecture, un PoolTimeout, un statut HTTP du backend, ni après le
  premier octet SSE. Chaque handle est pinné et relâché exactement une fois,
  pin de garde du stream compris, et la requête ne laisse qu'une ligne d'usage.
- SEC-022 : en cluster, un 503 de chargement ne porte ni identifiant de nœud
  ou d'opération, ni URL, port ou chemin ; le détail reste au journal.
- COR-019 : un 503 « aucun placement » porte `Retry-After`, comme la queue
  d'admission.

Règle des tests d'absence (AGENTS.md) : chaque « absent du corps » est adossé
à un contrôle positif — le même détail lu dans le journal, ou le même montage
qui produit bien une nouvelle tentative en mode cluster.
"""
from __future__ import annotations

import asyncio
import json
import logging
import socket

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

import main
import proxy
import request_context
import telemetry
from cluster.cluster_manager import ClusterLoadUncertainError
from cluster.scheduler import NoPlacementError
from model_manager import CapacityQueueFull, CapacityQueueTimeout, ModelReservedError
from tests.test_cluster_manager import FakeModelDef as ClusterModelDef
from tests.test_cluster_manager import FakeNodeBackend, make_manager

USER = {"user_id": "u1", "key_id": "k1"}
MODEL_ID = "test-model"
REQUEST_ID = "rid-cluster-retry"

_SSE_OK = (
    b'data: {"model":"upstream","choices":[{"delta":{"content":"ok"}}]}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":7}}\n\n'
    b"data: [DONE]\n\n"
)
_JSON_OK = {
    "model": "upstream",
    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 7},
}

# Erreurs qui prouvent un backend injoignable (proxy._BACKEND_UNREACHABLE_ERRORS).
_UNREACHABLE = [
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ── Doubles de test ───────────────────────────────────────────────────────────

class FakeModel:
    def __init__(self, mid: str = MODEL_ID) -> None:
        self.id = mid


class FakeHandle:
    """Handle de placement : compte pin/unpin et signalements d'échec."""

    def __init__(self, port: int, mid: str = MODEL_ID) -> None:
        self.model = FakeModel(mid)
        self.port = port
        self.pin_calls = 0
        self.unpin_calls = 0
        self.backend_failure_calls = 0

    def pin(self) -> None:
        self.pin_calls += 1

    def unpin(self) -> None:
        self.unpin_calls += 1

    def llama_url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer test-internal"}

    async def report_backend_failure(self) -> None:
        self.backend_failure_calls += 1

    @property
    def pins(self) -> tuple[int, int]:
        return self.pin_calls, self.unpin_calls


class SequenceModelManager:
    """ModelManager factice : chaque appel rend le résultat suivant (handle ou exception)."""

    def __init__(self, *outcomes) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def ensure_model_loaded(self, model_id: str):
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _Request:
    """Request minimal : pas de canal `receive`, donc pas de veilleur de déconnexion."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    async def body(self) -> bytes:
        return self._body


def _body(*, stream: bool, model: str = MODEL_ID) -> bytes:
    return json.dumps({
        "model": model,
        "stream": stream,
        "messages": [{"role": "user", "content": "coucou"}],
    }).encode()


class UsageRecorder:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.tasks: list[asyncio.Task] = []

    async def flush(self) -> None:
        tasks, self.tasks = self.tasks, []
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @property
    def statuses(self) -> list[int]:
        return [row["status_code"] for row in self.rows]


@pytest.fixture(autouse=True)
def usage(monkeypatch) -> UsageRecorder:
    """Capture les lignes d'usage (et les tâches fire-and-forget) sans DB."""
    recorder = UsageRecorder()

    async def _capture(**kwargs) -> None:
        recorder.rows.append(dict(kwargs))

    def _plan(coro, name=None):
        task = asyncio.get_running_loop().create_task(coro, name=name)
        recorder.tasks.append(task)
        return task

    monkeypatch.setattr(proxy.db, "log_usage", _capture)
    monkeypatch.setattr(proxy, "fire_and_forget", _plan)
    telemetry.reset_all()
    yield recorder
    telemetry.reset_all()


@pytest.fixture(autouse=True)
def restore_http_client():
    saved = proxy._http_client
    proxy.set_http_client(None)
    yield
    proxy.set_http_client(saved)


@pytest.fixture
def cluster_mode(monkeypatch) -> None:
    monkeypatch.setattr(proxy.settings, "cluster_mode", "cluster")


@pytest.fixture
def local_mode(monkeypatch) -> None:
    monkeypatch.setattr(proxy.settings, "cluster_mode", "local")


@pytest.fixture
def request_id():
    request_context.set_request_id(REQUEST_ID)
    yield REQUEST_ID
    request_context.set_request_id("")


def _inject(handler) -> list[int]:
    """Client partagé sur MockTransport ; retourne les ports effectivement appelés."""
    ports: list[int] = []

    def _recording(request: httpx.Request) -> httpx.Response:
        ports.append(request.url.port)
        return handler(request)

    proxy.set_http_client(httpx.AsyncClient(
        transport=httpx.MockTransport(_recording), timeout=proxy._INFERENCE_TIMEOUT,
    ))
    return ports


async def _drain(response) -> str:
    assert isinstance(response, StreamingResponse)
    return b"".join([chunk async for chunk in response.body_iterator]).decode()


def _retry_logs(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "nouvelle tentative" in r.getMessage()]


# ── 1. Keepalive TCP du client d'inférence partagé ───────────────────────────

def _idle_option() -> int:
    """Linux : TCP_KEEPIDLE ; macOS : TCP_KEEPALIVE (même sens)."""
    idle = getattr(socket, "TCP_KEEPIDLE", None)
    return idle if idle is not None else socket.TCP_KEEPALIVE


@pytest.mark.anyio
async def test_shared_client_sockets_carry_short_tcp_keepalive():
    """
    Un nœud qui disparaît sans RST (coupure réseau, hôte gelé) n'envoie plus
    rien : sans keepalive, la lecture attend 600 s, modèle pinné. Avec des
    sondes courtes, le noyau ferme la socket et httpx lève une ReadError —
    déjà traitée comme « backend injoignable ». Vérifié sur une vraie socket.
    """
    async def _serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(_serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = proxy._build_http_client()
    try:
        async with client.stream("GET", f"http://127.0.0.1:{port}/") as response:
            sock = response.extensions["network_stream"].get_extra_info("socket")
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
            idle = sock.getsockopt(socket.IPPROTO_TCP, _idle_option())
            interval = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL)
            probes = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT)
            await response.aread()
    finally:
        await client.aclose()
        server.close()
        await server.wait_closed()

    assert idle == proxy._TCP_KEEPALIVE_IDLE_SECONDS
    assert interval == proxy._TCP_KEEPALIVE_INTERVAL_SECONDS
    assert probes == proxy._TCP_KEEPALIVE_PROBES
    # Détection bien en deçà d'une minute.
    assert idle + interval * probes < 60


def test_shared_client_transport_keeps_pool_limits_timeout_and_no_env(monkeypatch):
    """
    Un transport explicite ignore les `limits` du client : ils doivent être
    posés sur le transport lui-même, sinon le pool redevient illimité en
    silence. `trust_env=False` et le timeout d'inférence restent en place.
    """
    monkeypatch.setattr(proxy.settings, "httpx_max_connections", 37)
    monkeypatch.setattr(proxy.settings, "httpx_max_keepalive", 11)
    monkeypatch.setattr(proxy.settings, "httpx_keepalive_expiry", 7.5)

    client = proxy._build_http_client()
    try:
        pool = client._transport._pool
        assert pool._max_connections == 37
        assert pool._max_keepalive_connections == 11
        assert pool._keepalive_expiry == 7.5
        assert client._trust_env is False
        assert client.timeout == proxy._INFERENCE_TIMEOUT
    finally:
        asyncio.run(client.aclose())


# ── 2. Nouvelle tentative avant le premier octet — streaming ─────────────────

@pytest.mark.anyio
@pytest.mark.parametrize("exc_type", _UNREACHABLE)
async def test_stream_preflight_unreachable_is_retried_once_on_new_placement(
    cluster_mode, request_id, usage, caplog, monkeypatch, exc_type,
):
    monkeypatch.setattr(proxy, "_STREAM_GUARD_SECONDS", 0.05)
    dead, alive = FakeHandle(8001), FakeHandle(8002)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == dead.port:
            raise exc_type("nœud disparu", request=request)
        return httpx.Response(200, content=_SSE_OK)

    ports = _inject(handler)
    models = SequenceModelManager(dead, alive)
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy.proxy_request(
            _Request(_body(stream=True)), "/v1/chat/completions", USER, models,
        )
        text = await _drain(response)
    await asyncio.sleep(0.15)  # au-delà du garde : aucun unpin tardif
    await usage.flush()

    assert '"content": "ok"' in text
    assert ports == [dead.port, alive.port]
    assert models.calls == 2
    assert dead.backend_failure_calls == 1
    assert alive.backend_failure_calls == 0
    assert dead.pins == (1, 1)    # pin de garde seul
    assert alive.pins == (2, 2)   # pin de garde + pin du générateur
    assert usage.statuses == [200]
    assert usage.rows[0]["request_id"] == REQUEST_ID
    retry = _retry_logs(caplog)
    assert len(retry) == 1
    assert retry[0].levelno == logging.WARNING
    assert MODEL_ID in retry[0].getMessage()
    assert REQUEST_ID in retry[0].getMessage()


@pytest.mark.anyio
async def test_stream_retry_happens_at_most_once(cluster_mode, usage):
    first, second, never = FakeHandle(8001), FakeHandle(8002), FakeHandle(8003)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    ports = _inject(handler)
    models = SequenceModelManager(first, second, never)
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 502
    assert ports == [first.port, second.port]
    assert models.calls == 2
    assert first.pins == second.pins == (1, 1)
    assert first.backend_failure_calls == second.backend_failure_calls == 1
    assert never.pins == (0, 0)
    assert usage.statuses == [502], "une ligne pour la requête, pas une par tentative"


@pytest.mark.anyio
async def test_stream_retry_guard_released_once_when_generator_never_starts(
    cluster_mode, usage, monkeypatch,
):
    """
    Le générateur n'est jamais itéré (déconnexion immédiate) après une
    nouvelle tentative réussie : le timer du garde de la SECONDE tentative
    rend le stream au pool et relâche son pin ; celui de la première, déjà
    relâché à l'échec, ne relâche rien une seconde fois.
    """
    monkeypatch.setattr(proxy, "_STREAM_GUARD_SECONDS", 0.05)

    class _TrackedSSE(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield _SSE_OK

        async def aclose(self) -> None:
            type(self).closed = True

    dead, alive = FakeHandle(8001), FakeHandle(8002)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == dead.port:
            raise httpx.ConnectError("connexion refusée", request=request)
        return httpx.Response(200, stream=_TrackedSSE())

    _inject(handler)
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER,
        SequenceModelManager(dead, alive),
    )
    assert isinstance(response, StreamingResponse)
    assert alive.pins == (1, 0), "pin de garde posé tant que le générateur n'a pas démarré"

    await asyncio.sleep(0.2)
    await usage.flush()

    assert dead.pins == (1, 1)
    assert alive.pins == (1, 1)
    assert _TrackedSSE.closed, "stream orphelin rendu au pool par le timer du garde"


# Garde et pré-flight lent : llama-server n'envoie les en-têtes d'un stream
# qu'avec le premier résultat (attente d'un slot, prefill). Le pré-flight peut
# donc durer bien plus que le délai du garde ; le pin doit tenir tout du long.

class _TrackedSSE(httpx.AsyncByteStream):
    """Corps SSE qui note sa fermeture (retour du stream au pool)."""

    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self):
        yield _SSE_OK

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.anyio
async def test_stream_slow_headers_keep_the_guard_pin(local_mode, usage, monkeypatch):
    monkeypatch.setattr(proxy, "_STREAM_GUARD_SECONDS", 0.05)
    handle = FakeHandle(8001)
    held_while_waiting: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)  # en-têtes après le délai du garde
        held_while_waiting.append(handle.pin_calls - handle.unpin_calls)
        return httpx.Response(200, content=_SSE_OK)

    _inject(handler)
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER,
        SequenceModelManager(handle),
    )
    text = await _drain(response)
    await asyncio.sleep(0.1)
    await usage.flush()

    assert held_while_waiting == [1], "pin perdu pendant que le backend servait la requête"
    assert '"content": "ok"' in text
    assert handle.pins == (2, 2)
    assert usage.statuses == [200]


@pytest.mark.anyio
async def test_stream_never_started_after_slow_preflight_closes_and_unpins_once(
    local_mode, usage, monkeypatch,
):
    monkeypatch.setattr(proxy, "_STREAM_GUARD_SECONDS", 0.05)
    handle = FakeHandle(8001)
    body = _TrackedSSE()

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return httpx.Response(200, stream=body)

    _inject(handler)
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER,
        SequenceModelManager(handle),
    )
    assert isinstance(response, StreamingResponse)
    assert handle.pins == (1, 0), "pin de garde tenu jusqu'au démarrage du générateur"

    await asyncio.sleep(0.2)  # le générateur ne démarre jamais
    await usage.flush()

    assert handle.pins == (1, 1)
    assert body.closed, "stream orphelin rendu au pool par le timer du garde"


@pytest.mark.anyio
async def test_stream_cancellation_during_preflight_unpins_once(local_mode, usage, monkeypatch):
    monkeypatch.setattr(proxy, "_STREAM_GUARD_SECONDS", 0.2)
    handle = FakeHandle(8001)
    entered = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.Event().wait()  # en-têtes jamais reçus
        raise AssertionError("inatteignable")

    _inject(handler)
    task = asyncio.ensure_future(proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER,
        SequenceModelManager(handle),
    ))
    await asyncio.wait_for(entered.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert handle.pins == (1, 1), "pin rendu dès l'annulation, sans attendre un timer"
    await asyncio.sleep(0.3)
    assert handle.pins == (1, 1), "aucun second unpin plus tard"


@pytest.mark.anyio
async def test_stream_retry_with_slow_headers_keeps_exact_pins(cluster_mode, usage, monkeypatch):
    monkeypatch.setattr(proxy, "_STREAM_GUARD_SECONDS", 0.05)
    dead, alive = FakeHandle(8001), FakeHandle(8002)
    held_while_waiting: list[tuple[int, int]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == dead.port:
            raise httpx.ConnectError("connexion refusée", request=request)
        await asyncio.sleep(0.2)
        held_while_waiting.append((
            dead.pin_calls - dead.unpin_calls, alive.pin_calls - alive.unpin_calls,
        ))
        return httpx.Response(200, content=_SSE_OK)

    _inject(handler)
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER,
        SequenceModelManager(dead, alive),
    )
    await _drain(response)
    await asyncio.sleep(0.1)
    await usage.flush()

    assert held_while_waiting == [(0, 1)]
    assert dead.pins == (1, 1)
    assert alive.pins == (2, 2)
    assert usage.statuses == [200]


@pytest.mark.anyio
@pytest.mark.parametrize("exc_type", [httpx.ReadTimeout, httpx.PoolTimeout])
async def test_stream_timeouts_are_never_retried(cluster_mode, usage, exc_type):
    handle = FakeHandle(8001)

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("trop lent", request=request)

    ports = _inject(handler)
    models = SequenceModelManager(handle, FakeHandle(8002))
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 504
    assert ports == [handle.port]
    assert models.calls == 1
    assert handle.pins == (1, 1)
    assert usage.statuses == [504]


@pytest.mark.anyio
async def test_stream_backend_http_error_is_never_retried(cluster_mode, usage):
    handle = FakeHandle(8001)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "slots occupés"}})

    ports = _inject(handler)
    models = SequenceModelManager(handle, FakeHandle(8002))
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert isinstance(response, JSONResponse)
    assert response.status_code == 503
    assert ports == [handle.port]
    assert models.calls == 1
    assert handle.pins == (1, 1)
    assert usage.statuses == [503]


@pytest.mark.anyio
async def test_stream_failure_after_first_byte_is_never_retried(cluster_mode, usage):
    class _FailAfterFirstEvent(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            raise httpx.ReadError("nœud disparu en plein flux")

    handle = FakeHandle(8001)
    ports = _inject(lambda request: httpx.Response(200, stream=_FailAfterFirstEvent()))
    models = SequenceModelManager(handle, FakeHandle(8002))
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER, models,
    )
    text = await _drain(response)
    await usage.flush()

    assert '"content":"a"' in text
    assert '"error"' in text and "data: [DONE]" in text
    assert ports == [handle.port]
    assert models.calls == 1
    assert handle.backend_failure_calls == 1
    assert handle.pins == (2, 2)
    assert usage.statuses == [502]


@pytest.mark.anyio
async def test_stream_local_mode_never_retries(local_mode, usage):
    """Contrôle : même montage que la nouvelle tentative cluster, mais en local."""
    handle = FakeHandle(8001)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    ports = _inject(handler)
    models = SequenceModelManager(handle, FakeHandle(8002))
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 502
    assert ports == [handle.port]
    assert models.calls == 1
    assert handle.pins == (1, 1)
    assert usage.statuses == [502]


@pytest.mark.anyio
async def test_stream_retry_reload_failure_returns_its_mapped_error(
    cluster_mode, usage, monkeypatch,
):
    monkeypatch.setattr(proxy.settings, "capacity_queue_retry_after_seconds", 17)
    dead = FakeHandle(8001)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    _inject(handler)
    models = SequenceModelManager(
        dead, NoPlacementError("gpu-secret-7 : VRAM insuffisante"),
    )
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 503
    assert response.headers["retry-after"] == "17"
    assert "gpu-secret-7" not in response.body.decode()
    assert models.calls == 2
    assert dead.pins == (1, 1)
    assert dead.backend_failure_calls == 1
    assert usage.statuses == [503], "issue finale de la requête, journalisée une fois"


# ── 3. Nouvelle tentative avant le premier octet — non streaming ─────────────

@pytest.mark.anyio
@pytest.mark.parametrize("exc_type", _UNREACHABLE)
async def test_non_stream_unreachable_is_retried_once_on_new_placement(
    cluster_mode, request_id, usage, caplog, exc_type,
):
    dead, alive = FakeHandle(8001), FakeHandle(8002)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == dead.port:
            raise exc_type("nœud disparu", request=request)
        return httpx.Response(200, json=_JSON_OK)

    ports = _inject(handler)
    models = SequenceModelManager(dead, alive)
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy.proxy_request(
            _Request(_body(stream=False)), "/v1/chat/completions", USER, models,
        )
    await usage.flush()

    assert response.status_code == 200
    assert json.loads(response.body)["model"] == MODEL_ID
    assert ports == [dead.port, alive.port]
    assert models.calls == 2
    assert dead.backend_failure_calls == 1
    assert dead.pins == alive.pins == (1, 1)
    assert usage.statuses == [200]
    retry = _retry_logs(caplog)
    assert len(retry) == 1
    assert MODEL_ID in retry[0].getMessage()
    assert REQUEST_ID in retry[0].getMessage()


@pytest.mark.anyio
async def test_non_stream_retry_happens_at_most_once(cluster_mode, usage):
    first, second, never = FakeHandle(8001), FakeHandle(8002), FakeHandle(8003)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    ports = _inject(handler)
    models = SequenceModelManager(first, second, never)
    response = await proxy.proxy_request(
        _Request(_body(stream=False)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 502
    assert ports == [first.port, second.port]
    assert models.calls == 2
    assert first.pins == second.pins == (1, 1)
    assert never.pins == (0, 0)
    assert usage.statuses == [502], "une ligne pour la requête, pas une par tentative"


def _real_app(models: SequenceModelManager) -> FastAPI:
    """Même forme que main.app : middleware HTTP de main.py + route proxifiée."""
    app = FastAPI()
    app.add_middleware(main.RequestLogMiddleware)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await proxy.proxy_request(request, "/v1/chat/completions", USER, models)

    return app


@pytest.mark.anyio
@pytest.mark.parametrize("http", ["h11", "httptools"])
async def test_real_uvicorn_disconnect_still_cancels_the_retried_request(
    cluster_mode, usage, http,
):
    """
    La première tentative annule son veilleur de déconnexion ; celui de la
    seconde doit encore voir `http.disconnect` à travers le middleware HTTP
    de main.py, sinon une génération rejouée tournerait pour personne.
    """
    dead, alive = FakeHandle(8001), FakeHandle(8002)
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == dead.port:
            raise httpx.ConnectError("connexion refusée", request=request)
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return httpx.Response(200, json=_JSON_OK)

    _inject(handler)
    models = SequenceModelManager(dead, alive)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        _real_app(models), log_level="warning", lifespan="off",
        access_log=False, ws="none", http=http,
    ))
    task = asyncio.ensure_future(server.serve(sockets=[sock]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        body = _body(stream=False)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
        )
        await writer.drain()
        await asyncio.wait_for(started.wait(), timeout=5)
        writer.close()  # le client abandonne pendant la seconde tentative

        await asyncio.wait_for(cancelled.wait(), timeout=5)
        for _ in range(500):
            if alive.unpin_calls:
                break
            await asyncio.sleep(0.01)
        await usage.flush()
        assert models.calls == 2
        assert dead.pins == alive.pins == (1, 1)
        assert usage.statuses == [499]
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=10)


@pytest.mark.anyio
async def test_non_stream_retry_reload_failure_returns_its_mapped_error(
    cluster_mode, usage, monkeypatch,
):
    monkeypatch.setattr(proxy.settings, "capacity_queue_retry_after_seconds", 17)
    dead = FakeHandle(8001)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    _inject(handler)
    models = SequenceModelManager(
        dead, NoPlacementError("gpu-secret-7 : VRAM insuffisante"),
    )
    response = await proxy.proxy_request(
        _Request(_body(stream=False)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 503
    assert response.headers["retry-after"] == "17"
    assert "gpu-secret-7" not in response.body.decode()
    assert models.calls == 2
    assert dead.pins == (1, 1)
    assert dead.backend_failure_calls == 1
    assert usage.statuses == [503], "issue finale de la requête, journalisée une fois"


@pytest.mark.anyio
@pytest.mark.parametrize("exc_type", [httpx.ReadTimeout, httpx.PoolTimeout])
async def test_non_stream_timeouts_are_never_retried(cluster_mode, usage, exc_type):
    handle = FakeHandle(8001)

    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("trop lent", request=request)

    ports = _inject(handler)
    models = SequenceModelManager(handle, FakeHandle(8002))
    response = await proxy.proxy_request(
        _Request(_body(stream=False)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 504
    assert ports == [handle.port]
    assert models.calls == 1
    assert handle.pins == (1, 1)
    assert usage.statuses == [504]


@pytest.mark.anyio
async def test_non_stream_backend_http_error_is_never_retried(cluster_mode, usage):
    handle = FakeHandle(8001)
    ports = _inject(lambda request: httpx.Response(500, json={"error": {"message": "boom"}}))
    models = SequenceModelManager(handle, FakeHandle(8002))
    response = await proxy.proxy_request(
        _Request(_body(stream=False)), "/v1/chat/completions", USER, models,
    )
    await usage.flush()

    assert response.status_code == 500
    assert ports == [handle.port]
    assert models.calls == 1
    assert handle.pins == (1, 1)
    assert usage.statuses == [500]


@pytest.mark.anyio
async def test_non_stream_local_mode_never_retries(local_mode):
    handle = FakeHandle(8001)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connexion refusée", request=request)

    ports = _inject(handler)
    models = SequenceModelManager(handle, FakeHandle(8002))
    response = await proxy.proxy_request(
        _Request(_body(stream=False)), "/v1/chat/completions", USER, models,
    )

    assert response.status_code == 502
    assert ports == [handle.port]
    assert models.calls == 1
    assert handle.backend_failure_calls == 1
    assert handle.pins == (1, 1)


# ── 4. SEC-022 : aucun détail d'infrastructure dans un 503 cluster ───────────

def _logged(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.name == "proxy")


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [True, False])
async def test_cluster_load_uncertain_hides_node_and_operation(cluster_mode, caplog, stream):
    models = SequenceModelManager(ClusterLoadUncertainError("m", "node-secret-name", "op-123"))
    with caplog.at_level(logging.ERROR, logger="proxy"):
        response = await proxy.proxy_request(
            _Request(_body(stream=stream, model="m")), "/v1/chat/completions", USER, models,
        )

    raw = response.body.decode()
    assert response.status_code == 503
    assert "node-secret-name" not in raw
    assert "op-123" not in raw
    assert json.loads(raw)["error"] == {
        "message": proxy._CLUSTER_UNAVAILABLE_MESSAGE,
        "type": "server_error",
        "code": "503",
    }
    # Contrôle positif : le détail complet est au journal, avec le modèle.
    logged = _logged(caplog)
    assert "node-secret-name" in logged
    assert "op-123" in logged
    assert "'m'" in logged


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("llama-server http://10.1.2.3:8081/health muet après 120 s"),
        RuntimeError("agent : 500 /srv/models/secret.gguf introuvable sur 10.1.2.3:8081"),
    ],
    ids=["timeout", "runtime"],
)
async def test_cluster_load_error_never_leaks_url_port_or_path(cluster_mode, caplog, exc):
    with caplog.at_level(logging.ERROR, logger="proxy"):
        response = await proxy.proxy_request(
            _Request(_body(stream=False)), "/v1/chat/completions", USER,
            SequenceModelManager(exc),
        )

    raw = response.body.decode()
    assert response.status_code == 503
    for secret in ("10.1.2.3", "8081", "/srv/models", "http://"):
        assert secret not in raw
    assert json.loads(raw)["error"]["message"] == proxy._CLUSTER_UNAVAILABLE_MESSAGE
    logged = _logged(caplog)
    assert "10.1.2.3:8081" in logged
    assert MODEL_ID in logged


@pytest.mark.anyio
async def test_local_load_error_message_is_unchanged(local_mode):
    exc = RuntimeError("Le modèle 'test-model' s'est arrêté prématurément.")
    response = await proxy.proxy_request(
        _Request(_body(stream=False)), "/v1/chat/completions", USER,
        SequenceModelManager(exc),
    )

    assert response.status_code == 503
    assert json.loads(response.body)["error"]["message"] == str(exc)


# ── 5. COR-019 : « aucun placement » porte Retry-After ───────────────────────

def _relayed_no_placement() -> RuntimeError:
    """Forme de `ClusterManager._raise_placement_exhausted` : `RuntimeError(...) from NoPlacementError`."""
    cause = NoPlacementError("gpu-node-7 : VRAM insuffisante pour 'test-model'")
    exc = RuntimeError(str(cause))
    exc.__cause__ = cause
    return exc


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc",
    [
        NoPlacementError("gpu-node-7 : VRAM insuffisante pour 'test-model'"),
        _relayed_no_placement(),
    ],
    ids=["direct", "relayed"],
)
async def test_cluster_no_placement_is_503_with_retry_after(cluster_mode, monkeypatch, caplog, exc):
    monkeypatch.setattr(proxy.settings, "capacity_queue_retry_after_seconds", 17)
    with caplog.at_level(logging.WARNING, logger="proxy"):
        response = await proxy.proxy_request(
            _Request(_body(stream=False)), "/v1/chat/completions", USER,
            SequenceModelManager(exc),
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "17"
    raw = response.body.decode()
    assert "gpu-node-7" not in raw
    assert json.loads(raw)["error"]["message"] == proxy._CLUSTER_UNAVAILABLE_MESSAGE
    assert "gpu-node-7" in _logged(caplog)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc_type", [CapacityQueueFull, CapacityQueueTimeout, ModelReservedError],
)
async def test_cluster_capacity_errors_keep_retry_after(cluster_mode, monkeypatch, exc_type):
    monkeypatch.setattr(proxy.settings, "capacity_queue_retry_after_seconds", 17)
    response = await proxy.proxy_request(
        _Request(_body(stream=True)), "/v1/chat/completions", USER,
        SequenceModelManager(exc_type("indisponible sur gpu-node-7")),
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "17"
    assert json.loads(response.body)["error"]["message"] == proxy._CLUSTER_UNAVAILABLE_MESSAGE


@pytest.mark.anyio
@pytest.mark.parametrize("queue_enabled", [False, True], ids=["queue-off", "queue-on"])
async def test_real_cluster_capacity_refusal_reaches_client_with_retry_after(
    cluster_mode, monkeypatch, caplog, queue_enabled,
):
    """
    Vrai ClusterManager : le seul nœud porte une copie pinnée, le nouveau
    modèle n'y tiendrait qu'après son départ. Queue désactivée, le refus
    remonte tel quel (`RuntimeError` interne causé par
    `CapacityUnavailableError`) ; activée, il devient `CapacityQueueTimeout`.
    Dans les deux cas le client reçoit 503, `Retry-After` et le message
    générique.
    """
    monkeypatch.setattr(proxy.settings, "capacity_queue_enabled", queue_enabled)
    monkeypatch.setattr(proxy.settings, "capacity_queue_timeout_seconds", 0.05)
    monkeypatch.setattr(proxy.settings, "capacity_queue_retry_after_seconds", 17)
    backend = FakeNodeBackend("gpu-node-7", total_vram=48.0)
    manager = make_manager(
        [backend], models=[ClusterModelDef("old", 40.0), ClusterModelDef("new", 40.0)],
    )
    await manager.start_health_monitor()
    handle = await manager.ensure_model_loaded("old")
    handle.pin()
    try:
        with caplog.at_level(logging.WARNING, logger="proxy"):
            response = await proxy.proxy_request(
                _Request(_body(stream=False, model="new")), "/v1/chat/completions",
                USER, manager,
            )
    finally:
        handle.unpin()
        await manager.shutdown()

    assert response.status_code == 503
    assert response.headers["retry-after"] == "17"
    assert json.loads(response.body)["error"]["message"] == proxy._CLUSTER_UNAVAILABLE_MESSAGE
    assert "Capacité indisponible pour 'new'" in _logged(caplog)


@pytest.mark.anyio
async def test_real_cluster_load_failure_everywhere_is_not_a_capacity_wait(
    cluster_mode, monkeypatch, caplog,
):
    """
    Échec de chargement sur tous les nœuds (GGUF absent partout) : définitif,
    jamais présenté comme une capacité épuisée. `_raise_placement_exhausted`
    chaînait la `NoPlacementError` finale ; le proxy, qui lit `__cause__`,
    répondait au premier appel `Retry-After` (puis plus au suivant, l'échec
    étant en cache).
    """
    monkeypatch.setattr(proxy.settings, "capacity_queue_retry_after_seconds", 17)
    backend = FakeNodeBackend("gpu-node-7", fail_load="GGUF introuvable", fail_load_status=500)
    manager = make_manager([backend], models=[ClusterModelDef(MODEL_ID, 20.0)])
    await manager.start_health_monitor()
    try:
        with caplog.at_level(logging.WARNING, logger="proxy"):
            responses = [
                await proxy.proxy_request(
                    _Request(_body(stream=False)), "/v1/chat/completions",
                    USER, manager,
                )
                for _ in range(2)
            ]
    finally:
        await manager.shutdown()

    assert len(backend.load_calls) == 1  # contrôle : un vrai échec de chargement
    for response in responses:
        assert response.status_code == 503
        assert "retry-after" not in response.headers
        assert json.loads(response.body)["error"]["message"] == proxy._CLUSTER_UNAVAILABLE_MESSAGE
    logged = _logged(caplog)
    assert f"Chargement de '{MODEL_ID}' impossible" in logged
    assert "Capacité indisponible" not in logged
