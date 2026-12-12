"""
Résilience du data-plane côté proxy en mode cluster (CLU-007, SEC-022, COR-019).

- Keepalive TCP du client d'inférence partagé : un nœud disparu sans RST
  remonte en erreur de lecture en une trentaine de secondes, au lieu de laisser
  la requête pendue (modèle pinné) jusqu'au timeout de lecture de 600 s.
- SEC-022 : en cluster, un 503 de chargement ne porte ni identifiant de nœud
  ou d'opération, ni URL, port ou chemin ; le détail reste au journal.
- COR-019 : un 503 « aucun placement » porte `Retry-After`, comme la queue
  d'admission.

Règle des tests d'absence (AGENTS.md) : chaque « absent du corps » est adossé
à un contrôle positif : le même détail lu dans le journal.
"""
from __future__ import annotations

import asyncio
import json
import logging
import socket

import pytest

import proxy
from cluster.cluster_manager import ClusterLoadUncertainError
from cluster.scheduler import NoPlacementError
from model_manager import CapacityQueueFull, CapacityQueueTimeout, ModelReservedError
from tests.test_cluster_manager import FakeModelDef as ClusterModelDef
from tests.test_cluster_manager import FakeNodeBackend, make_manager

USER = {"user_id": "u1", "key_id": "k1"}
MODEL_ID = "test-model"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ── Doubles de test ───────────────────────────────────────────────────────────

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


@pytest.fixture
def cluster_mode(monkeypatch) -> None:
    monkeypatch.setattr(proxy.settings, "cluster_mode", "cluster")


@pytest.fixture
def local_mode(monkeypatch) -> None:
    monkeypatch.setattr(proxy.settings, "cluster_mode", "local")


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
