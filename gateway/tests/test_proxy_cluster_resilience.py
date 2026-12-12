"""
Résilience du data-plane côté proxy en mode cluster (CLU-007).

- Keepalive TCP du client d'inférence partagé : un nœud disparu sans RST
  remonte en erreur de lecture en une trentaine de secondes, au lieu de laisser
  la requête pendue (modèle pinné) jusqu'au timeout de lecture de 600 s.
"""
from __future__ import annotations

import asyncio
import socket

import pytest

import proxy


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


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


