"""
Tests pour cluster/node_client.py — RemoteNodeClient + LocalNodeAdapter.

Le RemoteNodeClient est testé via httpx.MockTransport (pas de vrai HTTPS),
ce qui permet de simuler des réponses 2xx/4xx/5xx, des timeouts et des
schémas invalides en restant 100% offline.
"""
from __future__ import annotations

import json

import httpx
import pytest

from cluster.node_client import (
    LocalNodeAdapter,
    NodeProtocolError,
    NodeUnreachableError,
    RemoteNodeClient,
)
from cluster.node_protocol import (
    NODE_PROTOCOL_VERSION,
    LoadResponse,
    NodeHealth,
    NodeStatus,
    UnloadResponse,
    deployment_digest,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_client(handler) -> RemoteNodeClient:
    """Construit un RemoteNodeClient avec un MockTransport — pas de réseau."""
    client = RemoteNodeClient(
        node_id="test-node",
        base_url="https://node.test:9443",
        agent_secret="s3cret",
        timeout_seconds=2.0,
        verify=False,
    )
    # Remplacer le transport interne par le mock
    client._client = httpx.AsyncClient(
        base_url="https://node.test:9443",
        transport=httpx.MockTransport(handler),
        headers={
            "Authorization": "Bearer s3cret",
            "User-Agent": "llm-gateway-orchestrator",
        },
    )
    return client


async def start_load(client: RemoteNodeClient, model_dict: dict) -> LoadResponse:
    """POST /agent/models/load avec une identité d'opération fixe (contrat CLU-005)."""
    return await client.start_load_model(
        model_dict,
        deployment_digest=deployment_digest(model_dict),
        generation_id="generation-test",
        operation_id="operation-test",
        deadline_seconds=60.0,
    )


@pytest.mark.anyio
async def test_remote_client_ignore_les_proxies_d_environnement():
    """
    Le client du plan de contrôle porte AGENT_SECRET, le secret partagé de tous
    les nœuds. Sans `trust_env=False`, httpx route aussi les URL privées via
    HTTPS_PROXY/ALL_PROXY : le proxy verrait le secret (surtout avec
    `tls_verify: false`, qui autorise un MITM).
    """
    client = RemoteNodeClient(
        node_id="test-node",
        base_url="https://node.test:9443",
        agent_secret="s3cret",
    )
    try:
        assert client._client._trust_env is False
    finally:
        await client.close()


HEALTH_OK = {
    "status": "ok",
    "agent_version": "1.0.0",
    "total_vram_gb": 120.0,
    "used_vram_gb": 0.0,
    "available_vram_gb": 120.0,
    "loaded_model_ids": [],
    "free_ports": 5,
}


# ── RemoteNodeClient — Happy paths ───────────────────────────────────────────

class TestRemoteClientHappyPath:
    @pytest.mark.anyio
    async def test_health_parses_response(self):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/agent/health"
            assert request.headers["Authorization"] == "Bearer s3cret"
            return httpx.Response(200, json=HEALTH_OK)

        client = make_client(handler)
        try:
            h = await client.health()
        finally:
            await client.close()

        assert isinstance(h, NodeHealth)
        assert h.total_vram_gb == 120.0
        assert h.free_ports == 5
        # Compatibilité ascendante : un ancien agent sans inventaire reste lu.
        assert h.gpu_measurement is None
        # Un agent qui n'annonce pas sa version de protocole est lu comme 0 :
        # reconnaissable, jamais confondu avec la version courante.
        assert h.protocol_version == 0

    @pytest.mark.anyio
    async def test_health_parses_announced_protocol_version(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={**HEALTH_OK, "protocol_version": NODE_PROTOCOL_VERSION},
            )

        client = make_client(handler)
        try:
            health = await client.health()
        finally:
            await client.close()

        assert health.protocol_version == NODE_PROTOCOL_VERSION

    def test_protocol_versions_are_ordered(self):
        """1 = protocole historique (sans annonce), 2 = annonce + cancel_loading."""
        assert NODE_PROTOCOL_VERSION == 2
        assert NodeHealth(
            total_vram_gb=1.0, used_vram_gb=0.0, available_vram_gb=1.0
        ).protocol_version == 0

    @pytest.mark.anyio
    async def test_health_parses_optional_gpu_measurement(self):
        body = {
            **HEALTH_OK,
            "gpu_measurement": {
                "status": "measured",
                "reason": "ok",
                "visible_uuids": ["GPU-visible"],
                "visible_used_mb": 256.0,
                "visible_total_mb": 2048.0,
                "devices": [
                    {
                        "index": 1,
                        "uuid": "GPU-visible",
                        "name": "NVIDIA Test",
                        "memory_used_mb": 256.0,
                        "memory_total_mb": 2048.0,
                        "memory_used_bytes": 268435456,
                        "memory_total_bytes": 2147483648,
                        "visible": True,
                    }
                ],
            },
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=body)

        client = make_client(handler)
        try:
            health = await client.health()
        finally:
            await client.close()

        assert health.gpu_measurement is not None
        assert health.gpu_measurement.visible_uuids == ["GPU-visible"]
        assert health.gpu_measurement.devices[0].uuid == "GPU-visible"

    @pytest.mark.anyio
    async def test_status_parses_response(self):
        body = {
            "node_id": "test-node",
            "health": HEALTH_OK,
            "models": [
                {
                    "id": "llama-70b",
                    "state": "ready",
                    "port": 8081,
                    "pid": 12345,
                    "vram_gb": 42.0,
                    "active_requests": 0,
                },
            ],
        }

        def handler(request):
            assert request.url.path == "/agent/status"
            return httpx.Response(200, json=body)

        client = make_client(handler)
        try:
            s = await client.status()
        finally:
            await client.close()

        assert isinstance(s, NodeStatus)
        assert s.node_id == "test-node"
        assert len(s.models) == 1
        assert s.models[0].id == "llama-70b"

    @pytest.mark.anyio
    async def test_load_model_sends_model_dict(self):
        captured = {}

        def handler(request):
            assert request.url.path == "/agent/models/load"
            captured["body"] = json.loads(request.content.decode())
            return httpx.Response(
                200,
                json={
                    "model_id": "m1",
                    "llama_url": "http://node.test:8081",
                    "internal_api_key": "key",
                    "port": 8081,
                    "pid": 999,
                    "already_loaded": False,
                },
            )

        client = make_client(handler)
        try:
            resp = await start_load(client, {"id": "m1", "path": "/x/y.gguf"})
        finally:
            await client.close()

        assert isinstance(resp, LoadResponse)
        assert resp.llama_url == "http://node.test:8081"
        assert resp.port == 8081
        assert captured["body"]["model"] == {"id": "m1", "path": "/x/y.gguf"}

    @pytest.mark.anyio
    async def test_unload_model_uses_path_segment(self):
        def handler(request):
            assert request.url.path == "/agent/models/llama-70b/unload"
            return httpx.Response(
                200,
                json={"model_id": "llama-70b", "unloaded": True, "freed_vram_gb": 42.0},
            )

        client = make_client(handler)
        try:
            resp = await client.unload_model("llama-70b")
        finally:
            await client.close()

        assert isinstance(resp, UnloadResponse)
        assert resp.unloaded is True
        assert resp.freed_vram_gb == 42.0
        # Agent antérieur au protocole 2 : champ absent, lu comme False.
        assert resp.load_cancelled is False

    @pytest.mark.anyio
    async def test_unload_model_sends_no_cancel_flag_by_default(self):
        """
        CLU-009 : sans demande explicite, l'agent garde son 409 sur un
        chargement en cours. Le client ne doit donc rien ajouter à l'URL.
        """
        seen: list[httpx.URL] = []

        def handler(request):
            seen.append(request.url)
            return httpx.Response(200, json={"model_id": "m1", "unloaded": True})

        client = make_client(handler)
        try:
            await client.unload_model("m1")
        finally:
            await client.close()

        assert seen[0].path == "/agent/models/m1/unload"
        assert seen[0].query == b""

    @pytest.mark.anyio
    async def test_unload_model_can_cancel_an_inflight_load(self):
        seen: list[httpx.URL] = []

        def handler(request):
            seen.append(request.url)
            return httpx.Response(
                200,
                json={
                    "model_id": "m1",
                    "unloaded": True,
                    "freed_vram_gb": 8.0,
                    "message": "Chargement en cours annulé (opération op-1).",
                    "load_cancelled": True,
                },
            )

        client = make_client(handler)
        try:
            resp = await client.unload_model("m1", cancel_loading=True)
        finally:
            await client.close()

        assert seen[0].path == "/agent/models/m1/unload"
        assert seen[0].params.get("cancel_loading") == "true"
        assert resp.load_cancelled is True
        assert resp.freed_vram_gb == 8.0

    @pytest.mark.anyio
    async def test_unload_all(self):
        called = {"count": 0}

        def handler(request):
            called["count"] += 1
            assert request.url.path == "/agent/unload-all"
            return httpx.Response(200, json={})

        client = make_client(handler)
        try:
            await client.unload_all()
        finally:
            await client.close()

        assert called["count"] == 1


# ── RemoteNodeClient — Sécurité : reconstruction de llama_url (anti-SSRF) ─────

class TestRemoteClientTrustedLlamaUrl:
    """
    Le llama_url renvoyé par l'agent n'est JAMAIS utilisé tel quel : il est
    reconstruit à partir de l'hôte réel du nœud (base_url) + le port retourné.
    """

    def _load_handler(self, llama_url: str, port: int = 8081, already: bool = False):
        def handler(request):
            assert request.url.path == "/agent/models/load"
            return httpx.Response(
                200,
                json={
                    "model_id": "m1",
                    "llama_url": llama_url,
                    "internal_api_key": "key",
                    "port": port,
                    "pid": 999,
                    "already_loaded": already,
                },
            )

        return handler

    @pytest.mark.anyio
    async def test_loopback_url_is_rebound_to_node_host(self):
        # L'agent renvoie 127.0.0.1 (défaut) → doit être remplacé par l'hôte du nœud.
        client = make_client(self._load_handler("http://127.0.0.1:8081"))
        try:
            resp = await start_load(client, {"id": "m1"})
        finally:
            await client.close()
        assert resp.llama_url == "http://node.test:8081"

    @pytest.mark.anyio
    async def test_attacker_url_is_ignored(self):
        # Un agent compromis / MITM renvoie une URL arbitraire → ignorée.
        client = make_client(self._load_handler("http://attacker.example:80"))
        try:
            resp = await start_load(client, {"id": "m1"})
        finally:
            await client.close()
        assert resp.llama_url == "http://node.test:8081"
        assert "attacker.example" not in resp.llama_url

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "reported_url", ["http://0.0.0.0:8081", "http://[::]:8081"]
    )
    async def test_wildcard_bind_is_rebound_without_mismatch_warning(
        self, caplog, reported_url
    ):
        client = make_client(self._load_handler(reported_url))
        try:
            resp = await start_load(client, {"id": "m1"})
        finally:
            await client.close()

        assert resp.llama_url == "http://node.test:8081"
        assert not any("diffère" in record.message for record in caplog.records)

    @pytest.mark.anyio
    async def test_already_loaded_url_is_also_rebound(self):
        # already_loaded=True passe par le même load_model → même correction.
        client = make_client(
            self._load_handler("http://attacker.example:80", port=8082, already=True)
        )
        try:
            resp = await start_load(client, {"id": "m1"})
        finally:
            await client.close()
        assert resp.already_loaded is True
        assert resp.llama_url == "http://node.test:8082"

    @pytest.mark.anyio
    async def test_ipv6_node_host_is_bracketed_in_reconstructed_url(self):
        client = RemoteNodeClient(
            node_id="ipv6-node",
            base_url="https://[fd00::1234]:9443",
            agent_secret="secret",
            verify=False,
        )

        def handler(request):
            return httpx.Response(
                200,
                json={
                    "model_id": "m1",
                    "llama_url": "http://[fd00::1234]:8081",
                    "internal_api_key": "key",
                    "port": 8081,
                },
            )

        client._client = httpx.AsyncClient(
            base_url="https://[fd00::1234]:9443",
            transport=httpx.MockTransport(handler),
        )
        try:
            response = await start_load(client, {"id": "m1"})
        finally:
            await client.close()

        assert response.llama_url == "http://[fd00::1234]:8081"

    @pytest.mark.anyio
    async def test_port_out_of_range_zero_raises_protocol_error(self):
        client = make_client(self._load_handler("http://node.test:8081", port=0))
        try:
            with pytest.raises(NodeProtocolError, match="port"):
                await start_load(client, {"id": "m1"})
        finally:
            await client.close()

    @pytest.mark.anyio
    async def test_port_out_of_range_high_raises_protocol_error(self):
        client = make_client(self._load_handler("http://node.test:8081", port=999999))
        try:
            with pytest.raises(NodeProtocolError, match="port"):
                await start_load(client, {"id": "m1"})
        finally:
            await client.close()


# ── RemoteNodeClient — Timeout de chargement dédié ───────────────────────────

class TestRemoteClientTimeouts:
    """
    Le POST de load n'attend que l'acceptation (timeout court du plan de
    contrôle, borné par l'échéance) ; unload et unload-all disposent d'un
    budget dédié couvrant l'arrêt du llama-server côté agent (SIGTERM 10 s +
    reap jusqu'à 15 s), au lieu du timeout court de 10 s.
    """

    @staticmethod
    def _spy_client(**kwargs) -> tuple[RemoteNodeClient, list]:
        captured: list = []
        client = RemoteNodeClient(
            node_id="test-node",
            base_url="https://node.test:9443",
            agent_secret="s3cret",
            verify=False,
            **kwargs,
        )
        original_post = client._post

        async def spy_post(path, *, json=None, timeout=None):
            captured.append((path, timeout))
            return await original_post(path, json=json, timeout=timeout)

        client._post = spy_post

        def handler(request):
            path = request.url.path
            if path == "/agent/models/load":
                return httpx.Response(
                    202,
                    json={
                        "model_id": "m1",
                        "state": "accepted",
                        "progress": 0.1,
                    },
                )
            if path.endswith("/unload"):
                return httpx.Response(
                    200, json={"model_id": "m1", "unloaded": True}
                )
            return httpx.Response(200, json={"unloaded": True})

        client._client = httpx.AsyncClient(
            base_url="https://node.test:9443",
            transport=httpx.MockTransport(handler),
        )
        return client, captured

    @pytest.mark.anyio
    async def test_unload_uses_dedicated_timeout_not_request_timeout(self):
        client, captured = self._spy_client(
            timeout_seconds=2.0, unload_timeout_seconds=45.0
        )
        try:
            await start_load(client, {"id": "m1"})
            await client.unload_model("m1")
            await client.unload_all()
        finally:
            await client.close()

        by_path = dict(captured)
        # Contrôle positif : le load garde le timeout court d'acceptation.
        assert by_path["/agent/models/load"] == 2.0
        assert by_path["/agent/models/m1/unload"] == 45.0
        assert by_path["/agent/unload-all"] == 45.0

    @pytest.mark.anyio
    async def test_default_unload_timeout_covers_agent_shutdown_budget(self):
        client, captured = self._spy_client(timeout_seconds=10.0)
        try:
            await client.unload_model("m1")
        finally:
            await client.close()
        # SIGTERM (10 s) + reap (15 s) côté agent : le défaut doit les couvrir.
        assert dict(captured)["/agent/models/m1/unload"] >= 30.0


# ── RemoteNodeClient — Erreurs réseau ────────────────────────────────────────

class TestRemoteClientNetworkErrors:
    @pytest.mark.anyio
    async def test_connect_error_raises_unreachable(self):
        def handler(request):
            raise httpx.ConnectError("connection refused")

        client = make_client(handler)
        try:
            with pytest.raises(NodeUnreachableError, match="injoignable"):
                await client.health()
        finally:
            await client.close()

    @pytest.mark.anyio
    async def test_timeout_raises_unreachable(self):
        def handler(request):
            raise httpx.ReadTimeout("timeout")

        client = make_client(handler)
        try:
            with pytest.raises(NodeUnreachableError):
                await client.status()
        finally:
            await client.close()

    @pytest.mark.anyio
    async def test_read_error_on_post_raises_unreachable(self):
        def handler(request):
            raise httpx.ReadError("network down")

        client = make_client(handler)
        try:
            with pytest.raises(NodeUnreachableError):
                await start_load(client, {"id": "x"})
        finally:
            await client.close()

    @pytest.mark.anyio
    async def test_remote_protocol_error_raises_unreachable(self):
        def handler(request):
            raise httpx.RemoteProtocolError("peer disconnected")

        client = make_client(handler)
        try:
            with pytest.raises(NodeUnreachableError, match="RemoteProtocolError"):
                await client.health()
        finally:
            await client.close()


# ── RemoteNodeClient — Erreurs protocole ─────────────────────────────────────

class TestRemoteClientProtocolErrors:
    @pytest.mark.anyio
    async def test_500_raises_protocol_error(self):
        def handler(request):
            return httpx.Response(500, text="boom")

        client = make_client(handler)
        try:
            with pytest.raises(NodeProtocolError, match="500"):
                await client.health()
        finally:
            await client.close()

    @pytest.mark.anyio
    async def test_403_raises_protocol_error(self):
        def handler(request):
            return httpx.Response(403, text="bad secret")

        client = make_client(handler)
        try:
            with pytest.raises(NodeProtocolError, match="403"):
                await client.health()
        finally:
            await client.close()

    @pytest.mark.anyio
    async def test_invalid_json_raises_protocol_error(self):
        def handler(request):
            return httpx.Response(200, text="not json")

        client = make_client(handler)
        try:
            with pytest.raises(NodeProtocolError):
                await client.health()
        finally:
            await client.close()

    @pytest.mark.anyio
    async def test_schema_mismatch_raises_protocol_error(self):
        def handler(request):
            # Manque total_vram_gb (champ obligatoire)
            return httpx.Response(200, json={"status": "ok"})

        client = make_client(handler)
        try:
            with pytest.raises(NodeProtocolError, match="schéma"):
                await client.health()
        finally:
            await client.close()


# ── LocalNodeAdapter ─────────────────────────────────────────────────────────

class FakeBackend:
    """Backend trivial pour exercer LocalNodeAdapter sans dépendre d'asyncio I/O."""

    def __init__(self):
        self.loaded: list[str] = []
        self.unloaded: list[str] = []
        self.all_unloaded = False

    async def health(self) -> NodeHealth:
        return NodeHealth(
            total_vram_gb=48.0,
            used_vram_gb=10.0,
            available_vram_gb=38.0,
            loaded_model_ids=list(self.loaded),
            free_ports=4,
        )

    async def status(self) -> NodeStatus:
        return NodeStatus(node_id="local", health=await self.health(), models=[])

    async def load_model(self, model_dict: dict) -> LoadResponse:
        self.loaded.append(model_dict["id"])
        return LoadResponse(
            model_id=model_dict["id"],
            llama_url="http://127.0.0.1:8081",
            internal_api_key="local-key",
            port=8081,
        )

    async def unload_model(self, model_id: str) -> UnloadResponse:
        self.unloaded.append(model_id)
        return UnloadResponse(model_id=model_id, unloaded=True, freed_vram_gb=10.0)

    async def unload_all(self) -> None:
        self.all_unloaded = True


class TestLocalNodeAdapter:
    @pytest.mark.anyio
    async def test_routes_to_backend(self):
        backend = FakeBackend()
        adapter = LocalNodeAdapter("local", backend)

        h = await adapter.health()
        assert h.total_vram_gb == 48.0

        load = await adapter.start_load_model(
            {"id": "m1"},
            deployment_digest="d" * 64,
            generation_id="generation",
            operation_id="operation",
            deadline_seconds=30.0,
        )
        # Backend synchrone : son résultat est déjà l'état terminal, avec
        # l'identité de l'opération demandée.
        assert load.model_id == "m1"
        assert load.state == "ready"
        assert load.operation_id == "operation"
        assert backend.loaded == ["m1"]

        unload = await adapter.unload_model("m1")
        assert unload.unloaded is True
        assert backend.unloaded == ["m1"]

        await adapter.unload_all()
        assert backend.all_unloaded is True

        # close() est un no-op pour le local — ne doit pas lever
        await adapter.close()

    def test_base_url_is_inprocess(self):
        adapter = LocalNodeAdapter("local", FakeBackend())
        assert adapter.base_url == "in-process"

    @pytest.mark.anyio
    async def test_cancel_loading_is_forwarded_only_when_requested(self):
        """
        Un backend in-process existant (`unload_model(model_id)`) reste appelé
        à l'identique ; le drapeau n'est transmis que s'il est demandé.
        """
        calls: list[tuple[str, dict]] = []

        class CancellingBackend(FakeBackend):
            async def unload_model(self, model_id: str, **kwargs) -> UnloadResponse:
                calls.append((model_id, kwargs))
                return UnloadResponse(
                    model_id=model_id,
                    unloaded=True,
                    load_cancelled=bool(kwargs.get("cancel_loading")),
                )

        adapter = LocalNodeAdapter("local", CancellingBackend())
        legacy = LocalNodeAdapter("local", FakeBackend())

        plain = await adapter.unload_model("m1")
        cancelled = await adapter.unload_model("m1", cancel_loading=True)
        legacy_plain = await legacy.unload_model("m1")

        assert calls == [("m1", {}), ("m1", {"cancel_loading": True})]
        assert plain.load_cancelled is False
        assert cancelled.load_cancelled is True
        assert legacy_plain.unloaded is True
