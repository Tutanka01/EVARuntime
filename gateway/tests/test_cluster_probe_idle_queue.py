"""
Durcissement de l'orchestrateur, second lot (audit cluster 2026-12) :

  - CLU-007 : sonde du plan de données (GET /health direct vers chaque
    llama-server routable, seuil d'échecs consécutifs, jamais sous un lock) ;
  - CLU-008 : déchargement d'inactivité piloté par la gateway, mêmes réglages
    que le mode local (global + `idle_timeout_seconds` par modèle, 0 = jamais) ;
  - COR-019 : queue d'admission cohérente avec le mode local (mêmes réglages,
    mêmes exceptions `CapacityQueueFull` / `CapacityQueueTimeout`).
"""
from __future__ import annotations

import asyncio
import socket
import time

import httpx
import pytest

import capacity_errors
import model_events
from capacity_errors import CapacityQueueError, CapacityQueueFull, CapacityQueueTimeout
from cluster.cluster_manager import ClusterLoadConflictError, _LoadedInfo, _PendingLoad
from cluster.node_protocol import LoadResponse, deployment_digest
from cluster.scheduler import NoPlacementError
from config import settings
from tests.test_cluster_manager import FakeModelDef, FakeNodeBackend, make_manager
from tests.test_cluster_regressions import DigestModelDef, _until


class ProbeTransport(httpx.AsyncBaseTransport):
    """
    llama-server simulé côté data-plane, piloté par `hôte:port` :
    `up` (200), `busy` (503 : serveur vivant mais saturé), `down` (connexion
    refusée), `hang` (aucune réponse, jamais).
    """

    def __init__(self) -> None:
        self.modes: dict[str, str] = {}
        self.requests: list[httpx.Request] = []
        self.hanging = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        mode = self.modes.get(f"{request.url.host}:{request.url.port}", "up")
        if mode == "down":
            raise httpx.ConnectError("connexion refusée", request=request)
        if mode == "hang":
            self.hanging.set()
            await asyncio.Event().wait()
        if mode == "busy":
            return httpx.Response(503, json={"error": "loading"})
        return httpx.Response(200, json={"status": "ok"})

    def hosts(self) -> list[str]:
        return [f"{r.url.host}:{r.url.port}" for r in self.requests]


class IdleModelDef(FakeModelDef):
    """
    Définition portant un `idle_timeout_seconds` par modèle, sérialisé par
    `to_dict()` comme le fait `ModelDefinition` (persistance du registre).
    """

    def __init__(self, mid: str, vram: float, idle_timeout_seconds: int | None):
        super().__init__(mid, vram)
        self.idle_timeout_seconds = idle_timeout_seconds

    def to_dict(self) -> dict:
        d = super().to_dict()
        if self.idle_timeout_seconds is not None:
            d["idle_timeout_seconds"] = self.idle_timeout_seconds
        return d


@pytest.fixture
def events():
    """Capture le journal `model_events` (le puits d'origine est restauré)."""
    captured: list = []
    previous = model_events._sink
    model_events.set_sink(captured.append)
    try:
        yield captured
    finally:
        model_events.set_sink(previous)


@pytest.fixture
def queue_settings(monkeypatch):
    monkeypatch.setattr(settings, "capacity_queue_enabled", True)
    monkeypatch.setattr(settings, "capacity_queue_timeout_seconds", 5)
    monkeypatch.setattr(settings, "capacity_queue_max_waiters", 10)


# ── CLU-007 : sonde du plan de données ────────────────────────────────────────

class TestDataPlaneProbe:
    @pytest.mark.anyio
    async def test_threshold_invalidates_route_and_success_resets(self, monkeypatch):
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 3)
        transport = ProbeTransport()
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend], data_plane_transport=transport)
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            state = mgr._nodes["a"]

            transport.modes["a:8081"] = "down"
            await mgr._probe_data_plane()
            await mgr._probe_data_plane()
            # Une réponse, même isolée, remet le compteur à zéro.
            transport.modes["a:8081"] = "up"
            await mgr._probe_data_plane()
            transport.modes["a:8081"] = "down"
            await mgr._probe_data_plane()
            await mgr._probe_data_plane()
            assert mgr._placement.get("m1") == "a"
            assert "m1" not in state.suspect_models

            await mgr._probe_data_plane()
            # Mêmes conséquences qu'un échec vu par le proxy.
            assert "m1" not in mgr._placement
            assert "m1" in state.suspect_models
            assert state.loaded["m1"] is handle._info

            # Même authentification que le proxy, route /health.
            first = transport.requests[0]
            assert first.url.path == "/health"
            assert first.headers["authorization"] == handle.auth_headers()["Authorization"]
            # Une copie suspecte n'est plus sondée.
            sent = len(transport.requests)
            await mgr._probe_data_plane()
            assert len(transport.requests) == sent
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_in_place_update_resets_the_probe_counter(self, monkeypatch):
        # Les échecs comptés visaient l'ancien processus : hérités, la copie
        # mise à jour en place serait suspecte avant d'atteindre le seuil.
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 3)
        transport = ProbeTransport()
        backend = FakeNodeBackend("a")
        model = FakeModelDef("m1", 20.0)
        mgr = make_manager([backend], models=[model], data_plane_transport=transport)
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            info = handle._info
            state = mgr._nodes["a"]
            transport.modes["a:8081"] = "down"
            await mgr._probe_data_plane()
            await mgr._probe_data_plane()
            assert info.data_plane_failures == 2  # contrôle : compteur entamé

            # Échec vu par le proxy, puis reprise de la même entrée sur le même
            # nœud par un load idempotent (`_refresh_reconciled`).
            await handle.report_backend_failure()
            again = await mgr.ensure_model_loaded("m1")
            assert again._info is info
            assert info.data_plane_failures == 0

            # Chargement abouti sur l'entrée existante (`_finish_pending_load`).
            info.data_plane_failures = 2
            pending = _PendingLoad(
                model_id="m1",
                deployment_digest=deployment_digest(model.to_dict()),
                generation_id="generation-2",
                operation_id="operation-2",
                vram_gb=20.0,
            )
            state.pending_loads["m1"] = pending
            response = LoadResponse(
                model_id="m1",
                deployment_digest=pending.deployment_digest,
                generation_id="generation-2",
                operation_id="operation-2",
                state="ready",
                llama_url="http://a:8082",
                internal_api_key="new-key",
                port=8082,
            )
            finished = await mgr._finish_pending_load(state, model, pending, response)
            assert finished._info is info
            assert info.data_plane_failures == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_any_http_status_proves_the_process_is_alive(self, monkeypatch):
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 1)
        transport = ProbeTransport()
        transport.modes["a:8081"] = "busy"
        mgr = make_manager([FakeNodeBackend("a")], data_plane_transport=transport)
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            for _ in range(3):
                await mgr._probe_data_plane()
            assert len(transport.requests) == 3
            assert mgr._placement.get("m1") == "a"
            assert "m1" not in mgr._nodes["a"].suspect_models
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_offline_node_is_not_probed(self, monkeypatch):
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 1)
        transport = ProbeTransport()
        mgr = make_manager(
            [FakeNodeBackend("a"), FakeNodeBackend("b")],
            data_plane_transport=transport,
        )
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")  # best-fit : a
            await mgr.ensure_model_loaded("m2")  # 40 GB : b
            assert mgr._placement == {"m1": "a", "m2": "b"}
            mgr._nodes["b"].online = False

            await mgr._probe_data_plane()
            # Contrôle positif : le nœud en ligne est bien sondé.
            assert transport.hosts() == ["a:8081"]
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_dead_duplicate_becomes_suspect_without_touching_the_route(
        self, monkeypatch
    ):
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 1)
        transport = ProbeTransport()
        mgr = make_manager(
            [FakeNodeBackend("a"), FakeNodeBackend("b")],
            data_plane_transport=transport,
        )
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")  # route primaire sur a
            # Doublon revenu d'un nœud offline, suivi mais hors route.
            mgr._nodes["b"].loaded["m1"] = _LoadedInfo(
                node_id="b",
                llama_url="http://b:8083",
                internal_api_key="k",
                vram_gb=20.0,
            )
            transport.modes["b:8083"] = "down"

            await mgr._probe_data_plane()

            assert "m1" in mgr._nodes["b"].suspect_models
            assert mgr._placement.get("m1") == "a"
            assert "m1" not in mgr._nodes["a"].suspect_models
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_real_sockets_reconciled_copy_alive_and_closed_port_dead(
        self, monkeypatch
    ):
        """
        Vrais sockets (transport httpx par défaut). Une entrée réconciliée n'a
        pas encore de clé interne : `Bearer ` vide est refusé localement par
        httpx (LocalProtocolError), ce qui ne prouve rien sur le serveur.
        """
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 3)
        received: list[bytes] = []

        async def llama_health(reader, writer):
            try:
                received.append(await reader.readuntil(b"\r\n\r\n"))
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                )
                await writer.drain()
            except asyncio.IncompleteReadError:
                pass  # requête jamais envoyée par le client
            finally:
                writer.close()

        server = await asyncio.start_server(llama_health, "127.0.0.1", 0)
        alive_port = server.sockets[0].getsockname()[1]
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
        probe.close()

        mgr = make_manager(
            [FakeNodeBackend("a", total_vram=96.0)],
            data_plane_transport=httpx.AsyncHTTPTransport(),
        )
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            await mgr.ensure_model_loaded("m2")
            state = mgr._nodes["a"]
            reconciled = state.loaded["m1"]
            reconciled.llama_url = f"http://127.0.0.1:{alive_port}"
            reconciled.internal_api_key = ""
            state.loaded["m2"].llama_url = f"http://127.0.0.1:{closed_port}"

            await mgr._probe_data_plane()

            assert reconciled.data_plane_failures == 0
            assert len(received) == 1
            assert b"authorization" not in received[0].lower()
            assert state.loaded["m2"].data_plane_failures == 1
        finally:
            server.close()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_disabled_probe_sends_nothing(self, monkeypatch):
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 0)
        transport = ProbeTransport()
        mgr = make_manager([FakeNodeBackend("a")], data_plane_transport=transport)
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            await mgr._heartbeat_round()
            assert transport.requests == []
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_hanging_probe_blocks_neither_heartbeat_nor_locks(self, monkeypatch):
        monkeypatch.setattr(settings, "cluster_data_plane_failures", 3)
        monkeypatch.setattr(settings, "cluster_data_plane_probe_timeout", 0.3)
        transport = ProbeTransport()
        transport.modes["a:8081"] = "hang"
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], data_plane_transport=transport)
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            state = mgr._nodes["a"]
            backend._reserved_vram = 4.0  # visible au prochain health

            round_task = asyncio.create_task(mgr._heartbeat_round())
            await asyncio.wait_for(transport.hanging.wait(), 1.0)
            # Le plan de contrôle est traité pendant que la sonde pend.
            await _until(
                lambda: state.last_health.available_vram_gb == pytest.approx(24.0)
            )
            assert not mgr._lock.locked()
            async with asyncio.timeout(0.1):
                async with state.operation_lock:
                    pass
            assert not round_task.done()

            started = time.monotonic()
            await asyncio.wait_for(round_task, 2.0)
            # Borné par le timeout de la sonde, pas par le serveur.
            assert time.monotonic() - started < 1.0
            assert state.loaded["m1"].data_plane_failures == 1
            assert mgr._placement.get("m1") == "a"
        finally:
            await mgr.shutdown()


# ── CLU-008 : déchargement d'inactivité piloté par la gateway ────────────────

def _backdate(info, seconds: float) -> None:
    info._last_request = time.monotonic() - seconds


class TestIdleUnload:
    @pytest.mark.anyio
    async def test_idle_copy_is_unloaded_and_journaled(self, monkeypatch, events):
        monkeypatch.setattr(settings, "idle_timeout_seconds", 60)
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            _backdate(handle._info, 120)

            await mgr._unload_idle_copies()

            assert backend.unload_calls == ["m1"]
            assert "m1" not in mgr._nodes["a"].loaded
            assert "m1" not in mgr._placement
            idle = [e for e in events if e.kind == model_events.IDLE_UNLOADED]
            assert len(idle) == 1
            assert idle[0].model_id == "m1"
            assert idle[0].source == "watchdog"
            assert idle[0].data["node"] == "a"
            assert idle[0].data["idle_seconds"] >= 120
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_recent_copy_is_kept(self, monkeypatch):
        monkeypatch.setattr(settings, "idle_timeout_seconds", 60)
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            _backdate(handle._info, 30)
            await mgr._unload_idle_copies()
            assert backend.unload_calls == []
            assert mgr._placement.get("m1") == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_pinned_copy_is_never_idle_unloaded(self, monkeypatch, events):
        monkeypatch.setattr(settings, "idle_timeout_seconds", 60)
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            handle.pin()
            # Un stream plus long que le délai ne rafraîchit pas l'horodatage.
            _backdate(handle._info, 600)
            await mgr._unload_idle_copies()
            assert backend.unload_calls == []
            assert mgr._nodes["a"].loaded["m1"] is handle._info

            # Fenêtre fraîche à la fin de la requête, comme en local.
            handle.unpin()
            await mgr._unload_idle_copies()
            assert backend.unload_calls == []
            assert not [e for e in events if e.kind == model_events.IDLE_UNLOADED]
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_pin_taken_while_waiting_for_the_node_is_rechecked(self, monkeypatch):
        monkeypatch.setattr(settings, "idle_timeout_seconds", 60)
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            _backdate(handle._info, 120)
            state = mgr._nodes["a"]

            await state.operation_lock.acquire()
            task = asyncio.create_task(mgr._unload_idle_copies())
            for _ in range(5):
                await asyncio.sleep(0)  # candidat retenu, attente du nœud
            handle.pin()
            state.operation_lock.release()
            await asyncio.wait_for(task, 1.0)

            assert backend.unload_calls == []
            assert state.loaded["m1"] is handle._info
            assert handle._info.evicting is False
        finally:
            handle.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_busy_node_is_skipped_without_waiting(self, monkeypatch):
        monkeypatch.setattr(settings, "idle_timeout_seconds", 60)
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        state = mgr._nodes["a"]
        try:
            handle = await mgr.ensure_model_loaded("m1")
            _backdate(handle._info, 120)
            async with state.operation_lock:  # load long d'un autre modèle
                await asyncio.wait_for(mgr._unload_idle_copies(), 1.0)
            assert backend.unload_calls == []
            # Rejoué au passage suivant.
            await mgr._unload_idle_copies()
            assert backend.unload_calls == ["m1"]
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_pending_load_is_never_touched(self, monkeypatch):
        monkeypatch.setattr(settings, "idle_timeout_seconds", 60)
        backend = FakeNodeBackend("a")
        model = FakeModelDef("m1", 20.0)
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            _backdate(handle._info, 120)
            mgr._nodes["a"].pending_loads["m1"] = _PendingLoad(
                model_id="m1",
                deployment_digest=deployment_digest(model.to_dict()),
                generation_id="g2",
                operation_id="op2",
                vram_gb=20.0,
            )
            await mgr._unload_idle_copies()
            assert backend.unload_calls == []
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_per_model_zero_never_and_override(self, monkeypatch, events):
        monkeypatch.setattr(settings, "idle_timeout_seconds", 3600)
        backend = FakeNodeBackend("a", total_vram=96.0)
        models = [
            IdleModelDef("never", 10.0, 0),
            IdleModelDef("short", 10.0, 10),
            IdleModelDef("default", 10.0, None),
        ]
        mgr = make_manager([backend], models=models)
        await mgr.start_health_monitor()
        try:
            handles = {mid: await mgr.ensure_model_loaded(mid) for mid in ("never", "short", "default")}
            for handle in handles.values():
                _backdate(handle._info, 7200 if handle.model.id == "never" else 20)

            await mgr._unload_idle_copies()

            # 0 = jamais ; 10 s par modèle prime sur 3600 s global.
            assert backend.unload_calls == ["short"]
            assert set(mgr._nodes["a"].loaded) == {"never", "default"}
            assert [e.model_id for e in events if e.kind == model_events.IDLE_UNLOADED] == ["short"]
        finally:
            await mgr.shutdown()


    @pytest.mark.anyio
    async def test_idle_timeout_change_keeps_the_copy_in_service(self):
        # Réglage propre à la gateway : hors digest et jamais envoyé à l'agent.
        # Haché, un PATCH de ce seul champ périmait la génération : 503
        # « génération en service » pendant un stream, puis rechargement.
        backend = FakeNodeBackend("a")
        model = IdleModelDef("m1", 20.0, 300)
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            stream = await mgr.ensure_model_loaded("m1")
            stream.pin()
            assert "idle_timeout_seconds" in model.to_dict()  # contrôle : persisté
            assert "idle_timeout_seconds" not in backend.load_calls[0]
            assert stream._info.deployment_digest == deployment_digest(
                IdleModelDef("m1", 20.0, None).to_dict()
            )

            model.idle_timeout_seconds = 600
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            assert handle._info is stream._info
            assert len(backend.load_calls) == 1
            assert backend.unload_calls == []
            assert mgr._idle_timeout_for("m1") == 600
            stream.unpin()
        finally:
            await mgr.shutdown()


# ── COR-019 : queue d'admission cohérente avec le mode local ─────────────────

def _blocking_models() -> list[FakeModelDef]:
    return [FakeModelDef("old", 40.0), FakeModelDef("new", 40.0)]


class TestAdmissionQueue:
    def test_same_exception_classes_as_local_mode(self):
        import model_manager

        assert model_manager.CapacityQueueFull is capacity_errors.CapacityQueueFull
        assert model_manager.CapacityQueueTimeout is capacity_errors.CapacityQueueTimeout

    @pytest.mark.anyio
    async def test_waiter_is_woken_by_unpin_and_placed(self, queue_settings):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=_blocking_models())
        await mgr.start_health_monitor()
        try:
            blocker = await mgr.ensure_model_loaded("old")
            blocker.pin()
            waiter = asyncio.create_task(mgr.ensure_model_loaded("new"))
            await _until(lambda: len(mgr._capacity_waiters) == 1)
            assert mgr.status()["capacity_queue"]["waiters"] == 1
            assert not waiter.done()
            # Aucun lock ni pin tenu pendant l'attente.
            assert not mgr._lock.locked()
            assert not mgr._model_locks["new"].locked()
            assert not mgr._nodes["a"].operation_lock.locked()

            blocker.unpin()
            handle = await asyncio.wait_for(waiter, 2.0)

            assert handle.model.id == "new"
            assert backend.unload_calls == ["old"]
            assert handle.active_requests == 0
            assert len(mgr._capacity_waiters) == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_waiter_cancelled_in_the_wake_up_round_does_not_load(
        self, queue_settings
    ):
        # Python 3.11 : `asyncio.wait_for` avalait l'annulation reçue au tour
        # même du réveil ; la requête abandonnée évinçait puis chargeait.
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=_blocking_models())
        await mgr.start_health_monitor()
        try:
            blocker = await mgr.ensure_model_loaded("old")
            blocker.pin()
            waiter = asyncio.create_task(mgr.ensure_model_loaded("new"))
            await _until(lambda: len(mgr._capacity_waiters) == 1)

            blocker.unpin()  # réveil de capacité...
            waiter.cancel()  # ... et client parti, dans le même tour
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiter, 2.0)

            assert backend.unload_calls == []
            assert [d["id"] for d in backend.load_calls] == ["old"]
            assert len(mgr._capacity_waiters) == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_waiter_is_woken_when_a_node_comes_online(self, queue_settings):
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0, fail_health=True)
        mgr = make_manager([a, b], models=_blocking_models())
        await mgr.start_health_monitor()
        try:
            blocker = await mgr.ensure_model_loaded("old")
            blocker.pin()
            waiter = asyncio.create_task(mgr.ensure_model_loaded("new"))
            await _until(lambda: len(mgr._capacity_waiters) == 1)

            b.fail_health = False
            await mgr._check_node(mgr._nodes["b"])
            handle = await asyncio.wait_for(waiter, 2.0)

            assert handle.telemetry_node == "b"
            assert a.unload_calls == []
            assert blocker.active_requests == 1
        finally:
            blocker.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_queue_full_raises_local_exception(self, queue_settings, monkeypatch):
        monkeypatch.setattr(settings, "capacity_queue_max_waiters", 1)
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=_blocking_models())
        await mgr.start_health_monitor()
        blocker = await mgr.ensure_model_loaded("old")
        blocker.pin()
        first = asyncio.create_task(mgr.ensure_model_loaded("new"))
        try:
            await _until(lambda: len(mgr._capacity_waiters) == 1)
            with pytest.raises(CapacityQueueFull):
                await asyncio.wait_for(mgr.ensure_model_loaded("new"), 1.0)
        finally:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            # Une attente annulée (client déconnecté) libère sa place.
            assert len(mgr._capacity_waiters) == 0
            blocker.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_queue_timeout_raises_local_exception_without_pin_leak(
        self, queue_settings, monkeypatch
    ):
        monkeypatch.setattr(settings, "capacity_queue_timeout_seconds", 0.2)
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=_blocking_models())
        await mgr.start_health_monitor()
        try:
            blocker = await mgr.ensure_model_loaded("old")
            blocker.pin()
            started = time.monotonic()
            with pytest.raises(CapacityQueueTimeout):
                await mgr.ensure_model_loaded("new")
            assert time.monotonic() - started < 2.0
            assert len(mgr._capacity_waiters) == 0
            assert backend.unload_calls == []
            assert blocker.active_requests == 1
            blocker.unpin()
            assert all(
                info.active_requests == 0
                for state in mgr._nodes.values()
                for info in state.loaded.values()
            )
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_disabled_queue_keeps_the_immediate_refusal(self, monkeypatch):
        monkeypatch.setattr(settings, "capacity_queue_enabled", False)
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=_blocking_models())
        await mgr.start_health_monitor()
        try:
            blocker = await mgr.ensure_model_loaded("old")
            blocker.pin()
            with pytest.raises(RuntimeError, match="pinnés") as excinfo:
                await asyncio.wait_for(mgr.ensure_model_loaded("new"), 1.0)
            assert not isinstance(excinfo.value, CapacityQueueError)
            assert len(mgr._capacity_waiters) == 0
        finally:
            blocker.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_model_larger_than_every_node_fails_immediately(self, queue_settings):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=[FakeModelDef("huge", 100.0)])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError) as excinfo:
                await asyncio.wait_for(mgr.ensure_model_loaded("huge"), 1.0)
            assert not isinstance(excinfo.value, CapacityQueueError)
            assert len(mgr._capacity_waiters) == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_no_online_node_fails_immediately(self, queue_settings):
        backend = FakeNodeBackend("a", total_vram=48.0, fail_health=True)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError, match="nœud") as excinfo:
                await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            assert not isinstance(excinfo.value, CapacityQueueError)
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_recent_load_failure_fails_immediately(self, queue_settings):
        backend = FakeNodeBackend("a", total_vram=48.0, fail_load="GGUF absent", fail_load_status=500)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            with pytest.raises(RuntimeError, match="échec récent") as excinfo:
                await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            assert not isinstance(excinfo.value, CapacityQueueError)
            assert len(mgr._capacity_waiters) == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_stale_generation_in_use_fails_immediately(self, queue_settings):
        backend = FakeNodeBackend("a", total_vram=48.0)
        model = DigestModelDef("m1", 20.0)
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            old = await mgr.ensure_model_loaded("m1")
            old.pin()
            model.description = "nouvelle définition"
            with pytest.raises(ClusterLoadConflictError):
                await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            assert len(mgr._capacity_waiters) == 0
        finally:
            old.unpin()
            await mgr.shutdown()


class TestSchedulerCapacityClassification:
    """Le scheduler distingue « plein pour l'instant » de « jamais possible »."""

    def test_pinned_copies_are_a_capacity_wait(self):
        from cluster.scheduler import (
            CapacityUnavailableError,
            LoadedModelSnapshot,
            ModelToPlace,
            NodeSnapshot,
            pick_node,
        )

        node = NodeSnapshot(
            node_id="a",
            online=True,
            total_vram_gb=48.0,
            used_vram_gb=40.0,
            free_ports=4,
            loaded_models=(LoadedModelSnapshot("p", 40.0, active_requests=1),),
        )
        with pytest.raises(CapacityUnavailableError):
            pick_node(ModelToPlace("m", 20.0), [node])

    def test_model_larger_than_the_node_is_not_a_capacity_wait(self):
        from cluster.scheduler import CapacityUnavailableError, ModelToPlace, NodeSnapshot, pick_node

        node = NodeSnapshot(node_id="a", online=True, total_vram_gb=48.0, free_ports=4)
        with pytest.raises(NoPlacementError) as excinfo:
            pick_node(ModelToPlace("m", 200.0), [node])
        assert not isinstance(excinfo.value, CapacityUnavailableError)
