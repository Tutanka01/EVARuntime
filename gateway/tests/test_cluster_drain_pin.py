"""
Exploitation du cluster (audit cluster 2026-12, lot 2a) :

  - drain opérable d'un nœud : clé `draining` de nodes.yaml (valeur de boot)
    et bascule à chaud `POST|DELETE /admin/cluster/nodes/{id}/drain`. Un nœud
    en drain ne reçoit aucun placement, ses copies ne sont plus distribuées
    aux nouvelles requêtes, les requêtes en vol finissent normalement et
    chaque copie est déchargée dès qu'elle n'a plus de requête active ;
  - `pin_to_node` réellement câblé : placement sur le nœud épinglé, copie
    ailleurs jamais routée, nœud épinglé inconnu / hors ligne / en drain ⇒
    refus immédiat (pas d'attente de capacité). Le pin est une métadonnée de
    placement : hors du digest de déploiement et du dict envoyé à l'agent.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

import admin
import main
import model_events
from capacity_errors import CapacityQueueError
from cluster.cluster_manager import _runtime_definition
from cluster.node_protocol import deployment_digest
from config import settings
from model_registry import ModelRegistry
from tests.test_cluster_manager import FakeModelDef, FakeNodeBackend, make_manager
from tests.test_cluster_regressions import _until


class PinModelDef(FakeModelDef):
    """
    Définition portant `pin_to_node`, sérialisé par `to_dict()` comme le fait
    `ModelDefinition` (persistance du registre).
    """

    def __init__(self, mid: str, vram: float, pin_to_node: str | None = None):
        super().__init__(mid, vram)
        self.pin_to_node = pin_to_node

    def to_dict(self) -> dict:
        d = super().to_dict()
        if self.pin_to_node is not None:
            d["pin_to_node"] = self.pin_to_node
        return d


class NeverIdleModelDef(FakeModelDef):
    """`idle_timeout_seconds: 0` — jamais déchargé pour inactivité."""

    def __init__(self, mid: str, vram: float):
        super().__init__(mid, vram)
        self.idle_timeout_seconds = 0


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


async def _online(mgr) -> None:
    """Nœuds en ligne SANS boucles de fond : aucun réveil parasite de la queue."""
    await mgr._check_all_nodes()


# ── Drain : placement et routage ──────────────────────────────────────────────

class TestDrainRouting:
    @pytest.mark.anyio
    async def test_drained_node_gets_no_new_placement(self):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        models = [FakeModelDef("m1", 20.0), FakeModelDef("m2", 20.0)]
        mgr = make_manager([a, b], models=models)
        await mgr.start_health_monitor()
        try:
            # Contrôle positif : sans drain, le best-fit départage sur l'id → a.
            first = await mgr.ensure_model_loaded("m1")
            assert first.telemetry_node == "a"

            # Best-fit seul choisirait encore a (résidu 8 GB contre 28 GB).
            await mgr.set_node_draining("a", True)
            second = await mgr.ensure_model_loaded("m2")
            assert second.telemetry_node == "b"
            assert [call["id"] for call in a.load_calls] == ["m1"]
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_drained_copy_is_not_handed_out_and_unloads_after_its_last_request(
        self, events,
    ):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        mgr = make_manager([a, b])
        await mgr.start_health_monitor()
        try:
            in_flight = await mgr.ensure_model_loaded("m1")
            assert in_flight.telemetry_node == "a"
            in_flight.pin()

            entry = await mgr.set_node_draining("a", True)
            assert entry["draining"] is True
            assert entry["active_requests"] == 1

            # Une nouvelle requête ne reçoit pas la copie du nœud en drain.
            fresh = await mgr.ensure_model_loaded("m1")
            assert fresh.telemetry_node == "b"
            assert mgr._placement["m1"] == "b"

            # La requête en vol n'est pas touchée : copie toujours suivie et
            # chargée, aucun unload tenté pendant qu'elle est pinnée.
            await mgr._unload_idle_copies()
            for _ in range(5):
                await asyncio.sleep(0)
            assert mgr._nodes["a"].loaded["m1"] is in_flight._info
            assert a.unload_calls == []

            # Fin de la requête : la copie part aussitôt, sans attendre le
            # moniteur d'inactivité.
            in_flight.unpin()
            await _until(lambda: "m1" not in mgr._nodes["a"].loaded)
            assert a.unload_calls == ["m1"]
            assert mgr._placement["m1"] == "b"
            assert b.unload_calls == []

            drained = [e for e in events if e.kind == model_events.IDLE_UNLOADED]
            assert len(drained) == 1
            assert drained[0].model_id == "m1"
            assert drained[0].data["reason"] == "drained"
            assert drained[0].data["node"] == "a"
            assert "idle_seconds" not in drained[0].data
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_drain_unloads_idle_copies_even_when_never_idle(self):
        model = NeverIdleModelDef("m1", 20.0)
        a = FakeNodeBackend("a")
        mgr = make_manager([a, FakeNodeBackend("b")], models=[model])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            # Contrôle positif : `0` protège bien la copie hors drain.
            await mgr._unload_idle_copies()
            assert a.unload_calls == []

            await mgr.set_node_draining("a", True)
            await _until(lambda: "m1" not in mgr._nodes["a"].loaded)
            assert a.unload_calls == ["m1"]
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_undrain_restores_routing_without_reloading(self):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        mgr = make_manager([a, b])
        await mgr.start_health_monitor()
        try:
            await mgr.set_node_draining("a", True)
            assert (await mgr.ensure_model_loaded("m1")).telemetry_node == "b"

            entry = await mgr.set_node_draining("a", False)
            assert entry["draining"] is False
            for _ in range(5):
                await asyncio.sleep(0)
            # Rien n'est rechargé de façon proactive.
            assert a.load_calls == []
            # Le nœud redevient candidat : best-fit → a (le plus libre).
            assert (await mgr.ensure_model_loaded("m2")).telemetry_node == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_drain_is_idempotent_and_unknown_node_raises(self):
        mgr = make_manager([FakeNodeBackend("a"), FakeNodeBackend("b")])
        await mgr.start_health_monitor()
        try:
            assert (await mgr.set_node_draining("a", True))["draining"] is True
            assert (await mgr.set_node_draining("a", True))["draining"] is True
            assert (await mgr.set_node_draining("a", False))["draining"] is False
            assert (await mgr.set_node_draining("a", False))["draining"] is False
            with pytest.raises(KeyError):
                await mgr.set_node_draining("ghost", True)
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_single_node_drained_refuses_immediately(self, queue_settings):
        mgr = make_manager([FakeNodeBackend("a")])
        await _online(mgr)
        try:
            await mgr.set_node_draining("a", True)
            with pytest.raises(RuntimeError, match="drain") as caught:
                await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            # Refus normal « aucun placement » (503), pas une attente de capacité.
            assert not isinstance(caught.value, CapacityQueueError)
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_pending_load_on_drained_node_is_not_resumed(self):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        mgr = make_manager([a, b])
        await mgr.start_health_monitor()
        a.load_started = asyncio.Event()
        a.release_load = asyncio.Event()
        try:
            # Chargement sur a, abandonné par son demandeur : la réservation
            # reste en place (l'agent peut encore le terminer).
            first = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, 2.0)  # borné, cf. aio_compat
            assert "m1" in mgr._nodes["a"].pending_loads

            await mgr.set_node_draining("a", True)
            # Une nouvelle requête ne reprend pas l'opération du nœud en drain.
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            assert handle.telemetry_node == "b"
        finally:
            a.release_load.set()
            await mgr.shutdown()


# ── Drain : queue d'admission et statut ───────────────────────────────────────

class TestDrainQueueAndStatus:
    @pytest.mark.anyio
    async def test_undrain_wakes_capacity_waiters(self, queue_settings):
        models = [FakeModelDef("big", 40.0), FakeModelDef("other", 40.0)]
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        mgr = make_manager([a, b], models=models, draining_nodes=("a",))
        await _online(mgr)
        try:
            busy = await mgr.ensure_model_loaded("other")
            assert busy.telemetry_node == "b"
            busy.pin()

            waiter = asyncio.create_task(mgr.ensure_model_loaded("big"))
            await _until(lambda: len(mgr._capacity_waiters) == 1)
            assert not waiter.done()

            await mgr.set_node_draining("a", False)
            handle = await asyncio.wait_for(waiter, 1.0)
            assert handle.telemetry_node == "a"
        finally:
            busy.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_drain_wakes_waiters_that_can_no_longer_be_placed(self, queue_settings):
        models = [FakeModelDef("big", 40.0), FakeModelDef("other", 40.0)]
        mgr = make_manager([FakeNodeBackend("a")], models=models)
        await _online(mgr)
        try:
            busy = await mgr.ensure_model_loaded("other")
            busy.pin()
            waiter = asyncio.create_task(mgr.ensure_model_loaded("big"))
            await _until(lambda: len(mgr._capacity_waiters) == 1)

            await mgr.set_node_draining("a", True)
            with pytest.raises(RuntimeError) as caught:
                await asyncio.wait_for(waiter, 1.0)
            assert not isinstance(caught.value, CapacityQueueError)
        finally:
            busy.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_status_exposes_draining_and_node_active_requests(self):
        a = FakeNodeBackend("a", total_vram=96.0)
        mgr = make_manager([a], draining_nodes=())
        await mgr.start_health_monitor()
        try:
            h1 = await mgr.ensure_model_loaded("m1")
            h2 = await mgr.ensure_model_loaded("m2")
            h1.pin()
            h1.pin()
            h2.pin()
            entry = next(n for n in mgr.cluster_status() if n["node_id"] == "a")
            assert entry["draining"] is False
            assert entry["active_requests"] == 3
            h1.unpin()
            h1.unpin()
            h2.unpin()
            entry = next(n for n in mgr.cluster_status() if n["node_id"] == "a")
            assert entry["active_requests"] == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_boot_drain_value_is_applied(self):
        mgr = make_manager(
            [FakeNodeBackend("a"), FakeNodeBackend("b")], draining_nodes=("a",)
        )
        await mgr.start_health_monitor()
        try:
            entries = {n["node_id"]: n for n in mgr.cluster_status()}
            assert entries["a"]["draining"] is True
            assert entries["b"]["draining"] is False
            assert (await mgr.ensure_model_loaded("m1")).telemetry_node == "b"
        finally:
            await mgr.shutdown()


# ── Drain : routes admin ──────────────────────────────────────────────────────

@pytest.fixture
async def drain_cluster(monkeypatch):
    backend = FakeNodeBackend("node-a")
    mgr = make_manager([backend, FakeNodeBackend("node-b")])
    await mgr.start_health_monitor()
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    monkeypatch.setattr(admin, "model_manager", mgr)
    try:
        yield mgr
    finally:
        await mgr.shutdown()


def _http() -> httpx.AsyncClient:
    # Même boucle que le manager : pas de TestClient (boucle séparée).
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://gateway"
    )


@pytest.fixture
def admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.admin_secret}"}


class TestDrainRoutes:
    @pytest.mark.anyio
    async def test_drain_and_undrain_routes(self, drain_cluster, admin_headers):
        handle = await drain_cluster.ensure_model_loaded("m1")
        assert handle.telemetry_node == "node-a"
        handle.pin()
        try:
            async with _http() as client:
                response = await client.post(
                    "/admin/cluster/nodes/node-a/drain", headers=admin_headers
                )
                assert response.status_code == 200, response.text
                body = response.json()
                assert body["node_id"] == "node-a"
                assert body["draining"] is True
                assert body["active_requests"] == 1
                assert [m["model_id"] for m in body["loaded_models"]] == ["m1"]

                # Idempotent.
                again = await client.post(
                    "/admin/cluster/nodes/node-a/drain", headers=admin_headers
                )
                assert again.status_code == 200
                assert again.json()["draining"] is True

                listed = (await client.get("/admin/cluster", headers=admin_headers)).json()
                by_id = {n["node_id"]: n for n in listed["nodes"]}
                assert by_id["node-a"]["draining"] is True
                assert by_id["node-b"]["draining"] is False

                undrained = await client.delete(
                    "/admin/cluster/nodes/node-a/drain", headers=admin_headers
                )
                assert undrained.status_code == 200
                assert undrained.json()["draining"] is False
                again = await client.delete(
                    "/admin/cluster/nodes/node-a/drain", headers=admin_headers
                )
                assert again.status_code == 200
                assert again.json()["draining"] is False
        finally:
            handle.unpin()

    @pytest.mark.anyio
    async def test_unknown_node_is_404(self, drain_cluster, admin_headers):
        async with _http() as client:
            for method in ("POST", "DELETE"):
                response = await client.request(
                    method, "/admin/cluster/nodes/ghost/drain", headers=admin_headers
                )
                assert response.status_code == 404, (method, response.text)
        assert all(not s.draining for s in drain_cluster._nodes.values())

    @pytest.mark.anyio
    async def test_drain_routes_require_admin(self, drain_cluster, admin_headers):
        async with _http() as client:
            for method in ("POST", "DELETE"):
                response = await client.request(
                    method, "/admin/cluster/nodes/node-a/drain"
                )
                assert response.status_code in (401, 403)
                wrong = await client.request(
                    method,
                    "/admin/cluster/nodes/node-a/drain",
                    headers={"Authorization": "Bearer wrong"},
                )
                assert wrong.status_code in (401, 403)
            # Contrôle positif : avec le secret, la route agit.
            ok = await client.post("/admin/cluster/nodes/node-a/drain", headers=admin_headers)
            assert ok.status_code == 200
        assert drain_cluster._nodes["node-a"].draining is True

    @pytest.mark.anyio
    async def test_drain_routes_are_cluster_only(self, monkeypatch, admin_headers):
        monkeypatch.setattr(settings, "cluster_mode", "local")
        async with _http() as client:
            for method in ("POST", "DELETE"):
                response = await client.request(
                    method, "/admin/cluster/nodes/node-a/drain", headers=admin_headers
                )
                assert response.status_code == 501, response.text


# ── pin_to_node ───────────────────────────────────────────────────────────────

class TestPinToNode:
    @pytest.mark.anyio
    async def test_pinned_model_is_placed_on_its_node(self):
        models = [PinModelDef("m1", 20.0, pin_to_node="b"), PinModelDef("m2", 20.0)]
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        mgr = make_manager([a, b], models=models)
        await mgr.start_health_monitor()
        try:
            # Contrôle positif : sans pin, le best-fit départage sur l'id → a.
            assert (await mgr.ensure_model_loaded("m2")).telemetry_node == "a"
            # a a désormais moins de VRAM libre : best-fit → a, le pin → b.
            assert (await mgr.ensure_model_loaded("m1")).telemetry_node == "b"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_copy_on_another_node_is_never_routed_once_pinned(self):
        model = PinModelDef("m1", 20.0)
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        mgr = make_manager([a, b], models=[model])
        await mgr.start_health_monitor()
        try:
            old = await mgr.ensure_model_loaded("m1")
            assert old.telemetry_node == "a"

            model.pin_to_node = "b"
            handle = await mgr.ensure_model_loaded("m1")
            assert handle.telemetry_node == "b"
            # Même définition d'exécution (le pin n'entre pas dans le digest) :
            # ni génération périmée ni suspicion, la copie de a reste un
            # doublon évictable, jamais redistribué.
            assert handle._info.deployment_digest == old._info.deployment_digest
            assert "m1" not in mgr._nodes["a"].suspect_models
            assert mgr._nodes["a"].loaded["m1"] is old._info
            assert mgr._placement["m1"] == "b"
            assert (await mgr.ensure_model_loaded("m1")).telemetry_node == "b"
            assert old._info.active_requests == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_reconciled_copy_elsewhere_is_not_reused(self):
        # La copie de a vient d'un état antérieur (réconciliation au boot).
        model = PinModelDef("m1", 20.0, pin_to_node="b")
        a = FakeNodeBackend("a", preloaded={"m1": 20.0})
        b = FakeNodeBackend("b")
        mgr = make_manager([a, b], models=[model])
        await mgr.start_health_monitor()
        try:
            assert "m1" in mgr._nodes["a"].loaded
            handle = await mgr.ensure_model_loaded("m1")
            assert handle.telemetry_node == "b"
            assert [call["id"] for call in b.load_calls] == ["m1"]
            assert a.load_calls == []
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    @pytest.mark.parametrize("case", ["unknown", "offline", "draining"])
    async def test_unavailable_pinned_node_fails_immediately(self, case, queue_settings):
        target = "ghost-node" if case == "unknown" else "node-b"
        model = PinModelDef("m1", 20.0, pin_to_node=target)
        a = FakeNodeBackend("node-a")
        b = FakeNodeBackend("node-b", fail_health=(case == "offline"))
        mgr = make_manager([a, b], models=[model])
        await _online(mgr)
        try:
            assert mgr._nodes["node-a"].online
            if case == "draining":
                await mgr.set_node_draining("node-b", True)
            with pytest.raises(RuntimeError, match="épinglé") as caught:
                await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            assert not isinstance(caught.value, CapacityQueueError)
            assert mgr._capacity_waiters == []
            assert a.load_calls == [] and b.load_calls == []
            # Le nom du nœud reste dans les journaux, pas dans le message client.
            assert target not in str(caught.value)
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_full_pinned_node_still_waits_for_capacity(self, queue_settings):
        # Contrôle : un nœud épinglé simplement plein reste une attente de
        # capacité (COR-019), pas un refus immédiat.
        models = [PinModelDef("big", 40.0, pin_to_node="a"), PinModelDef("other", 40.0)]
        mgr = make_manager([FakeNodeBackend("a"), FakeNodeBackend("b")], models=models)
        await _online(mgr)
        try:
            busy = await mgr.ensure_model_loaded("other")
            assert busy.telemetry_node == "a"
            busy.pin()
            waiter = asyncio.create_task(mgr.ensure_model_loaded("big"))
            await _until(lambda: len(mgr._capacity_waiters) == 1)
            busy.unpin()
            handle = await asyncio.wait_for(waiter, 1.0)
            assert handle.telemetry_node == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_pin_is_neither_sent_to_the_agent_nor_hashed(self):
        model = PinModelDef("m1", 20.0, pin_to_node="a")
        a = FakeNodeBackend("a")
        mgr = make_manager([a], models=[model])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            assert "pin_to_node" in model.to_dict()  # contrôle : persisté
            sent = a.load_calls[0]
            assert "pin_to_node" not in sent
            unpinned = PinModelDef("m1", 20.0).to_dict()
            assert handle._info.deployment_digest == deployment_digest(unpinned)
            assert _runtime_definition(model) == unpinned
        finally:
            await mgr.shutdown()


# ── pin_to_node : registre et API admin ───────────────────────────────────────

def test_real_definition_runtime_dict_drops_only_gateway_keys(tmp_path):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        "  - id: m1\n"
        "    path: /models/m1.gguf\n"
        "    vram_gb: 4.0\n"
        "    pin_to_node: dgx-spark-b\n"
        "    idle_timeout_seconds: 600\n",
        encoding="utf-8",
    )
    model = ModelRegistry(config_path=cfg).get("m1")
    assert model.pin_to_node == "dgx-spark-b"
    assert model.idle_timeout_seconds == 600
    gateway_only = {"pin_to_node", "idle_timeout_seconds"}
    persisted = model.to_dict()
    assert gateway_only <= persisted.keys()  # contrôle : persistés
    runtime = _runtime_definition(model)
    assert {k: v for k, v in persisted.items() if k not in gateway_only} == runtime
