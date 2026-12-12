"""
Cluster, lot 2b (audit cluster 2026-12) :

  - garde de protocole : un agent dont le `protocol_version` annoncé diffère
    de `NODE_PROTOCOL_VERSION` (égalité stricte) est joignable mais
    incompatible. Il ne reçoit aucun placement, ses copies ne sont plus
    distribuées (mais ne sont pas déchargées), cela ne compte pas comme une
    panne réseau, la transition est journalisée une fois, et le nœud revient
    dès qu'un health compatible arrive. `/ready` le traite comme hors ligne ;
  - CLU-009 côté gateway : un unload admin pendant un chargement en cours
    l'annule (`cancel_loading=true`) au lieu de le refuser. Le chargement
    annulé n'est ni un échec du modèle (aucun cache négatif) ni un motif de
    failover ; un refus 409 de l'agent (agent antérieur, annulation encore en
    cours) reste un refus propre.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

import admin
import model_events
from admin import _unload_conflict_detail
from cluster.cluster_manager import _PendingLoad
from cluster.node_client import NodeProtocolError
from cluster.node_protocol import NODE_PROTOCOL_VERSION, deployment_digest
from config import settings
from readiness import _check_cluster_nodes_online, _extract_serving_state
from tests.test_cluster_drain_pin import _http, _online
from tests.test_cluster_manager import FakeModelDef, FakeNodeBackend, make_manager
from tests.test_cluster_regressions import _until

_LOGGER = "cluster.cluster_manager"
_INCOMPATIBLE = [0, NODE_PROTOCOL_VERSION + 1]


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
def admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.admin_secret}"}


def _incompatibility_errors(caplog) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == _LOGGER
        and record.levelno == logging.ERROR
        and "incompatible" in record.getMessage().lower()
    ]


# ── Garde de protocole ────────────────────────────────────────────────────────

class TestProtocolGate:
    @pytest.mark.anyio
    @pytest.mark.parametrize("announced", _INCOMPATIBLE)
    async def test_incompatible_node_keeps_its_copy_but_serves_nothing(
        self, announced
    ):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        models = [FakeModelDef("m1", 20.0), FakeModelDef("m2", 20.0)]
        mgr = make_manager([a, b], models=models)
        try:
            await _online(mgr)
            first = await mgr.ensure_model_loaded("m1")
            assert first.telemetry_node == "a"
            # Contrôle positif : compatible, la copie de a est redistribuée.
            again = await mgr.ensure_model_loaded("m1")
            assert again.telemetry_node == "a"

            a.protocol_version = announced
            await mgr._check_node(mgr._nodes["a"])

            routed = await mgr.ensure_model_loaded("m1")
            assert routed.telemetry_node == "b"
            # À égalité de résidu (28 GB chacun), le best-fit choisirait a.
            placed = await mgr.ensure_model_loaded("m2")
            assert placed.telemetry_node == "b"
            assert [call["id"] for call in a.load_calls] == ["m1"]
            # La copie suivie n'est pas déchargée par la garde.
            assert a.unload_calls == []
            assert "m1" in mgr._nodes["a"].loaded
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    @pytest.mark.parametrize("announced", _INCOMPATIBLE)
    async def test_lone_incompatible_node_gets_no_placement(self, announced):
        a = FakeNodeBackend("a")
        a.protocol_version = announced
        mgr = make_manager([a])
        try:
            await _online(mgr)
            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("m1")
            assert a.load_calls == []
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_incompatibility_is_not_counted_as_a_network_failure(self):
        a = FakeNodeBackend("a")
        mgr = make_manager([a], failures_threshold=2)
        try:
            await _online(mgr)
            a.protocol_version = 0
            for _ in range(4):
                await mgr._check_node(mgr._nodes["a"])
            state = mgr._nodes["a"]
            assert state.consecutive_failures == 0
            assert state.online is False

            # Contrôle positif : une vraie panne réseau, elle, compte.
            a.fail_health = True
            await mgr._check_node(state)
            assert state.consecutive_failures == 1
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_transition_is_logged_once_and_recovery_is_immediate(
        self, caplog
    ):
        caplog.set_level(logging.INFO, logger=_LOGGER)
        a = FakeNodeBackend("a")
        a.agent_version = "9.9.9"
        mgr = make_manager([a], failures_threshold=3)
        try:
            await _online(mgr)
            state = mgr._nodes["a"]
            assert _incompatibility_errors(caplog) == []

            a.protocol_version = 0
            for _ in range(3):
                await mgr._check_node(state)
            errors = _incompatibility_errors(caplog)
            assert len(errors) == 1
            message = errors[0].getMessage()
            assert "'a'" in message
            assert "9.9.9" in message
            assert "0" in message and str(NODE_PROTOCOL_VERSION) in message

            # Un seul health compatible suffit : aucun seuil de retour.
            a.protocol_version = NODE_PROTOCOL_VERSION
            await mgr._check_node(state)
            assert state.online is True
            handle = await mgr.ensure_model_loaded("m1")
            assert handle.telemetry_node == "a"

            # Nouvelle transition : nouveau message.
            a.protocol_version = NODE_PROTOCOL_VERSION + 1
            await mgr._check_node(state)
            await mgr._check_node(state)
            assert len(_incompatibility_errors(caplog)) == 2
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_both_transitions_wake_capacity_waiters(self):
        a = FakeNodeBackend("a")
        mgr = make_manager([a])
        try:
            await _online(mgr)
            state = mgr._nodes["a"]
            event = mgr._capacity_event
            a.protocol_version = 0
            await mgr._check_node(state)
            assert event.is_set()

            event = mgr._capacity_event
            await mgr._check_node(state)  # pas de transition
            assert not event.is_set()

            a.protocol_version = NODE_PROTOCOL_VERSION
            await mgr._check_node(state)
            assert event.is_set()
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_cluster_status_exposes_versions_and_compatibility(self):
        a = FakeNodeBackend("a")
        a.agent_version = "2.4.0"
        mgr = make_manager([a])
        try:
            await _online(mgr)
            entry = mgr.cluster_status()[0]
            assert entry["agent_version"] == "2.4.0"
            assert entry["protocol_version"] == NODE_PROTOCOL_VERSION
            assert entry["compatible"] is True
            assert entry["online"] is True

            a.protocol_version = 0
            await mgr._check_node(mgr._nodes["a"])
            entry = mgr.cluster_status()[0]
            assert entry["protocol_version"] == 0
            assert entry["compatible"] is False
            assert entry["online"] is False
            assert entry["consecutive_failures"] == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_readiness_treats_an_incompatible_node_as_offline(self):
        a = FakeNodeBackend("a")
        mgr = make_manager([a])
        config = SimpleNamespace(cluster_mode="cluster")
        try:
            await _online(mgr)
            # Contrôle positif : nœud compatible, contrôle au vert.
            _, _, nodes_online = _extract_serving_state(mgr.status())
            assert nodes_online == 1
            assert _check_cluster_nodes_online(config, nodes_online).status == "pass"

            a.protocol_version = 0
            await mgr._check_node(mgr._nodes["a"])
            _, _, nodes_online = _extract_serving_state(mgr.status())
            assert nodes_online == 0
            assert _check_cluster_nodes_online(config, nodes_online).status == "fail"
        finally:
            await mgr.shutdown()


# ── CLU-009 : un unload admin annule le chargement en cours ───────────────────

def _blocked_loader(backend: FakeNodeBackend) -> None:
    backend.load_started = asyncio.Event()
    backend.release_load = asyncio.Event()


class TestUnloadCancelsPendingLoad:
    @pytest.mark.anyio
    async def test_unload_cancels_in_flight_load_without_failover_or_backoff(
        self, events
    ):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        _blocked_loader(a)
        mgr = make_manager([a, b], models=[FakeModelDef("m1", 20.0)])
        try:
            await _online(mgr)
            loader = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            state = mgr._nodes["a"]
            await _until(
                lambda: "m1" in state.pending_loads
                and state.pending_loads["m1"].acknowledged
            )

            await asyncio.wait_for(mgr.unload_model("m1"), 3.0)
            assert a.cancel_unload_calls == ["m1"]

            # La requête qui attendait ce chargement reçoit un échec de
            # chargement ordinaire (RuntimeError → 503 côté proxy)...
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(loader, 3.0)
            # ... sans failover vers b ni cache négatif.
            assert b.load_calls == []
            assert mgr._load_failures == {}
            assert "m1" not in state.pending_loads
            assert "m1" not in state.suspect_models
            assert "m1" not in a._loaded
            assert not [
                e for e in events if e.kind == model_events.LOAD_FAILED
            ]

            # Rechargeable aussitôt, sur le même nœud.
            a.release_load.set()
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 3.0)
            assert handle.telemetry_node == "a"
        finally:
            a.release_load.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unload_cancels_a_resumed_load_without_replacement(self):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        _blocked_loader(a)
        mgr = make_manager([a, b], models=[FakeModelDef("m1", 20.0)])
        try:
            await _online(mgr)
            first = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            first.cancel()  # le demandeur se déconnecte, le pending reste
            with pytest.raises(asyncio.CancelledError):
                await first
            state = mgr._nodes["a"]
            pending = state.pending_loads["m1"]

            # Une nouvelle requête reprend le chargement en suspens (elle le
            # sonde sous le verrou du modèle).
            polls = a.operation_status_calls
            resumed = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await _until(lambda: a.operation_status_calls > polls)
            await asyncio.wait_for(mgr.unload_model("m1"), 3.0)

            with pytest.raises(RuntimeError):
                await asyncio.wait_for(resumed, 3.0)
            assert pending.cancel_requested is True
            # Ni replacement sur b, ni cache négatif.
            assert b.load_calls == []
            assert mgr._load_failures == {}
            assert "m1" not in state.pending_loads
        finally:
            a.release_load.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unconfirmed_cancel_is_a_503_and_keeps_the_reservation(self):
        from cluster.node_client import NodeUnreachableError

        a = FakeNodeBackend("a")
        _blocked_loader(a)
        mgr = make_manager([a], models=[FakeModelDef("m1", 20.0)])
        try:
            await _online(mgr)
            loader = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            state = mgr._nodes["a"]
            await _until(lambda: "m1" in state.pending_loads)
            a.unload_exc = NodeUnreachableError("coupure")

            with pytest.raises(RuntimeError) as caught:
                await asyncio.wait_for(mgr.unload_model("m1"), 3.0)
            # Issue inconnue : pas un conflit (409) mais une indisponibilité.
            assert _unload_conflict_detail(caught.value) is None
            assert "m1" in state.pending_loads

            a.unload_exc = None
            a.release_load.set()
            handle = await asyncio.wait_for(loader, 3.0)
            assert handle.telemetry_node == "a"
        finally:
            a.release_load.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_old_agent_409_on_cancel_is_still_a_clean_refusal(self):
        a = FakeNodeBackend("a")
        _blocked_loader(a)
        mgr = make_manager([a], models=[FakeModelDef("m1", 20.0)])
        try:
            await _online(mgr)
            loader = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            state = mgr._nodes["a"]
            await _until(lambda: "m1" in state.pending_loads)
            # Agent antérieur au protocole 2 (paramètre ignoré) ou annulation
            # encore en nettoyage : 409 « chargement en cours ».
            a.unload_exc = NodeProtocolError(
                "chargement en cours", status_code=409
            )

            with pytest.raises(RuntimeError) as caught:
                await asyncio.wait_for(mgr.unload_model("m1"), 3.0)
            assert _unload_conflict_detail(caught.value) is not None
            assert a.cancel_unload_calls == ["m1"]
            assert "m1" in state.pending_loads
            assert state.consecutive_failures == 0 and state.online

            # Le chargement n'a pas été annulé : il aboutit normalement.
            a.unload_exc = None
            a.release_load.set()
            handle = await asyncio.wait_for(loader, 3.0)
            assert handle.telemetry_node == "a"
            assert state.loaded["m1"].unload_uncertain is False
        finally:
            a.release_load.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_copy_with_active_requests_refuses_before_cancelling(self):
        a, b = FakeNodeBackend("a"), FakeNodeBackend("b")
        model = FakeModelDef("m1", 20.0)
        mgr = make_manager([a, b], models=[model])
        try:
            await _online(mgr)
            handle = await mgr.ensure_model_loaded("m1")
            assert handle.telemetry_node == "a"
            handle.pin()
            # Chargement resté en suspens sur b (nœud revenu après failover).
            mgr._nodes["b"].pending_loads["m1"] = _PendingLoad(
                model_id="m1",
                deployment_digest=deployment_digest(model.to_dict()),
                generation_id="g2",
                operation_id="op2",
                vram_gb=20.0,
            )

            with pytest.raises(RuntimeError, match="requête") as caught:
                await mgr.unload_model("m1")
            assert _unload_conflict_detail(caught.value) is not None
            # Refus global : rien n'est annulé ni déchargé.
            assert b.cancel_unload_calls == []
            assert a.unload_calls == []
            assert "m1" in mgr._nodes["b"].pending_loads
            handle.unpin()
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_admin_unload_route_cancels_an_in_flight_load(
        self, monkeypatch, admin_headers
    ):
        a = FakeNodeBackend("a")
        _blocked_loader(a)
        mgr = make_manager([a], models=[FakeModelDef("m1", 20.0)])
        monkeypatch.setattr(settings, "cluster_mode", "cluster")
        monkeypatch.setattr(admin, "model_manager", mgr)
        try:
            await _online(mgr)
            loader = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            async with _http() as client:
                # Borné : avant CLU-009, l'unload attendait le verrou du modèle,
                # tenu par le chargeur pendant tout le chargement.
                response = await asyncio.wait_for(
                    client.post("/admin/models/m1/unload", headers=admin_headers),
                    3.0,
                )
            assert response.status_code == 200, response.text
            assert a.cancel_unload_calls == ["m1"]
            with pytest.raises(RuntimeError):
                await asyncio.wait_for(loader, 3.0)
        finally:
            a.release_load.set()
            await mgr.shutdown()
