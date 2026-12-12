"""
Cluster, lot 2b (audit cluster 2026-12) — garde de protocole : un agent dont le `protocol_version` annoncé diffère
    de `NODE_PROTOCOL_VERSION` (égalité stricte) est joignable mais
    incompatible. Il ne reçoit aucun placement, ses copies ne sont plus
    distribuées (mais ne sont pas déchargées), cela ne compte pas comme une
    panne réseau, la transition est journalisée une fois, et le nœud revient
    dès qu'un health compatible arrive. `/ready` le traite comme hors ligne ;
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from cluster.node_protocol import NODE_PROTOCOL_VERSION
from readiness import _check_cluster_nodes_online, _extract_serving_state
from tests.test_cluster_drain_pin import _online
from tests.test_cluster_manager import FakeModelDef, FakeNodeBackend, make_manager

_LOGGER = "cluster.cluster_manager"
_INCOMPATIBLE = [0, NODE_PROTOCOL_VERSION + 1]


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
