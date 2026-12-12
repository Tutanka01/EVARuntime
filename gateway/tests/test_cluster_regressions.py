"""
Régressions du mode cluster (audit 2026-11) — chacune reproduit un défaut
vérifié du ClusterManager sur le chemin de production (contrat d'opérations
`start_load_model` / `get_operation_status`, cf. FakeNodeBackend).

Invariant central : un modèle qui traite une requête active n'est jamais
évincé, même après replacement, heartbeat périmé ou réadoption.
"""
from __future__ import annotations

import asyncio
import signal
import time

import pytest

from cluster.cluster_manager import (
    ClusterLoadConflictError,
    ClusterUnloadUncertainError,
    _LoadedInfo,
    _PendingLoad,
)
import cluster.cluster_manager as cm_module
from config import settings
from cluster.node_client import LocalNodeAdapter
from cluster.node_protocol import LoadResponse, NodeHealth, deployment_digest
from tests.test_cluster_manager import (
    FakeModelDef,
    FakeNodeBackend,
    OperationNodeBackend,
    make_manager,
)


async def _until(predicate, timeout: float = 2.0) -> None:
    """Attend une condition en cédant la main (sans durée arbitraire)."""
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition jamais atteinte"
        await asyncio.sleep(0)


class SlowHealthBackend(FakeNodeBackend):
    """health() photographié tout de suite, réponse retenue sur le fil."""

    gate: asyncio.Event | None = None

    async def health(self) -> NodeHealth:
        snapshot = await super().health()
        if self.gate is not None:
            gate, self.gate = self.gate, None
            await gate.wait()
        return snapshot


class BlockingUnloadBackend(FakeNodeBackend):
    block: asyncio.Event | None = None

    async def unload_model(self, model_id: str, **kwargs):
        if self.block is not None:
            await self.block.wait()
        return await super().unload_model(model_id, **kwargs)


class DigestModelDef(FakeModelDef):
    """Définition dont un champ éditable (description) entre dans le digest."""

    def to_dict(self) -> dict:
        return {**super().to_dict(), "description": self.description}


# ── 1. Replacement sur le même nœud : les pins survivent ─────────────────────

class TestReplacementKeepsPins:
    @pytest.mark.anyio
    async def test_data_plane_failure_then_replacement_never_evicts_pinned_stream(
        self, monkeypatch
    ):
        # Refus immédiat attendu : queue d'admission désactivée (COR-019).
        monkeypatch.setattr(settings, "capacity_queue_enabled", False)
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager(
            [backend], models=[FakeModelDef("m1", 20.0), FakeModelDef("big", 40.0)]
        )
        await mgr.start_health_monitor()
        try:
            stream = await mgr.ensure_model_loaded("m1")
            stream.pin()
            other = await mgr.ensure_model_loaded("m1")
            await other.report_backend_failure()

            await mgr.ensure_model_loaded("m1")
            info = mgr._nodes["a"].loaded["m1"]
            assert info is stream._info
            assert info.active_requests == 1

            with pytest.raises(RuntimeError, match="pinnés"):
                await mgr.ensure_model_loaded("big")
            assert "m1" not in backend.unload_calls
        finally:
            stream.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_finish_pending_load_updates_existing_entry_in_place(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        model = FakeModelDef("m1", 20.0)
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            handle.pin()
            state = mgr._nodes["a"]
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
                already_loaded=True,
            )
            refreshed = await mgr._finish_pending_load(state, model, pending, response)

            assert refreshed._info is handle._info
            assert state.loaded["m1"] is handle._info
            assert handle._info.active_requests == 1
            assert handle._info.llama_url == "http://a:8082"
            assert "m1" not in state.pending_loads
        finally:
            handle.unpin()
            await mgr.shutdown()


# ── 2. Heartbeat périmé ───────────────────────────────────────────────────────

class TestStaleHeartbeat:
    @pytest.mark.anyio
    async def test_stale_health_does_not_drop_load_finished_during_round_trip(
        self, monkeypatch
    ):
        monkeypatch.setattr(settings, "capacity_queue_enabled", False)
        backend = SlowHealthBackend("a", total_vram=48.0)
        mgr = make_manager(
            [backend], models=[FakeModelDef("m1", 20.0), FakeModelDef("big", 40.0)]
        )
        await mgr.start_health_monitor()
        try:
            gate = asyncio.Event()
            backend.gate = gate
            heartbeat = asyncio.create_task(mgr._check_node(mgr._nodes["a"]))
            await asyncio.sleep(0.01)  # health() photographié : rien de chargé
            handle = await mgr.ensure_model_loaded("m1")
            handle.pin()
            gate.set()
            await heartbeat

            assert mgr._nodes["a"].loaded.get("m1") is handle._info
            assert mgr._placement.get("m1") == "a"

            await mgr._check_node(mgr._nodes["a"])
            assert mgr._nodes["a"].loaded["m1"] is handle._info
            with pytest.raises(RuntimeError, match="pinnés"):
                await mgr.ensure_model_loaded("big")
            assert "m1" not in backend.unload_calls
        finally:
            handle.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_vanished_pinned_entry_is_kept_suspect_and_readopted_in_place(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            handle.pin()
            saved = backend._loaded.pop("m1")  # absent d'un health
            await mgr._check_node(mgr._nodes["a"])

            state = mgr._nodes["a"]
            assert state.loaded.get("m1") is handle._info
            assert "m1" in state.suspect_models
            assert "m1" not in mgr._placement

            backend._loaded["m1"] = saved  # de retour, même génération
            await mgr._check_node(mgr._nodes["a"])
            assert state.loaded["m1"] is handle._info
            assert handle._info.active_requests == 1

            # Une fois la requête terminée, une vraie disparition est purgée.
            handle.unpin()
            backend._loaded.pop("m1")
            await mgr._check_node(mgr._nodes["a"])
            assert "m1" not in state.loaded
        finally:
            await mgr.shutdown()


# ── 3. Replacement : réutiliser la copie existante ───────────────────────────

class TestReuseExistingCopy:
    @pytest.mark.anyio
    async def test_single_node_pinned_suspect_is_refreshed_not_rejected(self):
        backend = FakeNodeBackend("a", total_vram=24.0)
        mgr = make_manager(
            [backend], models=[FakeModelDef("x", 16.0), FakeModelDef("y", 6.0)]
        )
        await mgr.start_health_monitor()
        try:
            stream = await mgr.ensure_model_loaded("x")
            stream.pin()
            failing = await mgr.ensure_model_loaded("x")
            await failing.report_backend_failure()

            recovered = await mgr.ensure_model_loaded("x")
            assert recovered._info is stream._info
            assert backend.unload_calls == []
        finally:
            stream.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_single_node_suspect_is_not_evicted_and_cold_reloaded(self):
        backend = FakeNodeBackend("a", total_vram=24.0)
        mgr = make_manager(
            [backend], models=[FakeModelDef("x", 16.0), FakeModelDef("y", 6.0)]
        )
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("y")
            handle = await mgr.ensure_model_loaded("x")
            await handle.report_backend_failure()
            await mgr.ensure_model_loaded("x")

            # Une seule erreur data-plane : aucune éviction, aucun rechargement
            # à froid — un load idempotent (already_loaded) sur la copie.
            assert backend.unload_calls == []
            assert [call["id"] for call in backend.load_calls] == ["y", "x", "x"]
            assert mgr._placement["x"] == "a"
            assert mgr._placement["y"] == "a"
        finally:
            await mgr.shutdown()


# ── 4. Double comptage VRAM / ports ──────────────────────────────────────────

class TestNoDoubleCounting:
    @pytest.mark.anyio
    async def test_loading_model_counted_once_during_and_after_load(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        backend.release_load = asyncio.Event()
        backend.load_started = asyncio.Event()
        mgr = make_manager(
            [backend],
            models=[FakeModelDef("a20", 20.0), FakeModelDef("old", 20.0),
                    FakeModelDef("c8", 8.0)],
        )
        await mgr.start_health_monitor()
        try:
            backend.release_load.set()
            await mgr.ensure_model_loaded("old")
            backend.release_load = asyncio.Event()
            backend.load_started = asyncio.Event()

            task = asyncio.create_task(mgr.ensure_model_loaded("a20"))
            await asyncio.wait_for(backend.load_started.wait(), 1.0)
            await mgr._check_node(mgr._nodes["a"])  # heartbeat pendant le load
            agent = await backend.health()
            snapshot = mgr._nodes["a"].snapshot()
            assert snapshot.available_vram_gb == agent.available_vram_gb == 8.0
            assert snapshot.free_ports == agent.free_ports

            backend.release_load.set()
            await task
            agent = await backend.health()
            assert mgr._nodes["a"].snapshot().available_vram_gb == agent.available_vram_gb

            # 8 GB réellement libres : c8 se place sans évincer personne.
            await mgr.ensure_model_loaded("c8")
            assert backend.unload_calls == []
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unload_delta_not_applied_when_health_already_excludes_model(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            state = mgr._nodes["a"]
            # Health plus récent que l'entrée : il ne compte déjà plus m1.
            state.last_health = NodeHealth(
                total_vram_gb=48.0, used_vram_gb=0.0, available_vram_gb=48.0,
                loaded_model_ids=[], free_ports=5,
            )
            await mgr.unload_model("m1")
            assert state.last_health.available_vram_gb == 48.0
            assert state.last_health.free_ports == 5
        finally:
            await mgr.shutdown()


# ── 5. Échec propre au modèle ≠ panne de nœud ────────────────────────────────

class TestModelFailureIsNotNodeFailure:
    @pytest.mark.anyio
    async def test_broken_model_never_takes_nodes_offline_and_waiters_share_failure(self):
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0)
        mgr = make_manager(
            [a, b],
            models=[FakeModelDef("good", 10.0), FakeModelDef("broken", 10.0)],
            failures_threshold=3,
        )
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("good")
            a.fail_load = b.fail_load = "Fichier GGUF introuvable sur le nœud."
            a.fail_load_status = b.fail_load_status = 422

            results = await asyncio.gather(
                *(mgr.ensure_model_loaded("broken") for _ in range(3)),
                return_exceptions=True,
            )
            assert all(isinstance(result, RuntimeError) for result in results)
            assert all("GGUF" not in str(result) for result in results)
            broken_calls = [
                call for backend in (a, b) for call in backend.load_calls
                if call["id"] == "broken"
            ]
            # Un seul passage sur chaque nœud ; les requêtes en file partagent
            # l'échec au lieu de rejouer le load sur tout le cluster.
            assert len(broken_calls) == 2
            assert {s.online for s in mgr._nodes.values()} == {True}
            assert {s.consecutive_failures for s in mgr._nodes.values()} == {0}

            a.fail_load = b.fail_load = None
            good = await mgr.ensure_model_loaded("good")
            assert good.model.id == "good"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_negative_cache_expires_and_is_keyed_by_digest(self):
        backend = FakeNodeBackend("a", total_vram=48.0, fail_load="échec")
        model = DigestModelDef("m1", 10.0)
        mgr = make_manager([backend], models=[model])
        mgr._load_failure_ttl_seconds = 0.2
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("m1")
            with pytest.raises(RuntimeError, match="échec récent"):
                await mgr.ensure_model_loaded("m1")
            assert len(backend.load_calls) == 1

            # Nouvelle définition : pas de cache, nouvelle tentative réelle.
            backend.fail_load = None
            model.description = "corrigé"
            await mgr.ensure_model_loaded("m1")
            assert len(backend.load_calls) == 2
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_capacity_failure_is_not_cached_as_model_failure(self):
        backend = FakeNodeBackend(
            "a", total_vram=48.0, fail_load="VRAM insuffisante", fail_load_status=503
        )
        mgr = make_manager([backend], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("m1")
            backend.fail_load = None
            handle = await mgr.ensure_model_loaded("m1")
            assert handle._info.node_id == "a"
            assert mgr._nodes["a"].consecutive_failures == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_in_process_backend_exception_is_a_terminal_failure(self):
        class LegacyBackend:
            async def load_model(self, model_dict):
                raise RuntimeError("llama-server a quitté")

        adapter = LocalNodeAdapter("legacy", LegacyBackend())
        response = await adapter.start_load_model(
            {"id": "m1"},
            deployment_digest="d" * 64,
            generation_id="g",
            operation_id="o",
            deadline_seconds=5.0,
        )
        assert response.state == "failed"
        assert response.operation_id == "o"


# ── 6. Changement de définition et unload admin ──────────────────────────────

class TestDefinitionChange:
    @pytest.mark.anyio
    async def test_new_definition_evicts_old_generation_on_same_node(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        model = DigestModelDef("m1", 20.0)
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            model.description = "nouveau texte"  # PATCH admin, sans unload
            handle = await mgr.ensure_model_loaded("m1")

            assert backend.unload_calls == ["m1"]
            assert handle._info.deployment_digest == deployment_digest(model.to_dict())
            assert backend._identity["m1"][0] == deployment_digest(model.to_dict())
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_pinned_old_generation_refuses_cleanly(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        model = DigestModelDef("m1", 20.0)
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            old = await mgr.ensure_model_loaded("m1")
            old.pin()
            model.description = "nouveau texte"
            with pytest.raises(ClusterLoadConflictError, match="génération précédente"):
                await mgr.ensure_model_loaded("m1")
            assert backend.unload_calls == []
            old.unpin()
            handle = await mgr.ensure_model_loaded("m1")
            assert handle._info.deployment_digest == deployment_digest(model.to_dict())
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_admin_unload_reaches_every_tracked_copy(self):
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0)
        model = DigestModelDef("m1", 20.0)
        mgr = make_manager([a, b], models=[model])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            first = mgr._placement["m1"]
            mgr._nodes[first].online = False
            await mgr.ensure_model_loaded("m1")  # doublon sur l'autre nœud
            mgr._nodes[first].online = True

            await mgr.unload_model("m1")
            assert a.unload_calls == ["m1"] and b.unload_calls == ["m1"]
            assert all("m1" not in s.loaded for s in mgr._nodes.values())
            assert "m1" not in a._loaded and "m1" not in b._loaded
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_admin_unload_of_suspect_copy_without_placement_is_not_a_noop(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            await handle.report_backend_failure()
            assert "m1" not in mgr._placement

            await mgr.unload_model("m1")
            assert backend.unload_calls == ["m1"]
            assert "m1" not in mgr._nodes["a"].loaded
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_admin_unload_refuses_when_any_copy_is_busy(self):
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0)
        mgr = make_manager([a, b], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            stream = await mgr.ensure_model_loaded("m1")
            stream.pin()
            first = mgr._placement["m1"]
            mgr._nodes[first].online = False
            await mgr.ensure_model_loaded("m1")
            mgr._nodes[first].online = True

            with pytest.raises(RuntimeError, match="ne peut pas être déchargé"):
                await mgr.unload_model("m1")
            assert a.unload_calls == [] and b.unload_calls == []
        finally:
            stream.unpin()
            await mgr.shutdown()


# ── 7. unload_uncertain levé quand le nœud sert toujours la génération ──────

class TestUnloadUncertainHeals:
    @pytest.mark.anyio
    async def test_heartbeat_clears_flag_when_same_generation_still_ready(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            backend.fail_unload = True
            with pytest.raises(ClusterUnloadUncertainError):
                await mgr.unload_model("m1")
            backend.fail_unload = False

            await mgr._check_node(mgr._nodes["a"])
            assert mgr._nodes["a"].loaded["m1"].unload_uncertain is False
            handle = await mgr.ensure_model_loaded("m1")
            assert handle._info.node_id == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_flag_kept_when_node_reports_another_generation(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            backend.fail_unload = True
            with pytest.raises(ClusterUnloadUncertainError):
                await mgr.unload_model("m1")
            digest, _, operation = backend._identity["m1"]
            backend._identity["m1"] = (digest, "other-generation", operation)

            await mgr._reconcile_node_status(mgr._nodes["a"])
            # Contrôle : le flag n'est levé que sur preuve de même génération.
            assert mgr._nodes["a"].loaded["m1"].generation_id == "other-generation"
            assert mgr._nodes["a"].loaded["m1"].unload_uncertain is True
        finally:
            backend.fail_unload = False
            await mgr.shutdown()


# ── 8. Réservations orphelines ───────────────────────────────────────────────

class TestPendingPurge:
    @pytest.mark.anyio
    async def test_cancelled_load_reservation_purged_and_stale_operation_not_reused(self):
        backend = OperationNodeBackend("a", total_vram=48.0, ready_after=None)
        mgr = make_manager(
            [backend], models=[FakeModelDef("m1", 20.0), FakeModelDef("m2", 20.0)]
        )
        await mgr.start_health_monitor()
        try:
            task = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.sleep(0.3)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            state = mgr._nodes["a"]
            assert "m1" in state.pending_loads

            backend._loaded["m1"] = 20.0  # l'agent a terminé seul
            await mgr._check_node(state)
            assert "m1" in state.loaded
            assert "m1" not in state.pending_loads
            agent = await backend.health()
            assert state.snapshot().available_vram_gb == agent.available_vram_gb

            await mgr.unload_model("m1")
            assert "m1" not in state.pending_loads
            calls = len(backend.start_requests)
            backend.ready_after = 0
            await mgr.ensure_model_loaded("m1")
            assert len(backend.start_requests) == calls + 1
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_finish_failure_purges_reservation(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        original = mgr._finish_pending_load

        async def unload_all_won_the_race(*args, **kwargs):
            mgr._unloading_all = True
            try:
                return await original(*args, **kwargs)
            finally:
                mgr._unloading_all = False

        mgr._finish_pending_load = unload_all_won_the_race
        try:
            with pytest.raises(RuntimeError, match="Déchargement global"):
                await mgr.ensure_model_loaded("m1")
            assert mgr._nodes["a"].pending_loads == {}
        finally:
            await mgr.shutdown()


# ── 9. `evicting` bloqué après annulation, boucle sans point de suspension ──

class TestEvictionCancellation:
    @pytest.mark.anyio
    async def test_cancelled_multi_eviction_resets_flags_and_retry_converges(self):
        backend = BlockingUnloadBackend("a", total_vram=48.0)
        mgr = make_manager(
            [backend],
            models=[FakeModelDef("a", 20.0), FakeModelDef("b", 20.0),
                    FakeModelDef("c", 44.0)],
        )
        await mgr.start_health_monitor()

        def spun(*_args):
            raise TimeoutError("la boucle de placement n'a jamais cédé la main")

        previous = signal.signal(signal.SIGALRM, spun)
        try:
            await mgr.ensure_model_loaded("a")
            await asyncio.sleep(0.02)
            await mgr.ensure_model_loaded("b")
            backend.block = asyncio.Event()
            task = asyncio.create_task(mgr.ensure_model_loaded("c"))
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            backend.block = None

            flags = {mid: info.evicting for mid, info in mgr._nodes["a"].loaded.items()}
            assert not any(flags.values()), flags

            signal.setitimer(signal.ITIMER_REAL, 3.0)
            handle = await mgr.ensure_model_loaded("c")
            assert handle.model.id == "c"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unstable_plan_is_bounded_and_yields(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager(
            [backend], models=[FakeModelDef("a", 40.0), FakeModelDef("b", 40.0)]
        )
        mgr._max_placement_attempts = 5
        await mgr.start_health_monitor()

        def spun(*_args):
            raise TimeoutError("la boucle de placement n'a jamais cédé la main")

        previous = signal.signal(signal.SIGALRM, spun)
        try:
            await mgr.ensure_model_loaded("a")
            # Victime marquée `evicting` par une autre opération qui ne finit
            # jamais : chaque plan est obsolète.
            mgr._nodes["a"].loaded["a"].evicting = True
            started = time.monotonic()
            signal.setitimer(signal.ITIMER_REAL, 3.0)
            with pytest.raises(RuntimeError, match="n'a pas convergé"):
                await mgr.ensure_model_loaded("b")
            assert time.monotonic() - started < 1.0
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            mgr._nodes["a"].loaded["a"].evicting = False
            await mgr.shutdown()


# ── 12. Métriques : nœuds interrogés en parallèle ────────────────────────────

@pytest.mark.anyio
async def test_collect_llama_metrics_queries_nodes_concurrently():
    a = FakeNodeBackend("a")
    b = FakeNodeBackend("b")
    both_in_flight = asyncio.Event()
    in_flight = 0

    def metrics_for(node_id):
        async def metrics():
            nonlocal in_flight
            in_flight += 1
            if in_flight == 2:
                both_in_flight.set()
            # En série, le premier nœud attendrait indéfiniment le second.
            await asyncio.wait_for(both_in_flight.wait(), 1.0)
            return {f"m-{node_id}": {"requests_processing": 1.0}}
        return metrics

    a.metrics = metrics_for("a")
    b.metrics = metrics_for("b")
    mgr = make_manager([a, b])
    await mgr.start_health_monitor()
    try:
        result = await mgr.collect_llama_metrics()
    finally:
        await mgr.shutdown()
    assert result["m-a"]["node"] == "a"
    assert result["m-b"]["node"] == "b"


# ── 11. Le fake de test emprunte le chemin de production ─────────────────────

@pytest.mark.anyio
async def test_fake_backend_runs_on_operations_contract_with_loading_visible():
    backend = FakeNodeBackend("a", total_vram=48.0)
    backend.release_load = asyncio.Event()
    backend.load_started = asyncio.Event()
    mgr = make_manager([backend], models=[FakeModelDef("m1", 20.0)])
    await mgr.start_health_monitor()
    try:
        task = asyncio.create_task(mgr.ensure_model_loaded("m1"))
        await asyncio.wait_for(backend.load_started.wait(), 1.0)
        health = await backend.health()
        status = await backend.status()
        assert "m1" in health.loaded_model_ids
        assert [m.state for m in status.models] == ["loading"]
        backend.release_load.set()
        await task
        assert backend.operation_status_calls >= 1
        assert not hasattr(mgr._nodes["a"].client, "load_model")
    finally:
        await mgr.shutdown()


def test_loaded_info_default_has_no_pins():
    # Contrôle positif des tests de pins ci-dessus.
    info = _LoadedInfo(node_id="a", llama_url="http://a:1", internal_api_key="k", vram_gb=1.0)
    assert info.active_requests == 0


# ── 10. Budget d'unload dédié ────────────────────────────────────────────────

class TestUnloadTimeoutSetting:
    @staticmethod
    def _settings(**overrides):
        from config import Settings

        return Settings(_env_file=None, **overrides)

    def test_default_covers_agent_sigterm_and_reap(self):
        assert self._settings().cluster_unload_timeout >= 30.0

    @pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True])
    def test_rejects_invalid_values(self, value):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            self._settings(cluster_unload_timeout=value)

    def test_cluster_mode_requires_unload_budget_not_below_request_timeout(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="CLUSTER_UNLOAD_TIMEOUT"):
            self._settings(
                cluster_mode="cluster",
                cluster_request_timeout=20.0,
                cluster_unload_timeout=15.0,
            )
        configured = self._settings(cluster_mode="cluster", cluster_unload_timeout=45.0)
        assert configured.cluster_unload_timeout == 45.0


# ── Revue 2026-11 : correctifs complémentaires ───────────────────────────────

class TestReviewFollowUps:
    @pytest.mark.anyio
    async def test_cancelled_admin_unload_during_resync_resets_evicting(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager(
            [backend], models=[FakeModelDef("x", 20.0), FakeModelDef("y", 40.0)]
        )
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("x")
            backend.fail_unload = True
            gate = asyncio.Event()
            real_health = backend.health

            async def slow_health():
                await gate.wait()
                return await real_health()

            backend.health = slow_health
            task = asyncio.create_task(mgr.unload_model("x"))
            await asyncio.sleep(0.05)  # bloqué dans la re-synchronisation health()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            backend.health = real_health
            backend.fail_unload = False

            assert mgr._nodes["a"].loaded["x"].evicting is False
            calls = len(backend.load_calls)
            await mgr.ensure_model_loaded("x")
            assert len(backend.load_calls) == calls  # fast-path, aucun nouveau load
            handle = await mgr.ensure_model_loaded("y")  # doit évincer x
            assert handle.model.id == "y"
            assert "x" in backend.unload_calls
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_orphan_reservation_of_cancelled_then_failed_load_is_purged(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        backend.release_load = asyncio.Event()
        backend.load_started = asyncio.Event()
        mgr = make_manager(
            [backend], models=[FakeModelDef("x", 20.0), FakeModelDef("y", 40.0)]
        )
        await mgr.start_health_monitor()
        try:
            task = asyncio.create_task(mgr.ensure_model_loaded("x"))
            await asyncio.wait_for(backend.load_started.wait(), 1.0)
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            state = mgr._nodes["a"]
            assert "x" in state.pending_loads  # réservation conservée (voulu)

            backend.fail_load, backend.fail_load_status = "GGUF introuvable", 422
            backend.release_load.set()
            await asyncio.sleep(0.05)
            await mgr._check_node(state)

            assert state.pending_loads == {}
            assert state.snapshot().available_vram_gb == 48.0
            backend.fail_load = None
            handle = await mgr.ensure_model_loaded("y")
            assert handle._info.node_id == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_one_failing_node_does_not_block_a_healthy_busy_node(self):
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=24.0)
        mgr = make_manager(
            [a, b], models=[FakeModelDef("busy", 20.0), FakeModelDef("x", 20.0)]
        )
        await mgr.start_health_monitor()
        try:
            mgr._nodes["a"].online = False
            busy = await mgr.ensure_model_loaded("busy")
            mgr._nodes["a"].online = True
            assert busy._info.node_id == "b"
            busy.pin()
            a.fail_load, a.fail_load_status = "GGUF introuvable", 422

            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("x")  # a échoue, b plein (pinné)
            busy.unpin()

            handle = await mgr.ensure_model_loaded("x")
            assert handle._info.node_id == "b"
            # a reste écarté le temps du TTL : aucun nouvel essai sur a.
            assert [c["id"] for c in a.load_calls] == ["x"]
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_fail_fast_only_when_every_online_node_recently_failed(self):
        a = FakeNodeBackend("a", total_vram=48.0, fail_load="GGUF introuvable")
        b = FakeNodeBackend("b", total_vram=48.0, fail_load="GGUF introuvable")
        mgr = make_manager([a, b], models=[FakeModelDef("x", 20.0)])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("x")
            with pytest.raises(RuntimeError, match="échec récent"):
                await mgr.ensure_model_loaded("x")
            assert len(a.load_calls) == len(b.load_calls) == 1
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_failure_without_error_status_is_not_cached(self):
        # Agent antérieur : `failed` sans `error_status` (capacité possible).
        backend = FakeNodeBackend(
            "a", total_vram=48.0, fail_load="VRAM insuffisante", fail_load_status=None
        )
        mgr = make_manager([backend], models=[FakeModelDef("x", 20.0)])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("x")
            with pytest.raises(RuntimeError) as caught:
                await mgr.ensure_model_loaded("x")
            assert "échec récent" not in str(caught.value)
            assert len(backend.load_calls) == 2
            assert mgr._nodes["a"].consecutive_failures == 0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_forget_load_failures_allows_immediate_retry(self):
        backend = FakeNodeBackend("a", total_vram=48.0, fail_load="GGUF introuvable")
        mgr = make_manager([backend], models=[FakeModelDef("x", 20.0)])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("x")
            backend.fail_load = None  # l'opérateur a corrigé le GGUF
            mgr.forget_load_failures("x")
            handle = await mgr.ensure_model_loaded("x")
            assert handle._info.node_id == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_refresh_in_place_clears_unload_uncertain(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        model = FakeModelDef("x", 20.0)
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("x")
            handle._info.unload_uncertain = True
            refreshed = await mgr._refresh_reconciled(mgr._nodes["a"], model)
            assert refreshed._info is handle._info
            assert handle._info.unload_uncertain is False
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unload_all_keeps_orphan_reservation_until_inventory_resolves(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        backend.release_load = asyncio.Event()
        backend.load_started = asyncio.Event()
        mgr = make_manager([backend], models=[FakeModelDef("x", 20.0)])
        await mgr.start_health_monitor()
        try:
            task = asyncio.create_task(mgr.ensure_model_loaded("x"))
            await asyncio.wait_for(backend.load_started.wait(), 1.0)
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            state = mgr._nodes["a"]

            await mgr.unload_all_models()
            # L'agent peut encore terminer une opération sans manager : la
            # réservation n'est pas jetée à l'aveugle…
            assert "x" in state.pending_loads
            # … mais l'inventaire la purge dès que l'agent ne la publie plus.
            await mgr._check_node(state)
            assert state.pending_loads == {}
        finally:
            backend.release_load.set()
            await mgr.shutdown()

    def test_unset_unload_timeout_is_derived_from_request_timeout(self):
        from config import Settings

        upgraded = Settings(
            _env_file=None, cluster_mode="cluster", cluster_request_timeout=40.0
        )
        assert upgraded.cluster_unload_timeout == 40.0
        assert Settings(_env_file=None).cluster_unload_timeout == 30.0


# ── 9. Opérations concurrentes : copie saine, unload, nœud occupé ─────────────

class TestPendingElsewhereAndBusyNodes:
    @pytest.mark.anyio
    async def test_leftover_pending_elsewhere_does_not_block_or_steal_route(self):
        model = FakeModelDef("m1", 20.0)
        a = FakeNodeBackend("a", total_vram=48.0, preloaded={"m1": 20.0})
        b = FakeNodeBackend("b", total_vram=48.0)
        b.release_load = asyncio.Event()
        mgr = make_manager([a, b], models=[model])
        await mgr.start_health_monitor()
        try:
            assert mgr._placement["m1"] == "a"
            await b.start_load_model(
                model.to_dict(),
                deployment_digest=deployment_digest(model.to_dict()),
                generation_id="gen-b",
                operation_id="op-b",
                deadline_seconds=60.0,
            )
            await asyncio.sleep(0)
            await mgr._reconcile_node_status(mgr._nodes["b"])
            assert "m1" in mgr._nodes["b"].pending_loads

            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 1.0)
            assert handle.telemetry_node == "a"

            # Le chargement restant aboutit : doublon évictable, route intacte.
            b.release_load.set()
            await asyncio.sleep(0)
            await mgr._check_node(mgr._nodes["b"])
            assert mgr._placement["m1"] == "a"
            assert "m1" not in mgr._nodes["b"].pending_loads
            assert "m1" in mgr._nodes["a"].loaded
            again = await mgr.ensure_model_loaded("m1")
            assert again.telemetry_node == "a"
        finally:
            b.release_load.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_admin_unload_cancels_orphan_pending_load(self):
        # CLU-009 : l'unload admin annule le chargement resté en suspens au
        # lieu de le refuser ; le modèle reste rechargeable aussitôt.
        a = FakeNodeBackend("a", total_vram=48.0)
        a.load_started = asyncio.Event()
        a.release_load = asyncio.Event()
        mgr = make_manager([a], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            task = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            task.cancel()  # le client se déconnecte, le pending est conservé
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2.0)  # borné, cf. aio_compat
            assert "m1" in mgr._nodes["a"].pending_loads

            await mgr.unload_model("m1")
            assert a.cancel_unload_calls == ["m1"]
            assert "m1" not in mgr._nodes["a"].pending_loads
            assert "m1" not in a._loaded

            a.release_load.set()
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 2.0)
            assert handle.telemetry_node == "a"
        finally:
            a.release_load.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_request_replans_on_idle_node_when_chosen_node_is_busy(
        self, monkeypatch
    ):
        monkeypatch.setattr(cm_module, "_BUSY_NODE_GRACE_SECONDS", 0.05)
        # b (30 GB) est le meilleur ajustement pour x, mais charge déjà y.
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=30.0)
        b.load_started = asyncio.Event()
        b.release_load = asyncio.Event()
        mgr = make_manager(
            [a, b], models=[FakeModelDef("x", 20.0), FakeModelDef("y", 10.0)]
        )
        await mgr.start_health_monitor()
        loading_y = None
        try:
            loading_y = asyncio.create_task(mgr.ensure_model_loaded("y"))
            await asyncio.wait_for(b.load_started.wait(), 1.0)
            assert b.load_calls[0]["id"] == "y"

            handle = await asyncio.wait_for(mgr.ensure_model_loaded("x"), 1.0)
            assert handle.telemetry_node == "a"
            assert [c["id"] for c in a.load_calls] == ["x"]
        finally:
            b.release_load.set()
            if loading_y is not None:
                await loading_y
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_wait_on_busy_node_is_bounded_when_no_alternative(
        self, monkeypatch, caplog
    ):
        monkeypatch.setattr(cm_module, "_BUSY_NODE_GRACE_SECONDS", 0.05)
        b = FakeNodeBackend("gpu-node-b", total_vram=48.0)
        b.load_started = asyncio.Event()
        b.release_load = asyncio.Event()
        mgr = make_manager(
            [b], models=[FakeModelDef("x", 20.0), FakeModelDef("y", 10.0)]
        )
        await mgr.start_health_monitor()
        loading_y = None
        try:
            loading_y = asyncio.create_task(mgr.ensure_model_loaded("y"))
            await asyncio.wait_for(b.load_started.wait(), 1.0)
            # Budget serré APRÈS le démarrage de y : seul l'attente de x est bornée.
            mgr._load_deadline_seconds = lambda *_args: 0.05
            mgr._operation_grace_seconds = 0.05
            with pytest.raises(RuntimeError, match="occupée") as excinfo:
                await asyncio.wait_for(mgr.ensure_model_loaded("x"), 2.0)
            assert [c["id"] for c in b.load_calls] == ["y"]
            # Le message client ne révèle ni nœud ni durée ; le journal si.
            message = str(excinfo.value)
            assert "gpu-node-b" not in message
            assert not any(ch.isdigit() for ch in message.replace("'x'", ""))
            assert "gpu-node-b" in caplog.text
        finally:
            b.release_load.set()
            if loading_y is not None:
                await asyncio.gather(loading_y, return_exceptions=True)
            await mgr.shutdown()


# ── 10. Port réutilisé : une route périmée ne sert pas un autre modèle ────────

class TestReusedPort:
    @pytest.mark.anyio
    async def test_entry_sharing_url_with_new_load_is_never_routed(self):
        # Collision forcée : m2 reçoit le port que m1 occupait, m1 en aura un autre.
        a = FakeNodeBackend("a", total_vram=48.0, port_sequence=[8081, 8081, 8082])
        mgr = make_manager(
            [a], models=[FakeModelDef("m1", 10.0), FakeModelDef("m2", 10.0)]
        )
        await mgr.start_health_monitor()
        try:
            first = await mgr.ensure_model_loaded("m1")
            old_url = first.llama_url("/")
            # Le llama-server de m1 meurt côté agent, avant tout heartbeat.
            a._drop("m1")
            other = await mgr.ensure_model_loaded("m2")
            assert other.llama_url("/") == old_url  # port réattribué

            again = await mgr.ensure_model_loaded("m1")
            assert again.llama_url("/") != old_url
            assert [c["id"] for c in a.load_calls] == ["m1", "m2", "m1"]
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_pinned_stale_entry_is_kept_as_suspect_not_dropped(self):
        a = FakeNodeBackend("a", total_vram=48.0, port_sequence=[8081, 8081])
        mgr = make_manager(
            [a], models=[FakeModelDef("m1", 10.0), FakeModelDef("m2", 10.0)]
        )
        await mgr.start_health_monitor()
        try:
            first = await mgr.ensure_model_loaded("m1")
            first.pin()
            a._drop("m1")
            await mgr.ensure_model_loaded("m2")
            state = mgr._nodes["a"]
            assert state.loaded["m1"] is first._info
            assert "m1" in state.suspect_models
            assert "m1" not in mgr._placement
            first.unpin()
        finally:
            await mgr.shutdown()


# ── 11. Nœud en ligne seulement après un premier health réussi ────────────────

class TestStartupOnlineState:
    @pytest.mark.anyio
    async def test_unreachable_nodes_at_boot_are_not_counted_online(self):
        down = FakeNodeBackend("down", fail_health=True)
        mgr = make_manager([down], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            assert mgr.status()["vram_budget"]["nodes_online"] == 0
            assert [n["online"] for n in mgr.cluster_status()] == [False]

            # Premier health réussi : en ligne tout de suite, sans hystérésis.
            down.fail_health = False
            await mgr._check_node(mgr._nodes["down"])
            assert mgr.status()["vram_budget"]["nodes_online"] == 1
            assert mgr.cluster_status()[0]["online"] is True
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_startup_reconcile_still_runs_for_answering_nodes(self):
        up = FakeNodeBackend("up", preloaded={"m1": 10.0})
        down = FakeNodeBackend("down", fail_health=True)
        mgr = make_manager([up, down], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            assert mgr._placement["m1"] == "up"
            assert mgr._nodes["up"].online and not mgr._nodes["down"].online
        finally:
            await mgr.shutdown()


# ── 12. is_model_loaded aligné sur status() ───────────────────────────────────

class TestIsModelLoadedMatchesStatus:
    @pytest.mark.anyio
    async def test_offline_or_suspect_copy_is_not_loaded(self):
        a = FakeNodeBackend("a", preloaded={"m1": 10.0})
        mgr = make_manager([a], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            assert mgr.is_model_loaded("m1") is True
            state = mgr._nodes["a"]
            state.suspect_models.add("m1")
            assert mgr.is_model_loaded("m1") is False
            state.suspect_models.clear()
            state.online = False
            assert mgr.is_model_loaded("m1") is False
            ready = {m["id"]: m["state"] for m in mgr.status()["models"]}
            assert ready["m1"] != "ready"
        finally:
            await mgr.shutdown()


# ── 13. Unload refusé (409 « chargement en cours ») par l'agent ───────────────

class TestUnloadRefusedWhileLoading:
    @pytest.mark.anyio
    async def test_admin_unload_409_is_truthful_and_not_a_node_failure(self):
        from admin import _unload_conflict_detail
        from cluster.node_client import NodeProtocolError

        a = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([a], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            a.unload_exc = NodeProtocolError("chargement en cours", status_code=409)
            state = mgr._nodes["a"]
            used_before = state.last_health.used_vram_gb

            with pytest.raises(RuntimeError, match="chargement") as excinfo:
                await mgr.unload_model("m1")
            assert _unload_conflict_detail(excinfo.value) is not None
            info = state.loaded["m1"]
            assert info.unload_uncertain is False
            assert info.evicting is False
            assert state.consecutive_failures == 0 and state.online
            assert state.last_health.used_vram_gb == used_before
            assert mgr._placement["m1"] == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_eviction_refused_with_409_keeps_victim_routable(self):
        from cluster.node_client import NodeProtocolError

        a = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager(
            [a], models=[FakeModelDef("m1", 30.0), FakeModelDef("big", 30.0)]
        )
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            a.unload_exc = NodeProtocolError("chargement en cours", status_code=409)
            state = mgr._nodes["a"]
            with pytest.raises(RuntimeError):
                await mgr.ensure_model_loaded("big")
            info = state.loaded["m1"]
            assert info.unload_uncertain is False and info.evicting is False
            assert state.consecutive_failures == 0 and state.online
            handle = await mgr.ensure_model_loaded("m1")
            assert handle.telemetry_node == "a"
        finally:
            await mgr.shutdown()


# ── 14. Poll d'opération : un 5xx isolé n'échoue pas la requête ───────────────

class FlakyPollBackend(OperationNodeBackend):
    def __init__(self, *args, flaky: list[int], **kwargs):
        super().__init__(*args, **kwargs)
        self.flaky = list(flaky)

    async def get_operation_status(self, operation_id: str):
        if self.flaky:
            from cluster.node_client import NodeProtocolError

            raise NodeProtocolError("agent KO", status_code=self.flaky.pop(0))
        return await super().get_operation_status(operation_id)


class TestPollTransientStatuses:
    @pytest.mark.anyio
    @pytest.mark.parametrize("statuses", [[503], [502, 429, 408]])
    async def test_transient_http_status_while_polling_is_retried(self, statuses):
        backend = FlakyPollBackend("a", ready_after=1, flaky=statuses)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 5.0)
            assert handle.telemetry_node == "a"
            assert backend.flaky == []
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_definitive_rejection_while_polling_stays_uncertain(self):
        from cluster.cluster_manager import ClusterLoadUncertainError

        backend = FlakyPollBackend("a", ready_after=1, flaky=[403])
        mgr = make_manager([backend], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(ClusterLoadUncertainError):
                await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()


# ── 15. Chargement repris puis échoué : le nœud n'est pas retenté aussitôt ────

class TestResumedLoadFailure:
    @pytest.mark.anyio
    async def test_resumed_failed_load_is_recorded_and_node_not_retried(self):
        a = FakeNodeBackend("a", total_vram=20.0, fail_load="GGUF illisible")
        b = FakeNodeBackend("b", total_vram=48.0)
        a.load_started = asyncio.Event()
        a.release_load = asyncio.Event()
        mgr = make_manager([a, b], models=[FakeModelDef("m1", 20.0)])
        await mgr.start_health_monitor()
        try:
            task = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            await asyncio.wait_for(a.load_started.wait(), 1.0)
            task.cancel()  # déconnexion : le pending est conservé
            # Borné : une annulation avalée (Python 3.11, aio_compat) échoue
            # ici au lieu de figer la suite jusqu'à l'échéance du polling.
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2.0)
            a.release_load.set()
            await _until(lambda: "m1" not in a._loading)

            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 2.0)
            assert handle.telemetry_node == "b"
            assert len(a.load_calls) == 1
            assert ("m1", "a") in mgr._load_failures
        finally:
            a.release_load.set()
            await mgr.shutdown()


# ── 16. Heartbeat et unload-all robustes ──────────────────────────────────────

class TestHeartbeatNeverWaitsOnOperationLock:
    @pytest.mark.anyio
    async def test_busy_node_does_not_stall_heartbeat_of_other_nodes(self):
        a = FakeNodeBackend("a")
        b = FakeNodeBackend("b")
        mgr = make_manager([a, b], failures_threshold=1)
        await mgr.start_health_monitor()
        try:
            a.fail_health = True
            await mgr._check_node(mgr._nodes["a"])
            assert mgr._nodes["a"].online is False
            a.fail_health = False  # a revient : il faudra un status()

            await mgr._nodes["a"].operation_lock.acquire()
            b.fail_health = True
            await asyncio.wait_for(mgr._check_all_nodes(), 1.0)
            assert mgr._nodes["b"].online is False
            assert mgr._nodes["a"].online is True
            assert mgr._nodes["a"].reconcile_pending is True

            mgr._nodes["a"].operation_lock.release()
            await mgr._check_node(mgr._nodes["a"])
            assert mgr._nodes["a"].reconcile_pending is False
        finally:
            await mgr.shutdown()


class TestUnloadAllRobustness:
    @pytest.mark.anyio
    async def test_flag_is_reset_even_if_cancelled_while_waiting_for_lock(self):
        a = FakeNodeBackend("a", preloaded={"m1": 10.0})
        gate = asyncio.Event()

        async def slow_unload_all():
            await gate.wait()

        a.unload_all = slow_unload_all
        mgr = make_manager([a], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            task = asyncio.create_task(mgr.unload_all_models())
            await _until(lambda: mgr._unloading_all)
            await mgr._lock.acquire()
            task.cancel()
            # Le finally n'attend plus le lock : le drapeau est déjà retombé.
            # (Avant le correctif, une 2e annulation ici le laissait levé.)
            await _until(lambda: task.done() or mgr._unloading_all is False)
            task.cancel()
            mgr._lock.release()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert mgr._unloading_all is False
        finally:
            gate.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unexpected_error_on_one_node_does_not_abandon_the_others(self):
        a = FakeNodeBackend("a", preloaded={"m1": 10.0})
        b = FakeNodeBackend("b", preloaded={"m2": 10.0})
        mgr = make_manager(
            [a, b], models=[FakeModelDef("m1", 10.0), FakeModelDef("m2", 10.0)]
        )
        await mgr.start_health_monitor()
        real = mgr._unload_node_all

        async def flaky(state):
            if state.node_id == "a":
                raise ValueError("boom")
            return await real(state)

        mgr._unload_node_all = flaky
        try:
            with pytest.raises(RuntimeError, match="incomplet.*a: boom"):
                await mgr.unload_all_models()
            assert b.unload_all_called is True
            assert mgr._unloading_all is False
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_agent_rejection_does_not_count_toward_offline_threshold(self):
        from cluster.node_client import NodeProtocolError

        a = FakeNodeBackend("a")

        async def refuse():
            raise NodeProtocolError("interdit", status_code=403)

        a.unload_all = refuse
        mgr = make_manager([a], failures_threshold=1)
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError, match="incomplet"):
                await mgr.unload_all_models()
            assert mgr._nodes["a"].online is True
            assert mgr._nodes["a"].consecutive_failures == 0
        finally:
            await mgr.shutdown()


# ── 17. Métriques llama : une copie dupliquée n'écrase pas l'autre ────────────

@pytest.mark.anyio
async def test_collect_llama_metrics_keeps_duplicate_copies_apart():
    a = FakeNodeBackend("a", preloaded={"m1": 10.0})
    b = FakeNodeBackend("b", preloaded={"m1": 10.0})

    async def metrics_a():
        return {"m1": {"requests_processing": 1.0}}

    async def metrics_b():
        return {"m1": {"requests_processing": 7.0}}

    a.metrics = metrics_a
    b.metrics = metrics_b
    mgr = make_manager([a, b], models=[FakeModelDef("m1", 10.0)])
    await mgr.start_health_monitor()
    try:
        placed = mgr._placement["m1"]
        result = await mgr.collect_llama_metrics()
    finally:
        await mgr.shutdown()
    other = "b" if placed == "a" else "a"
    assert result["m1"]["node"] == placed
    assert result[f"m1@{other}"]["node"] == other
    assert result[f"m1@{other}"]["model"] == "m1"
    assert sorted(m["requests_processing"] for m in result.values()) == [1.0, 7.0]


# ── 18. Revue : borne des 5xx, grâce nœud occupé, unload partiel, alias ──────

class TestSecondReviewFollowUps:
    @pytest.mark.anyio
    async def test_persistent_poll_500_fails_after_streak_cap(self):
        from cluster.cluster_manager import (
            _POLL_TRANSIENT_STREAK_MAX,
            ClusterLoadUncertainError,
        )

        backend = FlakyPollBackend("a", ready_after=1, flaky=[500] * 50)
        mgr = make_manager([backend], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(ClusterLoadUncertainError):
                await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 10.0)
            consumed = 50 - len(backend.flaky)
            assert consumed == _POLL_TRANSIENT_STREAK_MAX + 1
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_briefly_busy_node_is_awaited_not_replanned(self, monkeypatch):
        # b serait le meilleur ajustement ; son lock se libère pendant la grâce.
        monkeypatch.setattr(cm_module, "_BUSY_NODE_GRACE_SECONDS", 2.0)
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=30.0)
        mgr = make_manager([a, b], models=[FakeModelDef("x", 20.0)])
        await mgr.start_health_monitor()
        try:
            lock = mgr._nodes["b"].operation_lock
            await lock.acquire()
            asyncio.get_running_loop().call_later(0.05, lock.release)
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("x"), 3.0)
            assert handle.telemetry_node == "b"
            assert a.load_calls == []
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unload_refusal_on_one_target_does_not_skip_the_others(self):
        from cluster.node_client import NodeProtocolError

        a = FakeNodeBackend("a", total_vram=48.0, preloaded={"m1": 10.0})
        b = FakeNodeBackend("b", total_vram=48.0, preloaded={"m1": 10.0})
        mgr = make_manager([a, b], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            a.unload_exc = NodeProtocolError("chargement", status_code=409)
            with pytest.raises(RuntimeError, match="en cours de chargement"):
                await mgr.unload_model("m1")
            # Le refus de a n'a pas empêché le traitement de b.
            assert b.unload_calls == ["m1"]
            assert "m1" not in mgr._nodes["b"].loaded
            assert "m1" in mgr._nodes["a"].loaded
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_reconcile_pending_survives_a_reconcile_that_did_not_apply(self):
        a = FakeNodeBackend("a")
        mgr = make_manager([a], failures_threshold=1)
        await mgr.start_health_monitor()
        try:
            a.fail_health = True
            await mgr._check_node(mgr._nodes["a"])
            a.fail_health = False

            async def broken_status():
                raise ValueError("status illisible")

            real_status, a.status = a.status, broken_status
            await mgr._check_node(mgr._nodes["a"])
            assert mgr._nodes["a"].reconcile_pending is True

            a.status = real_status
            await mgr._check_node(mgr._nodes["a"])
            assert mgr._nodes["a"].reconcile_pending is False
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_reconcile_keeps_pending_published_under_primary_operation_id(self):
        model = FakeModelDef("m1", 20.0)
        a = FakeNodeBackend("a", total_vram=48.0)
        a.load_started = asyncio.Event()
        a.release_load = asyncio.Event()
        mgr = make_manager([a], models=[model])
        await mgr.start_health_monitor()
        try:
            digest = deployment_digest(model.to_dict())
            async with mgr._lock:
                _, generation = mgr._identity_for_model_locked("m1", digest)
            # Opération primaire P déjà en vol côté agent (même génération).
            await a.start_load_model(
                model.to_dict(),
                deployment_digest=digest,
                generation_id=generation,
                operation_id="primary",
                deadline_seconds=60.0,
            )
            task = asyncio.create_task(mgr.ensure_model_loaded("m1"))
            state = mgr._nodes["a"]
            await _until(lambda: "m1" in state.pending_loads)
            await _until(lambda: state.pending_loads["m1"].acknowledged)
            held = state.pending_loads["m1"]
            assert held.operation_id != "primary"  # alias renvoyé sous un autre id
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            await mgr._reconcile_node_status(state)  # status() publie « primary »
            assert state.pending_loads["m1"] is held

            a.release_load.set()
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 2.0)
            assert handle.telemetry_node == "a"
            assert "m1" not in state.pending_loads
            assert list(a._loaded) == ["m1"]
        finally:
            a.release_load.set()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_agent_supplied_model_key_cannot_override_metrics_label(self):
        a = FakeNodeBackend("a", preloaded={"m1": 10.0})

        async def metrics_a():
            return {"m1": {"requests_processing": 1.0, "model": "evil"}}

        a.metrics = metrics_a
        mgr = make_manager([a], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            result = await mgr.collect_llama_metrics()
        finally:
            await mgr.shutdown()
        assert result["m1"]["model"] == "m1"
