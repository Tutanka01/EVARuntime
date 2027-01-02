"""
Tests du cycle de vie des opérations et du déchargement des modèles de l'agent.

Regroupe test_operations_lifecycle (opérations READY périmées, statuts d'échec,
unload-all concurrent, client de métriques partagé) et test_unload_cancel_loading
(CLU-009 : annulation d'un chargement en cours, course avec la validation, arrêt
réel d'un processus llama-server).

Scénarios asynchrones exécutés via `asyncio.run(...)` dans des fonctions de
test synchrones normales.
"""
from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from helpers import (
    FakeServerManager,
    _reset_fake_manager_failures,  # noqa: F401 — fixture autouse
    load_and_wait,
    make_model_dict,
)
from server_manager import ModelState, ServerManager

SECRET = "s3cret-fort-de-test-assez-long-123"
AUTH = {"Authorization": f"Bearer {SECRET}"}


@pytest.fixture
def state(monkeypatch) -> "main._AgentState":
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)
    return main._AgentState()


async def _until(predicate, *, timeout: float = 2.0) -> None:
    """Laisse tourner la boucle jusqu'à ce que `predicate()` soit vrai."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition jamais atteinte")
        await asyncio.sleep(0.005)


def _accounting(state: "main._AgentState") -> tuple:
    return (
        len(state._port_pool),
        state._used_vram(),
        sorted(state._managers),
        dict(state._active_operations),
        state.health().loaded_model_ids,
    )


def _idle_accounting() -> tuple:
    return (main.settings.max_loaded_models, 0.0, [], {}, [])


class TestStaleReadyOperation:
    def test_operation_status_after_unload_is_not_ready_on_reused_port(self, state):
        # Un seul port : force la réutilisation (le pool est FIFO, cf.
        # test_agent_api.py::TestPortReuseOrder).
        state._port_pool = state._port_pool[:1]

        async def scenario():
            first = await load_and_wait(
                state, make_model_dict("model-a"), operation_id="op-a"
            )
            # Contrôle positif : tant que le manager sert, l'opération est READY.
            still = await state.operation_status("op-a")
            await state.unload("model-a")
            second = await load_and_wait(
                state, make_model_dict("model-b"), operation_id="op-b"
            )
            late = await state.operation_status("op-a")
            return first, still, second, late

        first, still, second, late = asyncio.run(scenario())
        assert still.state == "ready"
        assert second.port == first.port  # port réutilisé par un autre modèle
        assert late.state == "failed"
        assert late.port is None and late.llama_url is None
        assert late.error_code == "unloaded"

    def test_replayed_post_after_unload_does_not_answer_ready(self, state):
        model = make_model_dict("model-a")

        async def scenario():
            await load_and_wait(state, model, operation_id="op-a")
            await state.unload("model-a")
            return await state.start_load(model, operation_id="op-a")

        replay = asyncio.run(scenario())
        assert replay.state == "failed"
        assert replay.llama_url is None

    def test_already_loaded_operation_tracks_the_serving_manager(self, state):
        model = make_model_dict("model-a")

        async def scenario():
            await load_and_wait(state, model, operation_id="op-1")
            again = await state.start_load(model, operation_id="op-2")
            ready = await state.operation_status("op-2")
            await state.unload("model-a")
            gone = await state.operation_status("op-2")
            return again, ready, gone

        again, ready, gone = asyncio.run(scenario())
        assert again.already_loaded is True
        assert ready.state == "ready"
        assert gone.state == "failed"


class TestFailedOperationStatus:
    def test_model_specific_failure_carries_error_status(self, state, monkeypatch):
        def missing(_model):
            raise HTTPException(status_code=422, detail="Fichier GGUF introuvable sur le nœud.")

        monkeypatch.setattr(main, "_validate_model_files", missing)

        async def scenario():
            accepted = await state.start_load(make_model_dict("broken"), operation_id="op")
            await state._operations["op"].task
            return accepted, await state.operation_status("op")

        accepted, failed = asyncio.run(scenario())
        assert accepted.state == "accepted"  # le POST est bien accepté (202)
        assert failed.state == "failed"
        assert failed.error_status == 422

    def test_llama_server_failure_is_500_and_capacity_is_503(self, state, monkeypatch):
        FakeServerManager.FAIL_LOAD.add("crashing")
        huge = make_model_dict("huge", vram_gb=main.settings.effective_vram_budget_gb() + 1)

        async def scenario():
            await state.start_load(make_model_dict("crashing"), operation_id="op-crash")
            await state._operations["op-crash"].task
            await state.start_load(huge, operation_id="op-huge")
            await state._operations["op-huge"].task
            return (
                await state.operation_status("op-crash"),
                await state.operation_status("op-huge"),
            )

        crashed, capacity = asyncio.run(scenario())
        assert (crashed.state, crashed.error_status) == ("failed", 500)
        assert (capacity.state, capacity.error_status) == ("failed", 503)


class TestUnloadAllConcurrent:
    def test_unload_all_stops_models_in_parallel(self, state):
        async def scenario():
            for model_id in ("m-a", "m-b"):
                await load_and_wait(state, make_model_dict(model_id))
                FakeServerManager.UNLOAD_GATES[model_id] = asyncio.Event()
            managers = [state._managers["m-a"], state._managers["m-b"]]
            task = asyncio.create_task(state.unload_all())
            for _ in range(100):
                if all(m.state == ModelState.UNLOADING for m in managers):
                    break
                await asyncio.sleep(0)
            # En série, le second resterait READY tant que le premier attend.
            both_stopping = all(m.state == ModelState.UNLOADING for m in managers)
            for gate in FakeServerManager.UNLOAD_GATES.values():
                gate.set()
            await task
            return both_stopping

        assert asyncio.run(scenario()) is True
        assert state._managers == {}
        assert len(state._port_pool) == main.settings.max_loaded_models


class _GatedMetricsClient:
    """Client httpx factice : chaque GET attend que tous soient en vol."""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.in_flight = 0
        self.all_in_flight = asyncio.Event()
        self.closed = False

    async def get(self, url, headers=None):
        self.in_flight += 1
        if self.in_flight == self.expected:
            self.all_in_flight.set()
        await asyncio.wait_for(self.all_in_flight.wait(), 1.0)

        class _Response:
            status_code = 200
            text = "llamacpp:requests_processing 2\n"

        return _Response()

    async def aclose(self) -> None:
        self.closed = True


class TestMetricsClient:
    def test_metrics_reuse_shared_client_and_scrape_concurrently(self, state):
        async def scenario():
            for model_id in ("m-a", "m-b"):
                await load_and_wait(state, make_model_dict(model_id))
                manager = state._managers[model_id]
                manager.llama_url = lambda path, mid=model_id: f"http://{mid}{path}"
                manager.auth_headers = lambda: {}
            client = _GatedMetricsClient(expected=2)
            state._metrics_client = client
            first = await state.agent_metrics()
            client.in_flight = 0
            client.all_in_flight = asyncio.Event()
            second = await state.agent_metrics()
            reused = state._metrics_client is client
            await state.shutdown()
            return first, second, reused, client.closed, state._metrics_client

        first, second, reused, closed, after = asyncio.run(scenario())
        assert first["m-a"]["requests_processing"] == 2.0
        assert set(second) == {"m-a", "m-b"}
        assert reused is True
        assert closed is True
        assert after is None

    def test_metrics_after_shutdown_do_not_recreate_client(self, state):
        async def scenario():
            await load_and_wait(state, make_model_dict("m-a"))
            manager = state._managers["m-a"]
            await state.shutdown()
            # Un appel tardif (requête arrivée pendant l'arrêt) sur un manager
            # encore référencé : aucun client ne doit être recréé.
            state._managers["m-a"] = manager
            manager.state = ModelState.READY
            manager.llama_url = lambda path: f"http://m-a{path}"
            manager.auth_headers = lambda: {}
            result = await state.agent_metrics()
            return result, state._metrics_client

        result, client = asyncio.run(scenario())
        assert result == {}
        assert client is None


class TestCancelLoading:
    def test_cancel_mid_load_stops_the_process_and_releases_port_and_vram(self, state):
        model = make_model_dict("slow", vram_gb=8.0)

        async def scenario():
            FakeServerManager.LOAD_GATES["slow"] = asyncio.Event()  # jamais posé
            accepted = await state.start_load(model, operation_id="op-load")
            await _until(lambda: FakeServerManager.ENSURE_CALLS.get("slow"))
            manager = state._managers["slow"]
            reserved = _accounting(state)
            response = await asyncio.wait_for(
                state.unload("slow", cancel_loading=True), timeout=2.0
            )
            operation = await state.operation_status("op-load")
            after = _accounting(state)
            # Un chargement ultérieur du même modèle doit aboutir normalement.
            FakeServerManager.LOAD_GATES.clear()
            reloaded = await load_and_wait(state, model, operation_id="op-reload")
            return accepted, manager, reserved, response, operation, after, reloaded

        accepted, manager, reserved, response, operation, after, reloaded = (
            asyncio.run(scenario())
        )
        # Contrôle positif : le chargement tenait réellement un port et sa VRAM.
        assert accepted.state in {"accepted", "loading"}
        assert reserved[0] == main.settings.max_loaded_models - 1
        assert reserved[1] == 8.0
        assert reserved[3] == {"slow": "op-load"}

        assert response.unloaded is True
        assert response.load_cancelled is True
        assert response.freed_vram_gb == 8.0
        assert "annulé" in response.message
        # L'opération reste observable dans son état terminal d'annulation.
        assert operation.state == "failed"
        assert operation.error_code == "cancelled"
        assert operation.error_status == 409
        assert operation.llama_url is None and operation.port is None
        # Le manager a été arrêté (chez le vrai ServerManager : llama-server tué).
        assert manager.state == ModelState.UNLOADED
        assert after == _idle_accounting()
        assert reloaded.state == "ready"
        assert reloaded.operation_id == "op-reload"

    def test_cancel_during_artifact_validation_before_any_process(self, state, monkeypatch):
        """Annulé avant toute réservation : rien à libérer, l'opération est close."""

        async def scenario():
            blocker = asyncio.Event()  # jamais posé : attestation interminable

            async def slow_validation(model) -> None:
                await blocker.wait()

            monkeypatch.setattr(state, "_validate_model_runtime", slow_validation)
            await state.start_load(make_model_dict("big"), operation_id="op-big")
            await _until(lambda: state._operations["op-big"].state == "loading")
            response = await state.unload("big", cancel_loading=True)
            return response, await state.operation_status("op-big"), _accounting(state)

        response, operation, after = asyncio.run(scenario())
        assert response.load_cancelled is True
        assert response.unloaded is True
        assert response.freed_vram_gb == 0.0
        assert operation.state == "failed" and operation.error_code == "cancelled"
        assert FakeServerManager.ENSURE_CALLS.get("big") is None  # jamais lancé
        assert after == _idle_accounting()

    def test_load_completing_just_before_the_cancel_is_unloaded_anyway(self, state):
        """
        Course : llama-server est déjà READY mais l'opération n'a pas encore été
        finalisée quand l'annulation arrive. Le modèle ne doit pas survivre à
        l'unload qui a été accepté.
        """
        model = make_model_dict("racy", vram_gb=4.0)

        async def scenario():
            FakeServerManager.LOAD_GATES["racy"] = asyncio.Event()
            await state.start_load(model, operation_id="op-racy")
            await _until(lambda: FakeServerManager.ENSURE_CALLS.get("racy"))
            manager = state._managers["racy"]
            model_lock = state._model_locks["racy"]
            # L'unload passe en premier dans la file du verrou d'état…
            await state._lock.acquire()
            try:
                unload = asyncio.ensure_future(
                    state.unload("racy", cancel_loading=True)
                )
                for _ in range(5):
                    await asyncio.sleep(0)
                # …puis le chargement aboutit et attend ce même verrou pour se
                # finaliser.
                FakeServerManager.LOAD_GATES["racy"].set()
                await _until(
                    lambda: manager.state == ModelState.READY
                    and not model_lock.locked()
                )
            finally:
                # Jamais de verrou orphelin : un échec doit échouer, pas geler.
                state._lock.release()
            response = await asyncio.wait_for(unload, timeout=2.0)
            return manager, response, await state.operation_status("op-racy"), _accounting(state)

        manager, response, operation, after = asyncio.run(scenario())
        assert response.unloaded is True
        assert response.load_cancelled is True
        assert response.freed_vram_gb == 4.0
        assert operation.state == "failed" and operation.error_code == "cancelled"
        assert manager.state == ModelState.UNLOADED
        assert after == _idle_accounting()

    def test_flag_is_harmless_once_the_load_has_finished(self, state):
        """Chargement déjà terminé : unload normal, rien n'est annoncé annulé."""

        async def scenario():
            await load_and_wait(state, make_model_dict("done"), operation_id="op-done")
            return await state.unload("done", cancel_loading=True)

        response = asyncio.run(scenario())
        assert response.unloaded is True
        assert response.load_cancelled is False
        assert "annulé" not in response.message

    def test_without_the_flag_an_inflight_load_still_answers_409(self, state):
        async def scenario():
            FakeServerManager.LOAD_GATES["slow"] = asyncio.Event()
            await state.start_load(make_model_dict("slow"), operation_id="op-slow")
            await _until(lambda: FakeServerManager.ENSURE_CALLS.get("slow"))
            with pytest.raises(HTTPException) as refused:
                await state.unload("slow", reject_if_loading=True)
            still_loading = dict(state._active_operations)
            FakeServerManager.LOAD_GATES["slow"].set()
            await asyncio.shield(state._operations["op-slow"].task)
            return refused.value, still_loading, await state.operation_status("op-slow")

        refused, still_loading, operation = asyncio.run(scenario())
        assert refused.status_code == 409
        assert still_loading == {"slow": "op-slow"}
        assert operation.state == "ready"  # rien n'a été annulé


class TestUnloadRoute:
    @pytest.fixture
    def recorded(self, monkeypatch):
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "agent_secret", SECRET)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        calls: list[dict] = []

        async def fake_unload(self, model_id, **kwargs):
            calls.append({"model_id": model_id, **kwargs})
            return main.UnloadResponse(model_id=model_id, unloaded=True)

        monkeypatch.setattr(main._AgentState, "unload", fake_unload)
        return calls

    def test_route_keeps_the_409_contract_without_the_flag(self, recorded):
        with TestClient(main.app) as client:
            response = client.post("/agent/models/m/unload", headers=AUTH)
        assert response.status_code == 200
        assert recorded == [
            {"model_id": "m", "reject_if_loading": True, "cancel_loading": False}
        ]

    def test_route_forwards_cancel_loading(self, recorded):
        with TestClient(main.app) as client:
            response = client.post(
                "/agent/models/m/unload?cancel_loading=true", headers=AUTH
            )
        assert response.status_code == 200
        assert recorded == [
            {"model_id": "m", "reject_if_loading": True, "cancel_loading": True}
        ]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.skipif(os.name != "posix", reason="groupe de processus POSIX requis")
def test_cancel_kills_a_real_llama_server_process(monkeypatch, tmp_path: Path):
    """
    Même scénario avec le VRAI ServerManager : un faux binaire qui ne devient
    jamais prêt tient le rôle d'un llama-server en plein chargement. Prouve que
    l'annulation tue réellement le processus, pas seulement un double de test.
    """
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\nexec sleep 300\n", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setattr(main.settings, "llama_server_bin", binary)
    monkeypatch.setattr(main.settings, "log_dir", tmp_path)
    monkeypatch.setattr(main.settings, "llama_server_health_host", "127.0.0.1")
    monkeypatch.setattr(main, "ServerManager", ServerManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)

    async def scenario():
        state = main._AgentState()
        port = _free_port()
        state._port_pool = [port]
        await state.start_load(make_model_dict("real"), operation_id="op-real")
        await _until(
            lambda: "real" in state._managers
            and state._managers["real"]._process is not None,
            timeout=5.0,
        )
        process = state._managers["real"]._process
        response = await asyncio.wait_for(
            state.unload("real", cancel_loading=True), timeout=30.0
        )
        operation = await state.operation_status("op-real")
        return process, response, operation, state._port_pool, dict(state._managers)

    process, response, operation, pool, managers = asyncio.run(scenario())
    assert response.load_cancelled is True
    assert operation.error_code == "cancelled"
    assert process.returncode is not None  # processus réellement terminé
    with pytest.raises(ProcessLookupError):
        os.kill(process.pid, 0)
    assert len(pool) == 1 and managers == {}


# ── Revue : nettoyage jamais interrompu, annulation jamais perdue ────────────

def test_cancel_during_deadline_cleanup_still_kills_a_term_ignoring_process(
    monkeypatch, tmp_path: Path
):
    """
    L'échéance d'opération déclenche le nettoyage (SIGTERM, puis SIGKILL après
    10 s). Un unload `cancel_loading` qui arrive pendant ces 10 s annulait la
    tâche : SIGKILL n'était jamais envoyé, l'unload rendait port et VRAM et un
    llama-server qui ignore SIGTERM restait vivant, hors de toute comptabilité.
    Désormais le nettoyage va jusqu'au bout, l'unload l'attend.
    """
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\ntrap '' TERM\nexec sleep 300\n", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setattr(main.settings, "llama_server_bin", binary)
    monkeypatch.setattr(main.settings, "log_dir", tmp_path)
    monkeypatch.setattr(main.settings, "llama_server_health_host", "127.0.0.1")
    monkeypatch.setattr(main, "ServerManager", ServerManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)
    pids: list[int] = []

    async def scenario():
        state = main._AgentState()
        state._port_pool = [_free_port()]
        await state.start_load(
            make_model_dict("real"), operation_id="op-real", deadline_seconds=1.0
        )
        await _until(
            lambda: "real" in state._managers
            and state._managers["real"]._process is not None,
            timeout=5.0,
        )
        manager = state._managers["real"]
        process = manager._process
        pids.append(process.pid)
        # Contrôle positif : le nettoyage de l'échéance est bien en cours.
        await _until(lambda: manager.state == ModelState.UNLOADING, timeout=5.0)
        await asyncio.sleep(0.3)
        response = await asyncio.wait_for(
            state.unload("real", cancel_loading=True), timeout=30.0
        )
        operation = await state.operation_status("op-real")
        return process, response, operation, list(state._port_pool), dict(state._managers)

    try:
        process, response, operation, pool, managers = asyncio.run(scenario())
        assert process.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(process.pid, 0)
        assert response.unloaded is True
        assert operation.state == "deadline_exceeded"
        assert len(pool) == 1 and managers == {}
    finally:
        for pid in pids:
            try:
                os.killpg(pid, 9)
            except (ProcessLookupError, PermissionError):
                pass


class _StuckUnloadingManager(FakeServerManager):
    """Comme le vrai ServerManager : unload() rend la main si déjà UNLOADING."""

    async def unload(self, reason: str = "manuel") -> None:
        if self.state in (ModelState.UNLOADED, ModelState.UNLOADING):
            return
        await super().unload(reason)


def test_a_manager_still_unloading_is_never_released(monkeypatch):
    """
    Défense en profondeur : tant qu'un arrêt est en cours ailleurs (processus
    peut-être encore vivant), ni port ni VRAM ne sont rendus et l'unload ne se
    dit pas réussi.
    """
    monkeypatch.setattr(main, "ServerManager", _StuckUnloadingManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)

    async def scenario():
        state = main._AgentState()
        await load_and_wait(state, make_model_dict("m", vram_gb=4.0), operation_id="op")
        manager = state._managers["m"]
        manager.state = ModelState.UNLOADING  # arrêt lancé par un autre chemin
        pool_before = len(state._port_pool)
        with pytest.raises(HTTPException) as exc:
            await state.unload("m")
        state._release_manager("m", manager)
        return state, manager, pool_before, exc.value

    state, manager, pool_before, error = asyncio.run(scenario())
    assert error.status_code == 409
    assert state._managers.get("m") is manager
    assert len(state._port_pool) == pool_before
    # Contrôle positif : une fois l'arrêt terminé, la libération a lieu.
    manager.state = ModelState.UNLOADED
    state._release_manager("m", manager)
    assert "m" not in state._managers
    assert len(state._port_pool) == pool_before + 1


def test_a_swallowed_cancellation_is_honoured_after_validation(state, monkeypatch):
    """
    Python 3.11 : `wait_for` peut rendre le résultat de la validation au lieu de
    lever l'annulation quand les deux coïncident. L'annulation était perdue, et
    le verrou `cancel_requested` empêchait d'en redemander une : chaque unload
    répondait 409 jusqu'à la fin du chargement (des minutes). Simulé ici par une
    validation qui avale l'annulation : déterministe à partir de 3.12, où
    `wait_for` exécute la coroutine dans la tâche appelante. Sur 3.11, c'est le
    test suivant, non simulé, qui reproduit le défaut.
    """
    monkeypatch.setattr(main, "_LOAD_CANCEL_SETTLE_SECONDS", 0.5)

    async def scenario():
        gate = asyncio.Event()

        async def swallowing_validation(model) -> None:
            try:
                await gate.wait()
            except asyncio.CancelledError:
                return  # annulation avalée, comme wait_for sur 3.11

        monkeypatch.setattr(state, "_validate_model_runtime", swallowing_validation)
        FakeServerManager.LOAD_GATES["m"] = asyncio.Event()  # chargement long
        await state.start_load(make_model_dict("m"), operation_id="op")
        await asyncio.sleep(0)
        response = await asyncio.wait_for(
            state.unload("m", cancel_loading=True), timeout=5.0
        )
        operation = await state.operation_status("op")
        return response, operation, dict(state._active_operations)

    response, operation, active = asyncio.run(scenario())
    assert response.load_cancelled is True
    assert operation.error_code == "cancelled"
    assert active == {}
    # Aucun llama-server n'a été lancé pour un chargement annulé.
    assert FakeServerManager.ENSURE_CALLS.get("m") is None


@pytest.mark.parametrize("spins", [0, 1, 2, 3, 4])
def test_cancel_racing_validation_completion(state, monkeypatch, spins):
    """Forme non simulée du cas précédent : échouait sur Python 3.11.15 (spins 0 et 1)."""
    monkeypatch.setattr(main, "_LOAD_CANCEL_SETTLE_SECONDS", 0.5)

    async def scenario():
        gate = asyncio.Event()

        async def validation(model) -> None:
            await gate.wait()

        monkeypatch.setattr(state, "_validate_model_runtime", validation)
        FakeServerManager.LOAD_GATES["m"] = asyncio.Event()
        await state.start_load(make_model_dict("m"), operation_id="op")
        for _ in range(3):
            await asyncio.sleep(0)
        gate.set()
        for _ in range(spins):
            await asyncio.sleep(0)
        return await asyncio.wait_for(
            state.unload("m", cancel_loading=True), timeout=5.0
        )

    response = asyncio.run(scenario())
    assert response.unloaded is True
