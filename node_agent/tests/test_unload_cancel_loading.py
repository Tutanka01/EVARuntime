"""
CLU-009 (côté agent) — un unload peut annuler un chargement en cours.

Avant : `POST /agent/models/{id}/unload` répondait 409 tant qu'un chargement
du modèle était actif, et l'opérateur devait réessayer après plusieurs minutes
pour désactiver ou modifier ce modèle. Avec `cancel_loading=true`, l'agent
annule l'opération (le chemin d'annulation existant arrête llama-server et rend
port et VRAM), attend qu'elle soit retombée, puis termine l'unload. Sans le
drapeau, le 409 historique est conservé pour les appelants qui l'ignorent.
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
from server_manager import ModelState, ServerManager
from test_main import FakeServerManager, load_and_wait, make_model_dict
# Fixture autouse : remet à zéro l'état de classe du double entre les tests.
from test_main import _reset_fake_manager_failures  # noqa: F401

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
