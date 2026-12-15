"""
Régressions de durcissement de l'agent (audit cluster 2026-12).

- A : un port libéré est réutilisé EN DERNIER (FIFO), pour qu'une route
  périmée de l'orchestrateur n'atteigne pas le llama-server du modèle suivant.
- B : secret et taille du corps sont contrôlés AVANT toute lecture du corps.
- C : un second load ou un unload ne bloque pas pendant un démarrage en cours.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from cluster.node_protocol import deployment_digest
from test_main import FakeServerManager, load_and_wait, make_model_dict

SECRET = "s3cret-fort-de-test-assez-long-123"
AUTH = {"Authorization": f"Bearer {SECRET}"}


@pytest.fixture
def state(monkeypatch) -> "main._AgentState":
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)
    FakeServerManager.LOAD_GATES.clear()
    FakeServerManager.UNLOAD_GATES.clear()
    return main._AgentState()


# ── A : ordre de réutilisation des ports ─────────────────────────────────────


class TestPortReuseOrder:
    def test_freed_port_is_not_handed_to_next_model(self, state):
        async def scenario():
            m1 = await load_and_wait(state, make_model_dict("m1"), operation_id="o1")
            # Crash simulé : le manager notifie sa sortie, le port est libéré.
            mgr = state._managers["m1"]
            mgr._on_unload("m1")
            m2 = await load_and_wait(state, make_model_dict("m2"), operation_id="o2")
            return m1, m2

        m1, m2 = asyncio.run(scenario())
        assert m1.port is not None and m2.port is not None
        assert m2.port != m1.port

    def test_initial_pool_is_deterministic_and_ascending(self, state):
        pool = list(state._port_pool)
        assert pool == sorted(pool)
        assert pool[0] == main.settings.base_llama_port

    def test_single_port_pool_still_reuses_the_port(self, state):
        state._port_pool = [main.settings.base_llama_port]

        async def scenario():
            m1 = await load_and_wait(state, make_model_dict("m1"), operation_id="o1")
            await state.unload("m1")
            m2 = await load_and_wait(state, make_model_dict("m2"), operation_id="o2")
            return m1, m2

        m1, m2 = asyncio.run(scenario())
        assert m2.port == m1.port


# ── B : auth et borne de taille avant lecture du corps ───────────────────────


class TestAuthAndBodyLimit:
    @pytest.fixture(autouse=True)
    def _secret(self, monkeypatch):
        monkeypatch.setattr(main.settings, "agent_secret", SECRET)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main, "_validate_model_files", lambda model: None)

    def test_unauthenticated_invalid_body_is_401_not_422(self):
        with TestClient(main.app) as client:
            resp = client.post(
                "/agent/models/load", content=b'{"model": ',
                headers={"Content-Type": "application/json"},
            )
            # Contrôle positif : authentifié, le même corps atteint bien la
            # validation (422) — la 401 ci-dessus n'est donc pas triviale.
            control = client.post(
                "/agent/models/load", content=b'{"model": ',
                headers={**AUTH, "Content-Type": "application/json"},
            )
        assert resp.status_code == 401
        assert "model" not in resp.text
        assert control.status_code == 422

    def test_wrong_bearer_oversized_is_401(self):
        with TestClient(main.app) as client:
            resp = client.post(
                "/agent/models/load",
                content=b"x" * (main.MAX_REQUEST_BODY_BYTES + 1),
                headers={"Authorization": "Bearer mauvais"},
            )
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Agent secret invalide."}

    def test_unauthenticated_body_is_never_read(self):
        reads = 0
        app_called = False

        async def inner(scope, receive, send):
            nonlocal app_called
            app_called = True
            while True:
                msg = await receive()
                if not msg.get("more_body"):
                    break
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        async def receive():
            nonlocal reads
            reads += 1
            return {"type": "http.request", "body": b"x" * 1024, "more_body": True}

        async def run(headers):
            sent = []

            async def send(message):
                sent.append(message)

            scope = {"type": "http", "method": "POST", "path": "/x", "headers": headers}
            await main.AuthAndBodyLimitMiddleware(inner)(scope, receive, send)
            return sent

        denied = asyncio.run(run([(b"content-length", b"20000000")]))
        assert denied[0]["status"] == 401
        assert reads == 0 and not app_called

        # Contrôle positif : authentifié, l'application lit bien le flux
        # (borné à 1 MiB → 413 en cours de lecture).
        allowed = asyncio.run(run([(b"authorization", f"Bearer {SECRET}".encode())]))
        assert app_called and reads > 0
        assert allowed[0]["status"] == 413

    def test_authenticated_oversized_content_length_is_413(self):
        with TestClient(main.app) as client:
            resp = client.post(
                "/agent/models/load",
                content=b"x" * (main.MAX_REQUEST_BODY_BYTES + 1),
                headers={**AUTH, "Content-Type": "application/json"},
            )
        assert resp.status_code == 413

    def test_authenticated_chunked_oversized_is_413(self):
        def chunks():
            for _ in range(main.MAX_REQUEST_BODY_BYTES // 1024 + 2):
                yield b"x" * 1024

        with TestClient(main.app) as client:
            resp = client.post(
                "/agent/models/load", content=chunks(),
                headers={**AUTH, "Content-Type": "application/json"},
            )
        assert resp.status_code == 413

    def test_authenticated_normal_calls_still_work(self):
        with TestClient(main.app) as client:
            health = client.get("/agent/health", headers=AUTH)
            load = client.post(
                "/agent/models/load",
                json={
                    "model": make_model_dict("tiny"),
                    "deployment_digest": deployment_digest(make_model_dict("tiny")),
                    "generation_id": "gen-1",
                    "operation_id": "op-1",
                    "deadline_seconds": 5.0,
                },
                headers=AUTH,
            )
        assert health.status_code == 200
        assert load.status_code == 202, load.text


# ── C : pas de blocage pendant un démarrage ──────────────────────────────────


class TestInFlightLoad:
    def test_second_operation_and_unload_answer_promptly(self, state):
        model = make_model_dict("slow")

        async def scenario():
            gate = asyncio.Event()
            FakeServerManager.LOAD_GATES["slow"] = gate
            first = await state.start_load(model, operation_id="op-1")
            # Laisser _run_load atteindre ensure_loaded sous model_lock.
            for _ in range(50):
                await asyncio.sleep(0.01)
                if FakeServerManager.ENSURE_CALLS.get("slow"):
                    break
            second = await asyncio.wait_for(
                state.start_load(model, operation_id="op-2"), timeout=0.5
            )
            with pytest.raises(HTTPException) as exc:
                await asyncio.wait_for(
                    state.unload("slow", reject_if_loading=True), timeout=0.5
                )
            with pytest.raises(HTTPException) as conflict:
                await asyncio.wait_for(
                    state.start_load(
                        model, operation_id="op-3", generation_id="autre-gen"
                    ),
                    timeout=0.5,
                )
            # Le polling de l'alias répond sous l'identifiant demandé (et non 404).
            polled = await state.operation_status("op-2")
            gate.set()
            await asyncio.shield(state._operations["op-1"].task)
            done = await state.operation_status("op-2")
            # Contrôle positif : une fois le chargement terminé, l'unload passe.
            unloaded = await state.unload("slow", reject_if_loading=True)
            return first, second, exc.value, conflict.value, polled, done, unloaded

        first, second, unload_exc, conflict_exc, polled, done, unloaded = asyncio.run(
            scenario()
        )
        assert unloaded.unloaded is True
        assert second.operation_id == "op-2"
        assert polled.operation_id == "op-2" and polled.state in {"accepted", "loading"}
        assert done.operation_id == "op-2" and done.state == "ready"
        assert FakeServerManager.ENSURE_CALLS["slow"] == 1  # single-flight
        assert second.generation_id == first.generation_id
        assert second.state in {"accepted", "loading"}
        assert unload_exc.status_code == 409
        assert conflict_exc.status_code == 409
        assert "slow" not in state._managers


class TestUnloadRecheckAndAliasCap:
    def test_unload_rechecks_active_load_after_taking_model_lock(self, state):
        async def scenario():
            lock = state._model_locks.setdefault("m", asyncio.Lock())
            await lock.acquire()
            task = asyncio.create_task(state.unload("m", reject_if_loading=True))
            await asyncio.sleep(0.02)  # a passé le 1er contrôle, attend le verrou
            async with state._lock:
                state._active_operations["m"] = "op-x"  # load enregistré entre-temps
            lock.release()
            with pytest.raises(HTTPException) as exc:
                await asyncio.wait_for(task, timeout=0.5)
            return exc.value

        assert asyncio.run(scenario()).status_code == 409

    def test_alias_count_is_capped_per_operation(self, state):
        model = make_model_dict("slow")

        async def scenario():
            FakeServerManager.LOAD_GATES["slow"] = asyncio.Event()
            await state.start_load(model, operation_id="op-1")
            for _ in range(50):
                await asyncio.sleep(0.01)
                if FakeServerManager.ENSURE_CALLS.get("slow"):
                    break
            for i in range(main._MAX_ALIASES_PER_OPERATION):
                await state.start_load(model, operation_id=f"alias-{i}")
            # Un alias déjà connu reste servi (idempotence).
            again = await state.start_load(model, operation_id="alias-0")
            with pytest.raises(HTTPException) as exc:
                await state.start_load(model, operation_id="one-too-many")
            FakeServerManager.LOAD_GATES["slow"].set()
            await asyncio.shield(state._operations["op-1"].task)
            return again, exc.value, len(state._operation_aliases)

        again, exc, count = asyncio.run(scenario())
        assert again.operation_id == "alias-0"
        assert exc.status_code == 409
        assert count == main._MAX_ALIASES_PER_OPERATION


class TestMiddlewareEdges:
    @pytest.fixture(autouse=True)
    def _secret(self, monkeypatch):
        monkeypatch.setattr(main.settings, "agent_secret", SECRET)

    @staticmethod
    def _run(headers):
        sent = []

        async def inner(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "GET", "path": "/x", "headers": headers}
        asyncio.run(main.AuthAndBodyLimitMiddleware(inner)(scope, receive, send))
        return sent[0]["status"]

    def test_valid_single_header_passes_control(self):
        assert self._run([(b"authorization", f"Bearer {SECRET}".encode())]) == 200

    def test_duplicate_authorization_headers_are_refused(self):
        good = (b"authorization", f"Bearer {SECRET}".encode())
        bad = (b"authorization", b"Bearer mauvais")
        assert self._run([bad, good]) == 401
        assert self._run([good, bad]) == 401

    def test_non_ascii_authorization_is_401_not_500(self):
        assert self._run([(b"authorization", b"Bearer s\xe9cret\xff")]) == 401

    def test_malformed_content_length_is_4xx(self):
        auth = (b"authorization", f"Bearer {SECRET}".encode())
        for value in (b"abc", b"\xff", b""):
            assert self._run([auth, (b"content-length", value)]) == 400


# ── D : un llama-server mort n'est plus annoncé READY ────────────────────────


class _Proc:
    def __init__(self) -> None:
        self.pid = 4242
        self.returncode: int | None = None


class CrashableManager(FakeServerManager):
    """Comme ServerManager : `process_exited` + `reap_if_crashed` (port rendu)."""

    async def ensure_loaded(self) -> None:
        await super().ensure_loaded()
        self._process = _Proc()

    @property
    def process_exited(self) -> bool:
        return (
            self.state == main.ModelState.READY
            and self._process is not None
            and self._process.returncode is not None
        )

    async def reap_if_crashed(self) -> bool:
        if not self.process_exited:
            return False
        self.state = main.ModelState.UNLOADED
        self._process = None
        if self._on_unload:
            self._on_unload(self.model.id)
        return True


@pytest.fixture
def crash_state(monkeypatch) -> "main._AgentState":
    monkeypatch.setattr(main, "ServerManager", CrashableManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)
    FakeServerManager.LOAD_GATES.clear()
    FakeServerManager.ENSURE_CALLS.clear()
    return main._AgentState()


def _kill(state, model_id: str) -> None:
    state._managers[model_id]._process.returncode = -9


class TestCrashedProcessNotReady:
    def test_live_process_is_unchanged(self, crash_state):
        async def scenario():
            await load_and_wait(crash_state, make_model_dict("m1"), operation_id="o1")
            again = await crash_state.start_load(make_model_dict("m1"), operation_id="o2")
            await crash_state.reap_crashed()
            return again, crash_state.health(), crash_state.node_status()

        again, health, status = asyncio.run(scenario())
        assert again.already_loaded is True and again.state == "ready"
        assert health.loaded_model_ids == ["m1"]
        assert [m.id for m in status.models] == ["m1"]

    def test_health_and_status_drop_dead_model(self, crash_state):
        async def scenario():
            await load_and_wait(crash_state, make_model_dict("m1"), operation_id="o1")
            free_before = len(crash_state._port_pool)
            _kill(crash_state, "m1")
            await crash_state.reap_crashed()
            return free_before, crash_state.health(), crash_state.node_status()

        free_before, health, status = asyncio.run(scenario())
        assert health.loaded_model_ids == []
        assert health.used_vram_gb == 0
        assert health.free_ports == free_before + 1
        assert status.models == []

    def test_health_is_correct_even_before_reaping(self, crash_state):
        async def scenario():
            await load_and_wait(crash_state, make_model_dict("m1"), operation_id="o1")
            _kill(crash_state, "m1")
            return crash_state.health()

        health = asyncio.run(scenario())
        assert "m1" not in health.loaded_model_ids
        assert health.used_vram_gb == 0

    def test_start_load_after_crash_starts_a_real_load(self, crash_state):
        async def scenario():
            first = await load_and_wait(
                crash_state, make_model_dict("m1"), operation_id="o1"
            )
            _kill(crash_state, "m1")
            again = await load_and_wait(
                crash_state, make_model_dict("m1"), operation_id="o2"
            )
            return first, again

        first, again = asyncio.run(scenario())
        assert again.already_loaded is False
        assert FakeServerManager.ENSURE_CALLS["m1"] == 2
        assert again.port != first.port  # FIFO : le port mort n'est pas rendu d'abord

    def test_ready_snapshot_of_dead_generation_is_downgraded(self, crash_state):
        async def scenario():
            await load_and_wait(crash_state, make_model_dict("m1"), operation_id="o1")
            _kill(crash_state, "m1")
            return await crash_state.operation_status("o1")

        late = asyncio.run(scenario())
        assert late.state == "failed"
        assert late.port is None and late.llama_url is None

    def test_dead_manager_reaching_load_serialized_is_replaced(self, crash_state):
        """Crash constaté dans le chemin de chargement, hors health/start_load."""
        async def scenario():
            first = await load_and_wait(
                crash_state, make_model_dict("m1"), operation_id="o1"
            )
            _kill(crash_state, "m1")
            dead = crash_state._managers["m1"]
            again = await crash_state._load_serialized(
                crash_state._parse_model(make_model_dict("m1"))
            )
            return first, dead, again

        first, dead, again = asyncio.run(scenario())
        assert again.already_loaded is False
        assert again.port != first.port
        assert crash_state._managers["m1"] is not dead
        assert FakeServerManager.ENSURE_CALLS["m1"] == 2
