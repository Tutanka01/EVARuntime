from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main
import model_manager as model_manager_module
import proxy
import telemetry
from auth import get_current_user
from config import settings
from model_manager import (
    CapacityQueueFull,
    CapacityQueueTimeout,
    LocalModelManager,
)
from server_manager import LOAD_CAPACITY_MARKERS, ModelState, ServerManager


class FakeModelDef:
    def __init__(
        self,
        mid: str,
        vram: float,
        enabled: bool = True,
        fail_load_once: bool = False,
        fail_message: str | None = None,
    ):
        self.id = mid
        self.vram_gb = vram
        self.enabled = enabled
        self.fail_load_once = fail_load_once
        # Échec persistant (non consommé au premier appel) : simule un refus
        # permanent comme un refus d'intégrité SEC-ART-001.
        self.fail_message = fail_message
        self.load_attempts = 0
        self.description = ""
        self.path = Path(f"/models/{mid}.gguf")
        self.capabilities = ["text_generation"]
        self.llama_params = None
        self.load_timeout_seconds = None


class FakeRegistry:
    def __init__(self, models: list[FakeModelDef]):
        self._models = {m.id: m for m in models}

    def get(self, model_id: str):
        return self._models.get(model_id)

    def list_all(self):
        return list(self._models.values())

    def list_enabled(self):
        return [m for m in self._models.values() if m.enabled]

    def first_enabled_id(self):
        for model in self._models.values():
            if model.enabled:
                return model.id
        return None


class FakeServerManager:
    # Processus toujours vivant : le constat de crash à la requête
    # (LocalModelManager -> reap_if_crashed) ne se déclenche jamais ici.
    process_exited = False
    last_crash_returncode = None

    async def reap_if_crashed(self) -> bool:
        return False

    def __init__(
        self,
        model,
        port: int,
        on_unload=None,
        on_capacity_change=None,
        *,
        ready: bool = False,
        active_requests: int = 0,
        last_request_time: float | None = None,
    ):
        self._model = model
        self._port = port
        self._on_unload = on_unload
        self._on_capacity_change = on_capacity_change
        self._state = ModelState.READY if ready else ModelState.UNLOADED
        self._active_requests = active_requests
        self._last_request_time = last_request_time or time.monotonic()
        self.unload_calls = 0

    @property
    def state(self):
        return self._state

    @property
    def model(self):
        return self._model

    @property
    def is_pinned(self):
        return self._active_requests > 0

    @property
    def idle_seconds(self):
        return time.monotonic() - self._last_request_time

    @property
    def active_requests(self):
        return self._active_requests

    async def ensure_loaded(self):
        self._model.load_attempts += 1
        fail_message = getattr(self._model, "fail_message", None)
        if fail_message is not None:
            self._state = ModelState.UNLOADED
            raise RuntimeError(fail_message)
        if getattr(self._model, "fail_load_once", False):
            self._model.fail_load_once = False
            self._state = ModelState.UNLOADED
            raise RuntimeError("cudaMalloc failed: out of memory")
        self._state = ModelState.READY
        self._last_request_time = time.monotonic()
        if self._on_capacity_change:
            self._on_capacity_change()

    async def unload(self, reason: str = "test"):
        self.unload_calls += 1
        self._state = ModelState.UNLOADED
        if self._on_unload:
            self._on_unload(self._model.id)

    def unpin(self):
        was_pinned = self._active_requests > 0
        self._active_requests = max(0, self._active_requests - 1)
        if was_pinned and self._active_requests == 0 and self._on_capacity_change:
            self._on_capacity_change()

    def status(self):
        return {
            "id": self._model.id,
            "description": self._model.description,
            "enabled": self._model.enabled,
            "vram_gb": self._model.vram_gb,
            "capabilities": self._model.capabilities,
            "state": self._state.value,
            "path": str(self._model.path),
            "pid": None,
            "port": self._port,
            "uptime_seconds": None,
            "idle_seconds": self.idle_seconds,
            "llama_params": None,
        }


class FakeRequest:
    def __init__(self, body: bytes):
        self._body = body

    async def body(self):
        return self._body


async def wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached before timeout")


@pytest.fixture
def capacity_settings(monkeypatch):
    monkeypatch.setattr(settings, "total_vram_gb", 10.0)
    monkeypatch.setattr(settings, "vram_overhead_gb", 0.0)
    monkeypatch.setattr(settings, "vram_safety_margin", 0.0)
    monkeypatch.setattr(settings, "max_loaded_models", 1)
    monkeypatch.setattr(settings, "base_llama_port", 18081)
    monkeypatch.setattr(settings, "capacity_queue_enabled", True)
    monkeypatch.setattr(settings, "capacity_queue_timeout_seconds", 1)
    monkeypatch.setattr(settings, "capacity_queue_max_waiters", 10)
    monkeypatch.setattr(settings, "capacity_queue_retry_after_seconds", 10)


def make_manager(monkeypatch, models: list[FakeModelDef]) -> LocalModelManager:
    monkeypatch.setattr(model_manager_module, "ServerManager", FakeServerManager)
    return LocalModelManager(FakeRegistry(models))


def add_loaded(
    manager: LocalModelManager,
    model: FakeModelDef,
    *,
    active_requests: int = 0,
    last_request_time: float | None = None,
) -> FakeServerManager:
    port = manager._port_pool.pop(0)
    manager._allocated_ports[model.id] = port
    server = FakeServerManager(
        model,
        port,
        on_unload=lambda mid: manager._on_model_unloaded(mid, server),
        on_capacity_change=manager._notify_capacity_changed,
        ready=True,
        active_requests=active_requests,
        last_request_time=last_request_time,
    )
    manager._managers[model.id] = server
    return server


@pytest.mark.anyio
async def test_waits_for_pinned_model_then_evicts(capacity_settings, monkeypatch):
    old = FakeModelDef("old", 10.0)
    new = FakeModelDef("new", 10.0)
    manager = make_manager(monkeypatch, [old, new])
    old_server = add_loaded(manager, old, active_requests=1)

    task = asyncio.create_task(manager.ensure_model_loaded("new"))
    await wait_until(lambda: len(manager._capacity_waiters) == 1)

    old_server.unpin()
    new_server = await asyncio.wait_for(task, timeout=1.0)

    assert new_server.model.id == "new"
    assert "old" not in manager._managers
    assert manager.status()["capacity_queue"]["waiters"] == 0


@pytest.mark.anyio
async def test_waiter_cancelled_while_being_woken_never_evicts(capacity_settings, monkeypatch):
    # Python 3.11 : `asyncio.wait_for` avalait l'annulation reçue entre la fin
    # de `_capacity_cond.wait()` et la reprise du waiter ; la requête
    # abandonnée évinçait puis chargeait. Le réveil traverse plusieurs tours
    # de boucle (tâche de notification, réacquisition du lock) : on annule à
    # chacun d'eux.
    for turns in range(8):
        old = FakeModelDef("old", 10.0)
        new = FakeModelDef("new", 10.0)
        manager = make_manager(monkeypatch, [old, new])
        old_server = add_loaded(manager, old, active_requests=1)
        task = asyncio.create_task(manager.ensure_model_loaded("new"))
        await wait_until(lambda: len(manager._capacity_waiters) == 1)

        old_server.unpin()
        for _ in range(turns):
            await asyncio.sleep(0)
        if task.done():
            # Réveil complet avant l'annulation : requête servie, légitime.
            assert task.result().model.id == "new"
            continue
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert old_server.unload_calls == 0, turns
        assert new.load_attempts == 0, turns
        assert manager.status()["capacity_queue"]["waiters"] == 0


@pytest.mark.anyio
async def test_evicts_idle_model_without_queue(capacity_settings, monkeypatch):
    old = FakeModelDef("old", 10.0)
    new = FakeModelDef("new", 10.0)
    manager = make_manager(monkeypatch, [old, new])
    add_loaded(manager, old, active_requests=0, last_request_time=time.monotonic() - 100)

    new_server = await manager.ensure_model_loaded("new")

    assert new_server.model.id == "new"
    assert "old" not in manager._managers
    assert manager.status()["capacity_queue"]["waiters"] == 0


@pytest.mark.anyio
async def test_load_oom_retries_after_extra_eviction(capacity_settings, monkeypatch):
    monkeypatch.setattr(settings, "total_vram_gb", 20.0)
    monkeypatch.setattr(settings, "max_loaded_models", 2)
    old = FakeModelDef("old", 10.0)
    new = FakeModelDef("new", 5.0, fail_load_once=True)
    manager = make_manager(monkeypatch, [old, new])
    add_loaded(manager, old, active_requests=0, last_request_time=time.monotonic() - 100)

    new_server = await manager.ensure_model_loaded("new")

    assert new_server.model.id == "new"
    assert new_server.state == ModelState.READY
    assert "old" not in manager._managers
    assert manager.status()["capacity_queue"]["waiters"] == 0


@pytest.mark.anyio
async def test_queue_full_raises(capacity_settings, monkeypatch):
    monkeypatch.setattr(settings, "capacity_queue_max_waiters", 1)
    old = FakeModelDef("old", 10.0)
    new = FakeModelDef("new", 10.0)
    other = FakeModelDef("other", 10.0)
    manager = make_manager(monkeypatch, [old, new, other])
    old_server = add_loaded(manager, old, active_requests=1)

    first = asyncio.create_task(manager.ensure_model_loaded("new"))
    await wait_until(lambda: len(manager._capacity_waiters) == 1)

    with pytest.raises(CapacityQueueFull):
        await manager.ensure_model_loaded("other")

    old_server.unpin()
    await asyncio.wait_for(first, timeout=1.0)


@pytest.mark.anyio
async def test_queue_timeout_raises(capacity_settings, monkeypatch):
    telemetry.reset_all()
    monkeypatch.setattr(settings, "capacity_queue_timeout_seconds", 0.05)
    old = FakeModelDef("old", 10.0)
    new = FakeModelDef("new", 10.0)
    manager = make_manager(monkeypatch, [old, new])
    add_loaded(manager, old, active_requests=1)

    with pytest.raises(CapacityQueueTimeout):
        await manager.ensure_model_loaded("new")

    assert manager.status()["capacity_queue"]["waiters"] == 0
    series = telemetry.CAPACITY_QUEUE_SECONDS.snapshot().series
    assert len(series) == 1
    assert (series[0].model, series[0].outcome, series[0].count) == (
        "new",
        "timeout",
        1,
    )


@pytest.mark.anyio
async def test_model_too_large_never_enters_queue(capacity_settings, monkeypatch):
    huge = FakeModelDef("huge", 11.0)
    manager = make_manager(monkeypatch, [huge])

    with pytest.raises(RuntimeError, match="ne peut pas tenir seul"):
        await manager.ensure_model_loaded("huge")

    assert manager.status()["capacity_queue"]["waiters"] == 0


@pytest.mark.anyio
async def test_queue_can_be_disabled(capacity_settings, monkeypatch):
    monkeypatch.setattr(settings, "capacity_queue_enabled", False)
    old = FakeModelDef("old", 10.0)
    new = FakeModelDef("new", 10.0)
    manager = make_manager(monkeypatch, [old, new])
    add_loaded(manager, old, active_requests=1)

    with pytest.raises(RuntimeError, match="requêtes en cours"):
        await manager.ensure_model_loaded("new")

    assert manager.status()["capacity_queue"]["waiters"] == 0


@pytest.mark.anyio
async def test_proxy_capacity_errors_include_retry_after(capacity_settings):
    class TimeoutManager:
        registry = FakeRegistry([FakeModelDef("new", 10.0)])

        async def ensure_model_loaded(self, model_id: str):
            raise CapacityQueueTimeout("capacity timeout")

    response = await proxy.proxy_request(
        FakeRequest(b'{"model":"new","messages":[]}'),
        "/v1/chat/completions",
        {"user_id": 1, "key_id": 1},
        TimeoutManager(),
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "10"


@pytest.mark.anyio
async def test_proxy_queue_full_includes_retry_after(capacity_settings):
    class FullManager:
        registry = FakeRegistry([FakeModelDef("new", 10.0)])

        async def ensure_model_loaded(self, model_id: str):
            raise CapacityQueueFull("queue full")

    response = await proxy.proxy_request(
        FakeRequest(b'{"model":"new","messages":[]}'),
        "/v1/chat/completions",
        {"user_id": 1, "key_id": 1},
        FullManager(),
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "10"


# ── Refus d'intégrité (SEC-ART-001) : jamais classé erreur de capacité ────────

@pytest.mark.anyio
async def test_integrity_refusal_is_not_capacity_error(capacity_settings, monkeypatch, tmp_path):
    """
    SEC-ART-001 : le message de refus d'intégrité ne contient aucun marqueur
    de capacité, donc LocalModelManager ne déclenche PAS sa retry après
    éviction — il remonte le refus tel quel en une seule tentative, sans
    évict d'autres modèles, et libère le port.
    """
    # Le message produit par le VRAI ServerManager._verify_artifact_integrity
    # sur un GGUF dont l'empreinte déclarée ne correspond pas au fichier.
    gguf = tmp_path / "falsifie.gguf"
    gguf.write_bytes(b"contenu legitime")
    probe = ServerManager(
        SimpleNamespace(id="victim", path=gguf, sha256="0" * 64),
        port=0,
        idle_unload_enabled=False,
    )
    with pytest.raises(RuntimeError) as exc_info:
        await probe._verify_artifact_integrity()
    refusal = exc_info.value

    text = str(refusal).lower()
    for marker in LOAD_CAPACITY_MARKERS:
        assert marker not in text, f"marqueur de capacité '{marker}' dans le refus"
    assert LocalModelManager._is_load_capacity_error(refusal) is False

    # Bout en bout au niveau LocalModelManager : le FakeServerManager échoue
    # avec ce message exact (le RuntimeError est la seule forme atteignant
    # LocalModelManager, l'IntegrityError étant convertie dans ServerManager).
    monkeypatch.setattr(settings, "total_vram_gb", 20.0)
    monkeypatch.setattr(settings, "max_loaded_models", 2)
    old = FakeModelDef("old", 10.0)
    new = FakeModelDef("new", 10.0, fail_message=str(refusal))
    manager = make_manager(monkeypatch, [old, new])
    add_loaded(manager, old, active_requests=0, last_request_time=time.monotonic() - 100)
    ports_avant = list(manager._port_pool)

    with pytest.raises(RuntimeError) as err_info:
        await manager.ensure_model_loaded("new")

    assert str(err_info.value) == str(refusal)
    assert new.load_attempts == 1, "un refus d'intégrité ne doit pas être retenté"
    assert "old" in manager._managers, "un refus d'intégrité ne doit rien évincer"
    assert "new" not in manager._managers, "le manager en échec est oublié"
    assert "new" not in manager._allocated_ports, "le port du manager en échec est libéré"
    assert sorted(manager._port_pool) == sorted(ports_avant), "port rendu au pool"


def test_status_reports_registry_vram_for_loaded_model(capacity_settings, monkeypatch):
    """PATCH vram_gb sans relance (VRAM calibrée) : le statut suit le registre.

    Le manager garde la définition capturée au chargement ; avant correction,
    l'admin voyait l'ancienne valeur alors que la comptabilité (_used_vram_gb)
    utilisait déjà la nouvelle.
    """
    loaded_def = FakeModelDef("m", 8.0)
    manager = make_manager(monkeypatch, [loaded_def])
    add_loaded(manager, loaded_def)

    calibrated = FakeModelDef("m", 3.5)
    calibrated.description = "calibré"
    manager._registry._models["m"] = calibrated  # ModelRegistry.update remplace l'objet

    entry = next(m for m in manager.status()["models"] if m["id"] == "m")
    assert entry["vram_gb"] == 3.5
    assert entry["description"] == "calibré"
    assert entry["state"] == "ready"  # contrôle positif : bien la branche « chargé »
    assert manager.status()["vram_budget"]["used_gb"] == 3.5  # même source


@pytest.mark.anyio
async def test_dead_ready_backend_is_reloaded_instead_of_served(capacity_settings, monkeypatch):
    """
    llama-server mort sans que le watchdog soit encore passé : la requête
    suivante doit recharger le modèle (manager neuf), pas renvoyer le manager
    mort dont le port ne répond plus.
    """
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    dead = add_loaded(manager, model)

    async def reap() -> bool:
        dead._state = ModelState.UNLOADED
        dead.last_crash_returncode = -11
        dead._on_unload("m")  # comme ServerManager._mark_crashed : port rendu
        return True

    dead.process_exited = True
    monkeypatch.setattr(dead, "reap_if_crashed", reap)
    assert manager.is_model_loaded("m") is False  # un processus mort n'est pas « chargé »

    served = await manager.ensure_model_loaded("m")
    assert served is not dead
    assert served.state == ModelState.READY
    assert model.load_attempts == 1  # rechargement effectif
    assert manager._managers["m"] is served


# ── Préchargement au démarrage (PRELOAD_MODELS) ──────────────────────────────

@pytest.mark.anyio
async def test_preload_loads_listed_models_in_order(capacity_settings, monkeypatch):
    monkeypatch.setattr(settings, "max_loaded_models", 3)
    a = FakeModelDef("a", 3.0)
    b = FakeModelDef("b", 3.0)
    off = FakeModelDef("off", 1.0, enabled=False)
    manager = make_manager(monkeypatch, [a, b, off])

    loaded = await manager.preload_models(["b", "unknown", "off", "a", "b"])

    assert loaded == ["b", "a"]
    assert manager.is_model_loaded("a") and manager.is_model_loaded("b")
    assert not manager.is_model_loaded("off")
    assert b.load_attempts == 1, "un doublon de la liste ne recharge pas"


@pytest.mark.anyio
async def test_preload_never_evicts_a_loaded_model(capacity_settings, monkeypatch):
    """Contrôle positif : une REQUÊTE sur `big` aurait évincé `small` (LRU)."""
    small = FakeModelDef("small", 6.0)
    big = FakeModelDef("big", 6.0)
    monkeypatch.setattr(settings, "max_loaded_models", 2)
    manager = make_manager(monkeypatch, [small, big])
    add_loaded(manager, small, last_request_time=time.monotonic() - 3600)

    assert await manager.preload_models(["big"]) == []
    assert manager.is_model_loaded("small")
    assert big.load_attempts == 0

    await manager.ensure_model_loaded("big")
    assert not manager.is_model_loaded("small")


@pytest.mark.anyio
async def test_preload_failure_does_not_stop_the_next_model(capacity_settings, monkeypatch):
    monkeypatch.setattr(settings, "max_loaded_models", 2)
    broken = FakeModelDef("broken", 2.0, fail_message="GGUF illisible")
    good = FakeModelDef("good", 2.0)
    manager = make_manager(monkeypatch, [broken, good])

    assert await manager.preload_models(["broken", "good"]) == ["good"]
    assert broken.load_attempts == 1
    assert manager.is_model_loaded("good")


@pytest.mark.anyio
async def test_start_preload_is_inert_without_models_or_outside_local_mode(monkeypatch):
    import main

    monkeypatch.setattr(settings, "preload_models", [])
    assert main._start_preload() is None

    monkeypatch.setattr(settings, "preload_models", ["a"])
    monkeypatch.setattr(main, "model_manager", SimpleNamespace())
    assert main._start_preload() is None

    calls: list[list[str]] = []

    async def _preload(ids):
        calls.append(list(ids))
        return list(ids)

    monkeypatch.setattr(main, "model_manager", SimpleNamespace(preload_models=_preload))
    task = main._start_preload()
    assert task is not None and await task == ["a"]
    assert calls == [["a"]]


def test_preload_models_setting_accepts_csv_and_empty(monkeypatch):
    from config import Settings

    monkeypatch.setenv("PRELOAD_MODELS", "qwen-7b, llama-8b")
    assert Settings().preload_models == ["qwen-7b", "llama-8b"]
    monkeypatch.setenv("PRELOAD_MODELS", "")
    assert Settings().preload_models == []


@pytest.mark.anyio
async def test_preload_cuda_refusal_does_not_retry_by_evicting(capacity_settings, monkeypatch):
    """
    Un refus CUDA déclenche, pour une requête, une retry après éviction LRU.
    Pour un préchargement, c'est un échec : le modèle déjà chargé reste.
    """
    monkeypatch.setattr(settings, "max_loaded_models", 2)
    loaded = FakeModelDef("loaded", 4.0)
    tight = FakeModelDef("tight", 4.0, fail_load_once=True)
    manager = make_manager(monkeypatch, [loaded, tight])
    add_loaded(manager, loaded, last_request_time=time.monotonic() - 3600)

    assert await manager.preload_models(["tight"]) == []
    assert tight.load_attempts == 1
    assert manager.is_model_loaded("loaded")


@pytest.mark.anyio
async def test_preload_does_not_jump_the_capacity_queue(capacity_settings, monkeypatch):
    """Une requête déjà en file d'attente de capacité passe avant le préchargement."""
    monkeypatch.setattr(settings, "max_loaded_models", 2)
    model = FakeModelDef("m", 2.0)
    manager = make_manager(monkeypatch, [model])
    manager._capacity_waiters.append(object())

    assert await manager.preload_models(["m"]) == []
    assert model.load_attempts == 0
    assert manager.last_request_at <= time.monotonic()


# ── Endpoint /v1/capacity : état minimal de la file authentifié ──────────────

class FakeManager:
    def __init__(self, queue: dict | None):
        self._queue = queue

    def status(self) -> dict:
        status = {
            "vram_budget": {},
            "models": [],
        }
        if self._queue is not None:
            status["capacity_queue"] = self._queue
        return status


async def fake_user() -> dict:
    return {"user_id": 1, "key_id": 1, "username": "test"}


def test_capacity_status_exposes_minimal_authenticated_queue_state(monkeypatch):
    monkeypatch.setattr(
        main,
        "model_manager",
        FakeManager({
            "enabled": True,
            "waiters": 2,
            "max_waiters": 100,
            "timeout_seconds": 120,
        }),
    )
    monkeypatch.setattr(settings, "capacity_queue_retry_after_seconds", 10)
    main.app.dependency_overrides[get_current_user] = fake_user
    try:
        client = TestClient(main.app)
        response = client.get("/v1/capacity", headers={"Authorization": "Bearer test"})
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "object": "capacity_queue",
        "mode": settings.cluster_mode,
        "available": True,
        "enabled": True,
        "status": "waiting",
        "waiters": 2,
        "max_waiters": 100,
        "timeout_seconds": 120,
        "retry_after_seconds": 10,
    }


def test_capacity_status_requires_user_auth():
    client = TestClient(main.app)
    response = client.get("/v1/capacity")

    assert response.status_code == 401


def test_capacity_status_handles_missing_queue(monkeypatch):
    monkeypatch.setattr(main, "model_manager", FakeManager(None))
    monkeypatch.setattr(settings, "capacity_queue_retry_after_seconds", 10)
    main.app.dependency_overrides[get_current_user] = fake_user
    try:
        client = TestClient(main.app)
        response = client.get("/v1/capacity", headers={"Authorization": "Bearer test"})
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body["status"] == "unavailable"
    assert body["waiters"] == 0

