"""
Tests du ClusterManager — utilise LocalNodeAdapter + FakeBackend pour
rester 100% offline et sans sous-processus llama-server.

Couvre :
  - Chargement d'un modèle sur le nœud avec le plus de VRAM libre (best-fit).
  - Éviction LRU automatique quand la VRAM est insuffisante.
  - Nœud offline : exclusion du placement, retour online.
  - Heartbeat : marquage offline après N échecs, retour online.
  - Déchargement admin via unload_model().
  - Rétro-compat registry : status() agrège correctement.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import telemetry
from config import settings

from cluster.cluster_manager import (
    ClusterManager,
    ClusterLoadConflictError,
    ClusterLoadUncertainError,
    ClusterModelHandle,
    ClusterUnloadUncertainError,
)
from cluster.node_client import (
    LocalNodeAdapter,
    NodeProtocolError,
    NodeUnreachableError,
)
from cluster.node_protocol import (
    NODE_PROTOCOL_VERSION,
    LoadResponse,
    ModelStateOnNode,
    NodeHealth,
    NodeStatus,
    UnloadResponse,
    deployment_digest,
)


# ── Fixtures registry ─────────────────────────────────────────────────────────
# On n'a pas besoin d'un vrai fichier YAML — on injecte un faux registry.

class FakeModelDef:
    """Simule ModelDefinition avec les champs utilisés par ClusterManager."""
    def __init__(self, mid: str, vram: float, enabled: bool = True):
        self.id = mid
        self.vram_gb = vram
        self.enabled = enabled
        self.description = ""
        self.path = Path(f"/models/{mid}.gguf")
        self.capabilities = ["text_generation"]

    def to_dict(self) -> dict:
        return {"id": self.id, "path": str(self.path), "vram_gb": self.vram_gb}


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
        for m in self._models.values():
            if m.enabled:
                return m.id
        return None


# ── FakeNodeBackend ───────────────────────────────────────────────────────────

class FakeNodeBackend:
    """
    Simule un node-agent sur le contrat d'opérations de PRODUCTION
    (`start_load_model` → 202 `accepted`, puis `get_operation_status`), comme
    `node_agent._AgentState` :
      - un modèle LOADING est compté dans health (VRAM, port,
        `loaded_model_ids`) dès l'acceptation ;
      - 409 si le modèle est READY sous une autre définition (identité) ;
      - capacité (VRAM/ports) vérifiée par l'agent → `failed` + 503 ;
      - `fail_load` → `failed` terminal rapporté par un agent joignable ;
      - `load_exc` → exception levée par le POST lui-même ;
      - une opération READY dont le modèle a été déchargé répond `failed`.
    """

    def __init__(
        self,
        node_id: str,
        *,
        total_vram: float = 48.0,
        max_ports: int = 5,
        fail_health: bool = False,
        health_exc: Exception | None = None,
        fail_unload: bool = False,
        fail_unload_all: bool = False,
        load_exc: Exception | None = None,
        fail_load: str | None = None,
        fail_load_status: int | None = 500,
        reserved_vram: float = 0.0,
        preloaded: dict[str, float] | None = None,
        port_sequence: list[int] | None = None,
    ):
        self._nid = node_id
        self._total = total_vram
        self._max_ports = max_ports
        # model_id → vram_gb pour tout manager présent (READY ou LOADING).
        self._loaded: dict[str, float] = dict(preloaded or {})
        self._loading: set[str] = set()
        # model_id → (digest, generation, operation) du manager READY.
        self._identity: dict[str, tuple[str, str, str]] = {}
        # Instance du llama-server servant le modèle : une opération READY
        # n'est valable que pour CETTE instance (port réutilisé ensuite).
        self._instances: dict[str, object] = {
            model_id: object() for model_id in self._loaded
        }
        self._operations: dict[str, dict] = {}
        self._active: dict[str, str] = {}
        # model_id → port llama-server : un port libéré est réattribué (comme
        # le pool de ports de l'agent), jamais partagé entre deux modèles.
        self._ports: dict[str, int] = {}
        self._free_ports: deque[int] = deque(range(8081, 8081 + max_ports))
        self._port_sequence: list[int] = list(port_sequence or [])
        self.fail_health = fail_health
        # Si fourni, health() lève cette exception « inattendue » (ni
        # NodeUnreachableError ni NodeProtocolError) — pour tester le catch-all.
        self.health_exc = health_exc
        # Si True, unload_model lève NodeUnreachableError (nœud flaky) sans
        # retirer le modèle de l'inventaire (le llama-server tourne toujours).
        self.fail_unload = fail_unload
        # Exception explicite de unload_model (ex. 409 « chargement en cours »).
        self.unload_exc: Exception | None = None
        self.fail_unload_all = fail_unload_all
        self.load_exc = load_exc
        self.fail_load = fail_load
        self.fail_load_status = fail_load_status
        # Répondre `already_loaded=True` à tout load (modèle déjà présent).
        self.answer_already_loaded = False
        self._reserved_vram = reserved_vram
        self.load_started: asyncio.Event | None = None
        self.release_load: asyncio.Event | None = None
        self.load_calls: list[dict] = []
        self.operation_status_calls = 0
        self.unload_calls: list[str] = []
        self.unload_all_called = False
        # Réponse explicite de l'agent, utile pour vérifier que l'orchestrateur
        # ne traite pas `unloaded=False` comme une confirmation.
        self.unload_response: UnloadResponse | None = None
        # Unloads demandés avec `cancel_loading=true` (CLU-009).
        self.cancel_unload_calls: list[str] = []
        # Versions annoncées par health() : un agent à jour par défaut.
        self.agent_version = "test-agent"
        self.protocol_version = NODE_PROTOCOL_VERSION

    @property
    def _used(self) -> float:
        return sum(self._loaded.values())

    def _port_for(self, model_id: str) -> int:
        if model_id not in self._ports:
            if self._port_sequence:
                # Collision forcée par le test (ex. port réattribué).
                self._ports[model_id] = self._port_sequence.pop(0)
            else:
                # Pool FIFO comme l'agent : un port libéré est réutilisé EN
                # DERNIER, jamais aussitôt.
                self._ports[model_id] = (
                    self._free_ports.popleft()
                    if self._free_ports
                    else 9000 + len(self._ports)
                )
        return self._ports[model_id]

    async def health(self) -> NodeHealth:
        if self.health_exc is not None:
            raise self.health_exc
        if self.fail_health:
            raise NodeUnreachableError("simulated network failure")
        return NodeHealth(
            status="ok",
            agent_version=self.agent_version,
            protocol_version=self.protocol_version,
            total_vram_gb=self._total,
            used_vram_gb=self._used,
            available_vram_gb=max(
                0.0, self._total - self._used - self._reserved_vram
            ),
            loaded_model_ids=list(self._loaded),
            free_ports=self._max_ports - len(self._loaded),
        )

    async def status(self) -> NodeStatus:
        models = []
        for mid, vram in self._loaded.items():
            if mid in self._loading:
                op = self._operations[self._active[mid]]
                digest, generation, operation_id = op["identity"]
                models.append(
                    ModelStateOnNode(
                        id=mid,
                        state="loading",
                        vram_gb=vram,
                        deployment_digest=digest,
                        generation_id=generation,
                        operation_id=operation_id,
                        progress=0.5,
                        deadline_seconds=op["deadline"],
                    )
                )
                continue
            digest, generation, operation_id = self._identity.get(mid, ("", "", None))
            models.append(
                ModelStateOnNode(
                    id=mid,
                    state="ready",
                    port=self._port_for(mid),
                    vram_gb=vram,
                    deployment_digest=digest,
                    generation_id=generation,
                    operation_id=operation_id,
                )
            )
        return NodeStatus(node_id=self._nid, health=await self.health(), models=models)

    def _ready_response(self, op: dict, *, already: bool) -> LoadResponse:
        digest, generation, operation_id = op["identity"]
        return LoadResponse(
            model_id=op["model"]["id"],
            deployment_digest=digest,
            generation_id=generation,
            operation_id=operation_id,
            state="ready",
            progress=1.0,
            llama_url=f"http://{self._nid}:{self._port_for(op['model']['id'])}",
            internal_api_key="internal-key",
            port=self._port_for(op["model"]["id"]),
            already_loaded=already,
            deadline_seconds=op["deadline"],
        )

    def _snapshot(self, op: dict) -> LoadResponse:
        if "alias_of" in op:
            alias_id = next(
                key for key, value in self._operations.items() if value is op
            )
            primary = self._snapshot(self._operations[op["alias_of"]])
            return primary.model_copy(update={"operation_id": alias_id})
        digest, generation, operation_id = op["identity"]
        mid = op["model"]["id"]
        if op["state"] == "ready":
            if self._instances.get(mid) is not op["instance"] or mid in self._loading:
                return LoadResponse(
                    model_id=mid,
                    deployment_digest=digest,
                    generation_id=generation,
                    operation_id=operation_id,
                    state="failed",
                    deadline_seconds=op["deadline"],
                    error_code="unloaded",
                    error_status=409,
                    message="modèle déchargé depuis",
                )
            return self._ready_response(op, already=op["already"])
        if op["state"] == "failed":
            return LoadResponse(
                model_id=mid,
                deployment_digest=digest,
                generation_id=generation,
                operation_id=operation_id,
                state="failed",
                progress=0.25,
                deadline_seconds=op["deadline"],
                error_code=op.get("error_code", "load_failed"),
                error_status=op["error_status"],
                message=op["message"],
            )
        return LoadResponse(
            model_id=mid,
            deployment_digest=digest,
            generation_id=generation,
            operation_id=operation_id,
            state=op["state"],
            progress=0.1 if op["state"] == "accepted" else 0.5,
            deadline_seconds=op["deadline"],
        )

    async def start_load_model(
        self,
        model_dict: dict,
        *,
        deployment_digest: str,
        generation_id: str,
        operation_id: str,
        deadline_seconds: float,
    ) -> LoadResponse:
        self.load_calls.append(model_dict)
        if self.load_started is not None:
            self.load_started.set()
        if self.load_exc is not None:
            raise self.load_exc
        existing = self._operations.get(operation_id)
        if existing is not None:
            return self._snapshot(existing)
        mid = model_dict["id"]
        vram = float(model_dict.get("vram_gb", 0.0))
        op = {
            "model": model_dict,
            "identity": (deployment_digest, generation_id, operation_id),
            "deadline": deadline_seconds,
            "state": "accepted",
            "already": False,
            "instance": None,
            "error_status": None,
            "message": "",
        }
        if mid in self._loading:
            active = self._operations[self._active[mid]]
            if active["identity"][:2] != (deployment_digest, generation_id):
                raise NodeProtocolError("autre génération active", status_code=409)
            if operation_id != active["identity"][2]:
                # Renvoi sous un NOUVEL operation_id pendant qu'une opération
                # primaire tourne : l'agent répond (et sert le GET) sous
                # l'alias, tandis que status() publie l'id primaire.
                self._operations[operation_id] = {"alias_of": self._active[mid]}
                return self._snapshot(self._operations[operation_id])
            return self._snapshot(active)
        if mid in self._loaded or self.answer_already_loaded:
            identity = self._identity.get(mid)
            if identity is not None and identity[0] != deployment_digest:
                # Réponse réelle de node_agent.start_load (identité).
                raise NodeProtocolError(
                    f"Le modèle '{mid}' est déjà associé à une autre génération",
                    status_code=409,
                )
            self._loaded.setdefault(mid, vram)
            self._instances.setdefault(mid, object())
            op.update(state="ready", already=True, instance=self._instances[mid])
            self._operations[operation_id] = op
            return self._ready_response(op, already=True)
        self._operations[operation_id] = op
        if (
            len(self._loaded) >= self._max_ports
            or self._total - self._used - self._reserved_vram < vram
        ):
            # Contrôle de capacité de l'agent (pool de ports / VRAM) : 503.
            op.update(state="failed", error_status=503, message="capacité du nœud")
            return self._snapshot(op)
        self._loaded[mid] = vram
        self._loading.add(mid)
        self._active[mid] = operation_id
        op["task"] = asyncio.create_task(self._run_load(op))
        return self._snapshot(op)

    async def _run_load(self, op: dict) -> None:
        mid = op["model"]["id"]
        op["state"] = "loading"
        if self.release_load is not None:
            await self.release_load.wait()
        if self._active.get(mid) == op["identity"][2]:
            self._active.pop(mid, None)
        if mid not in self._loading:
            op.update(state="failed", error_status=503, message="déchargé pendant le load")
            return
        self._loading.discard(mid)
        if self.fail_load is not None:
            self._loaded.pop(mid, None)
            op.update(
                state="failed",
                error_status=self.fail_load_status,
                message=self.fail_load,
            )
            return
        self._identity[mid] = op["identity"]
        self._instances[mid] = object()
        op.update(state="ready", instance=self._instances[mid])

    async def get_operation_status(self, operation_id: str) -> LoadResponse:
        self.operation_status_calls += 1
        # Laisse progresser une tâche de chargement non bloquée, comme le
        # ferait le round-trip HTTP réel.
        await asyncio.sleep(0)
        op = self._operations.get(operation_id)
        if op is None:
            raise NodeProtocolError("Opération inconnue.", status_code=404)
        return self._snapshot(op)

    def _drop(self, model_id: str) -> float:
        self._loading.discard(model_id)
        freed = self._ports.pop(model_id, None)
        if freed is not None and not self._port_sequence:
            self._free_ports.append(freed)
        self._identity.pop(model_id, None)
        self._instances.pop(model_id, None)
        return self._loaded.pop(model_id, 0.0)

    async def unload_model(
        self, model_id: str, *, cancel_loading: bool = False
    ) -> UnloadResponse:
        self.unload_calls.append(model_id)
        if cancel_loading:
            self.cancel_unload_calls.append(model_id)
        if self.unload_exc is not None:
            raise self.unload_exc
        if cancel_loading and model_id in self._loading:
            # Agent protocole 2 : le chargement en cours est annulé, son
            # opération finit `failed`/`cancelled` (409), VRAM et port rendus.
            op = self._operations[self._active.pop(model_id)]
            op.update(
                state="failed",
                error_status=409,
                error_code="cancelled",
                message="Chargement annulé : déchargement demandé.",
            )
            task = op.get("task")
            if task is not None:
                task.cancel()
            freed = self._drop(model_id)
            return UnloadResponse(
                model_id=model_id,
                unloaded=True,
                freed_vram_gb=freed,
                load_cancelled=True,
            )
        if self.fail_unload:
            # Nœud flaky : l'appel réseau échoue et le modèle reste chargé.
            raise NodeUnreachableError("simulated unload failure")
        if self.unload_response is not None:
            response = self.unload_response.model_copy(update={"model_id": model_id})
            if response.unloaded:
                self._drop(model_id)
            return response
        if model_id not in self._loaded:
            return UnloadResponse(model_id=model_id, unloaded=False)
        freed = self._drop(model_id)
        return UnloadResponse(model_id=model_id, unloaded=True, freed_vram_gb=freed)

    async def unload_all(self) -> None:
        if self.fail_unload_all:
            raise NodeUnreachableError("simulated unload-all failure")
        self.unload_all_called = True
        for model_id in list(self._loaded):
            self._drop(model_id)


class OperationNodeBackend(FakeNodeBackend):
    """Backend CLU-005 : POST accepté, puis résultat observable par operation_id."""

    def __init__(self, node_id: str, *, ready_after: int | None = 2, **kwargs):
        super().__init__(node_id, **kwargs)
        self.ready_after = ready_after
        self.start_requests: list[dict] = []
        self.operation_status_calls = 0
        self.operation: dict | None = None
        self.fail_initial_request = False
        # Refus explicite du POST : l'opération n'est jamais enregistrée.
        self.start_exc: Exception | None = None
        # Nombre de GET initiaux répondant 404 « Opération inconnue. ».
        self.unknown_polls = 0

    async def start_load_model(
        self,
        model_dict: dict,
        *,
        deployment_digest: str,
        generation_id: str,
        operation_id: str,
        deadline_seconds: float,
    ) -> LoadResponse:
        request = {
            "model": model_dict,
            "deployment_digest": deployment_digest,
            "generation_id": generation_id,
            "operation_id": operation_id,
            "deadline_seconds": deadline_seconds,
        }
        self.start_requests.append(request)
        if self.start_exc is not None:
            raise self.start_exc
        self.operation = request
        if self.fail_initial_request:
            raise NodeUnreachableError("réponse POST perdue")
        return LoadResponse(
            model_id=model_dict["id"],
            deployment_digest=deployment_digest,
            generation_id=generation_id,
            operation_id=operation_id,
            state="accepted",
            progress=0.1,
            deadline_seconds=deadline_seconds,
        )

    async def get_operation_status(self, operation_id: str) -> LoadResponse:
        self.operation_status_calls += 1
        if self.operation_status_calls <= self.unknown_polls or self.operation is None:
            # Réponse réelle de node_agent.operation_status pour un id inconnu.
            raise NodeProtocolError("Opération inconnue.", status_code=404)
        assert operation_id == self.operation["operation_id"]
        request = self.operation
        if self.ready_after is None or self.operation_status_calls < self.ready_after:
            return LoadResponse(
                model_id=request["model"]["id"],
                deployment_digest=request["deployment_digest"],
                generation_id=request["generation_id"],
                operation_id=operation_id,
                state="loading",
                progress=0.5,
                deadline_seconds=request["deadline_seconds"],
            )
        model_id = request["model"]["id"]
        self._loaded[model_id] = float(request["model"].get("vram_gb", 0.0))
        return LoadResponse(
            model_id=model_id,
            deployment_digest=request["deployment_digest"],
            generation_id=request["generation_id"],
            operation_id=operation_id,
            state="ready",
            progress=1.0,
            llama_url=f"http://{self._nid}:8081",
            internal_api_key="internal-key",
            port=8081,
            deadline_seconds=request["deadline_seconds"],
        )


def make_adapter(backend: FakeNodeBackend) -> LocalNodeAdapter:
    return LocalNodeAdapter(backend._nid, backend)


def alive_data_plane() -> httpx.MockTransport:
    """llama-server simulé toujours joignable : la sonde data-plane (CLU-007)
    ne touche jamais le réseau réel pendant les tests."""
    return httpx.MockTransport(lambda request: httpx.Response(200, json={"status": "ok"}))


def make_manager(
    backends: list[FakeNodeBackend],
    models: list[FakeModelDef] | None = None,
    *,
    health_interval: int = 1,
    failures_threshold: int = 3,
    data_plane_transport: httpx.AsyncBaseTransport | None = None,
    draining_nodes: tuple[str, ...] = (),
) -> ClusterManager:
    if models is None:
        models = [FakeModelDef("m1", 20.0), FakeModelDef("m2", 40.0)]
    registry = FakeRegistry(models)
    adapters = [make_adapter(b) for b in backends]
    return ClusterManager(
        registry=registry,
        nodes=adapters,
        health_interval=health_interval,
        health_failures_to_offline=failures_threshold,
        data_plane_transport=data_plane_transport or alive_data_plane(),
        draining_nodes=draining_nodes,
    )


# ── Tests de placement ────────────────────────────────────────────────────────

class TestPlacement:
    @pytest.mark.anyio
    async def test_loads_on_single_node(self):
        telemetry.reset_all()
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()

        assert isinstance(handle, ClusterModelHandle)
        assert handle.model.id == "m1"
        assert len(backend.load_calls) == 1
        assert backend.load_calls[0]["id"] == "m1"
        assert handle.telemetry_node == "a"
        # Issue #31 : la durée mesurée pour le RPC de chargement est exposée
        # dans le statut, comme l'observation MODEL_LOAD_SECONDS qui l'accompagne.
        st_entry = next(e for e in mgr.status()["models"] if e["id"] == "m1")
        series = telemetry.MODEL_LOAD_SECONDS.snapshot().series
        assert len(series) == 1
        assert (series[0].model, series[0].node, series[0].outcome) == (
            "m1",
            "a",
            "success",
        )
        assert st_entry["state"] == "ready"
        assert st_entry["last_load_seconds"] is not None
        assert round(series[0].total, 2) == st_entry["last_load_seconds"]

    @pytest.mark.anyio
    async def test_last_load_seconds_none_when_already_loaded(self):
        """
        Issue #31 : already_loaded=True — le modèle tournait déjà sur le nœud,
        la durée du chargement d'origine est inconnue. Le statut ne doit pas
        inventer une valeur à partir du seul aller-retour RPC.
        """
        telemetry.reset_all()
        backend = FakeNodeBackend("a", total_vram=48.0)
        backend.answer_already_loaded = True
        mgr = make_manager([backend], models=[FakeModelDef("m1", 10.0)])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            st_entry = next(
                e for e in mgr.status()["models"] if e["id"] == "m1"
            )
        finally:
            await mgr.shutdown()

        assert st_entry["state"] == "ready"
        assert st_entry["last_load_seconds"] is None

    @pytest.mark.anyio
    async def test_best_fit_picks_tighter_node(self):
        """m1 nécessite 20 GB — le nœud 'small' (30 GB libre) est préféré au nœud 'large'."""
        small = FakeNodeBackend("small", total_vram=30.0)  # résidu 10
        large = FakeNodeBackend("large", total_vram=80.0)  # résidu 60
        mgr = make_manager([large, small])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()

        assert handle.llama_url("/v1/chat/completions") == "http://small:8081/v1/chat/completions"
        assert len(small.load_calls) == 1
        assert len(large.load_calls) == 0

    @pytest.mark.anyio
    async def test_second_model_goes_to_other_node(self):
        """m1 sur node-a, m2 sur node-b (best-fit, node-a est déjà plein)."""
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0)
        models = [FakeModelDef("m1", 40.0), FakeModelDef("m2", 40.0)]
        mgr = make_manager([a, b], models=models)
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")  # atterrit sur a ou b (best-fit)
            await mgr.ensure_model_loaded("m2")  # atterrit sur l'autre
        finally:
            await mgr.shutdown()

        # Les deux nœuds doivent chacun avoir exactement 1 modèle chargé
        assert len(a.load_calls) + len(b.load_calls) == 2
        assert len(a.load_calls) == 1
        assert len(b.load_calls) == 1

    @pytest.mark.anyio
    async def test_returns_cached_handle_on_second_call(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            h1 = await mgr.ensure_model_loaded("m1")
            h2 = await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()

        # Load n'est appelé qu'une seule fois
        assert len(backend.load_calls) == 1
        assert h1.model.id == h2.model.id

    @pytest.mark.anyio
    async def test_unknown_model_raises_lookup_error(self):
        mgr = make_manager([FakeNodeBackend("a")])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(LookupError, match="inconnu"):
                await mgr.ensure_model_loaded("does-not-exist")
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_disabled_model_raises_permission_error(self):
        models = [FakeModelDef("m1", 20.0, enabled=False)]
        mgr = make_manager([FakeNodeBackend("a")], models=models)
        await mgr.start_health_monitor()
        try:
            with pytest.raises(PermissionError, match="désactivé"):
                await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_no_online_node_raises_runtime_error(self):
        backend = FakeNodeBackend("a", total_vram=48.0, fail_health=True)
        mgr = make_manager([backend], failures_threshold=1)
        await mgr.start_health_monitor()
        try:
            with pytest.raises(RuntimeError, match="nœud"):
                await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()


# ── Éviction LRU ─────────────────────────────────────────────────────────────

class TestEviction:
    @pytest.mark.anyio
    async def test_evicts_lru_model_when_full(self):
        """
        Node a 40 GB de VRAM. m_old (20 GB, idle) est chargé.
        m_new (30 GB) ne rentre pas sans évincer → m_old doit être évincé.
        """
        backend = FakeNodeBackend("a", total_vram=48.0)
        models = [
            FakeModelDef("m-old", 40.0),
            FakeModelDef("m-new", 40.0),
        ]
        mgr = make_manager([backend], models=models)
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m-old")
            # m-old est maintenant chargé (40 GB), reste 8 GB libres sur 48 GB
            await mgr.ensure_model_loaded("m-new")  # a besoin de 40 GB → éviction
        finally:
            await mgr.shutdown()

        # m-old doit avoir été évincé avant que m-new soit chargé
        assert "m-old" in backend.unload_calls
        assert backend.load_calls[-1]["id"] == "m-new"


# ── Heartbeat & offline ───────────────────────────────────────────────────────

class TestHeartbeat:
    @pytest.mark.anyio
    async def test_node_marked_offline_after_failures(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], failures_threshold=3, health_interval=999)
        await mgr.start_health_monitor()
        assert mgr._nodes["a"].online is True

        backend.fail_health = True
        # Simuler 3 échecs manuellement
        for _ in range(3):
            await mgr._check_node(mgr._nodes["a"])

        assert mgr._nodes["a"].online is False
        assert mgr._nodes["a"].consecutive_failures == 3
        await mgr.shutdown()

    @pytest.mark.anyio
    async def test_node_comes_back_online(self):
        backend = FakeNodeBackend("a", total_vram=48.0, fail_health=True)
        mgr = make_manager([backend], failures_threshold=2, health_interval=999)
        await mgr.start_health_monitor()

        for _ in range(2):
            await mgr._check_node(mgr._nodes["a"])
        assert mgr._nodes["a"].online is False

        backend.fail_health = False
        await mgr._check_node(mgr._nodes["a"])
        assert mgr._nodes["a"].online is True
        assert mgr._nodes["a"].consecutive_failures == 0
        await mgr.shutdown()

    @pytest.mark.anyio
    async def test_offline_node_excluded_from_placement(self):
        offline_backend = FakeNodeBackend("offline", total_vram=48.0, fail_health=True)
        online_backend = FakeNodeBackend("online", total_vram=48.0)
        mgr = make_manager([offline_backend, online_backend], failures_threshold=1)
        await mgr.start_health_monitor()
        # offline est déjà offline après le check initial

        handle = await mgr.ensure_model_loaded("m1")
        await mgr.shutdown()

        assert handle.llama_url("/") == "http://online:8081/"
        assert len(offline_backend.load_calls) == 0
        assert len(online_backend.load_calls) == 1


# ── Déchargement admin ────────────────────────────────────────────────────────

class TestAdminUnload:
    @pytest.mark.anyio
    async def test_unload_model_calls_node_client(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")
        await mgr.unload_model("m1")
        await mgr.shutdown()

        assert "m1" in backend.unload_calls
        assert "m1" not in mgr._placement

    @pytest.mark.anyio
    async def test_unload_nonexistent_is_noop(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            await mgr.unload_model("does-not-exist")  # ne doit pas lever
        finally:
            await mgr.shutdown()


# ── Pin / Unpin ───────────────────────────────────────────────────────────────

class TestPinUnpin:
    @pytest.mark.anyio
    async def test_pin_increments_active_requests(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        handle = await mgr.ensure_model_loaded("m1")

        assert handle.active_requests == 0
        handle.pin()
        assert handle.active_requests == 1
        handle.pin()
        assert handle.active_requests == 2
        handle.unpin()
        assert handle.active_requests == 1
        handle.unpin()
        assert handle.active_requests == 0
        handle.unpin()  # sous zéro doit rester 0
        assert handle.active_requests == 0

        await mgr.shutdown()

    @pytest.mark.anyio
    async def test_llama_url_concatenates_path(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        handle = await mgr.ensure_model_loaded("m1")
        await mgr.shutdown()

        assert handle.llama_url("/v1/chat/completions") == "http://a:8081/v1/chat/completions"


# ── Status ────────────────────────────────────────────────────────────────────

class TestStatus:
    @pytest.mark.anyio
    async def test_status_shows_loaded_and_unloaded(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        models = [FakeModelDef("m1", 20.0), FakeModelDef("m2", 20.0)]
        mgr = make_manager([backend], models=models)
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")
        st = mgr.status()
        await mgr.shutdown()

        ids_by_state = {e["id"]: e["state"] for e in st["models"]}
        assert ids_by_state["m1"] == "ready"
        assert ids_by_state["m2"] == "unloaded"

    @pytest.mark.anyio
    async def test_cluster_status_shows_nodes(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        cluster = mgr.cluster_status()
        await mgr.shutdown()

        assert len(cluster) == 1
        assert cluster[0]["node_id"] == "a"
        assert cluster[0]["online"] is True
        assert cluster[0]["total_vram_gb"] == 48.0

    @pytest.mark.anyio
    async def test_cluster_status_exposes_optional_gpu_measurement(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        mgr._nodes["a"].last_health = NodeHealth(
            total_vram_gb=48.0,
            used_vram_gb=1.0,
            available_vram_gb=43.0,
            gpu_measurement={
                "status": "measured",
                "reason": "ok",
                "visible_uuids": ["GPU-a"],
                "devices": [
                    {
                        "index": 0,
                        "uuid": "GPU-a",
                        "memory_used_mb": 1024.0,
                        "memory_total_mb": 49152.0,
                        "visible": True,
                    }
                ],
            },
        )

        try:
            measurement = mgr.cluster_status()[0]["gpu_measurement"]
        finally:
            await mgr.shutdown()

        assert measurement["status"] == "measured"
        assert measurement["visible_uuids"] == ["GPU-a"]


# ── Réconciliation d'état au démarrage ────────────────────────────────────────

class TestReconciliation:
    @pytest.mark.anyio
    async def test_reconciles_already_loaded_model(self):
        """
        Au démarrage, un nœud rapporte déjà m1 chargé via status() →
        _placement / loaded sont reconstruits SANS rechargement.
        """
        backend = FakeNodeBackend("a", total_vram=48.0, preloaded={"m1": 20.0})
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            # Placement restauré directement depuis status(), aucun load appelé.
            assert mgr._placement.get("m1") == "a"
            assert "m1" in mgr._nodes["a"].loaded
            assert len(backend.load_calls) == 0
            assert mgr._nodes["a"].loaded["m1"].vram_gb == 20.0
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_reconciled_entry_refreshed_on_first_request(self):
        """
        Une entrée réconciliée (internal_api_key vide) est rafraîchie via un
        load_model idempotent (already_loaded) au premier ensure_model_loaded,
        sur le MÊME nœud, sans replacement ailleurs.
        """
        backend = FakeNodeBackend("a", total_vram=48.0, preloaded={"m1": 20.0})
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            assert mgr._nodes["a"].loaded["m1"].internal_api_key == ""
            handle = await mgr.ensure_model_loaded("m1")
            # Un unique load idempotent, resté sur le nœud 'a'.
            assert len(backend.load_calls) == 1
            assert backend.load_calls[0]["id"] == "m1"
            assert handle.auth_headers()["Authorization"] == "Bearer internal-key"
            assert mgr._placement["m1"] == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_reconciled_ipv6_node_url_keeps_required_brackets(self):
        backend = FakeNodeBackend("ipv6", preloaded={"m1": 20.0})
        mgr = make_manager([backend])
        mgr._nodes["ipv6"].client.base_url = "https://[fd00::1234]:9443"
        await mgr.start_health_monitor()
        try:
            info = mgr._nodes["ipv6"].loaded["m1"]
            assert info.llama_url == "http://[fd00::1234]:8081"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_reconciliation_skips_unreachable_node(self):
        """Un nœud dont status() échoue (offline) est sauté proprement."""
        offline = FakeNodeBackend("off", total_vram=48.0, fail_health=True,
                                  preloaded={"m1": 20.0})
        mgr = make_manager([offline], failures_threshold=1)
        await mgr.start_health_monitor()
        try:
            # Nœud offline → aucune réconciliation, placement vide.
            assert "m1" not in mgr._placement
        finally:
            await mgr.shutdown()


# ── Failover rapide (nœud offline entre deux heartbeats) ──────────────────────

class TestFailover:
    @pytest.mark.anyio
    async def test_offline_node_invalidates_fast_path_and_replaces(self):
        """
        m1 est chargé sur node-a. node-a crashe (online=False) SANS heartbeat.
        Le fast-path ne doit PAS renvoyer son handle : ensure_model_loaded
        replace m1 sur node-b (online).
        """
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0)
        mgr = make_manager([a, b])
        await mgr.start_health_monitor()
        try:
            h1 = await mgr.ensure_model_loaded("m1")
            first_node = mgr._placement["m1"]
            # Simuler le crash du nœud qui héberge m1 (sans attendre le heartbeat).
            mgr._nodes[first_node].online = False

            h2 = await mgr.ensure_model_loaded("m1")
            second_node = mgr._placement["m1"]
        finally:
            await mgr.shutdown()

        # Replacé sur un nœud ONLINE différent du nœud crashé.
        assert second_node != first_node
        assert mgr._nodes[second_node].online is True
        assert h2.llama_url("/") == f"http://{second_node}:8081/"
        # L'ancien handle pointait vers le nœud crashé, le nouveau vers l'autre.
        assert h1.llama_url("/") != h2.llama_url("/")


# ── _check_node robuste à toute exception ─────────────────────────────────────

class TestCheckNodeRobustness:
    @pytest.mark.anyio
    async def test_unexpected_exception_marks_offline(self):
        """
        Un health() qui lève une exception INATTENDUE (ValueError) incrémente
        consecutive_failures et finit par passer le nœud offline.
        """
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], failures_threshold=3, health_interval=999)
        await mgr.start_health_monitor()
        assert mgr._nodes["a"].online is True

        backend.health_exc = ValueError("boom inattendu")
        for _ in range(3):
            await mgr._check_node(mgr._nodes["a"])

        assert mgr._nodes["a"].consecutive_failures == 3
        assert mgr._nodes["a"].online is False
        await mgr.shutdown()


# ── _do_unload sur nœud flaky (pas de purge optimiste) ────────────────────────

class TestFlakyUnload:
    @pytest.mark.anyio
    async def test_failed_unload_keeps_state_when_model_still_loaded(self):
        """
        unload_model échoue (nœud flaky) ET le modèle tourne toujours côté nœud.
        L'état local NE doit PAS être purgé de façon optimiste (VRAM occupée),
        pour ne pas sur-réserver au placement suivant.
        """
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            assert "m1" in mgr._placement

            # Rendre le nœud flaky : unload lèvera, mais health() confirme que
            # m1 est toujours chargé → l'entrée doit être conservée.
            backend.fail_unload = True
            with pytest.raises(ClusterUnloadUncertainError) as caught:
                await mgr.unload_model("m1")

            # Non purgé : placement + comptabilité VRAM conservés.
            assert caught.value.model_id == "m1"
            assert caught.value.node_id == "a"
            assert mgr._placement.get("m1") == "a"
            assert "m1" in mgr._nodes["a"].loaded
            assert mgr._nodes["a"].loaded["m1"].unload_uncertain is True
            assert mgr.status()["models"][0]["state"] == "unload_uncertain"

            # Tant que l'incertitude n'est pas résolue, l'admission est
            # fail-closed : aucun handle potentiellement périmé et aucun
            # doublon sur un autre nœud.
            load_calls = len(backend.load_calls)
            with pytest.raises(ClusterUnloadUncertainError):
                await mgr.ensure_model_loaded("m1")
            assert len(backend.load_calls) == load_calls
            assert mgr._placement.get("m1") == "a"
        finally:
            backend.fail_unload = False
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_failed_unload_purges_when_node_confirms_gone(self):
        """
        unload_model échoue MAIS health() montre que le modèle n'est plus chargé
        (parti quand même côté nœud) → purge sûre de l'état local.
        """
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")

            backend.fail_unload = True
            backend._loaded.pop("m1", None)
            await mgr.unload_model("m1")

            assert "m1" not in mgr._placement
            assert "m1" not in mgr._nodes["a"].loaded
        finally:
            backend.fail_unload = False
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unloaded_false_resync_keeps_state_and_raises_typed_error(self):
        """Une réponse `unloaded=False` conserve placement et VRAM."""
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            before = mgr._nodes["a"].last_health
            backend.unload_response = UnloadResponse(
                model_id="m1", unloaded=False, message="encore chargé"
            )

            with pytest.raises(ClusterUnloadUncertainError):
                await mgr.unload_model("m1")

            assert mgr._placement.get("m1") == "a"
            assert "m1" in mgr._nodes["a"].loaded
            assert mgr._nodes["a"].loaded["m1"].unload_uncertain is True
            assert mgr._nodes["a"].last_health.used_vram_gb == before.used_vram_gb
            assert mgr.status()["models"][0]["state"] == "unload_uncertain"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unloaded_false_resync_confirms_gone_and_succeeds(self):
        """`unloaded=False` est accepté si health confirme ensuite l'absence."""
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            backend.unload_response = UnloadResponse(model_id="m1", unloaded=False)
            backend._loaded.pop("m1")

            await mgr.unload_model("m1")

            assert "m1" not in mgr._placement
            assert "m1" not in mgr._nodes["a"].loaded
            assert mgr.status()["models"][0]["state"] == "unloaded"
        finally:
            await mgr.shutdown()


# ── Régressions production multi-nœuds ──────────────────────────────────────────

class TestEffectiveCapacity:
    @pytest.mark.anyio
    async def test_uses_agent_effective_available_not_total_minus_used(self):
        # physical-big annonce seulement 10 GB effectifs (110 GB réservés).
        # Le calcul historique total-used l'aurait choisi à tort.
        physical_big = FakeNodeBackend(
            "physical-big", total_vram=120.0, reserved_vram=110.0
        )
        effective_fit = FakeNodeBackend(
            "effective-fit", total_vram=48.0, reserved_vram=18.0
        )
        mgr = make_manager([physical_big, effective_fit])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            assert handle._info.node_id == "effective-fit"
            assert not physical_big.load_calls
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_offline_nodes_do_not_contribute_status_capacity_or_readiness(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend], failures_threshold=1)
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")
        backend.fail_health = True
        await mgr._check_node(mgr._nodes["a"])

        status = mgr.status()
        assert status["vram_budget"]["total_gb"] == 0.0
        assert status["vram_budget"]["used_gb"] == 0.0
        assert status["vram_budget"]["available_gb"] == 0.0
        assert status["models"][0]["state"] == "unloaded"
        await mgr.shutdown()


class TestLoadFailover:
    @pytest.mark.anyio
    async def test_load_failure_retries_another_node(self):
        first = FakeNodeBackend("a", total_vram=30.0, fail_load="load refusé")
        fallback = FakeNodeBackend("b", total_vram=80.0)
        mgr = make_manager([first, fallback])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            assert handle._info.node_id == "b"
            assert len(first.load_calls) == 1
            assert len(fallback.load_calls) == 1
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_concurrent_same_model_load_is_deduplicated(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            first, second = await asyncio.gather(
                mgr.ensure_model_loaded("m1"),
                mgr.ensure_model_loaded("m1"),
            )
            assert first._info is second._info
            assert len(backend.load_calls) == 1
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_slow_load_does_not_hold_global_lock_or_block_heartbeat(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        backend.load_started = asyncio.Event()
        backend.release_load = asyncio.Event()
        load_task = asyncio.create_task(mgr.ensure_model_loaded("m1"))
        await asyncio.wait_for(backend.load_started.wait(), timeout=0.5)
        try:
            # Le heartbeat doit pouvoir acquérir _lock pendant le load réseau.
            await asyncio.wait_for(
                mgr._check_node(mgr._nodes["a"]), timeout=0.1
            )
        finally:
            backend.release_load.set()
        await load_task
        await mgr.shutdown()


class TestLoadOperations:
    @pytest.mark.anyio
    async def test_timeout_then_polling_adopts_same_operation_without_failover(self):
        first = OperationNodeBackend("a", ready_after=2)
        first.fail_initial_request = True
        fallback = OperationNodeBackend("b", ready_after=1)
        mgr = make_manager([first, fallback])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()

        assert handle._info.node_id == "a"
        assert len(first.start_requests) == 1
        assert first.operation_status_calls >= 2
        assert fallback.start_requests == []
        assert mgr._placement["m1"] == "a"

    @pytest.mark.anyio
    async def test_unknown_operation_blocks_duplicate_failover(self):
        first = OperationNodeBackend("a", ready_after=None)
        first.fail_initial_request = True
        fallback = OperationNodeBackend("b", ready_after=1)
        model = FakeModelDef("m1", 20.0)
        mgr = make_manager([first, fallback], models=[model])
        # Le registre réel impose un timeout minimal de 30 s ; réduire le
        # budget ici garde le test d'incertitude instantané.
        mgr._load_deadline_seconds = lambda *_args: 0.05
        await mgr.start_health_monitor()
        try:
            with pytest.raises(ClusterLoadUncertainError):
                await mgr.ensure_model_loaded("m1")
            assert fallback.start_requests == []
            # Toujours dans la fenêtre échéance + grâce : l'agent peut encore
            # aboutir, aucun doublon n'est lancé.
            with pytest.raises(ClusterLoadUncertainError):
                await mgr.ensure_model_loaded("m1")
            assert fallback.start_requests == []
        finally:
            await mgr.shutdown()

    # ── P0-2 : une réservation ne doit jamais bloquer le modèle à vie ─────────

    @pytest.mark.anyio
    @pytest.mark.parametrize("status", [401, 404, 422])
    async def test_post_rejection_purges_pending_and_fails_over(self, status):
        first = OperationNodeBackend("a", total_vram=30.0, ready_after=1)
        first.start_exc = NodeProtocolError("refus de l'agent", status_code=status)
        fallback = OperationNodeBackend("b", total_vram=80.0, ready_after=1)
        mgr = make_manager([first, fallback])
        await mgr.start_health_monitor()
        try:
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 2.0)
        finally:
            await mgr.shutdown()

        assert handle._info.node_id == "b"
        assert len(first.start_requests) == 1
        # Une opération jamais acceptée n'est pas pollée (elle répondrait 404).
        assert first.operation_status_calls == 0
        assert "m1" not in mgr._nodes["a"].pending_loads
        # Un refus prouve que l'agent répond : ce n'est pas une panne de nœud.
        assert mgr._nodes["a"].consecutive_failures == 0

    @pytest.mark.anyio
    @pytest.mark.parametrize("status", [408, 429, 503])
    async def test_ambiguous_post_status_still_resolves_same_operation(self, status):
        """Contrôle positif : 408/429/5xx restent incertains → même operation_id."""
        first = OperationNodeBackend("a", total_vram=30.0, ready_after=1)
        fallback = OperationNodeBackend("b", total_vram=80.0, ready_after=1)
        mgr = make_manager([first, fallback])
        original = first.start_load_model

        async def accepted_then_ambiguous(*args, **kwargs):
            await original(*args, **kwargs)
            raise NodeProtocolError("réponse ambiguë", status_code=status)

        first.start_load_model = accepted_then_ambiguous
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()
        assert handle._info.node_id == "a"
        assert first.operation_status_calls == 1
        assert fallback.start_requests == []

    @pytest.mark.anyio
    async def test_post_conflict_is_typed_purged_and_heals(self):
        first = OperationNodeBackend("a", ready_after=1)
        first.start_exc = NodeProtocolError(
            "corps-agent /models/secret-path.gguf", status_code=409
        )
        mgr = make_manager([first])
        await mgr.start_health_monitor()
        try:
            with pytest.raises(ClusterLoadConflictError) as excinfo:
                await mgr.ensure_model_loaded("m1")
            # Le corps de l'agent ne remonte pas au client.
            assert "secret-path" not in str(excinfo.value)
            assert "m1" not in mgr._nodes["a"].pending_loads
            assert first.operation_status_calls == 0

            # Guérison sans redémarrage de la gateway.
            first.start_exc = None
            handle = await mgr.ensure_model_loaded("m1")
            assert handle._info.node_id == "a"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_unknown_operation_after_grace_is_abandoned_and_fails_over(self):
        """POST perdu ET jamais enregistré : 404 tolérés pendant la grâce, puis failover."""
        first = OperationNodeBackend("a", total_vram=30.0, ready_after=1)
        first.fail_initial_request = True
        first.unknown_polls = 10**9
        fallback = OperationNodeBackend("b", total_vram=80.0, ready_after=1)
        mgr = make_manager([first, fallback])
        mgr._operation_grace_seconds = 0.3
        await mgr.start_health_monitor()
        try:
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 2.0)
        finally:
            await mgr.shutdown()

        assert handle._info.node_id == "b"
        assert first.operation_status_calls >= 2, "404 tolérés pendant la grâce"
        assert "m1" not in mgr._nodes["a"].pending_loads

    @pytest.mark.anyio
    async def test_unknown_operation_within_grace_adopts_late_registration(self):
        """Le POST était encore en vol : le 404 initial ne déclenche aucun doublon."""
        first = OperationNodeBackend("a", total_vram=30.0, ready_after=2)
        first.fail_initial_request = True
        first.unknown_polls = 1
        fallback = OperationNodeBackend("b", total_vram=80.0, ready_after=1)
        mgr = make_manager([first, fallback])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()

        assert handle._info.node_id == "a"
        assert len(first.start_requests) == 1
        assert fallback.start_requests == []

    @pytest.mark.anyio
    async def test_acknowledged_operation_lost_by_agent_fails_over_immediately(self):
        """Opération acceptée puis inconnue (agent redémarré) : pas d'attente de grâce."""
        first = OperationNodeBackend("a", total_vram=30.0, ready_after=None)
        first.unknown_polls = 10**9
        fallback = OperationNodeBackend("b", total_vram=80.0, ready_after=1)
        mgr = make_manager([first, fallback])
        assert mgr._operation_grace_seconds >= 10  # la grâce par défaut n'est pas attendue
        await mgr.start_health_monitor()
        try:
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 2.0)
        finally:
            await mgr.shutdown()

        assert handle._info.node_id == "b"
        assert first.operation_status_calls == 1
        assert "m1" not in mgr._nodes["a"].pending_loads

    @pytest.mark.anyio
    async def test_pending_on_offline_node_is_purged_and_replaced(self):
        first = OperationNodeBackend("a", total_vram=30.0, ready_after=None)
        first.fail_initial_request = True
        fallback = OperationNodeBackend("b", total_vram=80.0, ready_after=1)
        mgr = make_manager([first, fallback], failures_threshold=1)
        mgr._load_deadline_seconds = lambda *_args: 0.05
        await mgr.start_health_monitor()
        try:
            with pytest.raises(ClusterLoadUncertainError):
                await mgr.ensure_model_loaded("m1")
            assert "m1" in mgr._nodes["a"].pending_loads

            first.fail_health = True
            await mgr._check_node(mgr._nodes["a"])
            assert mgr._nodes["a"].online is False

            handle = await mgr.ensure_model_loaded("m1")
            assert handle._info.node_id == "b"
            assert "m1" not in mgr._nodes["a"].pending_loads
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_uncertain_pending_expires_and_model_heals_elsewhere(self):
        """Agent figé en « loading » : au-delà de échéance + grâce, la réservation tombe."""
        first = OperationNodeBackend("a", total_vram=30.0, ready_after=None)
        first.fail_initial_request = True
        fallback = OperationNodeBackend("b", total_vram=80.0, ready_after=1)
        mgr = make_manager([first, fallback])
        mgr._load_deadline_seconds = lambda *_args: 0.05
        mgr._operation_grace_seconds = 0.1
        await mgr.start_health_monitor()
        try:
            with pytest.raises(ClusterLoadUncertainError):
                await mgr.ensure_model_loaded("m1")
            assert fallback.start_requests == []

            await asyncio.sleep(0.2)
            handle = await asyncio.wait_for(mgr.ensure_model_loaded("m1"), 2.0)
            assert handle._info.node_id == "b"
            assert "m1" not in mgr._nodes["a"].pending_loads
            # Une seule opération sur a : la réservation expirée n'est pas relancée.
            assert len(first.start_requests) == 1
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_model_specific_deadline_is_sent_to_agent(self):
        backend = OperationNodeBackend("a", ready_after=1)
        model = FakeModelDef("m1", 20.0)
        model.load_timeout_seconds = 37
        mgr = make_manager([backend], models=[model])
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
        finally:
            await mgr.shutdown()

        request = backend.start_requests[0]
        assert request["deployment_digest"] == deployment_digest(model.to_dict())
        assert request["generation_id"]
        assert request["operation_id"]
        assert request["deadline_seconds"] == 47.0


class TestContinuousReconciliation:
    @pytest.mark.anyio
    async def test_heartbeat_removes_model_that_crashed_on_node(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")

        backend._loaded.pop("m1")  # llama-server crash entre deux heartbeats
        await mgr._check_node(mgr._nodes["a"])

        assert "m1" not in mgr._placement
        assert "m1" not in mgr._nodes["a"].loaded
        await mgr.shutdown()

    @pytest.mark.anyio
    async def test_returned_duplicate_is_accounted_evictable_and_not_primary(self):
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0)
        models = [FakeModelDef("m1", 20.0), FakeModelDef("m2", 40.0)]
        mgr = make_manager([a, b], models=models, failures_threshold=1)
        await mgr.start_health_monitor()
        try:
            await mgr.ensure_model_loaded("m1")
            assert mgr._placement["m1"] == "a"

            a.fail_health = True
            await mgr._check_node(mgr._nodes["a"])
            await mgr.ensure_model_loaded("m1")
            assert mgr._placement["m1"] == "b"

            # a revient avec son ancienne copie : elle reste dans l'inventaire
            # (VRAM non fantôme), mais ne vole pas le placement sain sur b.
            a.fail_health = False
            await mgr._check_node(mgr._nodes["a"])
            assert "m1" in mgr._nodes["a"].loaded
            assert mgr._placement["m1"] == "b"

            # m2 requiert l'éviction de la copie sur a. Cette éviction d'un
            # doublon ne doit surtout pas supprimer le placement primaire b.
            await mgr.ensure_model_loaded("m2")
            assert "m1" in a.unload_calls
            assert mgr._placement["m1"] == "b"
            assert "m1" in mgr._nodes["b"].loaded
        finally:
            await mgr.shutdown()


class TestHeartbeatProtocolFailures:
    @pytest.mark.anyio
    async def test_protocol_errors_apply_offline_threshold(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend], failures_threshold=2)
        await mgr.start_health_monitor()
        backend.health_exc = NodeProtocolError("schema invalide")

        await mgr._check_node(mgr._nodes["a"])
        assert mgr._nodes["a"].online is True
        await mgr._check_node(mgr._nodes["a"])
        assert mgr._nodes["a"].online is False
        await mgr.shutdown()


class TestActiveRequestSafety:
    @pytest.mark.anyio
    async def test_cluster_never_evicts_pinned_model(self, monkeypatch):
        # Refus immédiat attendu : queue d'admission désactivée (COR-019).
        monkeypatch.setattr(settings, "capacity_queue_enabled", False)
        backend = FakeNodeBackend("a", total_vram=48.0)
        models = [FakeModelDef("old", 40.0), FakeModelDef("new", 40.0)]
        mgr = make_manager([backend], models=models)
        await mgr.start_health_monitor()
        handle = await mgr.ensure_model_loaded("old")
        handle.pin()
        try:
            with pytest.raises(RuntimeError, match="pinnés"):
                await mgr.ensure_model_loaded("new")
            assert "old" not in backend.unload_calls
        finally:
            handle.unpin()
            await mgr.shutdown()


class TestDataPlaneFailureFeedback:
    @pytest.mark.anyio
    async def test_failure_invalidates_current_handle_and_stale_report_is_safe(self):
        a = FakeNodeBackend("a", total_vram=30.0)
        b = FakeNodeBackend("b", total_vram=80.0)
        mgr = make_manager([a, b])
        await mgr.start_health_monitor()
        try:
            old = await mgr.ensure_model_loaded("m1")
            assert old._info.node_id == "a"
            await old.report_backend_failure()
            # Un heartbeat/status control-plane READY ne prouve pas que le port
            # data-plane est joignable et ne doit pas republier a.
            await mgr._check_node(mgr._nodes["a"])
            assert "m1" not in mgr._placement
            assert "m1" in mgr._nodes["a"].suspect_models
            replacement = await mgr.ensure_model_loaded("m1")
            assert replacement._info.node_id == "b"

            # Un signal tardif de l'ancien handle ne touche pas le nouveau.
            await old.report_backend_failure()
            assert mgr._placement["m1"] == "b"
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_suspect_is_retried_when_healthy_alternative_has_no_capacity(self):
        primary = FakeNodeBackend("a", total_vram=30.0)
        too_small = FakeNodeBackend("b", total_vram=10.0)
        mgr = make_manager([primary, too_small])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            await handle.report_backend_failure()
            recovered = await mgr.ensure_model_loaded("m1")

            assert recovered._info.node_id == "a"
            assert len(primary.load_calls) == 2
            assert not too_small.load_calls
            assert "m1" not in mgr._nodes["a"].suspect_models
        finally:
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_single_node_recovers_and_idempotent_reload_keeps_accounting(self):
        backend = FakeNodeBackend("a", total_vram=48.0)
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        try:
            handle = await mgr.ensure_model_loaded("m1")
            before = mgr._nodes["a"].last_health
            await handle.report_backend_failure()
            recovered = await mgr.ensure_model_loaded("m1")
            after = mgr._nodes["a"].last_health

            assert recovered._info.node_id == "a"
            assert len(backend.load_calls) == 2
            assert after.used_vram_gb == before.used_vram_gb
            assert after.available_vram_gb == before.available_vram_gb
        finally:
            await mgr.shutdown()


class TestGracefulShutdown:
    @pytest.mark.anyio
    async def test_runtime_unload_all_keeps_manager_reusable(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")

        await mgr.unload_all_models()
        assert "m1" not in mgr._placement
        assert mgr._monitor_task is not None and not mgr._monitor_task.done()

        recovered = await mgr.ensure_model_loaded("m1")
        assert recovered._info.node_id == "a"
        assert len(backend.load_calls) == 2
        await mgr.shutdown()

    @pytest.mark.anyio
    async def test_runtime_unload_all_reports_partial_failure_and_keeps_failed_state(self):
        a = FakeNodeBackend("a", total_vram=48.0)
        b = FakeNodeBackend("b", total_vram=48.0)
        models = [FakeModelDef("m1", 40.0), FakeModelDef("m2", 40.0)]
        mgr = make_manager([a, b], models=models)
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")
        await mgr.ensure_model_loaded("m2")
        b.fail_unload_all = True

        with pytest.raises(RuntimeError, match="Unload-all incomplet"):
            await mgr.unload_all_models()

        assert "m1" not in mgr._nodes["a"].loaded
        assert mgr._placement.get("m2") == "b"
        assert "m2" in mgr._nodes["b"].loaded
        b.fail_unload_all = False
        await mgr.shutdown()

    @pytest.mark.anyio
    async def test_runtime_unload_all_refuses_active_request(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        handle = await mgr.ensure_model_loaded("m1")
        handle.pin()
        try:
            with pytest.raises(RuntimeError, match="requêtes actives"):
                await mgr.unload_all_models()
            assert backend.unload_all_called is False
            assert mgr._placement["m1"] == "a"
        finally:
            handle.unpin()
            await mgr.shutdown()

    @pytest.mark.anyio
    async def test_default_shutdown_preserves_hot_remote_models(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")
        await mgr.shutdown()

        assert backend.unload_all_called is False
        assert "m1" in backend._loaded

    @pytest.mark.anyio
    async def test_explicit_destructive_shutdown_unloads_nodes(self):
        backend = FakeNodeBackend("a")
        mgr = make_manager([backend])
        await mgr.start_health_monitor()
        await mgr.ensure_model_loaded("m1")
        await mgr.shutdown(unload_nodes=True)

        assert backend.unload_all_called is True
        assert backend._loaded == {}


@pytest.mark.anyio
async def test_admission_rechecks_enabled_after_waiting_for_model_lock():
    """Un rollback gagné pendant l'attente du lock interdit tout nouveau load."""
    backend = FakeNodeBackend("a")
    model = FakeModelDef("m1", 20.0, enabled=True)
    mgr = make_manager([backend], models=[model])
    lock = mgr._model_locks.setdefault("m1", asyncio.Lock())
    await lock.acquire()
    task = asyncio.create_task(mgr.ensure_model_loaded("m1"))
    await asyncio.sleep(0)

    model.enabled = False
    lock.release()

    with pytest.raises(PermissionError):
        await task
    assert backend.load_calls == []
