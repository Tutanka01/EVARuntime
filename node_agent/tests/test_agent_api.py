"""
Tests de l'API et du cycle de vie HTTP de `node_agent/main.py`.

Regroupe les tests historiques de test_main, test_agent_hardening,
test_definition_error_privacy et test_protocol_version :

- authentification, health, métriques et cycle de vie de `_AgentState` ;
- durcissement (ordre de réutilisation des ports, bordures du middleware,
  chargements en vol, processus llama-server mort) ;
- SEC-020 : aucun chemin du nœud dans les 422 « Définition de modèle invalide » ;
- annonce de la version produit et du protocole.

Aucun vrai llama-server n'est lancé : ServerManager est remplacé par
`FakeServerManager` (cf. helpers.py). Les scénarios asynchrones utilisent
`asyncio.run(...)` dans des fonctions de test synchrones normales.
"""
from __future__ import annotations

import asyncio
import logging
import tempfile
import threading
import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from cluster.node_protocol import LoadRequest, NODE_PROTOCOL_VERSION, deployment_digest
from helpers import (
    FakeServerManager,
    _reset_fake_manager_failures,  # noqa: F401 — fixture autouse
    load_and_wait,
    make_model_dict,
)
from server_manager import ModelState
from version import VERSION

SECRET = "s3cret-fort-de-test-assez-long-123"
AUTH = {"Authorization": f"Bearer {SECRET}"}

# SEC-020 : secret dédié aux tests de confidentialité des erreurs.
SEC020_SECRET = "s3cret-fort-de-test-sec020-0123456789"
# Hors de /models et du répertoire temporaire autorisés par conftest.py.
OUTSIDE_DIR = "/srv/eva-sec020-arbo-privee"
OUTSIDE_GGUF = f"{OUTSIDE_DIR}/modele-secret.gguf"


@pytest.fixture
def state(monkeypatch) -> "main._AgentState":
    """
    Construit une _AgentState fraîche avec ServerManager patché — AVANT la
    construction, comme recommandé pour éviter toute fuite vers le vrai
    ServerManager (qui, lui, lancerait un vrai sous-processus).
    """
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)
    return main._AgentState()


# ── Authentification (require_agent_secret via TestClient) ──────────────────

class TestAuthentication:
    def test_placeholder_secret_rejects_any_bearer_503(self, monkeypatch):
        """Secret laissé au placeholder CHANGE_ME_* → fail-closed, 503 systématique."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        assert main.settings.agent_secret_is_placeholder() is True

        creds = type("Credentials", (), {"credentials": "whatever-random-token"})()
        with pytest.raises(HTTPException) as exc_info:
            main.require_agent_secret(creds)
        assert exc_info.value.status_code == 503

    def test_placeholder_secret_rejects_even_without_header(self, monkeypatch):
        """Sans en-tête Authorization du tout : HTTPBearer(auto_error=True) refuse
        en 401 avant même d'atteindre require_agent_secret (comportement FastAPI
        documenté, pas un bug de l'agent) — jamais un 200 silencieux."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "agent_secret", "a" * 32)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        with TestClient(main.app) as client:
            resp = client.get("/agent/health")
        assert resp.status_code == 401

    def test_configured_secret_wrong_bearer_401(self, monkeypatch):
        """Secret fort configuré + mauvais token → 401 (pas 503, pas d'auth silencieuse)."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "agent_secret", "s3cret-fort-de-test-assez-long-123")
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        assert main.settings.agent_secret_is_placeholder() is False

        with TestClient(main.app) as client:
            resp = client.get(
                "/agent/health",
                headers={"Authorization": "Bearer mauvais-token"},
            )
        assert resp.status_code == 401

    def test_configured_secret_correct_bearer_200(self, monkeypatch):
        """Secret fort + bon token → 200 et un NodeHealth cohérent avec la config."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "agent_secret", "s3cret-fort-de-test-assez-long-123")
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)

        with TestClient(main.app) as client:
            resp = client.get(
                "/agent/health",
                headers={"Authorization": "Bearer s3cret-fort-de-test-assez-long-123"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["total_vram_gb"] == main.settings.total_vram_gb
        assert body["used_vram_gb"] == 0.0
        assert body["loaded_model_ids"] == []
        assert body["free_ports"] == main.settings.max_loaded_models


# ── Cycle de vie de _AgentState (asyncio.run, pas de vrai sous-processus) ───

class TestAgentStateLoadUnload:
    def test_load_already_ready_returns_already_loaded(self, state):
        """Un modèle déjà READY/LOADING est renvoyé tel quel — pas de second lancement."""
        model_dict = make_model_dict("already-ready")

        async def scenario():
            first = await load_and_wait(state, model_dict)
            # Second appel : le manager existe déjà et est READY.
            second = await load_and_wait(state, model_dict)
            return first, second

        first, second = asyncio.run(scenario())

        assert first.already_loaded is False
        assert second.already_loaded is True
        assert second.model_id == "already-ready"
        assert second.port == first.port
        # Un seul manager créé au total pour ce modèle.
        assert len(state._managers) == 1

    def test_load_loading_state_also_short_circuits(self, state):
        """already_loaded=True aussi quand l'état existant est LOADING (pas seulement READY)."""
        model_dict = make_model_dict("loading-model")

        async def scenario():
            await load_and_wait(state, model_dict)
            # Forcer artificiellement l'état à LOADING pour simuler une requête
            # concurrente arrivée pendant un chargement en cours.
            mgr = state._managers["loading-model"]
            mgr.state = ModelState.LOADING
            return await load_and_wait(state, model_dict)

        second = asyncio.run(scenario())
        assert second.already_loaded is True

    def test_port_pool_exhaustion_raises_503(self, state):
        """Charger max_loaded_models modèles épuise le pool ; un de plus → 503."""
        max_models = main.settings.max_loaded_models

        async def scenario():
            for i in range(max_models):
                await load_and_wait(state, make_model_dict(f"model-{i}", vram_gb=0.1))
            # Un modèle supplémentaire : plus aucun port disponible.
            with pytest.raises(HTTPException) as exc_info:
                await load_and_wait(state, make_model_dict("one-too-many", vram_gb=0.1))
            return exc_info.value

        exc = asyncio.run(scenario())
        assert exc.status_code == 503
        assert "port" in exc.detail.lower()

    def test_insufficient_vram_raises_503(self, state):
        """vram_gb du modèle > budget net disponible → 503, pas de crash serveur."""
        huge_vram = main.settings.effective_vram_budget_gb() + 1000.0
        model_dict = make_model_dict("modele-enorme", vram_gb=huge_vram)

        async def scenario():
            with pytest.raises(HTTPException) as exc_info:
                await load_and_wait(state, model_dict)
            return exc_info.value

        exc = asyncio.run(scenario())
        assert exc.status_code == 503
        assert "vram" in exc.detail.lower()
        # Aucun port ne doit avoir été consommé par cette tentative avortée.
        assert len(state._port_pool) == main.settings.max_loaded_models

    def test_failed_load_releases_port_and_manager_raises_500(self, state):
        """
        Échec de ensure_loaded() (fake) → le port ET le manager sont libérés
        (pas de fuite de port), et l'agent lève une HTTPException 500.
        """
        model_id = "modele-qui-echoue"
        FakeServerManager.FAIL_LOAD.add(model_id)
        model_dict = make_model_dict(model_id)

        async def scenario():
            with pytest.raises(HTTPException) as exc_info:
                await load_and_wait(state, model_dict)
            return exc_info.value

        exc = asyncio.run(scenario())
        assert exc.status_code == 500
        assert "chargement" in exc.detail.lower()

        # Pas de fuite : le manager a été retiré et le port rendu au pool.
        assert model_id not in state._managers
        assert model_id not in state._allocated_ports
        assert len(state._port_pool) == main.settings.max_loaded_models

        # Un rechargement ultérieur (sans le flag d'échec) doit redevenir possible,
        # preuve que le port a bien été rendu utilisable.
        FakeServerManager.FAIL_LOAD.discard(model_id)

        async def retry():
            return await load_and_wait(state, model_dict)

        result = asyncio.run(retry())
        assert result.already_loaded is False

    def test_unload_not_loaded_returns_unloaded_false(self, state):
        """unload() sur un modèle jamais chargé → UnloadResponse(unloaded=False)."""
        resp = asyncio.run(state.unload("jamais-charge"))
        assert resp.unloaded is False
        assert resp.model_id == "jamais-charge"
        assert resp.freed_vram_gb == 0.0

    def test_unload_loaded_model_frees_port(self, state):
        """unload() d'un modèle chargé libère bien son port dans le pool."""
        model_dict = make_model_dict("a-decharger", vram_gb=2.0)

        async def scenario():
            await load_and_wait(state, model_dict)
            ports_before = len(state._port_pool)
            resp = await state.unload("a-decharger")
            return resp, ports_before

        resp, ports_before = asyncio.run(scenario())
        assert resp.unloaded is True
        assert resp.freed_vram_gb == 2.0
        assert len(state._port_pool) == ports_before + 1
        assert "a-decharger" not in state._managers

    def test_concurrent_loads_share_one_manager_and_wait_until_ready(self, state):
        model_id = "concurrent-load"

        async def scenario():
            gate = asyncio.Event()
            FakeServerManager.LOAD_GATES[model_id] = gate
            first_task = asyncio.create_task(load_and_wait(state, make_model_dict(model_id)))
            while (
                model_id not in state._managers
                or state._managers[model_id].state != ModelState.LOADING
            ):
                await asyncio.sleep(0)

            second_task = asyncio.create_task(load_and_wait(state, make_model_dict(model_id)))
            await asyncio.sleep(0.01)
            assert not first_task.done()
            assert not second_task.done()
            gate.set()
            return await asyncio.gather(first_task, second_task)

        first, second = asyncio.run(scenario())

        assert first.already_loaded is False
        # Le second appel s'accroche au chargement actif sans attendre le
        # verrou du modèle : il suit la même opération, pas un « déjà chargé ».
        assert second.already_loaded is False
        assert first.port == second.port
        assert FakeServerManager.ENSURE_CALLS[model_id] == 1
        assert len(FakeServerManager.INSTANCES) == 1
        assert len(state._managers) == 1
        assert len(state._port_pool) == main.settings.max_loaded_models - 1

    def test_load_waits_for_concurrent_unload_without_port_corruption(self, state):
        model_id = "unload-load-race"

        async def scenario():
            first = await load_and_wait(state, make_model_dict(model_id))
            old_manager = state._managers[model_id]
            gate = asyncio.Event()
            FakeServerManager.UNLOAD_GATES[model_id] = gate

            unload_task = asyncio.create_task(state.unload(model_id))
            while old_manager.state != ModelState.UNLOADING:
                await asyncio.sleep(0)

            reload_task = asyncio.create_task(load_and_wait(state, make_model_dict(model_id)))
            await asyncio.sleep(0.01)
            assert not reload_task.done()
            assert state._managers[model_id] is old_manager
            assert len(state._allocated_ports) == 1

            gate.set()
            unload_response = await unload_task
            reload_response = await reload_task
            return first, old_manager, unload_response, reload_response

        first, old_manager, unloaded, reloaded = asyncio.run(scenario())

        assert unloaded.unloaded is True
        assert reloaded.already_loaded is False
        # Pool FIFO à plusieurs ports : le port libéré passe en dernier.
        assert reloaded.port != first.port
        assert first.port in state._port_pool
        assert state._managers[model_id] is not old_manager
        assert len(FakeServerManager.INSTANCES) == 2
        assert len(state._allocated_ports) == 1
        assert reloaded.port not in state._port_pool
        assert len(state._port_pool) == main.settings.max_loaded_models - 1
        assert len(state._port_pool) == len(set(state._port_pool))


class TestLoadOperations:
    def test_http_load_returns_202_and_status_can_be_polled(self, monkeypatch):
        """Le POST ne bloque pas sur un contrôle d'artefact lent."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main, "_validate_model_files", lambda model: None)
        secret = "s3cret-fort-de-test-123456789-xyz"
        monkeypatch.setattr(main.settings, "agent_secret", secret)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        release = threading.Event()

        async def slow_attestation(_model):
            await asyncio.to_thread(release.wait, 2.0)

        monkeypatch.setattr(main, "attest_model_artifacts", slow_attestation)
        model = make_model_dict("http-operation")
        model["sha256"] = "a" * 64
        digest = deployment_digest(model)
        payload = {
            "model": model,
            "deployment_digest": digest,
            "generation_id": "generation-http",
            "operation_id": "operation-http",
            "deadline_seconds": 5.0,
        }
        with TestClient(main.app) as client:
            accepted = client.post(
                "/agent/models/load",
                json=payload,
                headers={"Authorization": f"Bearer {secret}"},
            )
            assert accepted.status_code == 202, accepted.text
            status = client.get(
                "/agent/operations/operation-http",
                headers={"Authorization": f"Bearer {secret}"},
            )
            assert status.status_code == 200, status.text
            assert status.json()["state"] == "loading"
            assert status.json()["progress"] < 1.0
            release.set()

    def test_start_returns_before_slow_attestation_and_is_idempotent(self, state, monkeypatch):
        """CLU-005 : le POST est accepté avant le hash et le polling observe la même op."""
        model = make_model_dict("slow-attestation")
        model["sha256"] = "a" * 64
        entered = asyncio.Event()
        release = asyncio.Event()

        async def slow_attestation(_model):
            entered.set()
            await release.wait()

        monkeypatch.setattr(main, "attest_model_artifacts", slow_attestation)

        async def scenario():
            digest = deployment_digest(model)
            first = await state.start_load(
                model,
                deployment_digest=digest,
                generation_id="generation-1",
                operation_id="operation-1",
                deadline_seconds=5.0,
            )
            await entered.wait()
            status = await state.operation_status("operation-1")
            second = await state.start_load(
                model,
                deployment_digest=digest,
                generation_id="generation-1",
                operation_id="operation-1",
                deadline_seconds=5.0,
            )
            release.set()
            await state._operations["operation-1"].task
            ready = await state.operation_status("operation-1")
            return first, status, second, ready

        first, status, second, ready = asyncio.run(scenario())
        assert first.state == "accepted"
        assert status.state == "loading"
        assert 0.0 <= status.progress < 1.0
        assert second.operation_id == first.operation_id
        assert ready.state == "ready"
        assert ready.generation_id == "generation-1"
        assert len(state._operations) == 1

    def test_changed_digest_cannot_return_already_loaded(self, state):
        model = make_model_dict("generation-conflict")
        digest = deployment_digest(model)

        async def scenario():
            first = await load_and_wait(state, 
                model,
                deployment_digest=digest,
                generation_id="generation-old",
                operation_id="operation-old",
            )
            changed = dict(model)
            changed["vram_gb"] = 2.0
            with pytest.raises(HTTPException) as caught:
                await load_and_wait(state, 
                    changed,
                    deployment_digest=deployment_digest(changed),
                    generation_id="generation-new",
                    operation_id="operation-new",
                )
            return first, caught.value

        first, exc = asyncio.run(scenario())
        assert first.already_loaded is False
        assert exc.status_code == 409
        assert "autre" in exc.detail

    def test_deadline_releases_manager_and_keeps_terminal_result(self, state):
        model_id = "deadline-model"
        gate = asyncio.Event()
        FakeServerManager.LOAD_GATES[model_id] = gate
        model = make_model_dict(model_id)

        async def scenario():
            digest = deployment_digest(model)
            accepted = await state.start_load(
                model,
                deployment_digest=digest,
                generation_id="generation-deadline",
                operation_id="operation-deadline",
                deadline_seconds=0.05,
            )
            await state._operations["operation-deadline"].task
            status = await state.operation_status("operation-deadline")
            return accepted, status

        accepted, status = asyncio.run(scenario())
        assert accepted.state == "accepted"
        assert status.state == "deadline_exceeded"
        assert model_id not in state._managers
        assert len(state._port_pool) == main.settings.max_loaded_models

    def test_terminal_operation_ttl_starts_at_completion(self, state):
        """Une opération lente reste observable pendant sa rétention terminale."""
        model = make_model_dict("retained-operation")

        async def scenario():
            digest = deployment_digest(model)
            await load_and_wait(state, 
                model,
                deployment_digest=digest,
                generation_id="generation-retained",
                operation_id="operation-retained",
            )
            operation = state._operations["operation-retained"]
            # La création est ancienne, mais l'opération vient de se terminer.
            operation.created_at = (
                time.monotonic() - main._OPERATION_RETENTION_SECONDS - 100.0
            )
            operation.completed_at = time.monotonic()
            retained = await state.operation_status("operation-retained")

            # Elle est supprimée une fois le délai calculé depuis la fin dépassé.
            operation.completed_at = (
                time.monotonic() - main._OPERATION_RETENTION_SECONDS - 1.0
            )
            with pytest.raises(HTTPException) as caught:
                await state.operation_status("operation-retained")
            return retained, caught.value

        retained, exc = asyncio.run(scenario())
        assert retained.state == "ready"
        assert exc.status_code == 404


class TestModelFilesFailFast:
    def test_missing_gguf_is_422_before_port_reservation(self, monkeypatch, tmp_path):
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        state = main._AgentState()
        model = make_model_dict("missing-gguf")
        model["path"] = str(tmp_path / "missing.gguf")

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(load_and_wait(state, model))

        assert exc_info.value.status_code == 422
        assert "introuvable" in exc_info.value.detail
        assert len(state._port_pool) == main.settings.max_loaded_models

    def test_unreadable_gguf_is_422_before_manager_creation(self, monkeypatch, tmp_path):
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        state = main._AgentState()
        gguf = tmp_path / "unreadable.gguf"
        gguf.write_bytes(b"test")
        monkeypatch.setattr(main.os, "access", lambda path, mode: False)
        model = make_model_dict("unreadable-gguf")
        model["path"] = str(gguf)

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(load_and_wait(state, model))

        assert exc_info.value.status_code == 422
        assert "non lisible" in exc_info.value.detail
        assert FakeServerManager.INSTANCES == []

    def test_missing_mmproj_is_422_before_port_reservation(self, monkeypatch, tmp_path):
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        state = main._AgentState()
        gguf = tmp_path / "vision.gguf"
        gguf.write_bytes(b"model")
        model = make_model_dict("missing-mmproj")
        model.update(
            {
                "path": str(gguf),
                "capabilities": ["text_generation", "vision"],
                "mmproj_path": str(tmp_path / "missing-mmproj.gguf"),
            }
        )

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(load_and_wait(state, model))

        assert exc_info.value.status_code == 422
        assert "projecteur multimodal" in exc_info.value.detail
        assert len(state._port_pool) == main.settings.max_loaded_models


class TestAgentMetrics:
    """Endpoint additif /agent/metrics + méthode _AgentState.agent_metrics()."""

    def test_metrics_empty_when_no_ready_model(self, state):
        """Aucun modèle READY → dict vide, sans I/O réseau ni exception."""
        result = asyncio.run(state.agent_metrics())
        assert result == {}

    def test_metrics_client_ignore_les_proxies_d_environnement(self):
        """
        La collecte interroge llama-server en HTTP avec INTERNAL_API_KEY : un
        HTTP_PROXY/ALL_PROXY d'environnement ne doit jamais recevoir la clé.
        """
        client = main._build_llama_metrics_client()
        try:
            assert client._trust_env is False
        finally:
            asyncio.run(client.aclose())

    def test_metrics_endpoint_requires_secret(self, monkeypatch):
        """Sans en-tête Authorization → 401 (HTTPBearer auto_error)."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "agent_secret", "a" * 32)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        with TestClient(main.app) as client:
            resp = client.get("/agent/metrics")
        assert resp.status_code == 401

    def test_metrics_endpoint_ok_empty_with_secret(self, monkeypatch):
        """Secret fort + bon token, aucun modèle chargé → 200 {}."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "agent_secret", "s3cret-fort-de-test-assez-long-123")
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        with TestClient(main.app) as client:
            resp = client.get(
                "/agent/metrics",
                headers={"Authorization": "Bearer s3cret-fort-de-test-assez-long-123"},
            )
        assert resp.status_code == 200
        assert resp.json() == {}


class TestLoadResponseUrl:
    def test_llama_url_uses_configured_host_and_allocated_port(self, state):
        """
        LoadResponse.llama_url = http://{llama_server_host}:{port}. Documente
        que l'agent ne fait AUCUNE validation d'hôte ici : c'est l'orchestrateur
        (RemoteNodeClient) qui reconstruit/valide cette URL contre le vrai hôte
        du nœud (cf. gateway/tests/test_node_client.py::TestRemoteClientTrustedLlamaUrl).
        """
        model_dict = make_model_dict("url-test")
        resp = asyncio.run(load_and_wait(state, model_dict))

        expected_port = resp.port
        assert resp.llama_url == f"http://{main.settings.llama_server_host}:{expected_port}"

    def test_agent_disables_blind_idle_unload(self, state):
        asyncio.run(load_and_wait(state, make_model_dict("cluster-lifecycle")))
        assert state._managers["cluster-lifecycle"].idle_unload_enabled is False

    def test_llama_url_brackets_ipv6_bind_host(self, state, monkeypatch):
        monkeypatch.setattr(main.settings, "llama_server_host", "::")
        resp = asyncio.run(load_and_wait(state, make_model_dict("ipv6-url")))

        assert resp.llama_url == f"http://[::]:{resp.port}"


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


# ── SEC-020 : les 422 ne divulguent aucun chemin ─────────────────────────────


def _allowed_dir_strings() -> list[str]:
    """Répertoires autorisés de l'agent, bruts et tels que le registre les cite."""
    state = main._AgentState()
    values = {str(d) for d in state._validator._allowed_dirs}
    values.update(main.settings.allowed_model_dirs_list())
    return sorted(values)


def _assert_no_node_path(detail: str) -> None:
    assert OUTSIDE_DIR not in detail
    assert "eva-sec020-arbo-privee" not in detail
    assert "modele-secret" not in detail
    for allowed in _allowed_dir_strings():
        assert allowed not in detail, allowed
    assert "Répertoires autorisés" not in detail


def _post_load(monkeypatch, model_dict: dict, operation_id: str):
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    # Liste de classe partagée avec les autres fichiers : repartir de zéro pour
    # que « aucun llama-server créé » ne dépende pas de l'ordre des tests.
    monkeypatch.setattr(FakeServerManager, "INSTANCES", [])
    monkeypatch.setattr(main.settings, "agent_secret", SEC020_SECRET)
    monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
    req = LoadRequest(
        model=model_dict,
        deployment_digest=deployment_digest(model_dict),
        generation_id=f"gen-{operation_id}",
        operation_id=operation_id,
        deadline_seconds=30.0,
    )
    with TestClient(main.app) as client:
        return client.post(
            "/agent/models/load",
            json=req.model_dump(),
            headers={"Authorization": f"Bearer {SEC020_SECRET}"},
        )


@pytest.mark.parametrize(
    ("field", "model_dict"),
    [
        (
            "path",
            {"id": "sec020-path", "path": OUTSIDE_GGUF, "vram_gb": 1.0},
        ),
        (
            "mmproj_path",
            {
                "id": "sec020-mmproj",
                "path": "/models/principal.gguf",
                "mmproj_path": f"{OUTSIDE_DIR}/mmproj-secret.gguf",
                "capabilities": ["text_generation", "vision"],
                "vram_gb": 1.0,
            },
        ),
        (
            "speculative.draft_path",
            {
                "id": "sec020-draft",
                "path": "/models/principal.gguf",
                "vram_gb": 1.0,
                "speculative": {
                    "type": "draft",
                    "draft_path": f"{OUTSIDE_DIR}/draft-secret.gguf",
                },
            },
        ),
    ],
)
def test_path_outside_allowed_dirs_returns_422_without_any_path(
    monkeypatch, field, model_dict
):
    resp = _post_load(monkeypatch, model_dict, f"op-sec020-{model_dict['id']}")

    assert resp.status_code == 422, resp.text
    detail = resp.json()["detail"]
    # Contrôle positif : le refus nomme le modèle, le champ et la règle violée.
    assert detail.startswith("Définition de modèle invalide : ")
    assert f"[{model_dict['id']}] {field} refusé" in detail
    assert "ALLOWED_MODEL_DIRS" in detail
    _assert_no_node_path(detail)
    assert "-secret" not in detail
    assert FakeServerManager.INSTANCES == []


@pytest.mark.parametrize(
    ("raw_path", "rule"),
    [
        ("relatif/modele-secret.gguf", "doit être un chemin absolu"),
        (f"{OUTSIDE_DIR}/modele-secret.bin", "doit pointer vers un fichier .gguf"),
    ],
)
def test_malformed_path_returns_rule_without_echoing_it(monkeypatch, raw_path, rule):
    model_dict = {"id": "sec020-forme", "path": raw_path, "vram_gb": 1.0}
    resp = _post_load(monkeypatch, model_dict, "op-sec020-forme")

    assert resp.status_code == 422, resp.text
    detail = resp.json()["detail"]
    assert f"[sec020-forme] path {rule}" in detail  # contrôle positif
    assert raw_path not in detail
    assert "modele-secret" not in detail


def test_non_string_path_is_not_echoed(monkeypatch):
    """Une liste de chemins n'est pas recopiée par le message de type."""
    model_dict = {"id": "sec020-type", "path": [OUTSIDE_GGUF], "vram_gb": 1.0}
    state = main._AgentState()

    with pytest.raises(HTTPException) as caught:
        state._parse_model(model_dict)

    assert caught.value.status_code == 422
    detail = caught.value.detail
    assert "[sec020-type] path doit être une chaîne" in detail  # contrôle positif
    _assert_no_node_path(detail)


def test_full_diagnostic_stays_in_agent_log(caplog):
    state = main._AgentState()
    model_dict = {"id": "sec020-journal", "path": OUTSIDE_GGUF, "vram_gb": 1.0}

    with caplog.at_level(logging.WARNING, logger=main.log.name):
        with pytest.raises(HTTPException) as caught:
            state._parse_model(model_dict)

    _assert_no_node_path(caught.value.detail)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    # Ce que la réponse HTTP retire, l'opérateur du nœud le retrouve ici.
    assert OUTSIDE_GGUF in logged
    assert "Répertoires autorisés" in logged
    assert str(state._validator._allowed_dirs[0]) in logged


def test_path_free_validation_message_is_kept_verbatim():
    """Le masquage ne doit pas appauvrir les refus utiles (ctx_size, etc.)."""
    state = main._AgentState()
    model_dict = {
        "id": "sec020-ctx",
        "path": "/models/principal.gguf",
        "vram_gb": 1.0,
        "llama_params": {"ctx_size": 64},
    }

    with pytest.raises(HTTPException) as caught:
        state._parse_model(model_dict)

    assert caught.value.status_code == 422
    assert "ctx_size doit être ≥ 512, reçu : 64" in caught.value.detail


def test_valid_definition_still_parses():
    """Contrôle positif global : un chemin autorisé reste accepté."""
    model = main._AgentState()._parse_model(
        {"id": "sec020-ok", "path": "/models/ok.gguf", "vram_gb": 1.0}
    )
    assert str(model.path) == "/models/ok.gguf"


def test_detail_masks_known_paths_even_outside_model_path_error():
    """Un futur message du registre citant un chemin hors ModelPathError."""
    allowed = tempfile.gettempdir()
    exc = ValueError(
        f"refus inattendu : {OUTSIDE_GGUF} hors de {allowed}/sous-dossier "
        f"et de {OUTSIDE_DIR}"
    )
    model_dict = {"id": "x", "path": OUTSIDE_GGUF}

    detail = main._definition_error_detail(exc, model_dict, [OUTSIDE_DIR, allowed])

    assert detail.startswith("refus inattendu : ")  # contrôle positif
    assert OUTSIDE_DIR not in detail
    assert allowed not in detail
    # Le plus long d'abord : le fichier n'est pas réduit à « <chemin>/modele… ».
    assert "modele-secret" not in detail
    assert detail.count("<chemin>") == 3


def test_non_path_value_is_not_masked():
    """`path: "path"` est refusé, mais le nom du champ doit rester lisible."""
    exc = ValueError("[p] path doit être un chemin absolu")
    detail = main._definition_error_detail(exc, {"path": "path"}, [])
    assert detail == "[p] path doit être un chemin absolu"


def test_caller_text_cannot_forge_a_log_line(caplog):
    """Une clé inconnue portant un saut de ligne reste sur une seule ligne de journal."""
    state = main._AgentState()
    forged = "x\n2026-12-13 00:00:00 [INFO] main: FORGED"
    model_dict = {
        "id": "sec020-log",
        "path": "/models/ok.gguf",
        "vram_gb": 1.0,
        "llama_params": {forged: 1},
    }

    with caplog.at_level(logging.WARNING, logger=main.log.name):
        with pytest.raises(HTTPException):
            state._parse_model(model_dict)

    refused = [r.getMessage() for r in caplog.records if "refusée" in r.getMessage()]
    assert refused, "contrôle positif : le refus est bien journalisé"
    assert all("\n" not in line for line in refused)
    assert "FORGED" in refused[0]  # échappé, pas supprimé


def test_single_character_candidate_does_not_shred_message():
    exc = ValueError("ctx_size / parallel incohérents")
    detail = main._definition_error_detail(exc, {"path": "/"}, ["/"])
    assert detail == "ctx_size / parallel incohérents"


# ── Annonce de version de l'agent (négociation de protocole) ─────────────────


def test_health_announces_product_and_protocol_versions(state):
    health = state.health()
    assert health.agent_version == VERSION
    assert health.protocol_version == NODE_PROTOCOL_VERSION


def test_status_carries_the_same_announcement(state):
    status = state.node_status()
    assert status.health.protocol_version == NODE_PROTOCOL_VERSION
    assert status.health.agent_version == VERSION


def test_announcement_is_on_the_wire(monkeypatch):
    """Le champ doit survivre à la sérialisation de la route, pas seulement au DTO."""
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    monkeypatch.setattr(main.settings, "agent_secret", SECRET)
    monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
    with TestClient(main.app) as client:
        body = client.get(
            "/agent/health", headers={"Authorization": f"Bearer {SECRET}"}
        ).json()
    assert body["protocol_version"] == NODE_PROTOCOL_VERSION
    assert body["agent_version"] == VERSION
    assert main.app.version == VERSION


def test_version_module_is_the_gateway_product_version():
    """`version` résout bien gateway/version.py, source unique de la version."""
    import version

    assert version.__file__.endswith("gateway/version.py")
