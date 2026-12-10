"""
Tests node-agent pour les paramètres de tuning étendus (`LlamaParams`) et le
speculative decoding (`ngram-*`, `draft` + `draft_sha256`).

Couvre :
  1. Validation bout-en-bout d'une `LoadRequest` portant les nouveaux champs
     `llama_params` (`kv_unified`, `jinja`, `reasoning_format`, `n_cpu_moe`) et
     `speculative` (`ngram-cache` et `draft` avec `draft_path` + `draft_sha256`),
     ainsi que la sensibilité de `deployment_digest` à chaque champ de tuning.
  2. Refus fail-closed (HTTP 422) sur `speculative.type == "draft"` lorsque
     `draft_path` manque (champ absent ou fichier inexistant) ou lorsque
     `draft_sha256` ne correspond pas, sans jamais fuiter le chemin du système
     de fichiers du nœud dans le détail HTTP.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import time
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import integrity
import main
from cluster.node_protocol import LoadRequest, deployment_digest
from test_main import FakeServerManager, load_and_wait


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_gguf(path: Path, content: bytes) -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def _base_tuned_model_dict(model_id: str, gguf_path: Path) -> dict:
    return {
        "id": model_id,
        "path": str(gguf_path),
        "vram_gb": 1.0,
        "llama_params": {
            "kv_unified": True,
            "jinja": True,
            "reasoning_format": "deepseek",
            "n_cpu_moe": 12,
        },
        "speculative": {
            "type": "ngram-cache",
            "draft_max": 16,
            "draft_min": 2,
            "draft_p_min": 0.2,
            "ngram_n": 12,
            "ngram_m": 48,
        },
    }


def _poll_operation_until_terminal(
    client: TestClient,
    operation_id: str,
    headers: dict[str, str],
    timeout: float = 5.0,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/agent/operations/{operation_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        if body["state"] in {"ready", "failed", "conflict", "deadline_exceeded"}:
            return body
        time.sleep(0.01)
    raise AssertionError(f"Opération {operation_id} jamais terminée dans le délai imparti")


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _reset_shared_state():
    integrity.reset_integrity_cache()
    FakeServerManager.FAIL_LOAD = set()
    FakeServerManager.LOAD_GATES = {}
    FakeServerManager.UNLOAD_GATES = {}
    FakeServerManager.ENSURE_CALLS = {}
    FakeServerManager.INSTANCES = []
    yield
    integrity.reset_integrity_cache()
    FakeServerManager.INSTANCES = []


@pytest.fixture
def real_files_state(monkeypatch) -> "main._AgentState":
    """_AgentState avec FakeServerManager mais VRAI `_validate_model_files`."""
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    return main._AgentState()


# ── 1. Tuning étendu, speculative et sensibilité de deployment_digest ────────


class TestExtendedTuningLoadAndDigest:
    def test_load_request_with_extended_llama_params_and_ngram_cache_passes(
        self, real_files_state, tmp_path
    ):
        gguf, _ = _make_gguf(tmp_path / "qwen-tuned.gguf", b"poids-modele-principal")
        model_dict = _base_tuned_model_dict("qwen-tuned", gguf)
        req = LoadRequest(
            model=model_dict,
            deployment_digest=deployment_digest(model_dict),
            generation_id="gen-tuning-1",
            operation_id="op-tuning-1",
            deadline_seconds=30.0,
        )

        resp = asyncio.run(
            load_and_wait(
                real_files_state,
                req.model,
                deployment_digest=req.deployment_digest,
                generation_id=req.generation_id,
                operation_id=req.operation_id,
                deadline_seconds=req.deadline_seconds,
            )
        )

        assert resp.state == "ready"
        assert resp.already_loaded is False
        assert resp.deployment_digest == req.deployment_digest
        assert FakeServerManager.ENSURE_CALLS["qwen-tuned"] == 1

        loaded_model = real_files_state._managers["qwen-tuned"].model
        assert loaded_model.llama_params.kv_unified is True
        assert loaded_model.llama_params.jinja is True
        assert loaded_model.llama_params.reasoning_format == "deepseek"
        assert loaded_model.llama_params.n_cpu_moe == 12
        assert loaded_model.speculative is not None
        assert loaded_model.speculative.type == "ngram-cache"
        assert loaded_model.speculative.ngram_n == 12
        assert loaded_model.speculative.ngram_m == 48

    def test_load_request_with_valid_draft_and_sha256_passes_and_attests(
        self, real_files_state, tmp_path
    ):
        gguf, main_sha = _make_gguf(tmp_path / "target-70b.gguf", b"poids-target")
        draft, draft_sha = _make_gguf(tmp_path / "draft-0.5b.gguf", b"poids-draft")
        model_dict = {
            "id": "target-with-draft",
            "path": str(gguf),
            "sha256": main_sha,
            "vram_gb": 1.0,
            "llama_params": {
                "kv_unified": True,
                "jinja": True,
                "reasoning_format": "auto",
                "n_cpu_moe": 6,
            },
            "speculative": {
                "type": "draft",
                "draft_path": str(draft),
                "draft_sha256": draft_sha,
                "draft_gpu_layers": 24,
                "draft_max": 8,
                "draft_min": 1,
                "draft_p_min": 0.4,
            },
        }
        req = LoadRequest(
            model=model_dict,
            deployment_digest=deployment_digest(model_dict),
            generation_id="gen-draft-ok",
            operation_id="op-draft-ok",
            deadline_seconds=30.0,
        )

        resp = asyncio.run(
            load_and_wait(
                real_files_state,
                req.model,
                deployment_digest=req.deployment_digest,
                generation_id=req.generation_id,
                operation_id=req.operation_id,
                deadline_seconds=req.deadline_seconds,
            )
        )

        assert resp.state == "ready"
        assert resp.already_loaded is False
        assert resp.deployment_digest == req.deployment_digest
        assert FakeServerManager.ENSURE_CALLS["target-with-draft"] == 1

        loaded = real_files_state._managers["target-with-draft"].model
        assert loaded.speculative is not None
        assert loaded.speculative.type == "draft"
        assert loaded.speculative.draft_path == draft.resolve()
        assert loaded.speculative.draft_sha256 == draft_sha
        assert loaded.speculative.draft_gpu_layers == 24

    def test_deployment_digest_updates_on_every_tuning_field_and_prevents_stale_reuse(
        self, real_files_state, tmp_path
    ):
        gguf, _ = _make_gguf(tmp_path / "digest-model.gguf", b"poids")
        draft, draft_sha = _make_gguf(tmp_path / "digest-draft.gguf", b"draft")
        base = _base_tuned_model_dict("digest-model", gguf)
        base_digest = deployment_digest(base)

        mutations: list[tuple[str, dict]] = []
        for label, mutator in (
            ("kv_unified", lambda d: d["llama_params"].update(kv_unified=False)),
            ("jinja", lambda d: d["llama_params"].update(jinja=False)),
            ("reasoning_format", lambda d: d["llama_params"].update(reasoning_format="none")),
            ("n_cpu_moe", lambda d: d["llama_params"].update(n_cpu_moe=24)),
            ("ngram_n", lambda d: d["speculative"].update(ngram_n=16)),
            ("ngram_m", lambda d: d["speculative"].update(ngram_m=64)),
            (
                "speculative_draft",
                lambda d: d.update(
                    speculative={
                        "type": "draft",
                        "draft_path": str(draft),
                        "draft_sha256": draft_sha,
                        "draft_max": 8,
                    }
                ),
            ),
        ):
            variant = copy.deepcopy(base)
            mutator(variant)
            mutations.append((label, variant))

        seen_digests = {"base": base_digest}
        for label, variant in mutations:
            # Chaque variante doit passer la validation du schéma LoadRequest.
            req = LoadRequest(
                model=variant,
                deployment_digest=deployment_digest(variant),
                generation_id=f"gen-{label}",
                operation_id=f"op-{label}",
                deadline_seconds=30.0,
            )
            assert req.deployment_digest != base_digest, (
                f"La mutation {label} n'a pas modifié deployment_digest"
            )
            assert req.deployment_digest not in seen_digests.values(), (
                f"Collision de deployment_digest pour la mutation {label}"
            )
            seen_digests[label] = req.deployment_digest

        # Une fois le modèle chargé avec `base`, recharger avec un tuning
        # modifié (et son nouveau digest) doit lever un conflit 409 plutôt que
        # de renvoyer `already_loaded=True` sur une configuration périmée.
        async def scenario():
            first = await load_and_wait(
                real_files_state,
                base,
                deployment_digest=base_digest,
                generation_id="gen-base",
                operation_id="op-base",
            )
            mutated = mutations[0][1]
            with pytest.raises(HTTPException) as exc_info:
                await load_and_wait(
                    real_files_state,
                    mutated,
                    deployment_digest=deployment_digest(mutated),
                    generation_id="gen-mutated",
                    operation_id="op-mutated",
                )
            return first, exc_info.value

        first, exc = asyncio.run(scenario())
        assert first.already_loaded is False
        assert exc.status_code == 409

    def test_mutually_exclusive_cpu_moe_and_n_cpu_moe_fails_422(
        self, real_files_state, tmp_path
    ):
        gguf, _ = _make_gguf(tmp_path / "moe-conflict.gguf", b"poids")
        model_dict = {
            "id": "moe-conflict",
            "path": str(gguf),
            "vram_gb": 1.0,
            "llama_params": {"cpu_moe": True, "n_cpu_moe": 8},
        }
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(load_and_wait(real_files_state, model_dict))
        assert exc_info.value.status_code == 422
        assert FakeServerManager.INSTANCES == []
        assert len(real_files_state._port_pool) == main.settings.max_loaded_models


# ── 2. Fail-closed 422 sur draft absent / SHA invalide sans fuite de chemin ──


class TestDraftFailClosedWithoutPathLeak:
    def test_draft_without_draft_path_field_fails_422_http(self, monkeypatch, tmp_path):
        """speculative.type='draft' sans champ draft_path → 422 immédiat, aucun chemin fuité."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        secret = "s3cret-fort-de-test-tuning-draft-001"
        monkeypatch.setattr(main.settings, "agent_secret", secret)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)

        private_dir = tmp_path / "noeud-prive-champ-absent"
        gguf, _ = _make_gguf(private_dir / "main.gguf", b"poids-principal")
        model_dict = {
            "id": "draft-no-path-field",
            "path": str(gguf),
            "vram_gb": 1.0,
            "speculative": {"type": "draft"},
        }
        req = LoadRequest(
            model=model_dict,
            deployment_digest=deployment_digest(model_dict),
            generation_id="gen-no-path",
            operation_id="op-no-path",
            deadline_seconds=30.0,
        )

        with TestClient(main.app) as client:
            resp = client.post(
                "/agent/models/load",
                json=req.model_dump(),
                headers={"Authorization": f"Bearer {secret}"},
            )

        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        # Contrôle positif : le refus porte bien sur draft_path obligatoire.
        assert "draft_path" in detail
        # Aucune fuite d'arborescence du nœud.
        assert str(private_dir) not in detail
        assert "noeud-prive-champ-absent" not in detail
        assert FakeServerManager.INSTANCES == []

    def test_draft_with_missing_draft_file_fails_422_without_path_leak(
        self, monkeypatch, tmp_path
    ):
        """draft_path pointant vers un fichier absent → 422 fail-closed, zéro chemin dans le détail."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        secret = "s3cret-fort-de-test-tuning-draft-002"
        monkeypatch.setattr(main.settings, "agent_secret", secret)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)

        private_dir = tmp_path / "noeud-prive-gpu0"
        gguf, _ = _make_gguf(private_dir / "main.gguf", b"poids-principal")
        missing_draft = private_dir / "draft-inexistant-secret.gguf"
        model_dict = {
            "id": "draft-missing-file",
            "path": str(gguf),
            "vram_gb": 1.0,
            "speculative": {
                "type": "draft",
                "draft_path": str(missing_draft),
                "draft_sha256": "a" * 64,
            },
        }
        req = LoadRequest(
            model=model_dict,
            deployment_digest=deployment_digest(model_dict),
            generation_id="gen-missing-draft",
            operation_id="op-missing-draft",
            deadline_seconds=30.0,
        )
        headers = {"Authorization": f"Bearer {secret}"}

        with TestClient(main.app) as client:
            accepted = client.post(
                "/agent/models/load", json=req.model_dump(), headers=headers
            )
            assert accepted.status_code == 202, accepted.text
            terminal = _poll_operation_until_terminal(
                client, req.operation_id, headers
            )
            health = client.get("/agent/health", headers=headers).json()

        assert terminal["state"] == "failed"
        assert terminal["error_status"] == 422
        detail = terminal["message"]
        # Contrôle positif : le détail décrit l'absence du modèle draft.
        assert "modèle draft" in detail
        assert "introuvable" in detail
        # Aucune fuite du chemin du nœud (brut, résolu, dossier ou nom de fichier).
        assert str(missing_draft) not in detail
        assert str(missing_draft.resolve()) not in detail
        assert "noeud-prive-gpu0" not in detail
        assert "draft-inexistant-secret.gguf" not in detail
        assert FakeServerManager.INSTANCES == []
        assert health["free_ports"] == main.settings.max_loaded_models

    def test_draft_with_mismatched_sha256_fails_422_without_path_leak(
        self, monkeypatch, tmp_path
    ):
        """draft_sha256 non conforme → 422 fail-closed, zéro chemin dans le détail HTTP."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        secret = "s3cret-fort-de-test-tuning-draft-003"
        monkeypatch.setattr(main.settings, "agent_secret", secret)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)

        private_dir = tmp_path / "noeud-prive-gpu1"
        gguf, main_sha = _make_gguf(private_dir / "main.gguf", b"poids-principal")
        draft, real_draft_sha = _make_gguf(
            private_dir / "draft-substitue-secret.gguf", b"poids-draft-reel"
        )
        wrong_sha = "0" * 64
        assert wrong_sha != real_draft_sha

        model_dict = {
            "id": "draft-bad-sha",
            "path": str(gguf),
            "sha256": main_sha,
            "vram_gb": 1.0,
            "speculative": {
                "type": "draft",
                "draft_path": str(draft),
                "draft_sha256": wrong_sha,
            },
        }
        req = LoadRequest(
            model=model_dict,
            deployment_digest=deployment_digest(model_dict),
            generation_id="gen-bad-sha",
            operation_id="op-bad-sha",
            deadline_seconds=30.0,
        )
        headers = {"Authorization": f"Bearer {secret}"}

        with TestClient(main.app) as client:
            accepted = client.post(
                "/agent/models/load", json=req.model_dump(), headers=headers
            )
            assert accepted.status_code == 202, accepted.text
            terminal = _poll_operation_until_terminal(
                client, req.operation_id, headers
            )
            health = client.get("/agent/health", headers=headers).json()

        assert terminal["state"] == "failed"
        assert terminal["error_status"] == 422
        detail = terminal["message"]
        # Contrôle positif : le détail signale bien l'échec d'intégrité du draft.
        assert "Vérification d'intégrité échouée" in detail
        assert "non conforme" in detail
        assert "modèle draft" in detail
        # Aucune fuite du chemin du nœud (brut, résolu, dossier ou nom de fichier).
        assert str(draft) not in detail
        assert str(draft.resolve()) not in detail
        assert str(private_dir) not in detail
        assert str(private_dir.resolve()) not in detail
        assert "noeud-prive-gpu1" not in detail
        assert "draft-substitue-secret.gguf" not in detail
        assert FakeServerManager.INSTANCES == []
        assert health["free_ports"] == main.settings.max_loaded_models
