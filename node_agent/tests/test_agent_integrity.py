"""
Tests d'intégrité GGUF de l'agent : hachage hors event loop, cache attesté,
single-flight, tuning étendu et speculative draft.

Regroupe test_integrity (CLU-002 : attestation dans le cycle de vie de
`_AgentState`) et test_tuning_and_draft_integrity (paramètres `LlamaParams`
étendus, speculative `ngram-*`/`draft`, sensibilité de `deployment_digest`,
fail-closed 422 sans fuite de chemin).

Conventions :
  - pas de plugin async dans ce venv → scénarios exécutés via asyncio.run(...)
    dans des fonctions de test synchrones normales ;
  - FakeServerManager prendre de helpers.py, monkeypatché sur
    `main.ServerManager` AVANT construction de `_AgentState` — aucun
    sous-processus llama-server n'est jamais lancé ;
  - les tests créent de VRAIS fichiers GGUF temporaires (le hachage lit
    réellement les octets).
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import integrity
import main
from cluster.node_protocol import LoadRequest, deployment_digest
from helpers import (
    FakeServerManager,
    load_and_wait,
    reset_fake_manager_state,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_gguf(tmp_path: Path, name: str, content: bytes) -> tuple[Path, str]:
    """Écrit un GGUF factice réel et renvoie (chemin, empreinte SHA-256)."""
    path = tmp_path / name
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def make_model_dict(
    model_id: str, path: Path, sha256: str | None = None, vram_gb: float = 1.0
) -> dict:
    """Entrée YAML valide pour ModelRegistry._parse_entry, avec vrai chemin."""
    entry: dict = {"id": model_id, "path": str(path), "vram_gb": vram_gb}
    if sha256 is not None:
        entry["sha256"] = sha256
    return entry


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
            "type": "ngram-simple",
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


class _HashProbe:
    """
    Remplaçant compteur de `integrity._hash_file` (thread worker).

    Enregistre le thread d'exécution de chaque hachage, signale la mise en vol
    via `started`, et peut retenir le hachage en vol via `gate` — permet de
    figer l'état « hash en cours » pendant qu'une sonde interroge l'agent.
    """

    def __init__(
        self,
        gate: threading.Event | None = None,
        started: threading.Event | None = None,
    ) -> None:
        self.calls = 0
        self.thread_idents: list[int] = []
        self.gate = gate
        self.started = started

    def __call__(self, path) -> str:
        self.calls += 1
        self.thread_idents.append(threading.get_ident())
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            assert self.gate.wait(timeout=10), "gate jamais libérée pendant le hachage"
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


async def _until(predicate, timeout: float = 5.0) -> None:
    """Attend (boucle event) qu'une condition devienne vraie — évite les sleeps."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition jamais remplie (délai dépassé)")
        await asyncio.sleep(0.005)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _reset_shared_state():
    """
    Le cache attesté (état module) et les registres de classe de
    FakeServerManager sont partagés — repartir de zéro avant/après chaque test.
    """
    integrity.reset_integrity_cache()
    reset_fake_manager_state()
    yield
    integrity.reset_integrity_cache()
    FakeServerManager.INSTANCES = []


@pytest.fixture
def fake_state(monkeypatch) -> "main._AgentState":
    """
    _AgentState fraîche, ServerManager remplacé AVANT construction (cf.
    helpers.FakeServerManager). `_validate_model_files` est neutralisé : le
    fichier est ensuite « validé » par l'attestation d'intégrité, qui est le
    sujet ici.
    """
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    monkeypatch.setattr(main, "_validate_model_files", lambda model: None)
    return main._AgentState()


@pytest.fixture
def real_files_state(monkeypatch) -> "main._AgentState":
    """_AgentState avec FakeServerManager mais VRAI `_validate_model_files`."""
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    return main._AgentState()


# ── CLU-002 : hachage hors event loop ────────────────────────────────────────

class TestHashOffEventLoop:
    def test_hash_does_not_block_loop_and_health_stays_responsive(
        self, fake_state, monkeypatch, tmp_path
    ):
        """
        CLU-002 — régression : pendant l'empreinte SHA-256 d'un GGUF, l'event
        loop de l'agent doit rester réactive.

        Mécanisme : le hachage est retenu par une gate dans le thread worker.
        Tant qu'il est en vol, une sonde `state.health()` doit aboutir dans un
        délai court — impossible si la boucle restait bloquée — et le thread
        enregistré du hachage doit différer du thread de la boucle.
        """
        gguf, digest = make_gguf(tmp_path, "gros-modele.gguf", b"contenu gguf de test")
        model_dict = make_model_dict("gros-modele", gguf, sha256=digest)

        gate = threading.Event()
        started = threading.Event()
        probe = _HashProbe(gate=gate, started=started)
        monkeypatch.setattr(integrity, "_hash_file", probe)

        async def scenario():
            # Le scénario EST la coroutine de la boucle : son thread est celui
            # de l'event loop.
            loop_ident = threading.get_ident()
            load_task = asyncio.create_task(load_and_wait(fake_state, model_dict))

            # Attendre que le hachage soit réellement en vol (gate fermée).
            await _until(lambda: probe.calls >= 1 and started.is_set())
            assert not gate.is_set()

            # Sonde de réactivité : /health doit répondre PENDANT le hachage.
            async def health_probe():
                return fake_state.health()

            health = await asyncio.wait_for(health_probe(), timeout=2.0)
            assert health.status == "ok"
            assert not gate.is_set(), "le hachage doit toujours être en vol pendant la sonde"

            gate.set()
            resp = await asyncio.wait_for(load_task, timeout=10.0)
            return loop_ident, resp

        loop_ident, resp = asyncio.run(scenario())

        assert resp.already_loaded is False
        # Contrôle positif du mécanisme : le substitut a réellement tourné
        # (calls == 1, ident enregistré) — la comparaison d'idents est
        # donc significative.
        assert probe.calls == 1
        assert probe.thread_idents
        assert probe.thread_idents[0] != loop_ident, (
            "le hachage doit s'exécuter hors thread de l'event loop (asyncio.to_thread)"
        )


# ── Échecs fail-closed avant réservation de port ─────────────────────────────

class TestIntegrityFailClosed:
    def test_wrong_declared_sha256_is_422_before_port_reservation(self, fake_state, tmp_path):
        """
        Empreinte déclarée ≠ contenu réel → 422, aucun manager créé, aucun port
        consommé (la garde précède la réservation).
        """
        gguf, _digest = make_gguf(tmp_path, "substitue.gguf", b"vrai contenu")
        model_dict = make_model_dict("substitue", gguf, sha256="0" * 64)

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(load_and_wait(fake_state, model_dict))

        exc = exc_info.value
        assert exc.status_code == 422
        assert "Vérification d'intégrité échouée" in exc.detail
        assert FakeServerManager.INSTANCES == []
        assert fake_state._allocated_ports == {}
        assert len(fake_state._port_pool) == main.settings.max_loaded_models


class TestVisionIntegrity:
    def test_valid_projector_is_attested_before_node_load(self, fake_state, tmp_path):
        """Le node-agent cluster charge une vision seulement après attestation du mmproj."""
        gguf, _model_digest = make_gguf(tmp_path, "vision.gguf", b"poids vision")
        projector, projector_digest = make_gguf(
            tmp_path, "vision-mmproj.gguf", b"projecteur conforme"
        )
        model_dict = make_model_dict("vision", gguf)
        model_dict.update(
            {
                "capabilities": ["text_generation", "vision"],
                "mmproj_path": str(projector),
                "mmproj_sha256": projector_digest,
            }
        )

        response = asyncio.run(load_and_wait(fake_state, model_dict))

        assert response.already_loaded is False
        assert FakeServerManager.ENSURE_CALLS["vision"] == 1
        assert fake_state._allocated_ports["vision"] == response.port

    def test_tampered_projector_is_422_before_node_port_reservation(
        self, fake_state, tmp_path
    ):
        """Un mmproj substitué est refusé côté agent avant toute réservation."""
        gguf, _model_digest = make_gguf(tmp_path, "vision.gguf", b"poids vision")
        projector, _projector_digest = make_gguf(
            tmp_path, "vision-mmproj.gguf", b"projecteur conforme"
        )
        model_dict = make_model_dict("vision-tampered", gguf)
        model_dict.update(
            {
                "capabilities": ["text_generation", "vision"],
                "mmproj_path": str(projector),
                "mmproj_sha256": "0" * 64,
            }
        )

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(load_and_wait(fake_state, model_dict))

        assert exc_info.value.status_code == 422
        assert "projecteur multimodal" in exc_info.value.detail
        assert FakeServerManager.INSTANCES == []
        assert fake_state._allocated_ports == {}
        assert len(fake_state._port_pool) == main.settings.max_loaded_models

    def test_missing_gguf_with_declared_sha256_is_422(self, fake_state, tmp_path):
        """
        Fichier absent + empreinte déclarée → 422 fail-closed. (`_validate_model_files`
        étant neutralisé par la fixture, c'est bien l'attestation qui refuse.)
        """
        model_dict = make_model_dict("absent", tmp_path / "absent.gguf", sha256="0" * 64)

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(load_and_wait(fake_state, model_dict))

        exc = exc_info.value
        assert exc.status_code == 422
        assert "Vérification d'intégrité échouée" in exc.detail
        assert "introuvable" in exc.detail
        assert FakeServerManager.INSTANCES == []
        assert len(fake_state._port_pool) == main.settings.max_loaded_models


# ── Cache attesté ────────────────────────────────────────────────────────────

class TestAttestedCache:
    def test_happy_path_then_idempotent_reload_hashes_once(self, fake_state, monkeypatch, tmp_path):
        """
        Chemin nominal : charge OK, puis rechargement idempotent du modèle
        READY → un SEUL hachage au total (cache attesté, O(stat) ensuite).
        """
        gguf, digest = make_gguf(tmp_path, "stable.gguf", b"contenu stable")
        model_dict = make_model_dict("stable", gguf, sha256=digest)

        probe = _HashProbe()
        monkeypatch.setattr(integrity, "_hash_file", probe)

        async def scenario():
            first = await load_and_wait(fake_state, model_dict)
            second = await load_and_wait(fake_state, model_dict)
            return first, second

        first, second = asyncio.run(scenario())

        assert first.already_loaded is False
        assert second.already_loaded is True
        assert second.port == first.port
        assert FakeServerManager.ENSURE_CALLS["stable"] == 1
        assert probe.calls == 1, (
            "un rechargement idempotent d'un modèle READY ne doit pas re-hacher (cache attesté)"
        )

    def test_content_change_between_loads_forces_rehash(self, fake_state, monkeypatch, tmp_path):
        """
        GGUF muté entre deux loads : le cache attesté est invalidé. Contenu +
        empreinte cohérents → OK (re-hachage) ; empreinte déclarée obsolète
        → 422.
        """
        gguf, digest1 = make_gguf(tmp_path, "mute.gguf", b"contenu v1")
        model_dict = make_model_dict("mute", gguf, sha256=digest1)

        probe = _HashProbe()
        monkeypatch.setattr(integrity, "_hash_file", probe)

        async def scenario():
            await load_and_wait(fake_state, model_dict)  # hachage n°1, charge OK
            await fake_state.unload("mute")

            # Contenu remplacé + empreinte déclarée mise à jour → re-hachage, OK.
            content2 = b"contenu v2 - plus long"
            gguf.write_bytes(content2)
            model_dict["sha256"] = hashlib.sha256(content2).hexdigest()
            reloaded = await load_and_wait(fake_state, model_dict)  # hachage n°2
            await fake_state.unload("mute")

            # Contenu remplacé SANS mettre à jour l'empreinte déclarée → 422.
            gguf.write_bytes(b"contenu v3 - encore plus long, taille differente")
            with pytest.raises(HTTPException) as exc_info:
                await load_and_wait(fake_state, model_dict)  # hachage n°3, empreinte obsolète
            return reloaded, exc_info.value

        reloaded, exc = asyncio.run(scenario())

        assert reloaded.already_loaded is False
        assert probe.calls == 3, "toute identité fichier nouvelle doit être re-hachée"
        assert exc.status_code == 422
        assert "non conforme" in exc.detail


# ── Single-flight ────────────────────────────────────────────────────────────

class TestSingleFlight:
    def test_concurrent_loads_share_one_hash(self, fake_state, monkeypatch, tmp_path):
        """Deux load() concurrents du même modèle → un seul hachage en vol."""
        gguf, digest = make_gguf(tmp_path, "partage.gguf", b"contenu partage")
        model_dict = make_model_dict("partage", gguf, sha256=digest)

        gate = threading.Event()
        probe = _HashProbe(gate=gate)
        monkeypatch.setattr(integrity, "_hash_file", probe)

        async def scenario():
            first = asyncio.create_task(load_and_wait(fake_state, model_dict))
            await _until(lambda: probe.calls == 1)  # hachage en vol, retenu par la gate
            second = asyncio.create_task(load_and_wait(fake_state, model_dict))
            await asyncio.sleep(0.05)  # laisse le second appelant rejoindre le vol
            assert not first.done() and not second.done()
            gate.set()
            return await asyncio.gather(first, second)

        first, second = asyncio.run(scenario())

        assert probe.calls == 1, "les chargements concurrents partagent le même hachage"
        assert first.already_loaded is False
        # Les deux appelants observent le même résultat terminal : le processus
        # n'était pas préexistant au démarrage de cette opération.
        assert second.already_loaded is False
        assert first.port == second.port
        assert FakeServerManager.ENSURE_CALLS["partage"] == 1
        assert len(fake_state._port_pool) == main.settings.max_loaded_models - 1


# ── No-op sans empreinte déclarée ────────────────────────────────────────────

class TestNoSha256Noop:
    def test_no_declared_sha256_never_invokes_hasher(self, fake_state, monkeypatch, tmp_path):
        """
        Sans empreinte déclarée, aucun hachage (no-op). Contrôle positif : le
        même compteur VOIT un appel dès qu'une empreinte (fausse) est déclarée
        — le zéro observé est donc significatif.
        """
        gguf, _digest = make_gguf(tmp_path, "non-signe.gguf", b"contenu non signe")
        model_dict = make_model_dict("non-signe", gguf)  # pas de sha256

        probe = _HashProbe()
        monkeypatch.setattr(integrity, "_hash_file", probe)

        async def scenario():
            resp = await load_and_wait(fake_state, model_dict)
            noop_calls = probe.calls
            await fake_state.unload("non-signe")
            # Contrôle positif : empreinte déclarée (fausse) → l'attestation hache.
            model_dict["sha256"] = "0" * 64
            with pytest.raises(HTTPException) as exc_info:
                await load_and_wait(fake_state, model_dict)
            return resp, noop_calls, exc_info.value

        resp, noop_calls, exc = asyncio.run(scenario())

        assert resp.already_loaded is False
        assert noop_calls == 0, "sans sha256 déclaré, aucun hachage ne doit avoir lieu"
        assert probe.calls == 1, (
            "contrôle positif : le compteur voit les appels dès qu'une empreinte existe"
        )
        assert exc.status_code == 422


# ── 1. Tuning étendu, speculative et sensibilité de deployment_digest ────────


class TestExtendedTuningLoadAndDigest:
    def test_load_request_with_extended_llama_params_and_ngram_simple_passes(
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
        assert loaded_model.speculative.type == "ngram-simple"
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
