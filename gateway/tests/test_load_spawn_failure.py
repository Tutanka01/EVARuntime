"""
OPS-031 — llama-server impossible à lancer (binaire absent, non exécutable).

L'`OSError` de `create_subprocess_exec` sortait brute : `POST /admin/models/
{id}/load` répondait 500 « Erreur interne » et le proxy /v1 de même, sans
cause. Elle devient un `ModelLoadError` : 503 des deux côtés, message client
générique, diagnostic admin qui nomme le réglage à vérifier, sans chemin.

Chaîne réelle de bout en bout : ModelRegistry, LocalModelManager et
ServerManager ne sont pas doublés ; seul le binaire manque.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import admin
import main
from config import settings
from model_manager import LocalModelManager
from model_registry import ModelRegistry
from proxy import proxy_request
from server_manager import ModelLoadError, build_spawn_failure

_SECRET = "C" * 40
_HEADERS = {"Authorization": f"Bearer {_SECRET}"}
MODEL = "spawn-m"


class _Request:
    def __init__(self, body: bytes) -> None:
        self._body = body

    async def body(self) -> bytes:
        return self._body


def _binary(tmp_path: Path, kind: str) -> Path:
    runtime = tmp_path / "secret-runtime"
    runtime.mkdir()
    binary = runtime / "llama-server"
    if kind == "non_executable":
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary.chmod(0o644)
    return binary


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    gguf = tmp_path / "models" / "m.gguf"
    gguf.parent.mkdir()
    gguf.write_bytes(b"GGUF" + b"\0" * 64)
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        f"  - id: \"{MODEL}\"\n"
        f"    path: \"{gguf}\"\n"
        "    vram_gb: 4.0\n"
        "    enabled: true\n"
        "    capabilities:\n"
        "      - text_generation\n",
        encoding="utf-8",
    )
    registry = ModelRegistry(config_path=cfg, allowed_model_dirs=[str(gguf.parent)])
    monkeypatch.setattr(settings, "admin_secret", _SECRET)
    monkeypatch.setattr(settings, "cluster_mode", "local")
    monkeypatch.setattr(settings, "total_vram_gb", 10.0)
    monkeypatch.setattr(settings, "vram_overhead_gb", 0.0)
    monkeypatch.setattr(settings, "vram_safety_margin", 0.0)
    monkeypatch.setattr(settings, "base_llama_port", 18181)
    monkeypatch.setattr(settings, "log_dir", tmp_path / "logs")
    manager = LocalModelManager(registry)
    monkeypatch.setattr(admin, "model_manager", manager)
    return {"manager": manager, "client": TestClient(main.app), "tmp": tmp_path}


@pytest.mark.parametrize("kind", ["absent", "non_executable"])
def test_admin_load_binaire_inutilisable_503_avec_cause(env, monkeypatch, kind) -> None:
    binary = _binary(env["tmp"], kind)
    monkeypatch.setattr(settings, "llama_server_bin", binary)
    manager: LocalModelManager = env["manager"]
    ports_before = list(manager._port_pool)

    resp = env["client"].post(f"/admin/models/{MODEL}/load", headers=_HEADERS)

    assert resp.status_code == 503, resp.text
    detail = resp.json()["detail"]
    assert "n'a pas pu être lancé" in detail
    assert "LLAMA_SERVER_BIN" in detail
    # Test d'absence adossé à un contrôle positif : le chemin existe bien et
    # figure dans la commande lancée, mais pas dans la réponse.
    assert binary.parent.exists()
    assert str(binary.parent) not in detail
    assert "secret-runtime" not in detail
    # Rien ne fuit côté pool : manager oublié, port rendu.
    assert MODEL not in manager._managers
    assert sorted(manager._port_pool) == sorted(ports_before)


@pytest.mark.anyio
async def test_proxy_binaire_absent_503_message_generique(env, monkeypatch, caplog) -> None:
    binary = _binary(env["tmp"], "absent")
    monkeypatch.setattr(settings, "llama_server_bin", binary)

    response = await proxy_request(
        _Request(json.dumps({"model": MODEL, "messages": []}).encode()),
        "/v1/chat/completions",
        {"user_id": 1, "key_id": 1},
        env["manager"],
    )

    assert response.status_code == 503
    body = json.loads(response.body)
    message = body["error"]["message"]
    assert body["error"]["type"] == "server_error"
    assert "n'a pas pu être lancé" in message
    # Le client /v1 n'apprend ni le réglage ni le chemin…
    assert "LLAMA_SERVER_BIN" not in message
    assert "secret-runtime" not in response.body.decode()
    # … que le journal serveur, lui, porte (contrôle positif).
    assert str(binary) in caplog.text


def test_diagnostic_sans_conseil_binaire_pour_une_autre_cause() -> None:
    """Une erreur système qui ne désigne pas le binaire ne renvoie pas vers lui."""
    exc = build_spawn_failure(MODEL, OSError(24, "Too many open files"))
    assert isinstance(exc, ModelLoadError)
    assert exc.diagnostic == "lancement de llama-server impossible : Too many open files"

    exc = build_spawn_failure(MODEL, PermissionError(13, "Permission denied"))
    assert "LLAMA_SERVER_BIN" in (exc.diagnostic or "")
