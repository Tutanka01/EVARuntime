"""
Helpers partagés par les tests node-agent.

Ce module n'est pas collecté par pytest (nom sans préfixe `test_`) : il
regroupe le double `FakeServerManager`, les utilitaires de scénario et les
générateurs de certificats TLS réutilisés par plusieurs fichiers de tests.
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest
from fastapi import HTTPException

import main
from server_manager import ModelState


# ── Scénarios de chargement ──────────────────────────────────────────────────

_TERMINAL_STATES = {"ready", "failed", "conflict", "deadline_exceeded"}


async def load_and_wait(
    state: "main._AgentState",
    model_dict: dict,
    *,
    deployment_digest: str | None = None,
    generation_id: str | None = None,
    operation_id: str | None = None,
    deadline_seconds: float | None = None,
):
    """
    Démarre une opération (`start_load`, seul chemin de production) puis
    attend son état terminal ; un échec est relevé en HTTPException comme le
    ferait un client qui suit l'opération. Remplace l'ancien
    `_AgentState.load`, appelé uniquement par les tests.
    """
    response = await state.start_load(
        model_dict,
        deployment_digest=deployment_digest,
        generation_id=generation_id,
        operation_id=operation_id,
        deadline_seconds=deadline_seconds,
    )
    operation = state._operations.get(response.operation_id)
    if response.state not in _TERMINAL_STATES:
        if operation is None or operation.task is None:
            return response
        await asyncio.shield(operation.task)
        async with state._lock:
            response = state._snapshot_operation(operation)
    if operation is not None and operation.state in _TERMINAL_STATES - {"ready"}:
        raise HTTPException(
            status_code=operation.error_status, detail=operation.error_detail
        )
    return response


def make_model_dict(model_id: str = "test-model", vram_gb: float = 1.0) -> dict:
    """Entrée YAML minimale valide acceptée par ModelRegistry._parse_entry.

    Chemin .gguf absolu arbitraire : aucun fichier réel requis tant qu'on ne
    lance pas llama-server et que le modèle ne déclare pas de `sha256`
    (allowed_model_dirs est vide par défaut → pas de contrainte de répertoire).
    """
    return {
        "id": model_id,
        "path": f"/models/{model_id}.gguf",
        "vram_gb": vram_gb,
    }


# ── Double du ServerManager ──────────────────────────────────────────────────

class FakeServerManager:
    """
    Remplace server_manager.ServerManager dans les tests : ne lance JAMAIS de
    vrai sous-processus. `ensure_loaded` bascule directement en état READY.

    Un hook de classe `FAIL_LOAD` (set de model_id) permet de simuler un échec
    de chargement pour un modèle donné, afin de tester le rollback (port +
    manager libérés) dans `_AgentState.load`.
    """

    FAIL_LOAD: set[str] = set()
    LOAD_GATES: dict[str, asyncio.Event] = {}
    UNLOAD_GATES: dict[str, asyncio.Event] = {}
    ENSURE_CALLS: dict[str, int] = {}
    INSTANCES: list["FakeServerManager"] = []

    def __init__(
        self,
        model,
        port,
        on_unload=None,
        on_capacity_change=None,
        idle_unload_enabled=True,
    ) -> None:
        self.model = model
        self._port = port
        self.port = port
        self._on_unload = on_unload
        self._on_capacity_change = on_capacity_change
        self.idle_unload_enabled = idle_unload_enabled
        self.state = ModelState.UNLOADED
        self._process = None
        self.uptime_seconds = None
        self.idle_seconds = 0.0
        self._last_request_time = 0.0
        self.active_requests = 0
        FakeServerManager.INSTANCES.append(self)

    async def ensure_loaded(self) -> None:
        FakeServerManager.ENSURE_CALLS[self.model.id] = (
            FakeServerManager.ENSURE_CALLS.get(self.model.id, 0) + 1
        )
        if self.model.id in FakeServerManager.FAIL_LOAD:
            raise RuntimeError("échec simulé de chargement")
        self.state = ModelState.LOADING
        gate = FakeServerManager.LOAD_GATES.get(self.model.id)
        if gate is not None:
            await gate.wait()
        self.state = ModelState.READY

    async def unload(self, reason: str = "manuel") -> None:
        if self.state in (ModelState.UNLOADED,):
            return
        self.state = ModelState.UNLOADING
        gate = FakeServerManager.UNLOAD_GATES.get(self.model.id)
        if gate is not None:
            await gate.wait()
        self.state = ModelState.UNLOADED
        if self._on_unload:
            self._on_unload(self.model.id)


def reset_fake_manager_state() -> None:
    """Remet à zéro l'état de classe partagé du double."""
    FakeServerManager.FAIL_LOAD = set()
    FakeServerManager.LOAD_GATES = {}
    FakeServerManager.UNLOAD_GATES = {}
    FakeServerManager.ENSURE_CALLS = {}
    FakeServerManager.INSTANCES = []


@pytest.fixture(autouse=True)
def _reset_fake_manager_failures():
    """Isole les scénarios d'échec entre tests (état de classe partagé)."""
    reset_fake_manager_state()
    yield
    reset_fake_manager_state()


# ── Certificats TLS (openssl) ────────────────────────────────────────────────

_LEAF_EXTENSIONS = (
    "basicConstraints=critical,CA:FALSE\n"
    "keyUsage=critical,digitalSignature,keyEncipherment\n"
    "extendedKeyUsage=serverAuth\n"
    "subjectKeyIdentifier=hash\n"
    "authorityKeyIdentifier=keyid,issuer\n"
    "subjectAltName=DNS:gpu-node-a\n"
)
_CA_EXTENSIONS = (
    "basicConstraints=critical,CA:TRUE\n"
    "keyUsage=critical,keyCertSign,cRLSign\n"
    "subjectKeyIdentifier=hash\n"
    "authorityKeyIdentifier=keyid,issuer\n"
)


def _openssl(*args: str | Path) -> None:
    subprocess.run(["openssl", *map(str, args)], check=True, capture_output=True)


def _self_signed(directory: Path, name: str) -> tuple[Path, Path]:
    """Même commande que `install-agent.sh`."""
    cert, key = directory / f"{name}.crt", directory / f"{name}.key"
    _openssl(
        "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-days", "30", "-nodes",
        "-keyout", key, "-out", cert, "-subj", "/CN=gpu-node-a",
        "-addext", "subjectAltName=DNS:gpu-node-a",
    )
    return cert, key


def _self_signed_sans_key_identifier(directory: Path, name: str) -> tuple[Path, Path]:
    """Forme produite par d'anciens outils : refusée par le mode strict de Python 3.13+."""
    cert, key, config = (directory / f"{name}.{ext}" for ext in ("crt", "key", "cnf"))
    config.write_text(
        "[req]\ndistinguished_name=dn\nx509_extensions=v3\nprompt=no\n"
        "[dn]\nCN=gpu-node-a\n"
        "[v3]\nbasicConstraints=CA:TRUE\nsubjectAltName=DNS:gpu-node-a\n",
        encoding="utf-8",
    )
    _openssl(
        "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-days", "30", "-nodes",
        "-keyout", key, "-out", cert, "-config", config,
    )
    return cert, key


def _issued(
    directory: Path, name: str, issuer: tuple[Path, Path], extensions: str,
) -> tuple[Path, Path]:
    cert, key, csr = (directory / f"{name}.{ext}" for ext in ("crt", "key", "csr"))
    ext_file = directory / f"{name}.ext"
    ext_file.write_text(extensions, encoding="utf-8")
    _openssl(
        "req", "-newkey", "rsa:2048", "-nodes", "-subj", f"/CN={name}",
        "-keyout", key, "-out", csr,
    )
    _openssl(
        "x509", "-req", "-in", csr, "-CA", issuer[0], "-CAkey", issuer[1],
        "-CAcreateserial", "-days", "30", "-sha256", "-extfile", ext_file, "-out", cert,
    )
    return cert, key


def _concat(target: Path, *parts: Path) -> Path:
    target.write_text("".join(p.read_text(encoding="utf-8") for p in parts), encoding="utf-8")
    return target
