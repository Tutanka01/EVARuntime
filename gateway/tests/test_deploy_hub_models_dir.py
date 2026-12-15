"""
`deploy_ensure_hub_models_dir` : le seul sous-dossier des modèles que le service possède.

La console télécharge depuis Hugging Face sous `<modèles>/hub` (`hub_pull.py`).
Sous Linux, `/models` reste root:<service> 750 ; `install.sh` et `update.sh`
créent `hub/` au nom du service, et à lui seul. Exécuté pour de vrai, sous
l'utilisateur courant comme « service » (chown vers soi-même n'exige pas root).
"""
from __future__ import annotations

import getpass
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
LIB = DEPLOY / "env-template-lib.sh"
BASH = shutil.which("bash") or "/bin/bash"
USER = getpass.getuser()

pytestmark = pytest.mark.skipif(os.name != "posix", reason="scripts de déploiement POSIX")


def ensure(models_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [BASH, "-c", f'source "{LIB}"; deploy_ensure_hub_models_dir "$1" "$2"', "bash", str(models_dir), USER],
        capture_output=True, text=True, timeout=30,
    )


def test_creates_hub_owned_by_the_service_and_closed_to_others(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "operator.gguf").write_bytes(b"GGUF")

    result = ensure(models)

    assert result.returncode == 0, result.stderr
    hub = models / "hub"
    info = hub.stat()
    assert hub.is_dir() and info.st_uid == os.getuid()
    assert stat.S_IMODE(info.st_mode) == 0o750
    # Rien d'autre n'est touché : le reste du répertoire garde ses droits.
    assert sorted(p.name for p in models.iterdir()) == ["hub", "operator.gguf"]
    # Idempotent.
    assert ensure(models).returncode == 0


def test_without_a_models_directory_nothing_is_created(tmp_path):
    missing = tmp_path / "absent"
    result = ensure(missing)
    assert result.returncode == 0
    assert not missing.exists()


def test_a_symlinked_hub_is_refused_and_its_target_untouched(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    (models / "hub").symlink_to(elsewhere)

    result = ensure(models)

    assert result.returncode == 1 and "lien symbolique" in result.stderr
    assert stat.S_IMODE(elsewhere.stat().st_mode) == 0o700


def test_both_linux_scripts_prepare_hub_in_local_mode():
    install = (DEPLOY / "install.sh").read_text(encoding="utf-8")
    update = (DEPLOY / "update.sh").read_text(encoding="utf-8")
    for text in (install, update):
        assert 'deploy_ensure_hub_models_dir "$MODELS_DIR" "$SERVICE_USER"' in text
    # Après le verrouillage root:<service> 750 du répertoire, jamais avant.
    assert install.index('chmod -R 750 "$MODELS_DIR"') < install.index("deploy_ensure_hub_models_dir")
    assert 'MODELS_DIR="${LLM_GATEWAY_MODELS_DIR:-/models}"' in update
