"""Le layout réellement déployé doit contenir tous les packages importés."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_ROOT = REPO_ROOT / "gateway"
LAYOUT_LIB = GATEWAY_ROOT / "deploy" / "code-layout-lib.sh"
INSTALL_SH = GATEWAY_ROOT / "deploy" / "install.sh"
UPDATE_SH = GATEWAY_ROOT / "deploy" / "update.sh"


def _layout(function: str, *paths: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "bash",
            "-c",
            f'source "$1"; shift; {function} "$@"',
            "bash",
            str(LAYOUT_LIB),
            *(str(path) for path in paths),
        ],
        capture_output=True,
        text=True,
    )


def test_layout_deploye_charge_bootstrap_et_la_politique_du_registre(tmp_path):
    """
    Reproduit la copie de production, puis importe depuis la CIBLE uniquement.

    Un test lancé depuis le checkout verrait toujours `gateway/bootstrap` et
    masquerait exactement la régression qui a échappé à la PR initiale.
    """
    cible = tmp_path / "opt" / "llm-gateway"
    result = _layout("deploy_sync_gateway_code", GATEWAY_ROOT, cible)
    assert result.returncode == 0, result.stderr

    assert (cible / "bootstrap" / "__init__.py").is_file()
    assert (cible / "bootstrap" / "catalog.yaml").is_file()
    assert (cible / "cluster" / "__init__.py").is_file()
    assert (cible / "advisor" / "__init__.py").is_file()
    assert (cible / "requirements.lock").read_bytes() == (
        GATEWAY_ROOT / "requirements.lock"
    ).read_bytes()

    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            "from bootstrap import registry_writer; "
            "import model_registry; "
            "assert model_registry._text_write_policy() is registry_writer",
        ],
        cwd=cible,
        capture_output=True,
        text=True,
    )
    assert imported.returncode == 0, imported.stderr

    cli_contract = subprocess.run(
        [
            sys.executable,
            "-c",
            "from typer.main import get_command; "
            "import cli; "
            "command = get_command(cli.app).commands['bootstrap-apply']; "
            "options = {option for parameter in command.params "
            "for option in getattr(parameter, 'opts', ())}; "
            "assert '--env-file' in options; "
            "assert '--runtime-root' in options; "
            "assert '--option-absente' not in options",
        ],
        cwd=cible,
        capture_output=True,
        text=True,
    )
    # Rich injecte des séquences ANSI dans l'aide sur GitHub Actions. Inspecter
    # le contrat Click vérifie les options sans dépendre du rendu du terminal.
    assert cli_contract.returncode == 0, cli_contract.stderr


def test_layout_deploye_couvre_tous_les_packages_et_importe_main(tmp_path):
    """
    Tout package Python de `gateway/` doit être copié et `main` doit s'importer
    uniquement depuis le répertoire déployé (sans retomber sur le checkout).
    """
    cible = tmp_path / "opt" / "llm-gateway"
    result = _layout("deploy_sync_gateway_code", GATEWAY_ROOT, cible)
    assert result.returncode == 0, result.stderr

    packages = sorted(
        entry.name
        for entry in GATEWAY_ROOT.iterdir()
        if entry.is_dir()
        and not entry.name.startswith(".")
        and entry.name not in {"tests", "__pycache__"}
        and (entry / "__init__.py").is_file()
    )
    assert {"advisor", "bootstrap", "cluster"}.issubset(packages)
    for pkg in packages:
        expected_py = {p.name for p in (GATEWAY_ROOT / pkg).glob("*.py")}
        deployed_dir = cible / pkg
        assert deployed_dir.is_dir(), f"package manquant dans le layout déployé : {pkg}/"
        deployed_py = {p.name for p in deployed_dir.glob("*.py")}
        assert deployed_py == expected_py, (
            f"modules manquants ou en trop dans {pkg}/ : {expected_py ^ deployed_py}"
        )

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["EVARUNTIME_ENV_FILE"] = str(tmp_path / "env-absent")
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; "
            "import main, advisor, advisor_api; "
            "cible = Path.cwd().resolve(); "
            "assert Path(main.__file__).resolve().parent == cible, main.__file__; "
            "assert Path(advisor.__file__).resolve().parent.parent == cible, advisor.__file__; "
            "assert Path(advisor_api.__file__).resolve().parent == cible, advisor_api.__file__",
        ],
        cwd=cible,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert imported.returncode == 0, imported.stderr


def test_synchronisation_retire_un_module_obsolete(tmp_path):
    cible = tmp_path / "opt" / "llm-gateway"
    assert _layout("deploy_sync_gateway_code", GATEWAY_ROOT, cible).returncode == 0
    obsolete_bootstrap = cible / "bootstrap" / "ancien_module.py"
    obsolete_advisor = cible / "advisor" / "ancien_module.py"
    obsolete_bootstrap.write_text("raise RuntimeError('obsolete')\n", encoding="utf-8")
    obsolete_advisor.write_text("raise RuntimeError('obsolete')\n", encoding="utf-8")

    result = _layout("deploy_sync_gateway_code", GATEWAY_ROOT, cible)
    assert result.returncode == 0, result.stderr
    assert not obsolete_bootstrap.exists(), "un module retiré de la release reste importable"
    assert not obsolete_advisor.exists(), "un module retiré de advisor/ reste importable"


def test_installation_neuve_recoit_tous_les_artefacts_operateur(tmp_path):
    cible = tmp_path / "opt" / "llm-gateway"
    result = _layout("deploy_sync_gateway_operational_files", GATEWAY_ROOT, cible)
    assert result.returncode == 0, result.stderr

    expected = {
        "llm-gateway-backup.sh",
        "smoke_test.sh",
        "uninstall.sh",
        "deploy-mode-lib.sh",
        "nginx-lib.sh",
        "cli-shim-lib.sh",
        "uninstall-lib.sh",
        "runtime-variants.yaml.example",
    }
    assert {path.name for path in (cible / "deploy").iterdir()} == expected

    help_result = subprocess.run(
        ["bash", str(cible / "deploy" / "smoke_test.sh"), "--help"],
        capture_output=True,
        text=True,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--base-url" in help_result.stdout


def test_snapshot_et_rollback_restaurent_bootstrap(tmp_path):
    installe = tmp_path / "opt" / "llm-gateway"
    snapshot = tmp_path / "snapshot"
    assert _layout("deploy_sync_gateway_code", GATEWAY_ROOT, installe).returncode == 0
    assert _layout(
        "deploy_sync_gateway_operational_files", GATEWAY_ROOT, installe
    ).returncode == 0
    original = (installe / "bootstrap" / "registry_writer.py").read_text(encoding="utf-8")
    advisor_original = (installe / "advisor" / "report.py").read_text(encoding="utf-8")
    lock_original = (installe / "requirements.lock").read_bytes()
    smoke_original = (installe / "deploy" / "smoke_test.sh").read_text(encoding="utf-8")

    snap = _layout("deploy_snapshot_gateway_code", installe, snapshot)
    assert snap.returncode == 0, snap.stderr
    (installe / "bootstrap" / "registry_writer.py").write_text(
        "raise RuntimeError('release cassée')\n", encoding="utf-8"
    )
    (installe / "bootstrap" / "module_nouveau.py").write_text("", encoding="utf-8")
    (installe / "advisor" / "report.py").write_text(
        "raise RuntimeError('release cassée')\n", encoding="utf-8"
    )
    (installe / "advisor" / "module_nouveau.py").write_text("", encoding="utf-8")
    (installe / "requirements.lock").write_text("release cassée\n", encoding="utf-8")
    (installe / "deploy" / "smoke_test.sh").write_text(
        "exit 99\n", encoding="utf-8"
    )

    restore = _layout("deploy_restore_gateway_code", snapshot, installe)
    assert restore.returncode == 0, restore.stderr
    assert (installe / "bootstrap" / "registry_writer.py").read_text(encoding="utf-8") == original
    assert not (installe / "bootstrap" / "module_nouveau.py").exists()
    assert (installe / "advisor" / "report.py").read_text(encoding="utf-8") == advisor_original
    assert not (installe / "advisor" / "module_nouveau.py").exists()
    assert (installe / "requirements.lock").read_bytes() == lock_original
    assert (installe / "deploy" / "smoke_test.sh").read_text(encoding="utf-8") == smoke_original


def test_install_et_update_utilisent_le_layout_partage():
    install = INSTALL_SH.read_text(encoding="utf-8")
    update = UPDATE_SH.read_text(encoding="utf-8")

    assert 'source "$SCRIPT_DIR/deploy/code-layout-lib.sh"' in install
    assert 'deploy_sync_gateway_code "$SCRIPT_DIR" "$INSTALL_DIR"' in install
    assert 'deploy_sync_static_files "$SCRIPT_DIR" "$INSTALL_DIR"' in install
    assert 'deploy_sync_gateway_operational_files "$SCRIPT_DIR" "$INSTALL_DIR"' in install
    assert 'source "$SCRIPT_DIR/deploy/code-layout-lib.sh"' in update
    assert 'deploy_sync_gateway_code "$SCRIPT_DIR" "$INSTALL_DIR"' in update
    assert 'deploy_sync_static_files "$SCRIPT_DIR" "$INSTALL_DIR"' in update
    assert 'deploy_sync_gateway_operational_files "$SCRIPT_DIR" "$INSTALL_DIR"' in update
    assert 'deploy_snapshot_gateway_code "$INSTALL_DIR" "$CODE_SNAPSHOT"' in update
    assert 'deploy_restore_gateway_code "$snapshot" "$INSTALL_DIR"' in update


def test_layout_refuse_une_cible_dangereuse_ou_identique():
    identique = _layout("deploy_sync_gateway_code", GATEWAY_ROOT, GATEWAY_ROOT)
    assert identique.returncode != 0
    assert "dangereuses ou identiques" in identique.stderr

    racine = _layout("deploy_sync_gateway_code", GATEWAY_ROOT, Path("/"))
    assert racine.returncode != 0
    assert "dangereuses ou identiques" in racine.stderr


def test_macos_livre_son_propre_desinstalleur_a_cote_des_libs(tmp_path):
    """`evaruntime uninstall` exécute la copie installée : elle doit être la
    version launchd (pas celle de deploy/, systemd) et trouver ses libs."""
    macos_lib = GATEWAY_ROOT / "deploy-macos" / "code-layout-lib.sh"
    cible = tmp_path / "gateway"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; deploy_sync_gateway_operational_files "$2" "$3" '
            '&& deploy_sync_macos_uninstaller "$2" "$3"',
            "bash",
            str(macos_lib),
            str(GATEWAY_ROOT),
            str(cible),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    installe = cible / "deploy" / "uninstall.sh"
    assert installe.read_bytes() == (
        GATEWAY_ROOT / "deploy-macos" / "uninstall.sh"
    ).read_bytes()
    assert "launchctl" in installe.read_text(encoding="utf-8")
    assert (cible / "deploy" / "cli-shim-lib.sh").is_file()
    assert (cible / "deploy" / "uninstall-lib.sh").is_file()
    assert (cible / "deploy" / "smoke_test.sh").is_file()


@pytest.mark.parametrize("arbre", ["deploy", "deploy-macos"])
def test_les_desinstalleurs_installes_trouvent_leurs_libs(tmp_path, arbre):
    """La copie installée source cli-shim-lib.sh, uninstall-lib.sh, nginx-lib.sh (Linux) et
    deploy-mode-lib.sh depuis son propre répertoire : `--help` le prouve sans
    rien exécuter (il sort pendant la lecture des options)."""
    cible = tmp_path / "gateway"
    script = 'source "$1"; deploy_sync_gateway_operational_files "$2" "$3"'
    if arbre == "deploy-macos":
        script += ' && deploy_sync_macos_uninstaller "$2" "$3"'
    result = subprocess.run(
        ["bash", "-c", script, "bash",
         str(GATEWAY_ROOT / arbre / "code-layout-lib.sh"), str(GATEWAY_ROOT), str(cible)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    aide = subprocess.run(
        ["bash", str(cible / "deploy" / "uninstall.sh"), "--help"],
        capture_output=True, text=True, timeout=30,
    )
    assert aide.returncode == 0, aide.stderr
    assert "--purge" in aide.stdout
    assert "Jamais supprimés" in aide.stdout


@pytest.mark.parametrize("arbre", ["deploy", "deploy-macos"])
def test_synchronisation_statique_retire_les_bundles_obsoletes(tmp_path, arbre):
    """Un bundle Vite hashé d'une release précédente doit être supprimé lors de la synchro."""
    source = tmp_path / "src"
    cible = tmp_path / "target"

    # Source : nouvelle release avec bundle hashé frais.
    (source / "static" / "admin" / "assets").mkdir(parents=True)
    (source / "static" / "dashboard.html").write_text("<html>new</html>\n", encoding="utf-8")
    (source / "static" / "admin" / "index.html").write_text("<html>spa-v2</html>\n", encoding="utf-8")
    (source / "static" / "admin" / "assets" / "index-NewHash99.js").write_text(
        "console.log('v2');\n", encoding="utf-8"
    )

    # Cible : ancienne release avec bundles hashés obsolètes.
    stale_dir = cible / "static" / "admin" / "assets"
    stale_dir.mkdir(parents=True)
    stale_js = stale_dir / "index-OldHash01.js"
    stale_css = stale_dir / "index-OldHash01.css"
    stale_js.write_text("console.log('v1');\n", encoding="utf-8")
    stale_css.write_text("body{}\n", encoding="utf-8")
    assert stale_js.is_file() and stale_css.is_file()

    lib = GATEWAY_ROOT / arbre / "code-layout-lib.sh"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; deploy_sync_static_files "$2" "$3"',
            "bash",
            str(lib),
            str(source),
            str(cible),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    # Contrôle positif : les nouveaux artefacts sont présents.
    assert (cible / "static" / "dashboard.html").read_text(encoding="utf-8") == "<html>new</html>\n"
    assert (cible / "static" / "admin" / "index.html").read_text(encoding="utf-8") == "<html>spa-v2</html>\n"
    assert (cible / "static" / "admin" / "assets" / "index-NewHash99.js").is_file()
    # Régression : aucun bundle obsolète ne subsiste.
    assert not stale_js.exists(), "un bundle JS hashé obsolète reste sur disque après update"
    assert not stale_css.exists(), "un bundle CSS hashé obsolète reste sur disque après update"
    assert {p.name for p in stale_dir.iterdir()} == {"index-NewHash99.js"}


def test_synchronisation_statique_refuse_cible_dangereuse_ou_identique(tmp_path):
    identique = _layout("deploy_sync_static_files", tmp_path, tmp_path)
    assert identique.returncode != 0
    assert "dangereuses ou identiques" in identique.stderr

    racine = _layout("deploy_sync_static_files", tmp_path, Path("/"))
    assert racine.returncode != 0
    assert "dangereuses ou identiques" in racine.stderr
