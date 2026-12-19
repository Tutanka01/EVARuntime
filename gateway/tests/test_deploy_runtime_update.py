"""
Tests de déploiement pour l'unité root `evaruntime-runtime-update` (mise à jour
du runtime llama.cpp depuis la console).

Aucun de ces tests ne touche l'hôte : ni systemd, ni GPU, ni root.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.test_deploy_platform_layer import (
    BASH,
    DEPLOY,
    SHIM_LIB,
    fake_command,
    sandbox_bin,
)

INSTALL_SH = DEPLOY / "install.sh"
UPDATE_SH = DEPLOY / "update.sh"
UNINSTALL_SH = DEPLOY / "uninstall.sh"
PATH_UNIT = DEPLOY / "evaruntime-runtime-update.path"
SERVICE_UNIT = DEPLOY / "evaruntime-runtime-update.service"
DEPLOY_SCRIPTS = (INSTALL_SH, UPDATE_SH)
SHELL_SCRIPTS = (INSTALL_SH, UPDATE_SH, UNINSTALL_SH)
MODE_LIB = DEPLOY / "deploy-mode-lib.sh"

RUNTIME_PATH_UNIT = "evaruntime-runtime-update.path"
RUNTIME_SERVICE_UNIT = "evaruntime-runtime-update.service"


def _directives(path: Path) -> list[tuple[str, str]]:
    """Paires (clé, valeur) actives d'une unité systemd (commentaires ignorés)."""
    items: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";", "[")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        items.append((key.strip(), value.strip()))
    return items


def _directive_map(path: Path) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for key, value in _directives(path):
        mapping.setdefault(key, []).append(value)
    return mapping


def _extract_function(script: Path, name: str) -> str:
    """Extrait verbatim une fonction bash de premier niveau (`nom() {` … `}`)."""
    text = script.read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(name)}\(\) \{{\n(.*?)^\}}\n", text, re.MULTILINE | re.DOTALL)
    assert match is not None, f"Fonction {name}() introuvable dans {script.name}"
    return match.group(0)


def _runtime_block(script: Path) -> str:
    """Extrait le bloc runtime-update d'install.sh ou update.sh."""
    text = script.read_text(encoding="utf-8")
    if script == INSTALL_SH:
        start = text.index("# ── 10b. Mise à jour du runtime depuis la console")
        end = text.index("# ── 11. Démarrage du service", start)
    else:
        start = text.index("# ── Mise à jour du runtime depuis la console")
        end = text.index("# ── Rétention des venvs de release", start)
    return text[start:end]


# ── 1. Unités systemd ─────────────────────────────────────────────────────────


def test_runtime_update_units_exist_and_are_hardened() -> None:
    assert PATH_UNIT.is_file()
    assert SERVICE_UNIT.is_file()

    path_cfg = _directive_map(PATH_UNIT)
    assert path_cfg.get("PathExists") == ["/var/lib/llm-gateway/runtime-update/request.json"]
    assert path_cfg.get("Unit") == [RUNTIME_SERVICE_UNIT]
    assert path_cfg.get("WantedBy") == ["multi-user.target"]

    svc_cfg = _directive_map(SERVICE_UNIT)
    assert svc_cfg.get("Type") == ["oneshot"]
    assert svc_cfg.get("TimeoutStartSec") == ["45min"]
    assert svc_cfg.get("NoNewPrivileges") == ["true"]
    assert svc_cfg.get("RestrictNamespaces") == ["true"]
    assert svc_cfg.get("PrivateTmp") == ["true"]
    assert svc_cfg.get("ProtectHome") == ["true"]
    assert svc_cfg.get("SyslogIdentifier") == ["evaruntime-runtime-update"]

    exec_start = svc_cfg.get("ExecStart")
    assert exec_start == [
        '"/usr/local/bin/evaruntime" runtime update --from-console '
        '"/var/lib/llm-gateway/runtime-update"'
    ]

    # Contrôle positif : le parseur ignore bien les commentaires et voit les directives.
    assert "NoNewPrivileges" in svc_cfg
    assert "PrivateDevices" not in svc_cfg, (
        "PrivateDevices=true masquerait /dev/nvidia* pour les sondes CUDA du runtime."
    )
    assert "ProtectSystem" not in svc_cfg or svc_cfg["ProtectSystem"] != ["strict"], (
        "ProtectSystem=strict empêcherait l'unité root d'écrire sous /opt/llama.cpp et /etc."
    )


def test_runtime_update_path_unit_leaves_path_exists_unquoted() -> None:
    """systemd ne retire pas les guillemets dans PathExists=."""
    path_cfg = _directive_map(PATH_UNIT)
    value = path_cfg["PathExists"][0]
    assert not value.startswith('"') and not value.endswith('"')
    assert value.startswith("/var/lib/llm-gateway/runtime-update/")


# ── 2. Ordre d'activation et comportement cluster / opérateur ────────────────


def test_install_activates_runtime_update_after_cli_shim() -> None:
    text = INSTALL_SH.read_text(encoding="utf-8")
    shim_pos = text.index('deploy_install_cli_shim "$BIN_DIR"')
    unit_pos = text.index("systemctl_enable_now evaruntime-runtime-update.path")
    service_start_pos = text.index("systemctl_restart llm-gateway.service")
    assert shim_pos < unit_pos < service_start_pos, (
        "install.sh doit installer et activer evaruntime-runtime-update APRÈS le shim CLI "
        "(et avant le résumé/démarrage)."
    )
    # Aucune ancienne étape 9c ne doit subsister avant le shim.
    assert "9c. Mise à jour du runtime" not in text


def test_update_activates_runtime_update_after_doctor_venv_switch_and_shim() -> None:
    text = UPDATE_SH.read_text(encoding="utf-8")
    doctor_before = text.index('run_doctor "$STAGED_VENV/bin/python"')
    venv_switch = text.index("\nactivate_staged_venv\n")
    doctor_after = text.index('run_doctor "$INSTALL_DIR/venv/bin/python"')
    shim_refresh = text.index('\nsection "Commande evaruntime"\nrefresh_cli_shim\n')
    unit_pos = text.index("systemctl_enable_now evaruntime-runtime-update.path")
    assert doctor_before < venv_switch < doctor_after < shim_refresh < unit_pos, (
        "update.sh doit installer/activer evaruntime-runtime-update APRÈS doctor, "
        "la bascule du venv et le rafraîchissement du shim CLI."
    )
    assert "4d bis. Mise à jour du runtime" not in text


@pytest.mark.parametrize("script", DEPLOY_SCRIPTS, ids=lambda p: p.name)
def test_runtime_update_block_reads_state_before_copy_and_locks_when_disabled(
    script: Path,
) -> None:
    block = _runtime_block(script)
    state_pos = block.index(
        'RUNTIME_UPDATE_STATE="$(systemctl is-enabled evaruntime-runtime-update.path'
    )
    copy_pos = block.index('"$SCRIPT_DIR/deploy/$unit" > "/etc/systemd/system/$unit"')
    assert state_pos < copy_pos, (
        f"{script.name} doit lire `systemctl is-enabled` AVANT de copier l'unité "
        "(après daemon-reload, une unité neuve apparaît `disabled`)."
    )
    assert "disabled|masked)" in block
    assert 'lock_runtime_update_dir "$RUNTIME_UPDATE_DIR"' in block
    assert 'chown "$SERVICE_USER:$SERVICE_USER" "$RUNTIME_UPDATE_DIR"' in block
    # L'activation passe toujours par systemctl_enable_now (COR-017).
    assert "systemctl_enable_now evaruntime-runtime-update.path" in block
    assert not re.search(r"^\s*systemctl enable --now\s", block, re.MULTILINE)
    # Le bloc utilise le répertoire dérivé de DB_PATH, pas DATA_DIR en dur.
    assert 'RUNTIME_UPDATE_DIR="$(resolve_runtime_update_dir)"' in block
    assert 's|/var/lib/llm-gateway/runtime-update|${ESCAPED_RUNTIME_UPDATE_DIR}|g' in block
    assert 's|/usr/local/bin|${ESCAPED_BIN_DIR}|g' in block
    assert "sed_escape" in block
    assert "$DATA_DIR/runtime-update" not in block


@pytest.mark.parametrize("script", DEPLOY_SCRIPTS, ids=lambda p: p.name)
def test_cluster_mode_disables_existing_units_and_locks_channel_dir(script: Path) -> None:
    block = _runtime_block(script)
    cluster_match = re.search(
        r'if \[\[ "\$EFFECTIVE_MODE" == "cluster" \]\]; then\n(.*?)\nelif ',
        block,
        re.DOTALL,
    )
    assert cluster_match is not None
    cluster_body = cluster_match.group(1)
    assert RUNTIME_PATH_UNIT in cluster_body
    assert RUNTIME_SERVICE_UNIT in cluster_body
    assert 'systemctl stop "$unit"' in cluster_body
    assert 'systemctl disable "$unit"' in cluster_body
    assert 'lock_runtime_update_dir "$RUNTIME_UPDATE_DIR"' in cluster_body


# ── 3. Exécution isolée des helpers bash ─────────────────────────────────────


@pytest.mark.parametrize("script", DEPLOY_SCRIPTS, ids=lambda p: p.name)
@pytest.mark.parametrize(
    ("db_path", "data_dir", "expected"),
    [
        ("/srv/eva/state/gateway.db", "/var/lib/llm-gateway", "/srv/eva/state/runtime-update"),
        ("", "/var/lib/llm-gateway", "/var/lib/llm-gateway/runtime-update"),
        ("", "/var/lib/llm-gateway/", "/var/lib/llm-gateway/runtime-update"),
        ("/srv/a&b|c\\d e/gateway.db", "/var/lib/llm-gateway", "/srv/a&b|c\\d e/runtime-update"),
    ],
    ids=["custom-db-path", "fallback-data-dir", "trailing-slash", "special-chars"],
)
def test_resolve_runtime_update_dir_and_sed_escape(
    script: Path, tmp_path: Path, db_path: str, data_dir: str, expected: str
) -> None:
    env_file = tmp_path / "env"
    if db_path:
        env_file.write_text(f"DB_PATH={db_path}\n", encoding="utf-8")
    else:
        env_file.write_text("ADMIN_SECRET=dummy\n", encoding="utf-8")

    bin_dir = "/opt/my&bin|dir\\1 with spaces"
    helpers = "\n".join(
        _extract_function(script, name) for name in ("sed_escape", "resolve_runtime_update_dir")
    )
    harness = tmp_path / "harness.sh"
    harness.write_text(
        f'set -euo pipefail\n'
        f'source "{MODE_LIB}"\n'
        f'CONFIG_FILE="{env_file}"\n'
        f'DATA_DIR="{data_dir}"\n'
        f'BIN_DIR="$1"\n'
        f'{helpers}\n'
        f'RUNTIME_UPDATE_DIR="$(resolve_runtime_update_dir)"\n'
        f'printf "DIR=%s\\n" "$RUNTIME_UPDATE_DIR"\n'
        f'ESC_DIR="$(sed_escape "$RUNTIME_UPDATE_DIR")"\n'
        f'ESC_BIN="$(sed_escape "$BIN_DIR")"\n'
        f'sed -e "s|/var/lib/llm-gateway/runtime-update|${{ESC_DIR}}|g" '
        f'-e "s|/usr/local/bin|${{ESC_BIN}}|g" "$2" > "$3"\n'
        f'sed -e "s|/var/lib/llm-gateway/runtime-update|${{ESC_DIR}}|g" '
        f'-e "s|/usr/local/bin|${{ESC_BIN}}|g" "$4" > "$5"\n',
        encoding="utf-8",
    )
    out_path_unit = tmp_path / RUNTIME_PATH_UNIT
    out_service_unit = tmp_path / RUNTIME_SERVICE_UNIT
    result = subprocess.run(
        [BASH, str(harness), bin_dir, str(PATH_UNIT), str(out_path_unit),
         str(SERVICE_UNIT), str(out_service_unit)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"DIR={expected}\n"
    assert _directive_map(out_path_unit)["PathExists"] == [f"{expected}/request.json"]
    assert _directive_map(out_service_unit)["ExecStart"] == [
        f'"{bin_dir}/evaruntime" runtime update --from-console "{expected}"'
    ]


# ── 4. Désinstallation ────────────────────────────────────────────────────────


def test_uninstall_lists_and_removes_runtime_update_units(tmp_path: Path) -> None:
    text = UNINSTALL_SH.read_text(encoding="utf-8")
    units_match = re.search(r"^UNITS=\((.*?)\)$", text, re.MULTILINE | re.DOTALL)
    assert units_match is not None
    units = units_match.group(1).split()
    assert RUNTIME_PATH_UNIT in units
    assert RUNTIME_SERVICE_UNIT in units

    assert "evaruntime-runtime-update" in text.splitlines()[141] or re.search(
        r'echo "    - .*evaruntime-runtime-update', text
    )
    assert re.search(r'info ".*evaruntime-runtime-update', text)

    # Exécution réelle dans un sysroot temporaire (comme test_deploy_uninstall.py).
    root = tmp_path / "root"
    src = tmp_path / "src" / "EVARuntime"
    (src / ".git").mkdir(parents=True)
    units_dir = root / "etc" / "systemd" / "system"
    units_dir.mkdir(parents=True)
    for unit in units:
        (units_dir / unit).write_text("[Unit]\n", encoding="utf-8")
    install_dir = root / "opt" / "llm-gateway"
    install_dir.mkdir(parents=True)
    (install_dir / "cli.py").write_text("", encoding="utf-8")
    config_dir = root / "etc" / "llm-gateway"
    config_dir.mkdir(parents=True)
    (config_dir / "env").write_text("ADMIN_SECRET=dummy\n", encoding="utf-8")
    bin_dir = root / "usr" / "local" / "bin"
    subprocess.run(
        [BASH, "-c", f'source "{SHIM_LIB}"; deploy_install_cli_shim "$@"', "bash",
         str(bin_dir), str(install_dir), str(config_dir / "env"), str(src),
         "linux-systemd", "llmservice"],
        check=True, capture_output=True, text=True,
    )

    fake_bin = sandbox_bin(tmp_path)
    calls = tmp_path / "calls.log"
    fake_command(fake_bin, "id", '[ "$1" = "-u" ] && echo 0\nexit 0\n')
    for name in ("systemctl", "userdel", "nginx"):
        fake_command(fake_bin, name, f'echo "{name} $*" >> "{calls}"\n')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLM_GATEWAY_", "EVARUNE_", "EVARUNTIME_"))}
    env.update(PATH=str(fake_bin), HOME=str(tmp_path / "home"), LLM_GATEWAY_SYSROOT=str(root))

    result = subprocess.run(
        [BASH, str(UNINSTALL_SH), "--yes"],
        capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "evaruntime-runtime-update" in result.stdout
    assert not list(units_dir.iterdir())
    log = calls.read_text(encoding="utf-8")
    for unit in (RUNTIME_PATH_UNIT, RUNTIME_SERVICE_UNIT):
        assert f"systemctl stop {unit}" in log
        assert f"systemctl disable {unit}" in log
        assert f"systemctl reset-failed {unit}" in log


# ── 5. Syntaxe bash ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_deploy_scripts_bash_syntax(script: Path) -> None:
    result = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, f"{script.name}: {result.stderr}"
