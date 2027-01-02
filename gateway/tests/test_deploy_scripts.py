"""
Tests des scripts de déploiement : unité root `evaruntime-runtime-update`,
désinstalleurs Linux/macOS et prérequis déclaratifs (OPS-011).

Aucun test ne touche l'hôte : unités et scripts sont lus ou exécutés dans des
répertoires temporaires avec des commandes système factices.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.test_deploy_install import (
    BASH,
    DEPLOY,
    DEPLOY_MACOS,
    SHIM_LIB,
    fake_command,
    run_bash,
    sandbox_bin,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_DEPLOY = REPO_ROOT / "gateway" / "deploy"
AGENT_DEPLOY = REPO_ROOT / "node_agent" / "deploy"
DEPLOYMENT_DOC = REPO_ROOT / "docs" / "deployment.md"

INSTALL_SH = DEPLOY / "install.sh"
UPDATE_SH = DEPLOY / "update.sh"
UNINSTALL_SH = DEPLOY / "uninstall.sh"
DEPLOY_SCRIPTS = (INSTALL_SH, UPDATE_SH)
SHELL_SCRIPTS = (INSTALL_SH, UPDATE_SH, UNINSTALL_SH)
PATH_UNIT = DEPLOY / "evaruntime-runtime-update.path"
SERVICE_UNIT = DEPLOY / "evaruntime-runtime-update.service"
MODE_LIB = DEPLOY / "deploy-mode-lib.sh"
RUNTIME_PATH_UNIT = "evaruntime-runtime-update.path"
RUNTIME_SERVICE_UNIT = "evaruntime-runtime-update.service"

LINUX_UNINSTALL = DEPLOY / "uninstall.sh"
MACOS_UNINSTALL = DEPLOY_MACOS / "uninstall.sh"
UNINSTALL_LIB = DEPLOY / "uninstall-lib.sh"
GUARD_FUNCTIONS = ("normalize_path", "remove_tree", "installed_value", "show_kept", "confirm")

# Scripts dont le préflight est déclaratif et donc dérivable. Ce sont les quatre
# points d'entrée privilégiés : installer et mettre à jour, gateway et nœud.
COVERED_SCRIPTS = (
    GATEWAY_DEPLOY / "install.sh",
    GATEWAY_DEPLOY / "update.sh",
    AGENT_DEPLOY / "install-agent.sh",
    AGENT_DEPLOY / "update-agent.sh",
)

# Déclaration : NOM_REQUIRED_COMMANDS[_VARIANTE]=(cmd cmd cmd)
_ARRAY_RE = re.compile(
    r"^(?P<name>[A-Z][A-Z0-9_]*_(?:REQUIRED|OPTIONAL)_COMMANDS[A-Z0-9_]*)"
    r"=\((?P<body>[^)]*)\)",
    re.MULTILINE,
)

# `command -v <nom littéral>` : la forme qu'on interdit dans les scripts
# couverts. Un `command -v "$var"` (la boucle de préflight) ne correspond pas,
# puisqu'il commence par un guillemet ou un `$`.
_LITERAL_COMMAND_V_RE = re.compile(r"command -v\s+(?P<name>[A-Za-z][A-Za-z0-9_.+-]*)")

# Un nom de commande plausible : évite qu'un commentaire mal placé dans un
# tableau n'injecte du bruit dans la liste dérivée.
_COMMAND_NAME_RE = re.compile(r"^[a-z][a-z0-9_.+-]*$")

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

    # Exécution réelle dans un sysroot temporaire (comme les tests uninstall).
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

# ── Désinstalleurs Linux et macOS ───────────────────────────────────────────

def _write(path: Path, content: str = "x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _install_shim(bin_dir: Path, home: Path, env_file: Path, src: Path, platform: str) -> None:
    result = run_bash(
        f'source "{SHIM_LIB}"; deploy_install_cli_shim "$@"',
        str(bin_dir), str(home), str(env_file), str(src), platform,
        "llmservice" if platform == "linux-systemd" else "",
    )
    assert result.returncode == 0, result.stderr


def _clean_environ() -> dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("LLM_GATEWAY_", "EVARUNE_", "EVARUNTIME_"))}


# ── Linux ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def linux_host(tmp_path):
    root = tmp_path / "root"
    src = tmp_path / "src" / "EVARuntime"
    (src / ".git").mkdir(parents=True)
    paths = {
        "install": root / "opt" / "llm-gateway",
        "config": root / "etc" / "llm-gateway",
        "data": root / "var" / "lib" / "llm-gateway",
        "log": root / "var" / "log" / "llm-gateway",
        "models": root / "models",
        "llama": root / "opt" / "llama.cpp",
        "bin": root / "usr" / "local" / "bin",
        "units": root / "etc" / "systemd" / "system",
        "journald": root / "etc" / "systemd" / "journald.conf.d" / "llm-gateway.conf",
        "site": root / "etc" / "nginx" / "sites-available" / "llm-gateway",
        "link": root / "etc" / "nginx" / "sites-enabled" / "llm-gateway",
        "src": src,
    }
    _write(paths["install"] / "cli.py")
    _write(paths["install"] / "venv" / "bin" / "python")
    for unit in ("llm-gateway.service", "llm-gateway-backup.timer", "llm-gateway-backup.service"):
        _write(paths["units"] / unit)
    _write(paths["journald"])
    _write(paths["config"] / "env", "ADMIN_SECRET=not-a-real-secret-for-tests\n")
    _write(paths["data"] / "models.yaml", "models: []\n")
    _write(paths["data"] / "gateway.db")
    _write(paths["log"] / "gateway.log")
    _write(paths["models"] / "model.gguf")
    _write(paths["llama"] / "current" / "llama-server")
    _write(paths["site"], "server { listen 443 ssl; }\n")
    _write(paths["config"] / "nginx-site.installed", "server { listen 443 ssl; }\n")
    paths["link"].parent.mkdir(parents=True, exist_ok=True)
    paths["link"].symlink_to(paths["site"])
    _install_shim(paths["bin"], paths["install"], paths["config"] / "env", src, "linux-systemd")

    bin_dir = sandbox_bin(tmp_path)
    calls = tmp_path / "calls.log"
    # `id -u` → root ; `id llmservice` → le compte existe.
    fake_command(bin_dir, "id", '[ "$1" = "-u" ] && echo 0\nexit 0\n')
    for name in ("systemctl", "userdel", "nginx"):
        fake_command(bin_dir, name, f'echo "{name} $*" >> "{calls}"\n')
    env = _clean_environ()
    env.update(PATH=str(bin_dir), HOME=str(tmp_path / "home"), LLM_GATEWAY_SYSROOT=str(root))
    return paths, env, calls


def _run_linux(env, *args, stdin: str | None = ""):
    return subprocess.run(
        [BASH, str(LINUX_UNINSTALL), *args],
        input=stdin, capture_output=True, text=True, env=env, timeout=60,
        stdin=subprocess.DEVNULL if stdin is None else None,
    )


def _snapshot(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*")}


@pytest.mark.parametrize("answer", ["n\n", "", None], ids=["non", "entree-vide", "stdin-ferme"])
def test_linux_asks_first_and_a_refusal_changes_nothing(linux_host, answer):
    paths, env, calls = linux_host
    root = Path(env["LLM_GATEWAY_SYSROOT"])
    before = _snapshot(root)
    result = _run_linux(env, stdin=answer)
    assert result.returncode == 1
    assert "Désinstaller EVARuntime ? [o/N]" in result.stdout
    assert "rien n'a été modifié" in result.stdout
    assert _snapshot(root) == before
    assert not calls.exists(), "une commande système a été lancée avant la confirmation"


def test_linux_default_keeps_data_models_runtime_and_account(linux_host):
    paths, env, calls = linux_host
    result = _run_linux(env, stdin="o\n")
    assert result.returncode == 0, result.stdout + result.stderr

    for removed in ("install", "journald", "site"):
        assert not paths[removed].exists(), removed
    assert not (paths["config"] / "nginx-site.installed").exists()
    assert not paths["link"].is_symlink()
    assert not list(paths["units"].iterdir())
    assert not (paths["bin"] / "evaruntime").exists()
    assert not (paths["bin"] / "eva").is_symlink()

    for kept in ("config", "data", "log", "models", "llama", "src"):
        assert paths[kept].exists(), f"{kept} supprimé sans --purge"
    assert (paths["config"] / "env").is_file()
    assert (paths["models"] / "model.gguf").is_file()

    log = calls.read_text(encoding="utf-8")
    assert "systemctl stop llm-gateway.service" in log
    assert "systemctl disable llm-gateway-backup.timer" in log
    assert "userdel" not in log
    assert f"pour le supprimer : sudo rm -rf -- {paths['src']}" in result.stdout


def test_linux_purge_needs_a_second_confirmation_listing_the_paths(linux_host):
    paths, env, calls = linux_host
    root = Path(env["LLM_GATEWAY_SYSROOT"])
    before = _snapshot(root)
    result = _run_linux(env, "--purge", stdin="o\nn\n")
    assert result.returncode == 1
    for listed in ("config", "data", "models", "llama"):
        assert str(paths[listed]) in result.stdout, listed
    assert "llmservice" in result.stdout
    assert _snapshot(root) == before
    assert not calls.exists()


def test_linux_purge_keeps_models_runtime_and_checkout_and_prints_them(linux_host):
    paths, env, calls = linux_host
    result = _run_linux(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    for removed in ("install", "config", "data", "log"):
        assert not paths[removed].exists(), removed
    assert "userdel llmservice" in calls.read_text(encoding="utf-8")
    assert (paths["models"] / "model.gguf").is_file(), "--purge a supprimé les modèles"
    assert (paths["llama"] / "current" / "llama-server").is_file(), "--purge a supprimé le runtime"
    assert (paths["src"] / ".git").is_dir()
    for kept in ("models", "llama", "src"):
        assert f"sudo rm -rf -- {paths[kept]}" in result.stdout, kept
    # Taille lue par du, y compris pour un petit répertoire (BSD du la cadre à droite).
    for kept in ("models", "src"):
        assert re.search(rf"- \S.* : {re.escape(str(paths[kept]))} \(\S+\)\n", result.stdout), kept


def _custom_linux_layout(root: Path) -> dict[str, Path]:
    """Installation hors défauts : chemins que seul l'env (ou le shim) connaît."""
    base = root / "srv" / "eva"
    custom = {
        "install": base / "gateway",
        "env": base / "conf" / "env",
        "state": base / "state",
        "logs": base / "logs",
        "registry": base / "registry" / "models.yaml",
        "registry_neighbour": base / "registry" / "other-stack.yaml",
    }
    _write(custom["install"] / "cli.py")
    _write(custom["env"], (
        "ADMIN_SECRET=not-a-real-secret-for-tests\n"
        f"DB_PATH={custom['state']}/gateway.db\n"
        f"LOG_DIR={custom['logs']}\n"
        f"MODELS_CONFIG_PATH={custom['registry']}\n"
    ))
    _write(custom["state"] / "gateway.db")
    _write(custom["logs"] / "gateway.log")
    _write(custom["registry"], "models: []\n")
    _write(custom["registry_neighbour"])
    return custom


@pytest.mark.parametrize("source", ["variables-du-shim", "relu-dans-le-shim"])
def test_linux_purge_targets_the_real_install_not_the_defaults(linux_host, source):
    """`evaruntime uninstall` exporte EVARUNTIME_* ; un appel direct relit le shim."""
    paths, env, _ = linux_host
    custom = _custom_linux_layout(Path(env["LLM_GATEWAY_SYSROOT"]))
    if source == "variables-du-shim":
        # Le shim installé désigne encore les défauts : les variables priment.
        env.update(EVARUNTIME_HOME=str(custom["install"]),
                   EVARUNTIME_ENV_FILE=str(custom["env"]), EVARUNTIME_SRC=str(paths["src"]))
    else:
        _install_shim(paths["bin"], custom["install"], custom["env"], paths["src"],
                      "linux-systemd")
    result = _run_linux(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr

    for removed in ("install", "env", "state", "logs", "registry"):
        assert not custom[removed].exists(), f"{removed} conservé : --purge a visé les défauts"
    assert custom["registry_neighbour"].is_file(), "registre hors données : son fichier seul"
    # Contrôle négatif : les répertoires par défaut n'appartiennent pas à cette
    # installation et restent intacts.
    for default in ("config", "data", "log", "models", "llama"):
        assert paths[default].exists(), f"{default} (défaut) supprimé à tort"
    assert str(custom["state"]) in result.stdout


def test_linux_default_paths_are_used_when_the_env_declares_nothing(linux_host):
    """Contrôle positif du précédent : sans valeur dans l'env, les défauts servent."""
    paths, env, _ = linux_host
    result = _run_linux(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    for removed in ("config", "data", "log"):
        assert not paths[removed].exists(), removed


def test_linux_keeps_foreign_eva_and_modified_vhost(linux_host):
    paths, env, _ = linux_host
    (paths["bin"] / "eva").unlink()
    _write(paths["bin"] / "eva", "#!/bin/sh\necho not ours\n")
    _write(paths["site"], "server { server_name edited.example; }\n")
    result = _run_linux(env, "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (paths["bin"] / "eva").read_text(encoding="utf-8") == "#!/bin/sh\necho not ours\n"
    assert paths["site"].read_text(encoding="utf-8") == "server { server_name edited.example; }\n"
    assert paths["link"].is_symlink()
    assert not (paths["bin"] / "evaruntime").exists()
    assert "conservé" in result.stderr


def test_linux_never_deletes_an_install_dir_holding_the_checkout(linux_host, tmp_path):
    paths, env, _ = linux_host
    inner_src = paths["install"] / "checkout"
    (inner_src / ".git").mkdir(parents=True)
    _install_shim(paths["bin"], paths["install"], paths["config"] / "env", inner_src,
                  "linux-systemd")
    result = _run_linux(env, "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (inner_src / ".git").is_dir()
    assert "contient le checkout source" in result.stdout + result.stderr


def test_linux_refuses_without_root(linux_host):
    paths, env, calls = linux_host
    fake_command(Path(env["PATH"]), "id", '[ "$1" = "-u" ] && echo 1000\nexit 0\n')
    result = _run_linux(env, "--yes", stdin=None)
    assert result.returncode == 1
    assert "root" in result.stderr
    assert paths["install"].exists()
    assert not calls.exists()


# ── macOS ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def macos_host(tmp_path):
    home = tmp_path / "home"
    base = home / "Library" / "Application Support" / "evaruntime"
    brew = tmp_path / "brew"
    src = tmp_path / "src" / "EVARuntime"
    (src / ".git").mkdir(parents=True)
    paths = {
        "install": base / "gateway",
        "data": base / "data",
        "log": base / "logs",
        "models": base / "models",
        "llama": base / "llama.cpp",
        "backup": base / "backup",
        "config": home / ".config" / "evaruntime",
        "bin": brew / "bin",
        "plist": tmp_path / "LaunchDaemons" / "com.evaruntime.gateway.plist",
        "src": src,
    }
    _write(paths["install"] / "main.py")
    _write(paths["data"] / "gateway.db")
    _write(paths["log"] / "gateway.log")
    _write(paths["models"] / "model.gguf")
    _write(paths["llama"] / "llama-server")
    _write(paths["backup"] / "old" / "main.py")
    _write(paths["config"] / "env", "ADMIN_SECRET=not-a-real-secret-for-tests\n")
    _write(paths["plist"], "<plist/>\n")
    _install_shim(paths["bin"], paths["install"], paths["config"] / "env", src, "macos-launchd")

    bin_dir = sandbox_bin(tmp_path)
    calls = tmp_path / "calls.log"
    fake_command(bin_dir, "brew", f'[ "$1" = "--prefix" ] && echo "{brew}"\nexit 0\n')
    # sudo factice : journalise puis exécute (launchctl est factice lui aussi,
    # et rm ne vise que le plist temporaire).
    fake_command(bin_dir, "sudo", f'echo "sudo $*" >> "{calls}"\nexec "$@"\n')
    # Le job disparaît au deuxième `print` qui suit bootout, comme un service qui
    # finit ses réponses en cours.
    state = tmp_path / "launchd-stopping"
    fake_command(bin_dir, "launchctl", f"""echo "launchctl $*" >> "{calls}"
case "$1" in
    bootout) echo x > "{state}" ;;
    print) [ -e "{state}" ] || exit 0
        [ -s "{state}" ] || exit 113
        : > "{state}" ;;
esac
exit 0
""")
    env = _clean_environ()
    env.update(PATH=str(bin_dir), HOME=str(home), EVARUNE_PLIST_PATH=str(paths["plist"]))
    return paths, env, calls


def _run_macos(env, *args, stdin: str | None = ""):
    return subprocess.run(
        [BASH, str(MACOS_UNINSTALL), *args],
        input=stdin, capture_output=True, text=True, env=env, timeout=60,
        stdin=subprocess.DEVNULL if stdin is None else None,
    )


@pytest.mark.parametrize("answer", ["n\n", None], ids=["non", "stdin-ferme"])
def test_macos_asks_before_stopping_anything(macos_host, answer):
    paths, env, calls = macos_host
    before = _snapshot(Path(env["HOME"]))
    result = _run_macos(env, stdin=answer)
    assert result.returncode == 1
    assert "Désinstaller EVARuntime ? [o/N]" in result.stdout
    assert not calls.exists(), "sudo/launchctl appelé avant la confirmation"
    assert _snapshot(Path(env["HOME"])) == before
    assert paths["plist"].exists()
    assert (paths["bin"] / "evaruntime").exists()


def test_macos_default_keeps_models_config_and_data(macos_host):
    paths, env, calls = macos_host
    result = _run_macos(env, stdin="o\n")
    assert result.returncode == 0, result.stdout + result.stderr
    log = calls.read_text(encoding="utf-8")
    assert "launchctl bootout system/com.evaruntime.gateway" in log
    assert not paths["plist"].exists()
    assert not paths["install"].exists()
    assert not (paths["bin"] / "evaruntime").exists()
    assert not (paths["bin"] / "eva").is_symlink()
    for kept in ("models", "config", "data", "log", "llama", "backup", "src"):
        assert paths[kept].exists(), f"{kept} supprimé sans --purge"
    assert f"pour le supprimer : rm -rf -- {paths['src']}" in result.stdout


def test_macos_purge_keeps_models_runtime_and_checkout_and_prints_them(macos_host):
    paths, env, _ = macos_host
    result = _run_macos(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    for removed in ("install", "config", "data", "log", "backup"):
        assert not paths[removed].exists(), removed
    assert (paths["models"] / "model.gguf").is_file(), "--purge a supprimé les modèles"
    assert (paths["llama"] / "llama-server").is_file(), "--purge a supprimé le runtime"
    assert (paths["src"] / ".git").is_dir()
    # Chemin avec espace : la commande affichée doit rester exécutable telle quelle.
    quoted = str(paths["models"]).replace(" ", "\\ ")
    assert f"rm -rf -- {quoted}" in result.stdout
    assert "sudo rm" not in result.stdout, "macOS : fichiers de l'utilisateur, pas de sudo"


def test_macos_purge_follows_the_env_file_and_never_touches_a_models_override(macos_host):
    """EVARUNE_MODELS_DIR=$HOME/models (dossier de l'utilisateur) survit à --purge."""
    paths, env, _ = macos_host
    home = Path(env["HOME"])
    state = home / "eva-state"
    _write(state / "gateway.db")
    _write(home / "eva-logs" / "gateway.log")
    _write(paths["config"] / "env", (
        "ADMIN_SECRET=not-a-real-secret-for-tests\n"
        f"DB_PATH={state}/gateway.db\nLOG_DIR={home / 'eva-logs'}\n"
    ))
    own_models = home / "models"
    _write(own_models / "personal.gguf")
    env.update(EVARUNE_MODELS_DIR=str(own_models),
               EVARUNTIME_ENV_FILE=str(paths["config"] / "env"))
    result = _run_macos(env, "--purge", "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not state.exists() and not (home / "eva-logs").exists()
    assert (own_models / "personal.gguf").is_file()
    assert paths["data"].exists(), "data/ par défaut n'est pas celui que l'env déclare"
    assert f"rm -rf -- {own_models}" in result.stdout


def test_macos_purge_second_refusal_changes_nothing(macos_host):
    paths, env, calls = macos_host
    before = _snapshot(Path(env["HOME"]))
    result = _run_macos(env, "--purge", stdin="o\nn\n")
    assert result.returncode == 1
    assert str(paths["models"]) in result.stdout
    assert _snapshot(Path(env["HOME"])) == before
    assert not calls.exists()


def test_macos_legacy_flags_are_still_accepted(macos_host):
    paths, env, _ = macos_host
    result = _run_macos(env, "--force", "--keep-data", "--keep-config", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert paths["models"].exists() and paths["config"].exists()
    assert not paths["install"].exists()


def test_macos_keeps_a_foreign_evaruntime(macos_host):
    paths, env, _ = macos_host
    (paths["bin"] / "eva").unlink()
    (paths["bin"] / "evaruntime").write_text("#!/bin/sh\necho other\n", encoding="utf-8")
    result = _run_macos(env, "--yes", stdin=None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (paths["bin"] / "evaruntime").read_text(encoding="utf-8") == "#!/bin/sh\necho other\n"


# ── Garde-fous de suppression (deploy/uninstall-lib.sh, source unique) ──────


def _defines(text: str, name: str) -> bool:
    return re.search(rf"^{name}\(\) \{{$", text, re.M) is not None


@pytest.mark.parametrize("script", [LINUX_UNINSTALL, MACOS_UNINSTALL], ids=["linux", "macos"])
def test_uninstallers_source_the_guards_instead_of_copying_them(script):
    """Une copie locale masquerait silencieusement la source unique."""
    lib = UNINSTALL_LIB.read_text(encoding="utf-8")
    # Contrôle positif : la recherche voit bien les définitions de la lib.
    assert all(_defines(lib, name) for name in GUARD_FUNCTIONS)
    text = script.read_text(encoding="utf-8")
    assert re.search(r'^source "\$\w+/uninstall-lib\.sh"$', text, re.M), f"{script}: lib non sourcée"
    copies = [name for name in GUARD_FUNCTIONS if _defines(text, name)]
    assert not copies, f"{script}: copies locales {copies}"


def _remove_tree(tmp_path: Path, target: str, src: str = ""):
    """
    remove_tree isolé : `rm` est une fonction qui journalise au lieu de
    supprimer. Rien ne peut donc toucher l'hôte, même si un garde cédait sur
    « /opt/ ».
    """
    harness = (
        "set -euo pipefail\n"
        'warn() { echo "WARN $*"; }\ninfo() { echo "INFO $*"; }\n'
        'rm() { echo "RM $*"; }\n'
        'source "$3"\n'
        'PROTECTED_PATHS=(/opt /usr/local /var/lib "$HOME" "$HOME/.config")\n'
        'SRC_DIR="$2"\n'
        'remove_tree "$1"\n'
    )
    env = {"PATH": str(sandbox_bin(tmp_path)), "HOME": str(tmp_path / "home")}
    return subprocess.run([BASH, "-c", harness, "bash", target, src, str(UNINSTALL_LIB)],
                          capture_output=True, text=True, env=env, timeout=30)


@pytest.mark.parametrize("target", [
    "/opt/", "//opt", "/opt//", "/usr//local/", "/var/lib/", "/", "//", "",
    "relative/dir", "/srv/eva/../..", "/srv/./eva",
])
def test_remove_tree_refuses_disguised_protected_or_ambiguous_paths(tmp_path, target):
    result = _remove_tree(tmp_path, target)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "RM" not in result.stdout, f"« {target} » aurait été supprimé"
    assert "Suppression refusée" in result.stdout


def test_remove_tree_normalizes_home_and_checkout_before_comparing(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    # $HOME écrit avec « / » final ou doublé reste protégé.
    for disguised in (f"{home}/", f"{home}//", f"{tmp_path}//home"):
        result = _remove_tree(tmp_path, disguised)
        assert "RM" not in result.stdout, disguised
    # Parent du checkout, écrit autrement que le checkout lui-même.
    (tmp_path / "parent" / "src").mkdir(parents=True)
    result = _remove_tree(tmp_path, f"{tmp_path}//parent/", src=f"{tmp_path}/parent//src/")
    assert "RM" not in result.stdout
    assert "contient le checkout source" in result.stdout


def test_remove_tree_deletes_the_normalized_path(tmp_path):
    """Contrôle positif : un chemin légitime est bien supprimé, sous sa forme normalisée."""
    victim = tmp_path / "eva" / "state"
    victim.mkdir(parents=True)
    result = _remove_tree(tmp_path, f"{tmp_path}//eva/state/")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"RM -rf -- {victim}\n" in result.stdout

# ── Prérequis déclaratifs et documentation (OPS-011) ────────────────────────

def _script_text(script: Path) -> str:
    return script.read_text(encoding="utf-8")


def _strip_comment(line: str) -> str:
    """Retire un commentaire de fin de ligne bash (aucun `#` dans un nom de commande)."""
    return line.split("#", 1)[0]


def derive_declared_commands(script: Path) -> dict[str, tuple[str, ...]]:
    """
    Lit les tableaux `*_REQUIRED_COMMANDS*` / `*_OPTIONAL_COMMANDS*` du script.

    C'est LE mécanisme de dérivation : la liste attendue par ce test n'est écrite
    nulle part ici, elle est extraite du code de production.
    """
    declared: dict[str, tuple[str, ...]] = {}
    for match in _ARRAY_RE.finditer(_script_text(script)):
        body = " ".join(_strip_comment(line) for line in match["body"].splitlines())
        tokens = tuple(
            token for token in body.split() if _COMMAND_NAME_RE.match(token)
        )
        declared[match["name"]] = tokens
    return declared


def all_declared_commands() -> set[str]:
    """Union des commandes déclarées par tous les scripts couverts."""
    found: set[str] = set()
    for script in COVERED_SCRIPTS:
        for commands in derive_declared_commands(script).values():
            found.update(commands)
    return found


def documented_commands() -> set[str]:
    """
    Littéraux `` `commande` `` présents dans la SECTION 1 de deployment.md.

    La section est découpée sur ses titres, pas cherchée dans tout le document :
    citer `rsync` au détour de la section 13 ne documente pas un prérequis.
    """
    text = DEPLOYMENT_DOC.read_text(encoding="utf-8")
    start = text.index("\n## 1. Prérequis")
    end = text.index("\n## 2.", start)
    section = text[start:end]
    return {
        token for token in re.findall(r"`([^`\n]+)`", section)
        if _COMMAND_NAME_RE.match(token)
    }


# ── 1. La dérivation voit quelque chose (contrôle positif du mécanisme) ────────

@pytest.mark.parametrize("script", COVERED_SCRIPTS, ids=lambda p: p.name)
def test_script_declares_its_commands_in_named_arrays(script: Path) -> None:
    """Chaque script couvert expose au moins un tableau déclaratif non vide."""
    declared = derive_declared_commands(script)
    assert declared, (
        f"{script.name} ne déclare aucun tableau *_REQUIRED_COMMANDS* : la "
        "dérivation d'OPS-011 ne voit plus rien et ce test est devenu inerte."
    )
    non_empty = {name: cmds for name, cmds in declared.items() if cmds}
    assert non_empty, (
        f"{script.name} : tous les tableaux dérivés sont vides — le parseur ne "
        f"reconnaît plus la syntaxe. Tableaux vus : {sorted(declared)}"
    )


def test_derivation_finds_the_defect_that_opened_this_item() -> None:
    """
    Contrôle positif nommé : `rsync` doit sortir de la dérivation.

    C'est la dépendance qui a fait échouer deux installations réelles. Si elle
    n'est plus dérivée, le mécanisme est cassé, quoi que disent les autres tests.
    """
    agent_commands = set()
    for commands in derive_declared_commands(AGENT_DEPLOY / "install-agent.sh").values():
        agent_commands.update(commands)
    assert "rsync" in agent_commands, (
        "install-agent.sh n'expose plus `rsync` par ses tableaux déclaratifs : "
        "soit la dépendance a disparu, soit le parseur de ce test ne la voit "
        "plus. Dans les deux cas, OPS-011 n'est plus couvert."
    )


def test_derivation_rejects_non_command_tokens() -> None:
    """Le parseur ne remonte que des noms de commande plausibles."""
    declared = all_declared_commands()
    assert declared, "Aucune commande dérivée : le parseur est inerte."
    intruders = {c for c in declared if not _COMMAND_NAME_RE.match(c)}
    assert not intruders, f"Jetons non plausibles remontés par la dérivation : {intruders}"


# ── 2. Le tableau est la SEULE expression du préflight ────────────────────────

@pytest.mark.parametrize("script", COVERED_SCRIPTS, ids=lambda p: p.name)
def test_every_probed_command_is_declared_in_an_array(script: Path) -> None:
    """
    Aucune dépendance ne s'exprime hors des tableaux.

    Sans cette règle, la dérivation resterait vraie tout en ratant la prochaine
    dépendance : il suffirait d'écrire `command -v foo || die …` à la main pour
    qu'elle échappe à la documentation.

    Deux formes légitimes coexistent, et toutes deux passent par un tableau :
    - le préflight bloquant itère sur une VARIABLE alimentée par
      `*_REQUIRED_COMMANDS*` ;
    - une sonde de fonction optionnelle (`if command -v nginx; then …`) cite le
      nom en clair, mais ce nom doit figurer dans `*_OPTIONAL_COMMANDS*`.
    """
    text = _script_text(script)

    # Contrôle positif : le script contient bien une boucle de préflight qui
    # interroge une VARIABLE. Sans lui, l'assertion ci-dessous serait vraie
    # parce que le script n'a plus de préflight du tout.
    assert re.search(r'command -v "\$', text), (
        f"{script.name} n'a plus de boucle `command -v \"$…\"` : le préflight a "
        "disparu ou changé de forme, ce test est devenu inerte."
    )

    declared: set[str] = set()
    for commands in derive_declared_commands(script).values():
        declared.update(commands)

    literals = {
        match["name"]
        for line in text.splitlines()
        if not line.strip().startswith("#")
        for match in _LITERAL_COMMAND_V_RE.finditer(_strip_comment(line))
    }
    undeclared = sorted(literals - declared)
    assert not undeclared, (
        f"{script.name} sonde des commandes non déclarées : {undeclared}. Une "
        "dépendance exprimée hors des tableaux *_REQUIRED_COMMANDS* / "
        "*_OPTIONAL_COMMANDS* échappe à la dérivation d'OPS-011, donc à la "
        "documentation. Déclarez-la dans le tableau du script."
    )


def test_undeclared_probe_would_be_caught(tmp_path: Path) -> None:
    """
    Contre-épreuve du garde-fou ci-dessus, sur un script fabriqué.

    Prouve que la règle attrape bien une dépendance ajoutée « à la main » —
    exactement le geste qui avait fait disparaître `rsync` des prérequis.
    """
    fake = tmp_path / "install-fake.sh"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "FAKE_REQUIRED_COMMANDS=(python3)\n"
        'for c in "${FAKE_REQUIRED_COMMANDS[@]}"; do command -v "$c" || exit 1; done\n'
        'command -v rsync >/dev/null || exit 1\n',
        encoding="utf-8",
    )
    declared: set[str] = set()
    for commands in derive_declared_commands(fake).values():
        declared.update(commands)
    literals = {
        match["name"]
        for line in fake.read_text(encoding="utf-8").splitlines()
        for match in _LITERAL_COMMAND_V_RE.finditer(_strip_comment(line))
    }
    assert declared == {"python3"}
    assert sorted(literals - declared) == ["rsync"], (
        "Le garde-fou ne détecte plus une sonde non déclarée : il ne protège "
        "plus contre la régression OPS-011."
    )


# ── 3. Tout ce qui est dérivé est documenté ───────────────────────────────────

def test_documentation_section_is_readable() -> None:
    """
    Contrôle positif de l'extracteur de documentation.

    Il doit voir des littéraux, et ne pas en inventer : un jeton absent du
    document ne doit jamais ressortir comme documenté.
    """
    documented = documented_commands()
    assert documented, (
        "La section 1 de docs/deployment.md ne contient aucun littéral "
        "`commande` : le découpage de section ou le motif est cassé."
    )
    assert "python3" in documented, (
        "python3 devrait être documenté en section 1 — l'extracteur ne lit pas "
        "la bonne section."
    )
    assert "cette-commande-nexiste-pas" not in documented, (
        "L'extracteur remonte un jeton absent du document : il est trop laxiste."
    )


def test_every_declared_command_is_documented() -> None:
    """
    Le cœur d'OPS-011 : documentation ⊇ dépendances réelles des scripts.

    La liste attendue est DÉRIVÉE des tableaux bash, jamais recopiée ici. Ajouter
    une commande à un script sans l'ajouter à `docs/deployment.md` §1 fait
    échouer ce test — c'est précisément le scénario `rsync`.
    """
    declared = all_declared_commands()
    documented = documented_commands()
    missing = sorted(declared - documented)
    assert not missing, (
        "Commandes exigées par les scripts de déploiement mais ABSENTES des "
        f"prérequis de docs/deployment.md §1 : {missing}. Une installation "
        "neuve échouera au premier écran sur une dépendance que rien n'annonce "
        "(OPS-011). Ajoutez-les au tableau de la section 1."
    )
