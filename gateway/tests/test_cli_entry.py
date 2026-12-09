"""
Point d'entrée `evaruntime` : fichier d'environnement, identité, aide, délégation.

Aucun systemctl, launchctl ni sudo réel : `os.execvp`, les appels d'identité et
les fonctions de pilotage de `ops` sont remplacés dans chaque test.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from typer.main import get_command
from typer.testing import CliRunner

import cli
import config
import database as db
import doctor
import ops
from version import VERSION

GATEWAY_ROOT = Path(__file__).resolve().parents[1]
SHIM_VARIABLES = (
    "EVARUNTIME_HOME", "EVARUNTIME_ENV_FILE", "EVARUNTIME_SRC",
    "EVARUNTIME_PLATFORM", "EVARUNTIME_SERVICE_USER",
)


class _Exec(Exception):
    """Levée à la place d'un exec : le test inspecte la commande déléguée."""

    def __init__(self, argv):
        super().__init__(argv)
        self.argv = argv


@pytest.fixture(autouse=True)
def _no_shim(monkeypatch):
    # Un poste où le lanceur est installé ne doit pas changer le résultat.
    for name in SHIM_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def shim(tmp_path, monkeypatch):
    """Variables du lanceur, avec une installation et un checkout factices."""
    home = tmp_path / "opt" / "llm-gateway"
    (home / "deploy").mkdir(parents=True)
    for name in ("smoke_test.sh", "uninstall.sh"):
        (home / "deploy" / name).write_text("#!/bin/bash\n", encoding="utf-8")
    src = tmp_path / "src"
    for tree in ("deploy", "deploy-macos"):
        (src / "gateway" / tree).mkdir(parents=True)
        (src / "gateway" / tree / "update.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (src / "gateway" / "deploy-macos" / "doctor-macos.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    env_file = tmp_path / "env"
    env_file.write_text("GATEWAY_PORT=8000\n", encoding="utf-8")
    values = {
        "EVARUNTIME_HOME": str(home),
        "EVARUNTIME_ENV_FILE": str(env_file),
        "EVARUNTIME_SRC": str(src),
        "EVARUNTIME_PLATFORM": ops.PLATFORM_LINUX,
        "EVARUNTIME_SERVICE_USER": "llmservice",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return SimpleNamespace(home=home, src=src, env_file=env_file)


@pytest.fixture
def captured_exec(monkeypatch):
    calls: dict = {}

    def fake_execvp(file, argv):
        raise _Exec(argv)

    def fake_chdir(path):
        calls["cwd"] = Path(path)

    monkeypatch.setattr(ops.os, "execvp", fake_execvp)
    monkeypatch.setattr(ops.os, "chdir", fake_chdir)
    return calls


@pytest.fixture
def identity(monkeypatch):
    """Root simulé, utilisateur de service présent ; trace l'ordre des appels."""
    calls: list = []
    monkeypatch.setattr(cli.os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        cli.pwd, "getpwnam",
        lambda name: SimpleNamespace(pw_name=name, pw_uid=991, pw_gid=990),
    )
    monkeypatch.setattr(cli.os, "initgroups", lambda name, gid: calls.append(("initgroups", name, gid)))
    monkeypatch.setattr(cli.os, "setgid", lambda gid: calls.append(("setgid", gid)))
    monkeypatch.setattr(cli.os, "setuid", lambda uid: calls.append(("setuid", uid)))
    return calls


# ── Version et aide ───────────────────────────────────────────────────────────

def test_version_option_needs_no_configuration(runner, tmp_path, monkeypatch):
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(tmp_path / "absent"))
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"evaruntime {VERSION}"


def test_version_is_single_sourced():
    import main

    assert VERSION == "2.0.0"
    assert main.app.version == VERSION


def test_version_command_degrades_gracefully(runner, tmp_path, monkeypatch):
    # Fichier d'environnement absent : `version` n'en dépend pas.
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(tmp_path / "absent"))
    monkeypatch.setattr(ops, "checkout_commit", lambda src: None)
    monkeypatch.setattr(ops, "llama_server_version", lambda binary: "illisible")
    result = runner.invoke(cli.app, ["version"])
    assert result.exit_code == 0, result.output
    assert VERSION in result.output
    assert "inconnu" in result.output
    assert "illisible" in result.output


def test_help_panels_follow_the_contract():
    group = get_command(cli.app)
    panels = {name: getattr(command, "rich_help_panel", None) for name, command in group.commands.items()}
    assert {n for n, p in panels.items() if p == cli.PANEL_SERVICE} == {
        "start", "stop", "restart", "status", "logs",
    }
    assert {n for n, p in panels.items() if p == cli.PANEL_USERS} == cli.DB_COMMANDS
    assert {n for n, p in panels.items() if p == cli.PANEL_MAINTENANCE} == {
        "update", "uninstall", "doctor", "smoke", "version", "bootstrap-plan", "bootstrap-apply",
    }
    assert None not in panels.values()


def test_panel_order_ignores_registration_order():
    demo = typer.Typer(cls=cli._PanelOrderedGroup)
    for name, panel in (
        ("purge", cli.PANEL_MAINTENANCE), ("add", cli.PANEL_USERS),
        ("start", cli.PANEL_SERVICE), ("setup", cli.PANEL_INSTALL),
    ):
        demo.command(name, rich_help_panel=panel)(lambda: None)
    group = get_command(demo)
    assert group.list_commands(None) == ["setup", "start", "add", "purge"]


def test_plain_python_help_works_without_shim_variables():
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVARUNTIME_")}
    result = subprocess.run(
        [sys.executable, "cli.py", "--help"],
        cwd=GATEWAY_ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "evaruntime" in result.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="root lit un fichier 000")
def test_version_option_works_when_the_env_file_is_unreadable(tmp_path):
    # Cas réel : `evaruntime --version` sans root, /etc/llm-gateway/env en 0640.
    env_file = tmp_path / "env"
    env_file.write_text("GATEWAY_PORT=8000\n", encoding="utf-8")
    env_file.chmod(0)
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVARUNTIME_")}
    env["EVARUNTIME_ENV_FILE"] = str(env_file)
    result = subprocess.run(
        [sys.executable, "cli.py", "--version"],
        cwd=GATEWAY_ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"evaruntime {VERSION}"


# ── Fichier d'environnement ───────────────────────────────────────────────────

def _settings_probe(cwd: Path, extra_env: dict[str, str]) -> subprocess.CompletedProcess:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("EVARUNTIME_") and k != "GATEWAY_PORT"
    }
    env["PYTHONPATH"] = str(GATEWAY_ROOT)
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", "from config import settings; print(settings.gateway_port)"],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=60,
    )


def test_settings_load_the_declared_env_file_not_the_cwd_dotenv(tmp_path):
    (tmp_path / ".env").write_text("GATEWAY_PORT=18124\n", encoding="utf-8")
    declared = tmp_path / "service.env"
    declared.write_text("GATEWAY_PORT=18123\n", encoding="utf-8")

    with_variable = _settings_probe(tmp_path, {"EVARUNTIME_ENV_FILE": str(declared)})
    assert with_variable.returncode == 0, with_variable.stderr
    assert with_variable.stdout.strip() == "18123"

    # Développement et tests : `.env` du répertoire courant, comme avant.
    without = _settings_probe(tmp_path, {})
    assert without.returncode == 0, without.stderr
    assert without.stdout.strip() == "18124"


def test_settings_env_file_resolution(tmp_path, monkeypatch):
    assert config._settings_env_file() == ".env"
    declared = tmp_path / "env"
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(declared))
    # Absent : pas chargé à l'import (la CLI refuse ensuite, cf. tests suivants).
    assert config._settings_env_file() is None
    declared.write_text("", encoding="utf-8")
    assert config._settings_env_file() == declared


def test_missing_env_file_fails_fast_before_the_database(runner, tmp_path, monkeypatch):
    missing = tmp_path / "absent"
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(missing))

    async def forbidden():
        raise AssertionError("la base ne doit pas être ouverte")

    monkeypatch.setattr(db, "init_db", forbidden)
    result = runner.invoke(cli.app, ["list-users"])
    assert result.exit_code == 2, result.output
    assert "introuvable" in result.output
    assert str(missing) in result.output


@pytest.mark.skipif(os.geteuid() == 0, reason="root lit un fichier 000")
def test_unreadable_env_file_fails_fast(runner, tmp_path, monkeypatch):
    env_file = tmp_path / "env"
    env_file.write_text("GATEWAY_PORT=8000\n", encoding="utf-8")
    env_file.chmod(0)
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(env_file))
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 2, result.output
    assert "illisible" in result.output
    assert "sudo" in result.output


def test_repair_commands_run_without_the_env_file(runner, shim, monkeypatch):
    # stop/uninstall/update/doctor servent justement à réparer : pas de garde.
    shim.env_file.unlink()
    stopped: list = []
    monkeypatch.setattr(ops, "service_stop", lambda: stopped.append(True))
    result = runner.invoke(cli.app, ["stop"])
    assert result.exit_code == 0, result.output
    assert stopped == [True]


def test_config_free_commands_never_include_database_commands():
    assert not (cli.COMMANDS_WITHOUT_CONFIG & cli.DB_COMMANDS)
    assert "status" not in cli.COMMANDS_WITHOUT_CONFIG
    assert "bootstrap-apply" not in cli.COMMANDS_WITHOUT_CONFIG


def test_doctor_defaults_to_the_declared_env_file(tmp_path, monkeypatch):
    declared = tmp_path / "env"
    declared.write_text("GATEWAY_PORT=8000\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert doctor.default_env_file() == doctor.DEFAULT_ENV_FILE
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(declared))
    assert doctor.default_env_file() == declared

    options = doctor.DoctorOptions(systemd_unit=tmp_path / "absent.service")
    _, env_path, explicit, _ = doctor.resolve_paths(options)
    assert env_path == declared
    assert explicit is False


# ── Identité du service ───────────────────────────────────────────────────────

def test_database_commands_are_the_contract_list():
    assert cli.DB_COMMANDS == {
        "add-user", "list-users", "disable-user", "enable-user", "anonymize-user",
        "create-key", "list-keys", "revoke-key", "usage-report", "purge-usage",
    }


def test_privileges_drop_before_the_database_is_touched(runner, shim, identity, monkeypatch):
    async def init_db():
        identity.append("init_db")

    async def list_users():
        identity.append("list_users")
        return []

    monkeypatch.setattr(db, "init_db", init_db)
    monkeypatch.setattr(db, "list_users", list_users)
    result = runner.invoke(cli.app, ["list-users"])
    assert result.exit_code == 0, result.output
    assert identity == [
        ("initgroups", "llmservice", 990), ("setgid", 990), ("setuid", 991),
        "init_db", "list_users",
    ]


class _Dropped(Exception):
    pass


@pytest.mark.parametrize("argv", [
    ["add-user", "alice"], ["list-users"], ["disable-user", "alice"],
    ["enable-user", "alice"], ["anonymize-user", "alice", "--yes"],
    ["create-key", "alice"], ["list-keys", "alice"], ["revoke-key", "llmgw-abc"],
    ["usage-report"], ["purge-usage", "--older-than-days", "30"],
])
def test_every_database_command_drops_privileges(runner, shim, identity, monkeypatch, argv):
    def setuid(uid):
        identity.append(("setuid", uid))
        raise _Dropped

    monkeypatch.setattr(cli.os, "setuid", setuid)
    result = runner.invoke(cli.app, argv)
    assert isinstance(result.exception, _Dropped), result.output
    assert identity == [("initgroups", "llmservice", 990), ("setgid", 990), ("setuid", 991)]


def test_other_commands_stay_root(runner, shim, identity, monkeypatch):
    monkeypatch.setattr(cli, "ModelRegistry", lambda **kwargs: SimpleNamespace(list_all=lambda: []))
    monkeypatch.setattr(ops, "service_state", lambda: "active")
    monkeypatch.setattr(ops, "http_get", lambda path, timeout_s=2.0: None)
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 0, result.output
    assert identity == []


def test_missing_service_user_is_a_clear_error(runner, shim, identity, monkeypatch):
    def unknown(name):
        raise KeyError(name)

    monkeypatch.setattr(cli.pwd, "getpwnam", unknown)
    result = runner.invoke(cli.app, ["list-users"])
    assert result.exit_code == 2, result.output
    assert "utilisateur de service introuvable : llmservice" in result.output
    assert identity == []


def test_env_file_unreadable_after_dropping_to_service_user_fails_fast(
    runner, shim, identity, monkeypatch
):
    """Un env 0600 root:root est lisible en root mais plus après setuid(llmservice)."""
    dropped = {"done": False}
    real_access = os.access

    def setuid(uid):
        identity.append(("setuid", uid))
        dropped["done"] = True

    def fake_access(path, mode):
        if Path(path) == shim.env_file and mode == os.R_OK:
            return not dropped["done"]
        return real_access(path, mode)

    async def forbidden():
        raise AssertionError("la base ne doit pas être ouverte")

    monkeypatch.setattr(cli.os, "setuid", setuid)
    monkeypatch.setattr(cli.os, "access", fake_access)
    monkeypatch.setattr(db, "init_db", forbidden)

    result = runner.invoke(cli.app, ["list-users"])
    assert result.exit_code == 2, result.output
    assert "illisible" in result.output
    assert "llmservice" in result.output
    assert ("setuid", 991) in identity


@pytest.mark.parametrize("euid,user", [(1000, "llmservice"), (0, "")])
def test_no_drop_without_root_or_without_service_user(runner, shim, identity, monkeypatch, euid, user):
    monkeypatch.setattr(cli.os, "geteuid", lambda: euid)
    monkeypatch.setenv("EVARUNTIME_SERVICE_USER", user)

    async def init_db():
        return None

    async def list_users():
        return []

    monkeypatch.setattr(db, "init_db", init_db)
    monkeypatch.setattr(db, "list_users", list_users)
    result = runner.invoke(cli.app, ["list-users"])
    assert result.exit_code == 0, result.output
    assert identity == []


# ── Commandes d'exploitation ──────────────────────────────────────────────────

@pytest.mark.parametrize("argv", [
    ["start"], ["stop"], ["restart"], ["logs"], ["update"], ["uninstall"], ["smoke"],
])
def test_ops_commands_refuse_outside_the_shim(runner, argv, captured_exec):
    result = runner.invoke(cli.app, argv)
    assert result.exit_code == 2, result.output
    assert "evaruntime" in result.output
    assert "EVARUNTIME_HOME" in result.output


def test_update_passes_arguments_verbatim(runner, shim, captured_exec):
    result = runner.invoke(cli.app, ["update", "--mode", "local", "--dry-run", "--help"])
    assert isinstance(result.exception, _Exec), result.output
    assert result.exception.argv == [
        "bash", str(shim.src / "gateway" / "deploy" / "update.sh"),
        "--mode", "local", "--dry-run", "--help",
    ]


def test_update_uses_the_macos_tree_on_macos(runner, shim, monkeypatch, captured_exec):
    monkeypatch.setenv("EVARUNTIME_PLATFORM", ops.PLATFORM_MACOS)
    result = runner.invoke(cli.app, ["update", "--nginx"])
    assert result.exception.argv == [
        "bash", str(shim.src / "gateway" / "deploy-macos" / "update.sh"), "--nginx",
    ]


def test_uninstall_runs_from_root_directory(runner, shim, captured_exec):
    result = runner.invoke(cli.app, ["uninstall", "--keep-data", "--force"])
    assert isinstance(result.exception, _Exec), result.output
    assert result.exception.argv == [
        "bash", str(shim.home / "deploy" / "uninstall.sh"), "--keep-data", "--force",
    ]
    assert captured_exec["cwd"] == Path("/")


def test_smoke_passes_arguments_verbatim(runner, shim, captured_exec):
    result = runner.invoke(cli.app, ["smoke", "--model", "qwen", "--json", "--ttft-threshold-ms", "900"])
    assert result.exception.argv == [
        "bash", str(shim.home / "deploy" / "smoke_test.sh"),
        "--model", "qwen", "--json", "--ttft-threshold-ms", "900",
    ]


def test_missing_script_is_an_operational_error(runner, shim, captured_exec):
    (shim.home / "deploy" / "smoke_test.sh").unlink()
    result = runner.invoke(cli.app, ["smoke"])
    assert result.exit_code == 1, result.output
    assert "smoke_test.sh introuvable" in result.output


def test_logs_on_linux_execs_journalctl(runner, shim, captured_exec):
    result = runner.invoke(cli.app, ["logs", "-f", "-n", "20"])
    assert result.exception.argv == [
        "journalctl", "-u", "llm-gateway.service", "--no-pager", "-n", "20", "-f",
    ]


def test_start_waits_for_health(runner, shim, monkeypatch):
    started: list = []
    monkeypatch.setattr(ops, "service_start", lambda: started.append(True))
    monkeypatch.setattr(ops, "wait_healthy", lambda timeout_s=90.0: True)
    result = runner.invoke(cli.app, ["start"])
    assert result.exit_code == 0, result.output
    assert started == [True]
    assert "démarrée" in result.output


def test_restart_reports_an_unhealthy_gateway(runner, shim, monkeypatch):
    monkeypatch.setattr(ops, "service_restart", lambda: None)
    monkeypatch.setattr(ops, "wait_healthy", lambda timeout_s=90.0: False)
    result = runner.invoke(cli.app, ["restart"])
    assert result.exit_code == 1, result.output
    assert "evaruntime logs" in result.output


def test_service_failure_exits_one(runner, shim, monkeypatch):
    def fail():
        raise ops.OpsError("`systemctl start llm-gateway.service` a échoué (code 1).")

    monkeypatch.setattr(ops, "service_start", fail)
    result = runner.invoke(cli.app, ["start"])
    assert result.exit_code == 1, result.output
    assert "a échoué" in result.output


def test_doctor_on_macos_delegates_to_the_shell_doctor(runner, shim, monkeypatch, captured_exec):
    monkeypatch.setenv("EVARUNTIME_PLATFORM", ops.PLATFORM_MACOS)
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exception.argv == [
        "bash", str(shim.src / "gateway" / "deploy-macos" / "doctor-macos.sh"),
    ]

    for rejected_args in (["doctor", "--json"], ["doctor", "--strict"], ["doctor", "--env-file", "/tmp/env"]):
        refused = runner.invoke(cli.app, rejected_args)
        assert refused.exit_code == 2, refused.output
        assert "sortie texte" in refused.output
        assert "n'accepte aucune option" in refused.output


@pytest.mark.parametrize("argv", [
    ["setup", "--help"],
    ["status", "--help"],
    ["add-user", "--help"],
    ["models", "--help"],
    ["models", "pull", "--help"],
])
def test_subcommand_help_skips_env_file_and_privilege_drop(runner, tmp_path, identity, monkeypatch, argv):
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(tmp_path / "absent"))
    result = runner.invoke(cli.app, argv)
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output
    assert identity == []


@pytest.mark.parametrize("argv", [
    ["add-user", "alice", "--notes", "--help"],
    ["add-user", "--", "--help"],
])
def test_help_flag_as_value_or_after_double_dash_does_not_bypass_env_check(
    runner, tmp_path, identity, monkeypatch, argv
):
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(tmp_path / "absent"))
    result = runner.invoke(cli.app, argv)
    assert result.exit_code == 2, result.output
    assert "introuvable" in result.output
    assert identity == []


def test_invalid_env_file_never_crashes_cli_or_leaks_secrets(tmp_path):
    secret = "super-secret-value-1234567890"
    env_file = tmp_path / "broken.env"
    env_file.write_text(
        f"GATEWAY_PORT=not-a-port\nADMIN_SECRET={secret}\n",
        encoding="utf-8",
    )
    # Contrôle positif : le secret est bien présent dans le fichier lu.
    assert secret in env_file.read_text(encoding="utf-8")

    home = tmp_path / "opt" / "llm-gateway"
    (home / "deploy").mkdir(parents=True)
    (home / "deploy" / "uninstall.sh").write_text(
        "#!/bin/bash\necho UNINSTALL_SCRIPT_OK \"$*\"\n", encoding="utf-8"
    )
    src = tmp_path / "src"
    (src / "gateway" / "deploy").mkdir(parents=True)
    (src / "gateway" / "deploy" / "update.sh").write_text(
        "#!/bin/bash\necho UPDATE_SCRIPT_OK \"$*\"\n", encoding="utf-8"
    )

    env = {k: v for k, v in os.environ.items() if not k.startswith("EVARUNTIME_")}
    env.update({
        "EVARUNTIME_HOME": str(home),
        "EVARUNTIME_ENV_FILE": str(env_file),
        "EVARUNTIME_SRC": str(src),
        "EVARUNTIME_PLATFORM": ops.PLATFORM_LINUX,
        "EVARUNTIME_SERVICE_USER": "",
    })

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "cli.py", *args],
            cwd=GATEWAY_ROOT, env=env, capture_output=True, text=True, timeout=60,
        )

    for args, expected in (
        (("--help",), "evaruntime"),
        (("--version",), f"evaruntime {VERSION}"),
        (("version",), VERSION),
        (("status", "--help"), "Usage:"),
        (("update", "--dry-run"), "UPDATE_SCRIPT_OK --dry-run"),
        (("uninstall", "--help"), "UNINSTALL_SCRIPT_OK --help"),
    ):
        res = run_cli(*args)
        combined = res.stdout + res.stderr
        assert res.returncode == 0, f"{args}: {combined}"
        assert expected in res.stdout, f"{args}: {combined}"
        assert secret not in combined
        assert "Traceback" not in combined

    # `doctor` diagnostique le fichier cassé proprement et rédige les secrets.
    doc = run_cli("doctor", "--systemd-unit", str(tmp_path / "absent.service"))
    doc_out = doc.stdout + doc.stderr
    assert doc.returncode == 1, doc_out
    assert "config_load" in doc_out or "illisible" in doc_out
    assert "Traceback" not in doc_out
    assert secret not in doc_out

    # Les commandes exigeant la config sortent en code 2 sans traceback ni secret.
    for args in (("status",), ("list-users",)):
        res = run_cli(*args)
        combined = res.stdout + res.stderr
        assert res.returncode == 2, f"{args}: {combined}"
        assert "evaruntime doctor" in combined, combined
        assert "Traceback" not in combined, combined
        assert secret not in combined, combined


# ── status ────────────────────────────────────────────────────────────────────

def test_status_outside_the_shim_with_gateway_down(runner, monkeypatch):
    monkeypatch.setattr(cli, "ModelRegistry", lambda **kwargs: SimpleNamespace(list_all=lambda: []))
    monkeypatch.setattr(ops, "http_get", lambda path, timeout_s=2.0: None)
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 0, result.output
    assert "non piloté" in result.output
    assert "injoignable" in result.output
    assert "non interrogée" in result.output
    # Ce qu'affichait déjà `status` reste là.
    assert "Configuration VRAM" in result.output
    assert "Registre des modèles" in result.output


def test_status_reports_service_health_and_readiness(runner, shim, monkeypatch):
    monkeypatch.setattr(cli, "ModelRegistry", lambda **kwargs: SimpleNamespace(list_all=lambda: []))
    monkeypatch.setattr(ops, "service_state", lambda: "active")
    probes = {
        "/health": (200, {"status": "ok"}),
        "/ready": (503, {"status": "not_ready", "reason": "no_enabled_model"}),
    }
    monkeypatch.setattr(ops, "http_get", lambda path, timeout_s=2.0: probes[path])
    monkeypatch.setattr(ops, "runtime_in_use", lambda binary: "/opt/llama.cpp/releases/b13079-cuda-13.5")
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 0, result.output
    assert "active" in result.output
    assert "OK" in result.output
    assert "pas prête (no_enabled_model)" in result.output
    assert "b13079-cuda-13.5" in result.output
