"""
CLU-008 (côté agent) — réglages d'inactivité morts retirés.

L'agent force `idle_unload_enabled=False` : le data-plane contourne l'agent,
qui ne peut pas juger de l'inactivité. `IDLE_TIMEOUT_SECONDS` n'avait donc
aucun effet et `IDLE_CHECK_INTERVAL_SECONDS` ne réglait plus que la période du
watchdog de crash, que l'agent double désormais par `reap_crashed()` à chaque
heartbeat. Les deux ne sont plus des réglages ; un EnvironmentFile qui les
définit encore doit continuer de démarrer, avec un simple avertissement.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import config
from config import AgentSettings
from preflight import load_settings_file

AGENT_DIR = Path(__file__).resolve().parents[1]
SERVER_MANAGER = AGENT_DIR.parent / "gateway" / "server_manager.py"


def make_settings(**overrides) -> AgentSettings:
    values = {
        "agent_secret": "a" * 32,
        "internal_api_key": "b" * 32,
        "allowed_model_dirs": "/models",
    }
    values.update(overrides)
    return AgentSettings(_env_file=None, **values)


def test_retired_settings_are_ignored_even_with_values_once_invalid(monkeypatch):
    # IDLE_TIMEOUT_SECONDS=0 faisait échouer le démarrage (gt=0) alors que le
    # réglage n'avait aucun effet sur l'agent.
    monkeypatch.setenv("IDLE_TIMEOUT_SECONDS", "0")
    monkeypatch.setenv("IDLE_CHECK_INTERVAL_SECONDS", "999")
    configured = AgentSettings(
        agent_secret="a" * 32, internal_api_key="b" * 32, allowed_model_dirs="/models"
    )
    configured.validate_runtime_security()
    assert configured.idle_check_interval_seconds == config.CRASH_WATCHDOG_INTERVAL_SECONDS


def test_crash_watchdog_period_is_no_longer_configurable():
    configured = make_settings(idle_check_interval_seconds=1, idle_timeout_seconds=1)
    assert configured.idle_check_interval_seconds == config.CRASH_WATCHDOG_INTERVAL_SECONDS
    assert "idle_check_interval_seconds" not in AgentSettings.model_fields
    assert "idle_timeout_seconds" not in AgentSettings.model_fields


def test_every_setting_read_by_the_shared_server_manager_exists_on_the_agent():
    """
    `server_manager.py` (code partagé avec la gateway) lit `settings.<nom>` ;
    sur l'agent, ce `settings` est AgentSettings. Retirer un attribut qu'il lit
    tuerait silencieusement le watchdog de crash (exception dans sa tâche).
    """
    names = set(re.findall(r"\bsettings\.([a-z_]+)", SERVER_MANAGER.read_text("utf-8")))
    # Contrôle positif : la recherche voit bien les lectures du watchdog.
    assert {"idle_check_interval_seconds", "idle_timeout_seconds"} <= names
    configured = make_settings()
    missing = sorted(name for name in names if not hasattr(configured, name))
    assert missing == []


def test_retired_settings_are_detected_case_insensitively():
    assert config.retired_settings_in(
        ["idle_timeout_seconds", "NODE_ID", "Idle_Check_Interval_Seconds"]
    ) == ["IDLE_TIMEOUT_SECONDS", "IDLE_CHECK_INTERVAL_SECONDS"]
    assert config.retired_settings_in(["NODE_ID"]) == []


def _complete_env(tmp_path: Path, extra: str) -> Path:
    models = tmp_path / "models"
    models.mkdir()
    cert = tmp_path / "agent.crt"
    key = tmp_path / "agent.key"
    cert.write_text("cert", encoding="utf-8")
    key.write_text("key", encoding="utf-8")
    key.chmod(0o640)
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 7000 (a1b2c3d)'\n", encoding="utf-8")
    binary.chmod(0o750)
    env_file = tmp_path / "agent.env"
    env_file.write_text(
        f"AGENT_SECRET={'a' * 32}\n"
        f"INTERNAL_API_KEY={'b' * 32}\n"
        f"LLAMA_SERVER_BIN={binary}\n"
        "LLAMA_SERVER_MIN_BUILD=6000\n"
        f"AGENT_TLS_CERT={cert}\n"
        f"AGENT_TLS_KEY={key}\n"
        f"ALLOWED_MODEL_DIRS={models}\n" + extra,
        encoding="utf-8",
    )
    env_file.chmod(0o640)
    return env_file


def test_preflight_accepts_a_legacy_env_file_with_a_one_line_warning(tmp_path):
    env_file = _complete_env(
        tmp_path, "IDLE_TIMEOUT_SECONDS=0\nIDLE_CHECK_INTERVAL_SECONDS=10\n"
    )
    assert load_settings_file(env_file).idle_check_interval_seconds == (
        config.CRASH_WATCHDOG_INTERVAL_SECONDS
    )

    completed = subprocess.run(
        [sys.executable, "preflight.py", "--env", str(env_file)],
        cwd=str(AGENT_DIR),
        env={k: v for k, v in os.environ.items() if not k.startswith("IDLE_")},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    warnings = [
        line for line in completed.stdout.splitlines() if "IDLE_" in line
    ]
    assert len(warnings) == 1, completed.stdout
    assert warnings[0].startswith("[AVERTISSEMENT]")
    assert "IDLE_TIMEOUT_SECONDS" in warnings[0]
    assert "IDLE_CHECK_INTERVAL_SECONDS" in warnings[0]


def test_preflight_stays_silent_without_retired_settings(tmp_path):
    """Contrôle négatif : l'avertissement ne doit pas apparaître à tort."""
    completed = subprocess.run(
        [sys.executable, "preflight.py", "--env", str(_complete_env(tmp_path, ""))],
        cwd=str(AGENT_DIR),
        env={k: v for k, v in os.environ.items() if not k.startswith("IDLE_")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "[OK]" in completed.stdout
    assert "IDLE_" not in completed.stdout


def test_shipped_templates_no_longer_set_retired_settings():
    shipped = [
        AGENT_DIR / "env.example",
        AGENT_DIR / "deploy" / "install-agent.sh",
    ]
    # Contrôle positif : ces fichiers définissent bien des réglages de l'agent.
    assert all("ALLOWED_MODEL_DIRS" in path.read_text("utf-8") for path in shipped)
    for path in shipped:
        text = path.read_text("utf-8")
        assert "IDLE_TIMEOUT_SECONDS" not in text, path
        assert "IDLE_CHECK_INTERVAL_SECONDS" not in text, path
