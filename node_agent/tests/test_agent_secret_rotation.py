"""
SEC-023 — rotation d'AGENT_SECRET sans coupure.

Avant : un seul secret partagé, donc changer le secret de la gateway et celui
des agents devait être simultané (panne de tout le plan de contrôle). Avec
`AGENT_SECRET_NEXT`, chaque agent accepte le secret courant ET le suivant
pendant la bascule ; la gateway change de secret quand tous les agents
acceptent déjà le nouveau.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from config import AgentSettings
from preflight import load_settings_file, validate_runtime_files
from test_main import FakeServerManager

CURRENT = "courant-0123456789abcdefghijklmnopqrstuv"
NEXT = "suivant-0123456789abcdefghijklmnopqrstuv"
AGENT_DIR = Path(__file__).resolve().parents[1]


def make_settings(**overrides) -> AgentSettings:
    values = {
        "agent_secret": CURRENT,
        "internal_api_key": "b" * 32,
        "allowed_model_dirs": "/models",
    }
    values.update(overrides)
    return AgentSettings(_env_file=None, **values)


@pytest.fixture
def rotating(monkeypatch):
    monkeypatch.setattr(main.settings, "agent_secret", CURRENT)
    monkeypatch.setattr(main.settings, "agent_secret_next", NEXT)


class TestAcceptance:
    def test_current_and_next_secrets_are_both_accepted(self, rotating):
        assert main._agent_secret_error(CURRENT) is None
        assert main._agent_secret_error(NEXT) is None
        assert main._agent_secret_error("x" * len(CURRENT)) == (
            401, "Agent secret invalide."
        )

    def test_without_next_secret_only_the_current_one_is_accepted(self, monkeypatch):
        monkeypatch.setattr(main.settings, "agent_secret", CURRENT)
        monkeypatch.setattr(main.settings, "agent_secret_next", "")
        assert main._agent_secret_error(CURRENT) is None
        assert main._agent_secret_error(NEXT) is not None
        # Un secret suivant vide ne doit jamais faire accepter un jeton vide.
        assert main._agent_secret_error("") is not None

    def test_placeholder_next_secret_is_never_accepted(self, monkeypatch):
        placeholder = "CHANGE_ME_NEXT_SECRET_PLACEHOLDER_0123456789"
        monkeypatch.setattr(main.settings, "agent_secret", CURRENT)
        monkeypatch.setattr(main.settings, "agent_secret_next", placeholder)
        assert main._agent_secret_error(placeholder) is not None
        assert main._agent_secret_error(CURRENT) is None  # contrôle positif

    def test_both_secrets_are_always_compared(self, rotating, monkeypatch):
        """
        Pas de court-circuit : la durée du contrôle ne doit pas révéler lequel
        des deux secrets a été présenté (ni qu'un secret suivant existe).
        """
        calls: list[tuple[bytes, bytes]] = []
        real = main.secrets.compare_digest

        def counting(a, b):
            calls.append((a, b))
            return real(a, b)

        monkeypatch.setattr(main.secrets, "compare_digest", counting)
        for token in (CURRENT, NEXT, "faux"):
            calls.clear()
            main._agent_secret_error(token)
            assert len(calls) == 2, token
            assert {b for _, b in calls} == {CURRENT.encode(), NEXT.encode()}

    def test_http_requests_accept_the_next_secret(self, rotating, monkeypatch):
        """Middleware ASGI ET dépendance FastAPI passent par le même contrôle."""
        monkeypatch.setattr(main, "ServerManager", FakeServerManager)
        monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
        with TestClient(main.app) as client:
            by_next = client.get(
                "/agent/health", headers={"Authorization": f"Bearer {NEXT}"}
            )
            by_current = client.get(
                "/agent/health", headers={"Authorization": f"Bearer {CURRENT}"}
            )
            wrong = client.get(
                "/agent/health", headers={"Authorization": "Bearer " + "z" * 40}
            )
        assert by_next.status_code == 200
        assert by_current.status_code == 200
        assert wrong.status_code == 401


class TestValidation:
    def test_absent_next_secret_is_valid(self):
        make_settings().validate_runtime_security()

    def test_strong_distinct_next_secret_is_valid(self):
        make_settings(agent_secret_next=NEXT).validate_runtime_security()

    @pytest.mark.parametrize(
        "value",
        [
            "trop-court",
            "CHANGE_ME_GENERATE_A_RANDOM_SECRET_OF_AT_LEAST_32_CHARS",
            CURRENT,
        ],
        ids=["court", "placeholder", "identique-au-courant"],
    )
    def test_weak_or_useless_next_secret_is_refused(self, value):
        with pytest.raises(RuntimeError, match="AGENT_SECRET_NEXT") as exc:
            make_settings(agent_secret_next=value).validate_runtime_security()
        # Le message d'erreur (journal, sortie du préflight) ne cite jamais le secret.
        assert value not in str(exc.value)

    def test_preflight_reports_a_short_next_secret_without_printing_it(self, tmp_path):
        env = tmp_path / "env"
        short = "suivant-trop-court"
        env.write_text(
            "\n".join(
                [
                    f"AGENT_SECRET={CURRENT}",
                    f"AGENT_SECRET_NEXT={short}",
                    "INTERNAL_API_KEY=" + "b" * 32,
                    "ALLOWED_MODEL_DIRS=/models",
                    "LLAMA_SERVER_MIN_BUILD=1",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        env.chmod(0o600)
        configured = load_settings_file(env)
        assert configured.agent_secret_next == short
        assert any("AGENT_SECRET_NEXT" in error for error in validate_runtime_files(configured))

        result = subprocess.run(
            [sys.executable, str(AGENT_DIR / "preflight.py"), "--env", str(env)],
            capture_output=True,
            text=True,
            env={k: v for k, v in os.environ.items() if not k.startswith("AGENT_")},
        )
        assert result.returncode == 1
        assert "AGENT_SECRET_NEXT" in result.stdout
        assert short not in result.stdout + result.stderr
        assert CURRENT not in result.stdout + result.stderr
