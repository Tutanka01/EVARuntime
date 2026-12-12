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


# ── Revue : preuve que l'agent en service accepte VRAIMENT le secret suivant ─
# Un agent antérieur à SEC-023 ignore AGENT_SECRET_NEXT (extra="ignore") : sans
# vérification positive, la gateway basculerait (étape 3) vers un secret que ce
# nœud refuse, et le nœud tomberait `offline`.

import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import ssl  # noqa: E402
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

needs_openssl = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="binaire openssl requis"
)
DEPLOYMENT_DOC = AGENT_DIR.parent / "docs" / "deployment.md"


class _RunningAgent(BaseHTTPRequestHandler):
    """/agent/health d'un agent en service : 200 pour les jetons acceptés, sinon 401."""

    accepted: set[str] = set()
    seen: list[str | None] = []

    def do_GET(self) -> None:  # noqa: N802 — nom imposé par http.server
        cls = type(self)
        authorization = self.headers.get("Authorization")
        cls.seen.append(authorization)
        token = (authorization or "").removeprefix("Bearer ")
        if token not in cls.accepted:
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        payload = json.dumps({"status": "ok", "loaded_model_ids": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        return None


@pytest.fixture
def running_agent(tmp_path):
    """Agent HTTPS simulé + EnvironmentFile complet qui le désigne."""
    from test_preflight_tls import _self_signed

    cert, key = _self_signed(tmp_path, "agent")
    key.chmod(0o640)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RunningAgent)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.handle_error = lambda *args: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _RunningAgent.accepted = {CURRENT}
    _RunningAgent.seen = []

    models = tmp_path / "models"
    models.mkdir()
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 7000 (a1b2c3d)'\n", encoding="utf-8")
    binary.chmod(0o750)

    def write_env(*, next_secret: str | None) -> Path:
        env = tmp_path / "agent.env"
        lines = [
            f"AGENT_SECRET={CURRENT}",
            "INTERNAL_API_KEY=" + "b" * 32,
            f"LLAMA_SERVER_BIN={binary}",
            "LLAMA_SERVER_MIN_BUILD=6000",
            "AGENT_HOST=127.0.0.1",
            f"AGENT_PORT={server.server_address[1]}",
            f"AGENT_TLS_CERT={cert}",
            f"AGENT_TLS_KEY={key}",
            f"ALLOWED_MODEL_DIRS={models}",
        ]
        if next_secret is not None:
            lines.append(f"AGENT_SECRET_NEXT={next_secret}")
        env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        env.chmod(0o600)
        return env

    yield write_env
    server.shutdown()
    server.server_close()


def _preflight(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "preflight.py", *args],
        cwd=str(AGENT_DIR),
        env={k: v for k, v in os.environ.items() if not k.startswith("AGENT_")},
        capture_output=True,
        text=True,
        check=False,
    )


@needs_openssl
class TestNextSecretProof:
    def test_agent_accepting_next_passes(self, running_agent):
        _RunningAgent.accepted = {CURRENT, NEXT}
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--check-health", "--use-next-secret")
        assert result.returncode == 0, result.stdout + result.stderr
        # Contrôle positif : c'est bien le secret SUIVANT qui a été présenté.
        assert _RunningAgent.seen == [f"Bearer {NEXT}"]
        assert NEXT not in result.stdout + result.stderr

    def test_agent_ignoring_next_fails(self, running_agent):
        """Agent pré-SEC-023 (ou pas redémarré) : seul le secret courant passe."""
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--check-health", "--use-next-secret")
        assert result.returncode == 1
        assert "AGENT_SECRET_NEXT" in result.stdout
        assert _RunningAgent.seen == [f"Bearer {NEXT}"]
        assert NEXT not in result.stdout + result.stderr
        assert CURRENT not in result.stdout + result.stderr

    def test_missing_next_secret_fails_without_probing(self, running_agent):
        env = running_agent(next_secret=None)
        result = _preflight("--env", str(env), "--check-health", "--use-next-secret")
        assert result.returncode == 1
        assert "AGENT_SECRET_NEXT" in result.stdout
        assert _RunningAgent.seen == []

    def test_plain_health_check_still_uses_the_current_secret(self, running_agent):
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--check-health")
        assert result.returncode == 0, result.stdout + result.stderr
        assert _RunningAgent.seen == [f"Bearer {CURRENT}"]

    def test_option_requires_check_health(self, running_agent):
        env = running_agent(next_secret=NEXT)
        result = _preflight("--env", str(env), "--use-next-secret")
        assert result.returncode == 2
        assert "exige --check-health" in result.stderr
        assert "unrecognized arguments" not in result.stderr


def _documented_append_command() -> str:
    """La commande d'ajout d'AGENT_SECRET_NEXT telle que documentée (étape 2)."""
    text = DEPLOYMENT_DOC.read_text(encoding="utf-8")
    matches = [
        line.strip() for line in text.splitlines()
        if "AGENT_SECRET_NEXT=" in line and ">>" in line
    ]
    assert len(matches) == 1, matches
    return re.sub(r"^sudo\s+", "", matches[0])


@pytest.mark.parametrize("trailing_newline", [True, False])
def test_documented_append_never_glues_onto_the_last_line(tmp_path, trailing_newline):
    """
    Un EnvironmentFile dont la dernière ligne n'a pas de fin de ligne devenait
    `ALLOWED_MODEL_DIRS=/modelsAGENT_SECRET_NEXT=…` : réglage cassé, secret
    jamais défini. Exécute la commande documentée elle-même.
    """
    env = tmp_path / "env"
    env.write_text(
        "AGENT_SECRET=x\nALLOWED_MODEL_DIRS=/models" + ("\n" if trailing_newline else ""),
        encoding="utf-8",
    )
    secret_file = tmp_path / "next"
    secret_file.write_text(NEXT + "\n", encoding="utf-8")
    command = (
        _documented_append_command()
        .replace("/root/evaruntime-agent-secret.next", str(secret_file))
        .replace("/etc/llm-gateway-agent/env", str(env))
    )
    # Contrôle positif : la substitution a bien eu lieu.
    assert str(env) in command and str(secret_file) in command
    subprocess.run(["sh", "-c", command.removeprefix("sh -c ").strip("'")], check=True)
    lines = env.read_text(encoding="utf-8").splitlines()
    assert "ALLOWED_MODEL_DIRS=/models" in lines
    assert f"AGENT_SECRET_NEXT={NEXT}" in lines
    assert env.read_text(encoding="utf-8").endswith("\n")
