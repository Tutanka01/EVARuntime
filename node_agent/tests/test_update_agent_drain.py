"""
OPS-032 (c) — `update-agent.sh` n'interrompt plus les générations en cours.

Avant : le script arrêtait l'agent (donc tous ses `llama-server`) sans regarder
s'ils servaient une requête ; chaque mise à jour d'un nœud chargé coupait des
streams en plein milieu. Désormais, avant tout arrêt, il interroge l'agent local
(`/agent/health` puis `/agent/metrics`, déjà servis par les agents en place) et
attend au plus `--drain-timeout` qu'aucun `llama-server` ne traite de requête ;
au-delà il abandonne sans rien modifier, sauf `--force`.

L'agent simulé est un vrai serveur HTTPS (certificat épinglé comme en
production) : seul le JSON des deux routes est scénarisé.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import preflight
from test_preflight_tls import _self_signed

pytestmark = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="binaire openssl requis"
)

AGENT_DIR = Path(__file__).resolve().parents[1]
DEPLOY_DIR = AGENT_DIR / "deploy"
UPDATE_SCRIPT = DEPLOY_DIR / "update-agent.sh"
DRAIN_LIB = DEPLOY_DIR / "agent-drain-lib.sh"
SECRET = "secret-de-drain-0123456789abcdefghijkl"

IDLE = {"m1": {"requests_processing": 0.0, "requests_deferred": 0.0}}
BUSY = {"m1": {"requests_processing": 2.0, "requests_deferred": 0.0}}
QUEUED = {"m1": {"requests_processing": 0.0, "requests_deferred": 1.0}}


class _Agent(BaseHTTPRequestHandler):
    """Agent simulé : `loaded` pour /agent/health, `metrics` successifs pour /agent/metrics."""

    loaded: list[str] = ["m1"]
    metrics: list[dict] = [IDLE]
    seen: list[tuple[str, str | None]] = []
    # Pannes scénarisées pour /agent/metrics : statut HTTP, corps brut, délai.
    metrics_status: int = 200
    metrics_raw: bytes | None = None
    delay: float = 0.0

    def do_GET(self) -> None:  # noqa: N802 — nom imposé par http.server
        cls = type(self)
        cls.seen.append((self.path, self.headers.get("Authorization")))
        if cls.delay:
            time.sleep(cls.delay)
        if self.path == "/agent/metrics" and (
            cls.metrics_status != 200 or cls.metrics_raw is not None
        ):
            payload = cls.metrics_raw or b""
            self.send_response(cls.metrics_status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/agent/health":
            body = {"status": "ok", "loaded_model_ids": cls.loaded}
        elif self.path == "/agent/metrics":
            # Le dernier état scénarisé se répète indéfiniment.
            body = cls.metrics.pop(0) if len(cls.metrics) > 1 else cls.metrics[0]
        else:
            self.send_error(404)
            return
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        return None


@pytest.fixture
def agent(tmp_path):
    """Démarre l'agent simulé et écrit l'EnvironmentFile qui le désigne."""
    cert, key = _self_signed(tmp_path, "agent")
    key.chmod(0o640)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Agent)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.handle_error = lambda *args: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Agent.loaded = ["m1"]
    _Agent.metrics = [IDLE]
    _Agent.seen = []
    _Agent.metrics_status = 200
    _Agent.metrics_raw = None
    _Agent.delay = 0.0

    env_file = tmp_path / "agent.env"
    env_file.write_text(
        f"AGENT_SECRET={SECRET}\n"
        f"INTERNAL_API_KEY={'b' * 32}\n"
        "ALLOWED_MODEL_DIRS=/models\n"
        "AGENT_HOST=127.0.0.1\n"
        f"AGENT_PORT={server.server_address[1]}\n"
        f"AGENT_TLS_CERT={cert}\n"
        f"AGENT_TLS_KEY={key}\n",
        encoding="utf-8",
    )
    env_file.chmod(0o600)
    yield env_file
    server.shutdown()
    server.server_close()


def _metrics_requests() -> int:
    return sum(1 for path, _ in _Agent.seen if path == "/agent/metrics")


def _wait(env_file: Path, drain_timeout: float = 5.0, timeout: float = 5.0) -> int:
    configured = preflight.load_settings_file(env_file)
    return asyncio.run(
        preflight.wait_until_idle(
            configured, drain_timeout=drain_timeout, poll_interval=0.05, timeout=timeout
        )
    )


# ── Préflight : détection de l'activité ──────────────────────────────────────

class TestWaitUntilIdle:
    def test_idle_node_proceeds_at_once(self, agent):
        assert _wait(agent) == 0
        assert _metrics_requests() == 1
        # Contrôle positif : la requête porte bien le secret (sinon l'agent
        # réel répondrait 401 et l'attente serait inerte).
        assert ("/agent/metrics", f"Bearer {SECRET}") in _Agent.seen

    def test_busy_then_idle_waits_then_proceeds(self, agent):
        _Agent.metrics = [BUSY, QUEUED, IDLE]
        assert _wait(agent) == 0
        assert _metrics_requests() == 3

    def test_still_busy_after_the_drain_timeout_is_refused(self, agent, capsys):
        _Agent.metrics = [BUSY]
        assert _wait(agent, drain_timeout=0.3) == preflight.EXIT_BUSY == 3
        assert _metrics_requests() >= 2
        out = capsys.readouterr().out
        assert "m1" in out
        assert SECRET not in out

    def test_a_ready_model_without_metrics_counts_as_busy(self, agent):
        """Activité inconnue (llama-server muet, chargement en cours) = occupé."""
        _Agent.metrics = [{}]
        assert _wait(agent, drain_timeout=0.2) == preflight.EXIT_BUSY

    def test_unknown_counters_count_as_busy(self, agent):
        _Agent.metrics = [{"m1": {"requests_processing": None, "requests_deferred": 0}}]
        assert _wait(agent, drain_timeout=0.2) == preflight.EXIT_BUSY

    def test_no_loaded_model_needs_no_metrics(self, agent):
        _Agent.loaded = []
        _Agent.metrics = [BUSY]  # ne doit même pas être lu
        assert _wait(agent) == 0
        assert _metrics_requests() == 0
        assert [path for path, _ in _Agent.seen] == ["/agent/health"]

    def test_unreachable_agent_proceeds_as_before(self, tmp_path, agent, capsys):
        """Agent arrêté : rien à interrompre, la mise à jour continue comme avant."""
        text = agent.read_text(encoding="utf-8")
        port = next(
            line.split("=", 1)[1] for line in text.splitlines() if line.startswith("AGENT_PORT=")
        )
        closed = tmp_path / "closed.env"
        # Port 1 : réservé, jamais en écoute en test.
        closed.write_text(text.replace(f"AGENT_PORT={port}", "AGENT_PORT=1"), encoding="utf-8")
        closed.chmod(0o600)
        assert _wait(closed) == 0
        out = capsys.readouterr().out
        assert "[AVERTISSEMENT]" in out
        assert SECRET not in out

    # ── Revue : seul « rien n'écoute » autorise à continuer ─────────────────
    # Avant, TOUTE erreur valait « agent injoignable, aucune attente » : un 401
    # (secret du fichier différent de celui de l'agent en service), un
    # certificat renouvelé sur disque ou une réponse illisible laissaient la
    # mise à jour couper des générations en cours.

    @pytest.mark.parametrize("status", [401, 403])
    def test_rejected_secret_aborts(self, agent, capsys, status):
        _Agent.metrics_status = status
        assert _wait(agent, drain_timeout=0.2) == preflight.EXIT_ACTIVITY_UNKNOWN == 4
        out = capsys.readouterr().out
        assert "AGENT_SECRET" in out and "--force" in out
        assert SECRET not in out

    def test_other_http_error_aborts(self, agent, capsys):
        _Agent.metrics_status = 500
        assert _wait(agent, drain_timeout=0.2) == preflight.EXIT_ACTIVITY_UNKNOWN
        assert "500" in capsys.readouterr().out

    def test_unreadable_answer_aborts(self, agent):
        _Agent.metrics_raw = b"<html>pas du JSON</html>"
        assert _wait(agent, drain_timeout=0.2) == preflight.EXIT_ACTIVITY_UNKNOWN

    def test_silent_agent_aborts(self, agent):
        _Agent.delay = 1.0
        assert _wait(agent, drain_timeout=0.2, timeout=0.3) == preflight.EXIT_ACTIVITY_UNKNOWN

    def test_certificate_mismatch_aborts_without_sending_the_secret(
        self, tmp_path, agent, capsys
    ):
        """Certificat renouvelé sur disque, agent pas encore redémarré."""
        renewed_dir = tmp_path / "renewed"
        renewed_dir.mkdir()
        renewed, _ = _self_signed(renewed_dir, "agent")
        text = agent.read_text(encoding="utf-8")
        current = next(
            line.split("=", 1)[1]
            for line in text.splitlines()
            if line.startswith("AGENT_TLS_CERT=")
        )
        agent.write_text(text.replace(current, str(renewed)), encoding="utf-8")
        assert _wait(agent, drain_timeout=0.2) == preflight.EXIT_ACTIVITY_UNKNOWN
        assert _Agent.seen == []
        assert "certificat" in capsys.readouterr().out.lower()

    def test_cli_exit_codes(self, agent):
        _Agent.metrics = [BUSY]
        busy = subprocess.run(
            [
                sys.executable, "preflight.py", "--env", str(agent), "--wait-idle",
                "--drain-timeout", "0.2", "--poll-interval", "0.05",
            ],
            cwd=str(AGENT_DIR), capture_output=True, text=True, check=False,
        )
        assert busy.returncode == 3, busy.stdout + busy.stderr
        _Agent.metrics = [IDLE]
        idle = subprocess.run(
            [sys.executable, "preflight.py", "--env", str(agent), "--wait-idle"],
            cwd=str(AGENT_DIR), capture_output=True, text=True, check=False,
        )
        assert idle.returncode == 0, idle.stdout + idle.stderr
        assert SECRET not in busy.stdout + busy.stderr + idle.stdout + idle.stderr


# ── Le garde shell utilisé par update-agent.sh ───────────────────────────────

def _gate(tmp_path: Path, env_file: Path, *, drain_timeout: str, force: str):
    """
    Appelle `agent_drain_gate` comme update-agent.sh, avec un python « espion »
    qui journalise sa ligne de commande : AGENT_SECRET ne doit jamais y figurer
    (visible de tout utilisateur via `ps`).
    """
    argv_log = tmp_path / "argv.log"
    spy = tmp_path / "python-spy"
    spy.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" >> '{argv_log}'\n"
        f"exec '{sys.executable}' \"$@\"\n",
        encoding="utf-8",
    )
    spy.chmod(0o755)
    script = (
        "set -Eeuo pipefail\n"
        f"source '{DRAIN_LIB}'\n"
        f"agent_drain_gate '{spy}' '{AGENT_DIR / 'preflight.py'}' '{env_file}' "
        f"'{drain_timeout}' '{force}' 0.05\n"
    )
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False
    )
    argv = argv_log.read_text(encoding="utf-8") if argv_log.exists() else ""
    return result, argv


class TestDrainGate:
    def test_unknown_activity_aborts_with_guidance(self, tmp_path, agent):
        _Agent.metrics_status = 401
        result, argv = _gate(tmp_path, agent, drain_timeout="0", force="false")
        assert result.returncode == 4
        message = result.stdout + result.stderr
        assert "rien n'a été modifié" in message
        assert "--force" in message
        assert SECRET not in argv + message

    def test_busy_then_idle_proceeds(self, tmp_path, agent):
        _Agent.metrics = [BUSY, IDLE]
        result, argv = _gate(tmp_path, agent, drain_timeout="5", force="false")
        assert result.returncode == 0, result.stdout + result.stderr
        assert _metrics_requests() == 2
        # Contrôle positif de l'espion : il a bien vu la commande lancée…
        assert "--wait-idle" in argv and str(agent) in argv
        # … et le secret n'y est pas, alors que l'agent l'a bien reçu.
        assert SECRET not in argv
        assert ("/agent/metrics", f"Bearer {SECRET}") in _Agent.seen
        assert SECRET not in result.stdout + result.stderr

    def test_still_busy_aborts_with_guidance(self, tmp_path, agent):
        _Agent.metrics = [BUSY]
        result, argv = _gate(tmp_path, agent, drain_timeout="0", force="false")
        assert result.returncode == 3
        message = result.stdout + result.stderr
        assert "drainez" in message.lower()
        assert "--force" in message
        assert "rien n'a été modifié" in message
        assert SECRET not in argv + message

    def test_force_does_not_wait_nor_query(self, tmp_path, agent):
        _Agent.metrics = [BUSY]
        result, argv = _gate(tmp_path, agent, drain_timeout="300", force="true")
        assert result.returncode == 0, result.stdout + result.stderr
        assert _Agent.seen == []
        assert argv == ""
        assert "--force" in result.stdout + result.stderr


# ── update-agent.sh : options et ordre des étapes ────────────────────────────

def _run_update(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(UPDATE_SCRIPT), *args], capture_output=True, text=True, check=False
    )


class TestUpdateScript:
    def test_help_documents_the_drain_options(self):
        result = _run_update("--help")
        assert result.returncode == 0
        assert "--drain-timeout" in result.stdout
        assert "--force" in result.stdout

    @pytest.mark.parametrize("value", ["abc", "-5", "1.5", ""])
    def test_invalid_drain_timeout_is_refused_before_anything_else(self, value):
        # Rejeté AVANT le contrôle root : le message ne doit pas être celui-là.
        result = _run_update("--drain-timeout", value)
        assert result.returncode != 0
        assert "--drain-timeout" in result.stderr
        assert "Option inconnue" not in result.stderr
        assert "sudo/root" not in result.stderr

    def test_missing_drain_timeout_value_is_refused(self):
        result = _run_update("--drain-timeout")
        assert result.returncode != 0
        assert "--drain-timeout" in result.stderr
        assert "Option inconnue" not in result.stderr

    def test_valid_options_reach_the_root_check(self):
        """Contrôle positif : une valeur valide passe le parsing (puis bute sur root)."""
        if os.geteuid() == 0:
            pytest.skip("contrôle valable hors root uniquement")
        result = _run_update("--drain-timeout", "60", "--force", "--dry-run")
        assert "sudo/root" in result.stderr

    def test_gate_runs_after_activity_detection_and_before_any_stop(self):
        text = UPDATE_SCRIPT.read_text(encoding="utf-8")
        call = text.index("agent_drain_gate ")
        assert text.index("WAS_ACTIVE=true\nfi") < call
        # Avant la sauvegarde de rollback et le premier arrêt hors rollback().
        assert call < text.index('rm -rf "$ROLLBACK_DIR"')
        rollback_end = text.index("\non_error()")
        first_stop = text.index('systemctl stop "$SERVICE"', rollback_end)
        assert call < first_stop
        assert 'source "$SCRIPT_DIR/agent-drain-lib.sh"' in text
        assert 'bash -n "$SOURCE_AGENT/deploy/agent-drain-lib.sh"' in text
        assert "EXIT_NODE_BUSY=3" in text
        assert "EXIT_NODE_ACTIVITY_UNKNOWN=4" in text
