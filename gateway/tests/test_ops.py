"""
`ops` : contexte du lanceur, commandes systemd/launchd, journaux, sondes HTTP.

Aucun systemctl, launchctl ni sudo réel : `subprocess.run` est remplacé par un
enregistreur. Les sondes HTTP parlent à un petit serveur local éphémère.
"""
from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import ops


def _shim(monkeypatch, platform: str, **overrides: str) -> None:
    values = {
        "EVARUNTIME_HOME": "/opt/llm-gateway",
        "EVARUNTIME_ENV_FILE": "/etc/llm-gateway/env",
        "EVARUNTIME_SRC": "/usr/local/src/evaruntime",
        "EVARUNTIME_PLATFORM": platform,
        "EVARUNTIME_SERVICE_USER": "llmservice" if platform == ops.PLATFORM_LINUX else "",
    }
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


class _Recorder:
    """Remplace subprocess.run : enregistre argv, rend une réponse programmée."""

    def __init__(self, responses=None):
        self.calls: list[list[str]] = []
        self.responses = responses or {}

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        returncode, stdout = self.responses.get(tuple(argv), (0, ""))
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr="")


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(ops.subprocess, "run", rec)
    return rec


# ── Contexte ──────────────────────────────────────────────────────────────────

def test_install_context_requires_the_shim():
    with pytest.raises(ops.OpsError, match="evaruntime"):
        ops.install_context()


def test_install_context_rejects_an_unknown_platform(monkeypatch):
    _shim(monkeypatch, "windows-service")
    with pytest.raises(ops.OpsError, match="EVARUNTIME_PLATFORM inconnu"):
        ops.install_context()


def test_install_context_reads_the_shim_variables(monkeypatch):
    _shim(monkeypatch, ops.PLATFORM_MACOS, EVARUNTIME_SRC="")
    context = ops.install_context()
    assert context == ops.InstallContext(
        home=Path("/opt/llm-gateway"),
        env_file=Path("/etc/llm-gateway/env"),
        src=None,
        platform=ops.PLATFORM_MACOS,
        service_user="",
    )


# ── systemd ───────────────────────────────────────────────────────────────────

@pytest.fixture
def linux_root(monkeypatch, recorder):
    _shim(monkeypatch, ops.PLATFORM_LINUX)
    monkeypatch.setattr(ops.os, "geteuid", lambda: 0)
    return recorder


def test_systemd_start_resets_the_start_limit_first(linux_root):
    ops.service_start()
    assert linux_root.calls == [
        ["systemctl", "reset-failed", "llm-gateway.service"],
        ["systemctl", "start", "llm-gateway.service"],
    ]


def test_systemd_restart_resets_the_start_limit_first(linux_root):
    ops.service_restart()
    assert linux_root.calls == [
        ["systemctl", "reset-failed", "llm-gateway.service"],
        ["systemctl", "restart", "llm-gateway.service"],
    ]


def test_systemd_stop_and_state(linux_root):
    linux_root.responses[("systemctl", "is-active", "llm-gateway.service")] = (3, "failed\n")
    ops.service_stop()
    assert ops.service_state() == "failed"
    assert ops.service_is_active() is False
    assert linux_root.calls[0] == ["systemctl", "stop", "llm-gateway.service"]


def test_systemd_active_state(linux_root):
    linux_root.responses[("systemctl", "is-active", "llm-gateway.service")] = (0, "active\n")
    assert ops.service_is_active() is True


def test_failed_control_command_raises(linux_root):
    linux_root.responses[("systemctl", "start", "llm-gateway.service")] = (1, "")
    with pytest.raises(ops.OpsError, match="code 1"):
        ops.service_start()


def test_systemd_non_root_uses_sudo_for_mutations_only(monkeypatch, recorder):
    _shim(monkeypatch, ops.PLATFORM_LINUX)
    monkeypatch.setattr(ops.os, "geteuid", lambda: 1000)
    recorder.responses[("systemctl", "is-active", "llm-gateway.service")] = (0, "active\n")

    ops.service_start()
    ops.service_restart()
    ops.service_stop()
    assert ops.service_state() == "active"

    assert recorder.calls == [
        ["sudo", "systemctl", "reset-failed", "llm-gateway.service"],
        ["sudo", "systemctl", "start", "llm-gateway.service"],
        ["sudo", "systemctl", "reset-failed", "llm-gateway.service"],
        ["sudo", "systemctl", "restart", "llm-gateway.service"],
        ["sudo", "systemctl", "stop", "llm-gateway.service"],
        ["systemctl", "is-active", "llm-gateway.service"],
    ]


# ── launchd ───────────────────────────────────────────────────────────────────

_PRINT = ("launchctl", "print", "system/com.evaruntime.gateway")


@pytest.fixture
def macos(monkeypatch, recorder):
    _shim(monkeypatch, ops.PLATFORM_MACOS)
    monkeypatch.setattr(ops.os, "geteuid", lambda: 501)
    return recorder


def test_launchd_start_bootstraps_an_unloaded_service(macos):
    macos.responses[_PRINT] = (113, "")
    ops.service_start()
    assert macos.calls[-1] == [
        "sudo", "launchctl", "bootstrap", "system",
        "/Library/LaunchDaemons/com.evaruntime.gateway.plist",
    ]


def test_launchd_start_kickstarts_a_loaded_service(macos):
    ops.service_start()
    assert macos.calls[-1] == ["sudo", "launchctl", "kickstart", "system/com.evaruntime.gateway"]


def test_launchd_restart_kills_and_waits(macos):
    ops.service_restart()
    assert macos.calls[-1] == ["sudo", "launchctl", "kickstart", "-k", "system/com.evaruntime.gateway"]


def _bootout_then(macos, monkeypatch, *, still_loaded: int, code: int = 0) -> list[str]:
    """Après `bootout`, `print` voit encore le job `still_loaded` fois."""
    naps: list[str] = []
    monkeypatch.setattr(ops.time, "sleep", lambda _s: naps.append("sleep"))
    remaining = {"n": None}

    def run(argv, **kwargs):
        macos.calls.append(list(argv))
        if "bootout" in argv:
            remaining["n"] = still_loaded
            return subprocess.CompletedProcess(argv, code, stdout="", stderr="")
        if remaining["n"] is None:
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        remaining["n"] -= 1
        return subprocess.CompletedProcess(argv, 0 if remaining["n"] >= 0 else 113, stdout="", stderr="")

    monkeypatch.setattr(ops.subprocess, "run", run)
    return naps


@pytest.mark.parametrize("code", [0, 36])
def test_launchd_stop_waits_for_the_job_to_disappear(macos, monkeypatch, code):
    """`bootout` rend la main avant la fin : un `start` immédiat échouerait (code 5)."""
    naps = _bootout_then(macos, monkeypatch, still_loaded=3, code=code)
    ops.service_stop()
    assert ["sudo", "launchctl", "bootout", "system/com.evaruntime.gateway"] in macos.calls
    assert macos.calls[-1] == list(_PRINT)
    assert len(naps) == 3


def test_launchd_stop_reports_a_refused_bootout(macos, monkeypatch):
    _bootout_then(macos, monkeypatch, still_loaded=0, code=1)
    with pytest.raises(ops.OpsError, match="code 1"):
        ops.service_stop()


def test_launchd_stop_gives_up_after_its_bound(macos, monkeypatch):
    _bootout_then(macos, monkeypatch, still_loaded=10**6)
    monkeypatch.setattr(ops, "LAUNCHD_STOP_WAIT_S", 0.0)
    with pytest.raises(ops.OpsError, match="toujours en cours d'arrêt"):
        ops.service_stop()


def test_launchd_stop_of_an_unloaded_service_is_a_no_op(macos):
    macos.responses[_PRINT] = (113, "")
    ops.service_stop()
    assert macos.calls == [list(_PRINT)]


def test_launchd_as_root_needs_no_sudo(macos, monkeypatch):
    monkeypatch.setattr(ops.os, "geteuid", lambda: 0)
    ops.service_restart()
    assert macos.calls[-1] == ["launchctl", "kickstart", "-k", "system/com.evaruntime.gateway"]


def test_launchd_state_is_read_from_launchctl_print(macos):
    macos.responses[_PRINT] = (0, "system/com.evaruntime.gateway = {\n\tstate = running\n\tpid = 42\n}\n")
    assert ops.service_state() == "running"
    assert ops.service_is_active() is True
    macos.responses[_PRINT] = (0, "system/com.evaruntime.gateway = {\n\tstate = not running\n}\n")
    assert ops.service_is_active() is False
    macos.responses[_PRINT] = (113, "")
    assert ops.service_state() == "non chargé"


# ── Journaux ──────────────────────────────────────────────────────────────────

def _context(platform: str, tmp_path: Path) -> ops.InstallContext:
    return ops.InstallContext(
        home=tmp_path / "home", env_file=tmp_path / "env",
        src=tmp_path / "src", platform=platform, service_user="",
    )


def test_linux_logs_use_journalctl(tmp_path):
    context = _context(ops.PLATFORM_LINUX, tmp_path)
    assert ops.logs_argv(context, follow=False, lines=50) == [
        "journalctl", "-u", "llm-gateway.service", "--no-pager", "-n", "50",
    ]


def test_macos_logs_come_from_the_installed_plist(tmp_path):
    plist = tmp_path / "com.evaruntime.gateway.plist"
    plist.write_bytes(plistlib.dumps({
        "Label": "com.evaruntime.gateway",
        "StandardOutPath": "/Users/op/Library/Application Support/evaruntime/logs/gateway.log",
        "StandardErrorPath": "/Users/op/Library/Application Support/evaruntime/logs/gateway-error.log",
    }))
    context = _context(ops.PLATFORM_MACOS, tmp_path)
    assert ops.logs_argv(context, follow=True, lines=30, plist_path=plist) == [
        "tail", "-n", "30", "-F",
        "/Users/op/Library/Application Support/evaruntime/logs/gateway.log",
        "/Users/op/Library/Application Support/evaruntime/logs/gateway-error.log",
    ]


def test_plist_log_paths_are_deduplicated(tmp_path):
    plist = tmp_path / "p.plist"
    plist.write_bytes(plistlib.dumps({"StandardOutPath": "/l/g.log", "StandardErrorPath": "/l/g.log"}))
    assert ops.launchd_log_files(plist) == [Path("/l/g.log")]


@pytest.mark.parametrize("content,message", [
    (None, "introuvable"),
    (b"<plist><dict><key>Label", "illisible"),
    (plistlib.dumps({"Label": "x"}), "StandardOutPath"),
])
def test_plist_problems_are_explained(tmp_path, content, message):
    plist = tmp_path / "p.plist"
    if content is not None:
        plist.write_bytes(content)
    with pytest.raises(ops.OpsError, match=message):
        ops.launchd_log_files(plist)


# ── Scripts délégués ──────────────────────────────────────────────────────────

def test_update_argv_needs_the_checkout(tmp_path):
    context = ops.InstallContext(
        home=tmp_path, env_file=tmp_path / "env", src=None,
        platform=ops.PLATFORM_LINUX, service_user="llmservice",
    )
    with pytest.raises(ops.OpsError, match="EVARUNTIME_SRC"):
        ops.update_argv(context, [])


def test_update_argv_refuses_a_missing_script(tmp_path):
    with pytest.raises(ops.OpsError, match="update.sh introuvable"):
        ops.update_argv(_context(ops.PLATFORM_LINUX, tmp_path), ["--dry-run"])


def test_doctor_macos_argv(tmp_path):
    script = tmp_path / "src" / "gateway" / "deploy-macos" / "doctor-macos.sh"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/bash\n", encoding="utf-8")
    context = _context(ops.PLATFORM_MACOS, tmp_path)
    assert ops.doctor_macos_argv(context) == ["bash", str(script)]


def test_exec_argv_replaces_the_process(monkeypatch, tmp_path):
    seen: dict = {}

    class Replaced(Exception):
        pass

    def fake_execvp(file, argv):
        seen["file"], seen["argv"] = file, argv
        raise Replaced

    monkeypatch.setattr(ops.os, "execvp", fake_execvp)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Replaced):
        ops.exec_argv(["bash", "x.sh", "--flag"], cwd=Path("/"))
    assert seen == {"file": "bash", "argv": ["bash", "x.sh", "--flag"]}
    assert Path.cwd() == Path("/")


def test_exec_argv_failure_is_an_ops_error(monkeypatch):
    def fake_execvp(file, argv):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(ops.os, "execvp", fake_execvp)
    with pytest.raises(ops.OpsError, match="journalctl"):
        ops.exec_argv(["journalctl", "-u", "x"])


# ── Versions et runtime ───────────────────────────────────────────────────────

def test_runtime_in_use_follows_the_current_link(tmp_path):
    release = tmp_path / "releases" / "b13079-cuda-13.5"
    release.mkdir(parents=True)
    (release / "llama-server").write_text("", encoding="utf-8")
    (tmp_path / "current").symlink_to(release)
    assert ops.runtime_in_use(tmp_path / "current" / "llama-server") == str(release.resolve())


def test_runtime_in_use_without_current_link(tmp_path):
    binary = tmp_path / "bin" / "llama-server"
    assert ops.runtime_in_use(binary).endswith("(introuvable)")
    binary.parent.mkdir()
    binary.write_text("", encoding="utf-8")
    assert ops.runtime_in_use(binary) == str(binary.resolve())


def test_checkout_commit(monkeypatch, recorder):
    src = Path("/usr/local/src/evaruntime")
    argv = ("git", "-c", f"safe.directory={src}", "-C", str(src), "rev-parse", "--short", "HEAD")
    recorder.responses[argv] = (0, "abc1234\n")
    assert ops.checkout_commit(src) == "abc1234"
    recorder.responses[argv] = (128, "")
    assert ops.checkout_commit(src) is None


def test_llama_server_version_reads_the_build(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: 13079 (b8d5e84)' >&2\n", encoding="utf-8")
    binary.chmod(0o755)
    assert ops.llama_server_version(binary) == "b13079 (b8d5e84)"


def test_llama_server_version_never_fails(tmp_path):
    assert ops.llama_server_version(tmp_path / "absent").startswith("illisible")


# ── HTTP local ────────────────────────────────────────────────────────────────

class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            code, body = 200, {"status": "ok"}
        else:
            code, body = 503, {"status": "not_ready", "reason": "no_enabled_model"}
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_gateway(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(ops.settings, "gateway_port", server.server_address[1])
    yield server
    server.shutdown()
    server.server_close()


def test_http_probes_against_a_local_gateway(local_gateway, monkeypatch):
    # Un proxy d'environnement ne doit pas intercepter 127.0.0.1.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    assert ops.gateway_url() == f"http://127.0.0.1:{local_gateway.server_address[1]}"
    assert ops.http_get("/health") == (200, {"status": "ok"})
    assert ops.http_get("/ready") == (503, {"status": "not_ready", "reason": "no_enabled_model"})
    assert ops.wait_healthy(timeout_s=5) is True


def test_http_probe_of_a_stopped_gateway(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    server.server_close()  # port libre : connexion refusée
    monkeypatch.setattr(ops.settings, "gateway_port", port)
    assert ops.http_get("/health") is None
    assert ops.wait_healthy(timeout_s=0.2) is False


@pytest.mark.parametrize("host, expected", [
    ("0.0.0.0", "http://127.0.0.1:9000"),
    ("::", "http://127.0.0.1:9000"),
    ("[::]", "http://127.0.0.1:9000"),
    ("", "http://127.0.0.1:9000"),
    ("::1", "http://[::1]:9000"),
    ("127.0.0.2", "http://127.0.0.2:9000"),
])
def test_gateway_url_normalizes_wildcard_hosts(host, expected):
    assert ops.gateway_url(port=9000, host=host) == expected


def test_gateway_url_reads_env_file_lazily_and_handles_invalid_port(tmp_path, monkeypatch):
    monkeypatch.delenv("GATEWAY_HOST", raising=False)
    monkeypatch.delenv("GATEWAY_PORT", raising=False)
    env_file = tmp_path / "env"
    env_file.write_text("GATEWAY_HOST=0.0.0.0\nGATEWAY_PORT=9123\n", encoding="utf-8")
    monkeypatch.setenv("EVARUNTIME_ENV_FILE", str(env_file))
    assert ops.gateway_url() == "http://127.0.0.1:9123"

    env_file.write_text("GATEWAY_HOST=::\nGATEWAY_PORT=not-a-port\n", encoding="utf-8")
    assert ops.gateway_url().startswith("http://127.0.0.1:")


def test_http_get_and_wait_healthy_accept_explicit_port_and_host(monkeypatch):
    seen_urls: list[str] = []

    class _FakeResp:
        status = 200

        def read(self):
            return b'{"status": "ok"}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open(url, timeout=None):
        seen_urls.append(url)
        return _FakeResp()

    monkeypatch.setattr(ops._LOCAL_OPENER, "open", fake_open)
    assert ops.http_get("/health", port=9123, host="0.0.0.0") == (200, {"status": "ok"})
    assert ops.wait_healthy(timeout_s=1.0, port=9124, host="::") is True
    assert seen_urls == ["http://127.0.0.1:9123/health", "http://127.0.0.1:9124/health"]


def test_importing_ops_does_not_import_config_on_invalid_env_file(tmp_path):
    env_file = tmp_path / "broken.env"
    env_file.write_text("GATEWAY_PORT=not-a-port\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVARUNTIME_")}
    env["EVARUNTIME_ENV_FILE"] = str(env_file)
    gateway_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys, ops; assert 'config' not in sys.modules; print(ops.gateway_url())",
        ],
        cwd=gateway_root, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "http://127.0.0.1:8000"
