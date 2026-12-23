"""
Arrêt et mise à jour sans couper les générations en cours.

Trois défauts se cumulaient :
- `KillMode=control-group` (défaut systemd) envoyait SIGTERM aux llama-server en
  même temps qu'à la gateway : tout stream était coupé à l'instant de l'arrêt ;
- sans `--timeout-graceful-shutdown`, uvicorn attend sans limite AVANT l'arrêt
  applicatif : systemd tuait tout à 30 s, sans drain ni flush des usages ;
- sous macOS, `launchctl bootout` rend la main avant la fin du processus : le
  `bootstrap` suivant échouait, et le rollback aussi.

Aucun systemctl, launchctl ni sudo réel.
"""
from __future__ import annotations

import os
import plistlib
import re
import shlex
import signal
import socket
import subprocess
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

import pytest
import uvicorn

import ops
from config import Settings

GATEWAY = Path(__file__).resolve().parents[1]
UNIT_LOCAL = GATEWAY / "deploy" / "llm-gateway.service"
UNIT_CLUSTER = GATEWAY / "deploy" / "llm-gateway-cluster.service"
MACOS = GATEWAY / "deploy-macos"
PLIST = MACOS / "com.evaruntime.gateway.plist"
LAUNCHD_LIB = MACOS / "launchd-lib.sh"
FLAG = "--timeout-graceful-shutdown"

# server_manager._kill_process : 10 s après SIGTERM, puis au plus 15 s de reap.
UNLOAD_SECONDS_PER_MODEL = 25


def _directive(unit: Path, name: str) -> str | None:
    found = re.findall(rf"^{name}=(.*)$", unit.read_text(encoding="utf-8"), re.MULTILINE)
    return found[-1] if found else None


def _seconds(value: str | None) -> int:
    assert value is not None and re.fullmatch(r"\d+s", value), value
    return int(value[:-1])


def _unit_argv(unit: Path) -> list[str]:
    text = unit.read_text(encoding="utf-8").replace("\\\n", " ")
    command = re.search(r"^ExecStart=(.*)$", text, re.MULTILINE)
    assert command is not None
    return shlex.split(command.group(1))[1:]


def _plist_argv() -> list[str]:
    return plistlib.loads(PLIST.read_bytes())["ProgramArguments"][1:]


def _uvicorn_params(argv: list[str]) -> dict:
    """Analyse par la vraie CLI uvicorn : une option renommée échoue ici."""
    return uvicorn.main.make_context("uvicorn", list(argv)).params


def _application_stop_seconds() -> float:
    """Durée maximale de l'arrêt applicatif local, avec les réglages par défaut."""
    default = {name: field.default for name, field in Settings.model_fields.items()}
    return (
        default["shutdown_drain_timeout_seconds"]
        + default["max_loaded_models"] * UNLOAD_SECONDS_PER_MODEL
        + default["shutdown_background_flush_seconds"]
    )


# ── Unités et plist ───────────────────────────────────────────────────────────

def test_all_platforms_give_requests_the_same_time():
    values = {
        name: _uvicorn_params(argv)["timeout_graceful_shutdown"]
        for name, argv in (
            ("local", _unit_argv(UNIT_LOCAL)),
            ("cluster", _unit_argv(UNIT_CLUSTER)),
            ("macos", _plist_argv()),
        )
    }
    assert values == {"local": 300, "cluster": 300, "macos": 300}


def test_systemd_does_not_signal_llama_servers_directly():
    assert _directive(UNIT_LOCAL, "KillMode") == "mixed"


def test_stop_ceiling_covers_requests_then_application_stop():
    needed = 300 + _application_stop_seconds()
    assert _seconds(_directive(UNIT_LOCAL, "TimeoutStopSec")) >= needed
    assert plistlib.loads(PLIST.read_bytes())["ExitTimeOut"] >= needed
    # Cluster : aucun modèle à décharger.
    assert _seconds(_directive(UNIT_CLUSTER, "TimeoutStopSec")) >= 330


def test_macos_waits_longer_than_launchd_itself():
    ceiling = plistlib.loads(PLIST.read_bytes())["ExitTimeOut"]
    lib_wait = re.search(
        r"^DEPLOY_LAUNCHD_STOP_WAIT_S=(\d+)$", LAUNCHD_LIB.read_text(encoding="utf-8"), re.MULTILINE
    )
    uninstall_wait = re.search(
        r"stop_deadline=\$\(\( SECONDS \+ (\d+) \)\)",
        (MACOS / "uninstall.sh").read_text(encoding="utf-8"),
    )
    assert lib_wait and uninstall_wait
    assert min(int(lib_wait[1]), int(uninstall_wait[1]), ops.LAUNCHD_STOP_WAIT_S) > ceiling


# ── Comportement réel d'uvicorn ───────────────────────────────────────────────

APP = """
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

@asynccontextmanager
async def lifespan(app):
    yield
    print("ARRET-APPLICATIF", flush=True)

app = FastAPI(lifespan=lifespan)

@app.get("/stream/{seconds}")
async def stream(seconds: float):
    async def body():
        yield "debut\\n"
        await asyncio.sleep(seconds)
        yield "fin\\n"
    return StreamingResponse(body())
"""


@pytest.mark.parametrize(
    ("grace", "stream_seconds", "complete"), [(20, 1.0, True), (1, 60.0, False)]
)
def test_uvicorn_finishes_requests_then_runs_the_application_stop(
    tmp_path, grace, stream_seconds, complete
):
    """
    Le contrat sur lequel reposent les unités : une requête plus courte que le
    délai se termine ; une plus longue est annulée ; dans les deux cas l'arrêt
    applicatif (déchargement, flush des usages) a lieu.
    """
    (tmp_path / "miniapp.py").write_text(APP, encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "miniapp:app", "--app-dir", str(tmp_path),
         "--port", str(port), "--log-level", "warning", FLAG, str(grace)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        url = f"http://127.0.0.1:{port}/stream/{stream_seconds}"
        deadline = time.monotonic() + 20
        while True:
            try:
                response = urllib.request.urlopen(url, timeout=20)
                break
            except OSError:
                assert time.monotonic() < deadline, "uvicorn n'a pas démarré"
                time.sleep(0.1)
        assert response.readline() == b"debut\n"
        server.send_signal(signal.SIGTERM)
        try:
            rest = response.read()
        except (OSError, urllib.request.http.client.HTTPException):
            rest = b""
        assert (rest == b"fin\n") is complete
        output, _ = server.communicate(timeout=20)
        assert "ARRET-APPLICATIF" in output
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()


# ── launchd-lib.sh ────────────────────────────────────────────────────────────

# État du job dans $STATE : nombre de `print` qui le voient encore après bootout
# (« 0 » : disparu). Sans $STATE/stopping, il tourne.
FAKE_LAUNCHCTL = """#!/usr/bin/env bash
echo "$*" >> "$STATE/calls"
case "$1" in
    print)
        [[ ! -e "$STATE/gone" ]] || exit 113
        [[ -e "$STATE/stopping" ]] || exit 0
        left="$(cat "$STATE/stopping")"
        (( left > 0 )) || { touch "$STATE/gone"; exit 113; }
        echo $(( left - 1 )) > "$STATE/stopping" ;;
    bootout) (( ${BOOTOUT_RC:-0} != 1 )) || exit 1
        echo "${STILL_LOADED:-0}" > "$STATE/stopping"; exit "${BOOTOUT_RC:-0}" ;;
    kill) touch "$STATE/gone" ;;
    unload) exit "${UNLOAD_RC:-1}" ;;
    bootstrap) [[ -e "$STATE/gone" ]] || exit 5
        rm -f "$STATE/gone" "$STATE/stopping" ;;
esac
"""


@pytest.fixture
def launchd_env(tmp_path):
    fake_bin, state = tmp_path / "bin", tmp_path / "state"
    fake_bin.mkdir()
    state.mkdir()
    for name, body in (
        ("launchctl", FAKE_LAUNCHCTL),
        ("sudo", '#!/bin/sh\nexec "$@"\n'),
        ("sleep", "#!/bin/sh\nexit 0\n"),
    ):
        (fake_bin / name).write_text(body, encoding="utf-8")
        (fake_bin / name).chmod(0o755)
    env = dict(os.environ, STATE=str(state))
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    return env


def _launchd(env: dict[str, str], body: str) -> tuple[int, str, list[str]]:
    script = textwrap.dedent(
        f"""
        set -Eeuo pipefail
        info() {{ echo "[INFO] $*"; }}
        warn() {{ echo "[WARN] $*"; }}
        source {shlex.quote(str(LAUNCHD_LIB))}
        """
    ) + body
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30)
    calls = (Path(env["STATE"]) / "calls").read_text(encoding="utf-8").splitlines()
    return done.returncode, done.stdout + done.stderr, calls


@pytest.mark.parametrize("bootout_rc", ["0", "36"])
def test_launchd_stop_waits_until_bootstrap_can_succeed(launchd_env, bootout_rc):
    launchd_env.update(STILL_LOADED="4", BOOTOUT_RC=bootout_rc)
    code, output, calls = _launchd(
        launchd_env, "deploy_launchd_stop system/x /x.plist 30; launchctl bootstrap system /x.plist"
    )
    assert code == 0, output
    assert not any(call.startswith(("kill", "unload")) for call in calls)


def test_launchd_stop_kills_a_job_that_outlives_the_bound(launchd_env):
    launchd_env["STILL_LOADED"] = "1000000"
    code, output, calls = _launchd(launchd_env, "deploy_launchd_stop system/x /x.plist 0")
    assert code == 0, output
    assert "kill SIGKILL system/x" in calls
    assert "arrêt forcé" in output


def test_launchd_stop_fails_when_launchd_refuses(launchd_env):
    launchd_env["BOOTOUT_RC"] = "1"
    code, output, calls = _launchd(launchd_env, "deploy_launchd_stop system/x /x.plist 30")
    assert code == 1
    assert "unload /x.plist" in calls
    assert "Impossible d'arrêter" in output


# ── Mise à niveau du plist installé ───────────────────────────────────────────

def _legacy_plist(path: Path, **overrides) -> dict:
    """Plist d'une installation antérieure, port choisi par l'opérateur."""
    content = plistlib.loads(PLIST.read_bytes())
    args = content["ProgramArguments"]
    at = args.index(FLAG)
    del args[at:at + 2]
    args[args.index("--port") + 1] = "9123"
    del content["ExitTimeOut"]
    content.update(overrides)
    path.write_bytes(plistlib.dumps(content, sort_keys=False))
    return content


def _upgrade(installed: Path, output: Path) -> int:
    command = 'source "$1"; deploy_upgraded_plist "$2" "$3" "$4" "$5"'
    return subprocess.run(
        ["bash", "-c", command, "_", str(LAUNCHD_LIB), sys.executable, str(PLIST), str(installed), str(output)],
        capture_output=True, timeout=30,
    ).returncode


def test_upgraded_plist_only_adds_what_is_missing(tmp_path):
    installed, output = tmp_path / "installed.plist", tmp_path / "new.plist"
    before = _legacy_plist(installed)
    assert _upgrade(installed, output) == 0
    after = plistlib.loads(output.read_bytes())
    assert after.pop("ExitTimeOut") == 480
    assert after["ProgramArguments"] == [*before["ProgramArguments"], FLAG, "300"]
    assert _uvicorn_params(after["ProgramArguments"][1:])["port"] == 9123
    after["ProgramArguments"] = before["ProgramArguments"]
    assert after == before
    # Idempotent : la mise à jour suivante n'écrit rien.
    assert _upgrade(output, tmp_path / "again.plist") == 3
    assert not (tmp_path / "again.plist").exists()


def test_upgraded_plist_keeps_operator_values(tmp_path):
    installed, output = tmp_path / "installed.plist", tmp_path / "new.plist"
    content = _legacy_plist(installed, ExitTimeOut=90)
    content["ProgramArguments"].append(f"{FLAG}=60")
    installed.write_bytes(plistlib.dumps(content))
    assert _upgrade(installed, output) == 3


def test_unreadable_plist_is_reported_not_rewritten(tmp_path):
    installed, output = tmp_path / "installed.plist", tmp_path / "new.plist"
    installed.write_text("pas un plist", encoding="utf-8")
    assert _upgrade(installed, output) not in (0, 3)
    assert not output.exists()


# ── bash 3.2 (macOS) ──────────────────────────────────────────────────────────

_GLUED = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*[^\x00-\x7f]")


def test_macos_scripts_brace_variables_before_non_ascii_text():
    """
    En locale UTF-8, le bash 3.2 de macOS lit `$VAR…` comme une variable dont le
    nom contient « … » : « unbound variable » sous `set -u`, en plein rollback.
    """
    assert _GLUED.search('info "depuis $SNAPSHOT_CODE…"')  # contrôle positif
    assert not _GLUED.search('info "depuis ${SNAPSHOT_CODE}…"')
    shared = [GATEWAY / "deploy" / name for name in (
        "smoke_test.sh", "llm-gateway-backup.sh", "deploy-mode-lib.sh", "cli-shim-lib.sh", "uninstall-lib.sh",
    )]
    scripts = [*sorted(MACOS.glob("*.sh")), *shared, GATEWAY.parent / "install.sh"]
    glued = [
        f"{script.name}:{number}"
        for script in scripts
        for number, line in enumerate(script.read_text(encoding="utf-8").splitlines(), start=1)
        if not line.lstrip().startswith("#") and _GLUED.search(line)
    ]
    assert not glued


# ── update.sh macOS de bout en bout (launchctl factice) ───────────────────────

@pytest.mark.parametrize(
    ("ready", "smoke_rc", "kept"),
    [
        (True, 0, True),
        (True, 5, True),    # identité de recette résiduelle : la version sert
        (True, 1, False),   # aucun token généré
        (False, 0, False),  # /ready jamais atteint
    ],
)
def test_macos_update_upgrades_the_plist_and_restores_it_on_rollback(
    launchd_env, tmp_path, ready, smoke_rc, kept
):
    install = tmp_path / "evaruntime" / "gateway"
    (install / "venv" / "bin").mkdir(parents=True)
    (install / "main.py").write_text("# version-originale\n", encoding="utf-8")
    for name, body in (("pip", "exit 0"), ("python", f'exec {shlex.quote(sys.executable)} "$@"')):
        tool = install / "venv" / "bin" / name
        tool.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        tool.chmod(0o755)
    # `bash` factice : seule la recette du premier token est remplacée.
    fake_bash = (
        f'case "$1" in */smoke_test.sh) exit {smoke_rc} ;; esac\nexec /bin/bash "$@"'
    )
    for name, body in (("curl", f"exit {0 if ready else 7}"), ("bash", fake_bash)):
        tool = tmp_path / "bin" / name
        tool.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        tool.chmod(0o755)
    # PATH fermé : ni le Homebrew ni le nginx de l'hôte ne doivent être visibles,
    # sinon le chemin nominal installerait la commande `evaruntime` pour de vrai.
    launchd_env["PATH"] = f"{tmp_path / 'bin'}:/usr/bin:/bin"
    env_file = tmp_path / "env"
    env_file.write_text(
        "ALLOWED_MODEL_DIRS=/tmp\nCORS_ALLOW_ORIGINS=\nLLAMA_SERVER_MIN_BUILD=0\n", encoding="utf-8"
    )
    plist = tmp_path / "com.evaruntime.gateway.plist"
    before = _legacy_plist(plist)
    # Le job met du temps à s'arrêter : c'est le cas qui échouait.
    launchd_env.update(
        LC_ALL="en_US.UTF-8",
        STILL_LOADED="5", HOME=str(tmp_path / "home"), EVARUNTIME_HOME=str(install),
        EVARUNTIME_ENV_FILE=str(env_file), EVARUNE_PLIST_PATH=str(plist),
    )
    done = subprocess.run(
        ["/bin/bash", str(MACOS / "update.sh"), "--no-pull"],
        env=launchd_env, capture_output=True, text=True, timeout=60,
    )
    output = done.stdout + done.stderr
    after = plistlib.loads(plist.read_bytes())
    assert "Plist launchd complété" in output, output
    calls = (Path(launchd_env["STATE"]) / "calls").read_text(encoding="utf-8")
    if kept:
        assert "Service opérationnel" in output, output
        assert "ROLLBACK" not in output, output
        assert done.returncode == (1 if smoke_rc else 0), output
        assert after["ExitTimeOut"] == 480
        assert calls.count("bootstrap") == 1
    else:
        assert done.returncode == 1, output
        assert "ROLLBACK transactionnel" in output
        assert after == before
        assert (install / "main.py").read_text(encoding="utf-8") == "# version-originale\n"
        assert calls.count("bootstrap") == 2
        assert "Impossible de redémarrer" not in output
