"""
Tests de déploiement opérationnel : arrêt gracieux, redémarrage systemd sans
start-limit, filtre seccomp, timer de sauvegarde, profils mémoire et script de
sauvegarde Linux/macOS.

Aucun test ne touche l'hôte : unités et scripts sont lus ou exécutés avec des
commandes système factices dans des répertoires temporaires.
"""
from __future__ import annotations

import math
import os
import plistlib
import re
import shlex
import shutil
import signal
import socket
import sqlite3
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
from model_registry import ModelDefinition, ModelRegistry


REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_ROOT = REPO_ROOT / "gateway"
DEPLOY_DIR = GATEWAY_ROOT / "deploy"
INSTALL_SH = DEPLOY_DIR / "install.sh"
UPDATE_SH = DEPLOY_DIR / "update.sh"
DEPLOY_SCRIPTS = (INSTALL_SH, UPDATE_SH)

MACOS = GATEWAY_ROOT / "deploy-macos"
PLIST = MACOS / "com.evaruntime.gateway.plist"
LAUNCHD_LIB = MACOS / "launchd-lib.sh"
FLAG = "--timeout-graceful-shutdown"

# server_manager._kill_process : 10 s après SIGTERM, puis au plus 15 s de reap.
UNLOAD_SECONDS_PER_MODEL = 25

LOCAL_UNIT = DEPLOY_DIR / "llm-gateway.service"
CLUSTER_UNIT = DEPLOY_DIR / "llm-gateway-cluster.service"
AGENT_UNIT = REPO_ROOT / "node_agent" / "deploy" / "llm-gateway-agent.service"
MODELS_YAML = GATEWAY_ROOT / "models.yaml"

# Hôte de référence documenté (docs/deployment.md §1 et §15) : serveur GPU L40S
# 48 Go avec 128 Go de RAM. C'est la cible contre laquelle un profil de modèles
# est déclaré compatible ou non.
REFERENCE_HOST_RAM_GB = 128.0

# RAM hôte consommée hors poids de modèle : processus gateway/agent (~0.3 Go),
# RSS des llama-server (allocations hôte CUDA, buffers épinglés proportionnels à
# batch/ubatch, threads HTTP), buffers de requêtes.
BASELINE_HOST_RAM_GB = 2.0

# Une commande qui met une unité EN MARCHE. `enable` seul ne démarre rien et
# n'est donc pas concerné; `enable --now` si (OPS-008).
STARTS_A_UNIT = re.compile(r"^systemctl\s+(start|restart|enable\s+--now)\b")
RESETS_FAILED = re.compile(r"^systemctl\s+reset-failed\b")

BACKUP_TIMER = DEPLOY_DIR / "llm-gateway-backup.timer"
TIMER_UNIT = "llm-gateway-backup.timer"
# Armement réel : le helper qui enchaîne reset-failed + `enable --now`.
ARMS_THE_TIMER = re.compile(rf"(?<![\w-])systemctl_enable_now {re.escape(TIMER_UNIT)}(?![\w.-])")
# Le défaut d'origine : `enable` seul, qui n'arme rien.
ENABLE_WITHOUT_NOW = re.compile(rf"^systemctl\s+enable\s+{re.escape(TIMER_UNIT)}\b")

# Toute exception au filtre est une décision de sécurité : l'ajouter ici ET
# dans docs/deployment.md §15, avec sa justification.
EXPECTED_EXCEPTIONS = {"mbind"}

BACKUP_SCRIPT = DEPLOY_DIR / "llm-gateway-backup.sh"
requires_sqlite3 = pytest.mark.skipif(shutil.which("sqlite3") is None, reason="sqlite3 absent")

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
            ("local", _unit_argv(LOCAL_UNIT)),
            ("cluster", _unit_argv(CLUSTER_UNIT)),
            ("macos", _plist_argv()),
        )
    }
    assert values == {"local": 300, "cluster": 300, "macos": 300}


def test_systemd_does_not_signal_llama_servers_directly():
    assert _directive(LOCAL_UNIT, "KillMode") == "mixed"


def test_stop_ceiling_covers_requests_then_application_stop():
    needed = 300 + _application_stop_seconds()
    assert _seconds(_directive(LOCAL_UNIT, "TimeoutStopSec")) >= needed
    assert plistlib.loads(PLIST.read_bytes())["ExitTimeOut"] >= needed
    # Cluster : aucun modèle à décharger.
    assert _seconds(_directive(CLUSTER_UNIT, "TimeoutStopSec")) >= 330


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
    shared = [GATEWAY_ROOT / "deploy" / name for name in (
        "smoke_test.sh", "llm-gateway-backup.sh", "deploy-mode-lib.sh", "cli-shim-lib.sh", "uninstall-lib.sh",
    )]
    scripts = [*sorted(MACOS.glob("*.sh")), *shared, GATEWAY_ROOT.parent / "install.sh"]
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

# ── Redémarrage systemd sans start-limit (COR-017) ──────────────────────────

def _command_lines(script: Path) -> list[tuple[int, str]]:
    """Lignes de commande du script : ni vides, ni commentaires.

    Les invocations réelles de `systemctl` sont toutes en début de commande dans
    ces scripts; les occurrences citées à l'opérateur vivent dans un `echo`/`warn`
    et ne sont donc jamais en tête de ligne.
    """
    lines: list[tuple[int, str]] = []
    for number, raw in enumerate(script.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append((number, stripped))
    return lines


def _extract_function(script: Path, name: str) -> str:
    """Extrait verbatim une fonction shell de premier niveau (`nom() {` … `}`)."""
    text = script.read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(name)}\(\) \{{\n(.*?)^\}}\n", text, re.MULTILINE | re.DOTALL)
    assert match is not None, f"Fonction {name}() introuvable dans {script.name}"
    return match.group(0)


# ── Invariant 1 : aucun démarrage sans reset-failed ───────────────────────────

@pytest.mark.parametrize("script", DEPLOY_SCRIPTS, ids=lambda p: p.name)
def test_every_unit_start_is_preceded_by_reset_failed(script: Path) -> None:
    """Tout `systemctl start|restart|enable --now` suit un `systemctl reset-failed`.

    Formulé sur la commande précédente plutôt que sur l'usage d'un helper : la
    règle reste vraie pour un futur démarrage écrit en clair, tant que la remise
    à zéro du compteur d'échecs le précède.
    """
    lines = _command_lines(script)
    starts = [
        (number, command)
        for index, (number, command) in enumerate(lines)
        if STARTS_A_UNIT.match(command)
    ]

    # Contrôle positif : sans démarrage détecté, l'assertion ci-dessous serait
    # vide et le test deviendrait inerte sans jamais échouer.
    assert starts, (
        f"Aucun démarrage d'unité trouvé dans {script.name} : le motif de "
        "recherche ne correspond plus, ce test est devenu inerte."
    )

    by_number = {number: index for index, (number, _) in enumerate(lines)}
    for number, command in starts:
        previous_index = by_number[number] - 1
        assert previous_index >= 0, f"{script.name}:{number} — démarrage en première commande"
        previous_number, previous = lines[previous_index]
        assert RESETS_FAILED.match(previous), (
            f"{script.name}:{number} — « {command} » n'est pas précédé d'un "
            f"`systemctl reset-failed` (COR-017). Commande précédente "
            f"(ligne {previous_number}) : « {previous} »."
        )


def test_deploy_scripts_route_starts_through_the_helpers() -> None:
    """Les sites de démarrage connus passent bien par les helpers.

    Contrôle positif de couverture : le test ci-dessus vérifie une règle, celui-ci
    vérifie que les appels réels existent toujours et n'ont pas été supprimés.
    """
    update = UPDATE_SH.read_text(encoding="utf-8")
    install = INSTALL_SH.read_text(encoding="utf-8")

    # `(?![\\w.-])` : ne pas confondre llm-gateway avec llm-gateway-backup.timer.
    gateway_starts = re.findall(r"systemctl_start llm-gateway(?![\w.-])", update)
    assert len(gateway_starts) == 4, (
        "update.sh doit démarrer llm-gateway par systemctl_start sur ses 4 sites : "
        "rollback transactionnel, rollback de mode, rollback de snapshot, bascule nominale."
    )
    assert "systemctl_restart systemd-journald" in update
    assert "systemctl_restart systemd-journald" in install
    # install.sh démarre la gateway en mode local (`evaruntime setup` lui parle)
    # et désarme d'abord un start-limit hérité d'une installation précédente.
    assert "systemctl reset-failed llm-gateway.service" in install
    assert "if systemctl_restart llm-gateway.service; then" in install, (
        "install.sh doit démarrer la gateway par le helper, échec fatal (COR-017)."
    )


# ── Invariant 2 : un rollback qui ne redémarre pas est une indisponibilité ────

def test_rollback_paths_never_silence_a_failed_start() -> None:
    """Aucun `|| true` ni `|| warn` sur un démarrage de chemin de rollback."""
    for name in ("rollback_failed_transaction", "rollback_deployed_release"):
        body = _extract_function(UPDATE_SH, name)
        starts = [line.strip() for line in body.splitlines() if "systemctl_start" in line]
        assert starts, f"{name}() ne démarre plus le service — test inerte."
        for line in starts:
            assert "|| true" not in line, f"{name}() : démarrage silencié par `|| true` ({line})"
            assert "|| warn" not in line, f"{name}() : démarrage silencié par `|| warn` ({line})"
        assert "service_down" in body, (
            f"{name}() doit signaler une indisponibilité si le service ne redémarre pas."
        )


def test_nominal_start_stays_non_fatal() -> None:
    """Le chemin nominal garde son échec non fatal : la readiness enchaîne le rollback."""
    update = UPDATE_SH.read_text(encoding="utf-8")
    assert re.search(
        r"^systemctl_start llm-gateway \|\| warn ", update, re.MULTILINE
    ), "La bascule nominale ne doit pas devenir fatale : elle court-circuiterait le rollback."


# ── Exécution réelle avec un systemctl factice ────────────────────────────────

FAKE_SYSTEMCTL = """#!/usr/bin/env bash
echo "$*" >> "$SYSTEMCTL_LOG"
for failing in $FAKE_SYSTEMCTL_FAIL; do
    if [[ "$1" == "$failing" ]]; then
        echo "Job for $2 failed: Start request repeated too quickly." >&2
        exit 1
    fi
done
exit 0
"""

FAKE_SLEEP = "#!/usr/bin/env bash\nexit 0\n"

# `timeout` (coreutils) n'existe pas sur macOS. FAKE_STOP_HANGS=1 : l'arrêt
# dépasse le délai (124), comme une version rejetée qui ne répond plus.
FAKE_TIMEOUT = """#!/usr/bin/env bash
echo "timeout $*" >> "$SYSTEMCTL_LOG"
shift
[[ "${FAKE_STOP_HANGS:-0}" != "1" ]] || exit 124
exec "$@"
"""

FAKE_CURL = """#!/usr/bin/env bash
[[ "${FAKE_READY:-0}" == "1" ]] || exit 7
exit 0
"""


@pytest.fixture()
def shell_env(tmp_path: Path) -> dict[str, str]:
    """PATH avec `systemctl`, `curl` et `sleep` factices."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name, content in (
        ("systemctl", FAKE_SYSTEMCTL),
        ("sleep", FAKE_SLEEP),
        ("curl", FAKE_CURL),
        ("timeout", FAKE_TIMEOUT),
    ):
        path = fake_bin / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["SYSTEMCTL_LOG"] = str(tmp_path / "systemctl.log")
    env["FAKE_SYSTEMCTL_FAIL"] = ""
    env["FAKE_READY"] = "0"
    return env


def _run_shell(body: str, env: dict[str, str], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Exécute un fragment bash après les fonctions extraites de update.sh."""
    preamble = textwrap.dedent(
        """
        set -Eeuo pipefail
        RED=''; GREEN=''; YELLOW=''; CYAN=''; NC=''
        info()    { echo "[INFO]  $*"; }
        warn()    { echo "[WARN]  $*"; }
        error()   { echo "[ERROR] $*" >&2; exit 1; }
        section() { echo "> $*"; }
        ROLLBACK_STOP_TIMEOUT_S=60
        """
    )
    functions = "\n".join(
        _extract_function(UPDATE_SH, name)
        for name in (
            "systemctl_start", "systemctl_restart", "systemctl_stop_rejected", "service_down",
        )
    )
    script = tmp_path / "harness.sh"
    script.write_text(preamble + functions + "\n" + textwrap.dedent(body), encoding="utf-8")
    return subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=60
    )


def test_systemctl_start_resets_failed_state_first(shell_env, tmp_path: Path) -> None:
    """L'ordre réel des appels : reset-failed PUIS start."""
    result = _run_shell("systemctl_start llm-gateway\n", shell_env, tmp_path)
    assert result.returncode == 0, result.stderr

    calls = Path(shell_env["SYSTEMCTL_LOG"]).read_text(encoding="utf-8").splitlines()
    assert calls == ["reset-failed llm-gateway", "start llm-gateway"]


def test_systemctl_start_propagates_a_refused_start(shell_env, tmp_path: Path) -> None:
    """Un démarrage refusé remonte bien un code non nul à l'appelant."""
    shell_env["FAKE_SYSTEMCTL_FAIL"] = "start"
    result = _run_shell(
        "if systemctl_start llm-gateway; then echo VERDICT=ok; else echo VERDICT=ko; fi\n",
        shell_env,
        tmp_path,
    )
    assert "VERDICT=ko" in result.stdout
    calls = Path(shell_env["SYSTEMCTL_LOG"]).read_text(encoding="utf-8").splitlines()
    assert calls == ["reset-failed llm-gateway", "start llm-gateway"]


def test_service_down_names_the_outage_and_the_recovery_command(shell_env, tmp_path: Path) -> None:
    """L'indisponibilité est explicite et donne la commande de rétablissement."""
    result = _run_shell('service_down "Rollback terminé."\n', shell_env, tmp_path)
    assert result.returncode != 0
    assert "INDISPONIBILITÉ" in result.stderr
    assert "À TERRE" in result.stderr
    assert "sudo systemctl reset-failed llm-gateway" in result.stderr
    assert "sudo systemctl start llm-gateway" in result.stderr


# ── Exécution de la vraie fonction de rollback ────────────────────────────────

ROLLBACK_HARNESS = """
    # Dépendances de rollback_deployed_release() hors périmètre du test.
    rollback_venv()                 { echo "stub:rollback_venv"; }
    restore_code_snapshot()         { echo "stub:restore_code_snapshot $1"; }
    restore_previous_service_unit() { echo "stub:restore_unit $1"; }
    deploy_set_env_value()          { echo "stub:set_env $2=$3"; }

    PREVIOUS_MODE="local"
    EFFECTIVE_MODE="${HARNESS_EFFECTIVE_MODE:-local}"
    GATEWAY_PORT="${HARNESS_GATEWAY_PORT:-8000}"
    CONFIG_FILE="/dev/null"
    CODE_SNAPSHOT="/tmp/code-pre-update-test"
    AFTER="0123456789abcdef"
    BACKUP_FILE=""

    rollback_deployed_release "Le service ne répond pas."
"""


def _run_rollback(shell_env, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    functions = _extract_function(UPDATE_SH, "rollback_deployed_release")
    return _run_shell(functions + "\n" + ROLLBACK_HARNESS, shell_env, tmp_path)


def test_rollback_reports_an_outage_when_the_service_refuses_to_start(
    shell_env, tmp_path: Path
) -> None:
    """Le défaut d'origine : rollback restauré, service à terre, simple [WARN]."""
    shell_env["FAKE_SYSTEMCTL_FAIL"] = "start"
    result = _run_rollback(shell_env, tmp_path)

    assert result.returncode != 0
    assert "INDISPONIBILITÉ" in result.stderr
    assert "sudo systemctl reset-failed llm-gateway" in result.stderr
    # Le snapshot a bien été restauré AVANT que l'échec ne soit signalé.
    assert "stub:restore_code_snapshot" in result.stdout
    assert "stub:restore_unit" in result.stdout
    # Et surtout : pas de verdict rassurant.
    assert "Rollback réussi" not in result.stdout

    calls = Path(shell_env["SYSTEMCTL_LOG"]).read_text(encoding="utf-8").splitlines()
    assert "reset-failed llm-gateway" in calls
    assert calls.index("reset-failed llm-gateway") < calls.index("start llm-gateway")


def test_rollback_succeeds_when_the_restored_service_becomes_ready(
    shell_env, tmp_path: Path
) -> None:
    """Contrôle positif : le chemin nominal du rollback reste fonctionnel."""
    shell_env["FAKE_READY"] = "1"
    result = _run_rollback(shell_env, tmp_path)

    assert result.returncode == 1, "un rollback réussi sort quand même en erreur"
    assert "Rollback réussi" in result.stdout
    assert "INDISPONIBILITÉ" not in result.stderr


def test_rollback_reports_a_failure_when_readiness_never_comes(shell_env, tmp_path: Path) -> None:
    """Service démarré mais jamais ready : échec de rollback, pas de succès annoncé."""
    shell_env["FAKE_READY"] = "0"
    result = _run_rollback(shell_env, tmp_path)

    assert result.returncode != 0
    assert "Rollback ÉCHOUÉ" in result.stderr
    assert "Rollback réussi" not in result.stdout


def test_mode_rollback_reports_an_outage_when_the_service_refuses_to_start(
    shell_env, tmp_path: Path
) -> None:
    """Le scénario réellement observé : rollback de bascule cluster → local."""
    shell_env["HARNESS_EFFECTIVE_MODE"] = "cluster"
    shell_env["FAKE_SYSTEMCTL_FAIL"] = "start"
    result = _run_rollback(shell_env, tmp_path)

    assert result.returncode != 0
    assert "INDISPONIBILITÉ" in result.stderr
    assert "stub:set_env CLUSTER_MODE=local" in result.stdout, (
        "le mode précédent doit être restauré AVANT que l'échec soit signalé"
    )


@pytest.mark.parametrize("effective_mode", ["local", "cluster"])
def test_rollback_does_not_wait_minutes_for_a_hung_version(
    shell_env, tmp_path: Path, effective_mode: str
) -> None:
    """L'arrêt propre dure jusqu'à TimeoutStopSec ; une version rejetée est tuée avant."""
    shell_env["FAKE_READY"] = "1"
    shell_env["FAKE_STOP_HANGS"] = "1"
    shell_env["HARNESS_EFFECTIVE_MODE"] = effective_mode
    _run_rollback(shell_env, tmp_path)

    calls = Path(shell_env["SYSTEMCTL_LOG"]).read_text(encoding="utf-8").splitlines()
    assert [c for c in calls if "daemon-reload" not in c] == [
        "timeout 60 systemctl stop llm-gateway",
        "kill -s SIGKILL llm-gateway",
        "stop llm-gateway",
        "reset-failed llm-gateway",
        "start llm-gateway",
    ]


def test_rollback_does_not_kill_a_version_that_stops_in_time(shell_env, tmp_path: Path) -> None:
    """Contrôle positif : arrêt dans les temps, aucun SIGKILL."""
    shell_env["FAKE_READY"] = "1"
    _run_rollback(shell_env, tmp_path)
    calls = Path(shell_env["SYSTEMCTL_LOG"]).read_text(encoding="utf-8").splitlines()
    assert "stop llm-gateway" in calls
    assert not any(call.startswith("kill") for call in calls)

# ── Filtre seccomp : exception mbind uniquement ─────────────────────────────

def _syscall_filters(path: Path) -> list[str]:
    """Valeurs des lignes `SystemCallFilter=`, dans l'ordre du fichier."""
    return [
        line.split("=", 1)[1].strip()
        for line in (raw.strip() for raw in path.read_text(encoding="utf-8").splitlines())
        if line.startswith("SystemCallFilter=")
    ]


def _exceptions_after_resources_deny(filters: list[str]) -> set[str]:
    """
    Appels réautorisés après la ligne `~…@resources…`, selon la règle de
    systemd : sans `~` on rajoute, avec `~` on retire.
    """
    deny_at = next(
        i for i, value in enumerate(filters)
        if value.startswith("~") and "@resources" in value[1:].split()
    )
    allowed: set[str] = set()
    for value in filters[deny_at + 1:]:
        if value.startswith("~"):
            allowed -= set(value[1:].split())
        else:
            allowed |= set(value.split())
    return allowed


def test_order_model_matches_systemd_semantics() -> None:
    """Contrôle positif du modèle : sans lui, le test suivant pourrait passer à vide."""
    assert _exceptions_after_resources_deny(
        ["@system-service", "~@privileged @resources", "mbind"]
    ) == {"mbind"}
    # Avant la ligne `~`, l'exception est retirée par elle : sans effet.
    assert _exceptions_after_resources_deny(
        ["@system-service", "mbind", "~@privileged @resources"]
    ) == set()
    # Rajoutée puis retirée : sans effet.
    assert _exceptions_after_resources_deny(
        ["@system-service", "~@resources", "mbind", "~mbind"]
    ) == set()


def test_local_unit_reallows_only_mbind_after_resources_deny() -> None:
    filters = _syscall_filters(LOCAL_UNIT)
    # Liste d'autorisation : c'est ce mode qui donne son sens à l'ordre.
    assert filters and filters[0] == "@system-service", filters
    exceptions = _exceptions_after_resources_deny(filters)
    assert exceptions == EXPECTED_EXCEPTIONS, (
        f"Exceptions effectives au filtre seccomp : {sorted(exceptions)}. "
        "Sans mbind, llama-server est tué par SIGSYS au premier changement de "
        "prompt sur GB10 ; toute autre exception (ou `@resources` entier) est "
        "une décision de sécurité à documenter d'abord dans docs/deployment.md §15."
    )

# ── Timer de sauvegarde armé (OPS-008) ──────────────────────────────────────

def _script_command_lines(script: Path) -> list[str]:
    """Lignes de commande : ni vides, ni commentaires.

    Les rappels adressés à l'opérateur (`warn "  sudo systemctl enable --now …"`)
    ne sont jamais en tête de ligne et sont donc naturellement écartés.
    """
    return [
        line.strip()
        for line in script.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


@pytest.mark.parametrize("script", DEPLOY_SCRIPTS, ids=lambda p: p.name)
def test_backup_timer_is_armed_with_now(script: Path) -> None:
    """Les deux scripts arment le timer, jamais un `enable` sec."""
    lines = _script_command_lines(script)

    armed = [line for line in lines if ARMS_THE_TIMER.search(line)]
    # Contrôle positif : sans site d'armement détecté, l'assertion d'absence
    # ci-dessous serait vraie pour de mauvaises raisons.
    assert armed, (
        f"{script.name} n'arme plus {TIMER_UNIT} : le motif de recherche ne "
        "correspond plus, ce test est devenu inerte."
    )

    stale = [line for line in lines if ENABLE_WITHOUT_NOW.match(line)]
    assert not stale, (
        f"{script.name} : `enable` sans `--now` laisse {TIMER_UNIT} `inactive` "
        f"jusqu'au prochain reboot (OPS-008). Lignes fautives : {stale}"
    )


def test_enable_now_helper_exists_in_both_scripts() -> None:
    """L'armement passe par un helper qui désarme aussi le start-limit (COR-017)."""
    for script in DEPLOY_SCRIPTS:
        text = script.read_text(encoding="utf-8")
        assert "systemctl_enable_now() {" in text, f"{script.name} : helper absent"
        helper = re.search(
            r"systemctl_enable_now\(\) \{\n(.*?)\n\}", text, re.DOTALL
        )
        assert helper is not None
        body = helper.group(1)
        assert "systemctl reset-failed" in body
        assert "systemctl enable --now" in body


def test_update_repairs_an_enabled_but_inactive_timer() -> None:
    """Le cas des hôtes déjà mis à jour : `enabled` mais `inactive`.

    Sans cette réparation, la branche `enabled` ne faisait rien et le défaut
    OPS-008 survivait à toutes les mises à jour suivantes.
    """
    update = UPDATE_SH.read_text(encoding="utf-8")
    assert f"systemctl is-active --quiet {TIMER_UNIT}" in update
    assert f"systemctl_start {TIMER_UNIT}" in update


def test_timer_arming_never_aborts_an_update() -> None:
    """Un timer récalcitrant ne doit pas faire rollbacker une mise à jour saine.

    Les deux armements de `update.sh` sont en position de condition (`if`/`elif`),
    donc jamais soumis au `set -e` ni au trap ERR qui déclenche le rollback
    transactionnel.
    """
    update = UPDATE_SH.read_text(encoding="utf-8")
    for command in (f"systemctl_enable_now {TIMER_UNIT}", f"systemctl_start {TIMER_UNIT}"):
        for match in re.finditer(rf"^(\s*)(\S+ )?{re.escape(command)}", update, re.MULTILINE):
            line = match.group(0).strip()
            assert line.startswith(("if ", "elif ")), (
                f"« {line} » doit rester en position de condition : sinon un échec "
                "d'armement du timer déclenche le rollback transactionnel."
            )


def test_install_arms_the_timer_after_database_initialisation() -> None:
    """L'ORDRE est la garantie : armement APRÈS l'initialisation de la base.

    `Persistent=true` fait rattraper une occurrence manquée au premier `start`
    lorsqu'un stamp périmé existe (cas d'une réinstallation). Armer après
    l'étape 9 garantit qu'une telle sauvegarde trouve une base initialisée.
    """
    lines = INSTALL_SH.read_text(encoding="utf-8").splitlines()

    db_init = next(
        (index for index, line in enumerate(lines) if "asyncio.run(database.init_db())" in line),
        None,
    )
    arming = next(
        (index for index, line in enumerate(lines) if ARMS_THE_TIMER.search(line)),
        None,
    )
    # Contrôle positif : les deux repères doivent exister.
    assert db_init is not None, "Initialisation de la DB introuvable dans install.sh"
    assert arming is not None, "Armement du timer introuvable dans install.sh"

    assert arming > db_init, (
        "install.sh arme le timer de sauvegarde AVANT d'initialiser la base : un "
        "rattrapage Persistent=true sauvegarderait une base inexistante (OPS-008)."
    )


def test_timer_unit_still_justifies_the_ordering_constraint() -> None:
    """Le raisonnement ci-dessus repose sur `Persistent=` — vérifier qu'il tient.

    Si l'unité perdait `Persistent=true`, la contrainte d'ordre deviendrait
    inutile; si elle gagnait un `OnBootSec`/`OnActiveSec`, elle deviendrait
    au contraire insuffisante. Dans les deux cas ce fichier doit être relu.
    """
    unit = BACKUP_TIMER.read_text(encoding="utf-8")
    assert re.search(r"^Persistent=true$", unit, re.MULTILINE), (
        "Persistent= a changé : revoir la justification d'ordre d'OPS-008."
    )
    assert re.search(r"^OnCalendar=\*-\*-\* 03:15:00$", unit, re.MULTILINE)
    assert not re.search(r"^On(Active|Boot|Unit\w+)Sec=", unit, re.MULTILINE), (
        "Un déclencheur relatif ferait tourner une sauvegarde peu après l'armement : "
        "la contrainte d'ordre d'OPS-008 devrait être renforcée."
    )

# ── Profils mémoire des modèles (COR-007) ───────────────────────────────────

class MemoryProfile:
    """Profil mémoire hôte d'un modèle du registre."""

    def __init__(
        self,
        *,
        vram_gb: float,
        gguf_size_gb: float,
        host_ram_resident_gb: float,
        host_ram_transient_gb: float,
        basis: str,
        note: str,
    ) -> None:
        self.vram_gb = vram_gb
        self.gguf_size_gb = gguf_size_gb
        self.host_ram_resident_gb = host_ram_resident_gb
        self.host_ram_transient_gb = host_ram_transient_gb
        self.basis = basis
        self.note = note


# Profil par ID de modèle. TOUT modèle présent dans models.yaml doit avoir une
# entrée ici, activé ou non : c'est ce qui force la revue de déploiement quand un
# modèle est ajouté au registre.
MEMORY_PROFILES: dict[str, MemoryProfile] = {
    "llama-3.3-70b-instruct": MemoryProfile(
        vram_gb=42.0,
        gguf_size_gb=42.5,
        host_ram_resident_gb=1.5,
        host_ram_transient_gb=42.5,
        basis="declared",
        note=(
            "Dense Q4_K_M, offload total (-ngl 999, pas de cpu_moe) : poids et KV "
            "cache en VRAM. Les pages mmap sont propres après chargement."
        ),
    ),
    "minimax-m2.7": MemoryProfile(
        vram_gb=32.0,
        gguf_size_gb=248.0,
        host_ram_resident_gb=236.0,
        host_ram_transient_gb=248.0,
        basis="declared",
        note=(
            "MoE avec cpu_moe: true — les experts FFN restent RÉSIDENTS en RAM "
            "hôte (~95 % du GGUF de 248 Go). Incompatible avec l'hôte de "
            "référence 128 Go : doit rester enabled: false."
        ),
    ),
    "gemma-4-26b-a4b": MemoryProfile(
        vram_gb=26.9,
        gguf_size_gb=16.0,
        host_ram_resident_gb=1.5,
        host_ram_transient_gb=16.0,
        basis="reasoned",
        note=(
            "MoE 26B A4B Q4_K_M SANS cpu_moe : tout est offloadé en VRAM, la RAM "
            "hôte n'est traversée qu'au chargement."
        ),
    ),
    "qwen3.5-9b-q5_k_m": MemoryProfile(
        vram_gb=7.0,
        gguf_size_gb=19.0,
        host_ram_resident_gb=16.0,
        host_ram_transient_gb=19.0,
        basis="reasoned",
        note=(
            "MoE 27B Q5_K_M avec cpu_moe: true — attention et embeddings en VRAM "
            "(7 Go), experts FFN résidents en RAM hôte (~15-16 Go)."
        ),
    ),
    "llama-3.1-8b-instruct": MemoryProfile(
        vram_gb=5.5,
        gguf_size_gb=4.9,
        host_ram_resident_gb=0.7,
        host_ram_transient_gb=4.9,
        basis="declared",
        note="Dense Q4_K_M, offload total. Modèle de test, désactivé par défaut.",
    ),
}


# ── Lecture des unités systemd ────────────────────────────────────────────────


def parse_unit(path: Path) -> dict[str, list[str]]:
    """
    Parse minimaliste d'une unité systemd : clé → liste des valeurs déclarées.

    Gère les commentaires (`#`, `;`) et les continuations de ligne (`\\`).
    Plusieurs assignations d'une même clé sont conservées dans l'ordre : pour
    `MemoryMax` la dernière gagne, pour `ReadWritePaths` elles s'accumulent.
    """
    directives: dict[str, list[str]] = {}
    pending = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not pending and (not line or line.startswith("#") or line.startswith(";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            continue
        if line.endswith("\\"):
            pending += line[:-1].rstrip() + " "
            continue
        line = pending + line
        pending = ""
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        directives.setdefault(key.strip(), []).append(value.strip())
    return directives


def last_value(directives: dict[str, list[str]], key: str) -> str | None:
    values = directives.get(key)
    return values[-1] if values else None


_SUFFIXES = {"K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0, "T": 1024.0}


def memory_allowance_gb(value: str, physical_ram_gb: float) -> float | None:
    """
    Convertit une valeur `MemoryHigh=`/`MemoryMax=` en gigaoctets autorisés.

    - `infinity` → None (aucune limite) ;
    - `80%`      → pourcentage de la RAM physique de l'hôte ;
    - `64G`      → valeur absolue.
    """
    value = value.strip()
    if value == "infinity":
        return None
    if value.endswith("%"):
        return physical_ram_gb * float(value[:-1]) / 100.0
    suffix = value[-1].upper()
    if suffix in _SUFFIXES:
        return float(value[:-1]) * _SUFFIXES[suffix]
    # Valeur nue = octets.
    return float(value) / 1024**3


def required_physical_ram_gb(host_ram_gb: float, limit_value: str) -> float:
    """
    RAM physique minimale de l'hôte pour que `host_ram_gb` + baseline tienne
    sous la limite exprimée par `limit_value`.

    Avec une limite en pourcentage la réponse dépend de la fraction ; avec une
    limite absolue, la limite elle-même est le plafond et la RAM physique doit au
    moins l'égaler.
    """
    needed = BASELINE_HOST_RAM_GB + host_ram_gb
    value = limit_value.strip()
    if value == "infinity":
        return needed
    if value.endswith("%"):
        fraction = float(value[:-1]) / 100.0
        return needed / fraction
    absolute = memory_allowance_gb(value, REFERENCE_HOST_RAM_GB)
    assert absolute is not None
    if needed > absolute:
        # La limite absolue est le facteur bloquant : aucune quantité de RAM
        # physique ne rend le modèle compatible sans changer l'unité.
        return math.inf
    return absolute


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return ModelRegistry(MODELS_YAML)


@pytest.fixture(scope="module")
def local_unit() -> dict[str, list[str]]:
    return parse_unit(LOCAL_UNIT)


@pytest.fixture(scope="module")
def agent_unit() -> dict[str, list[str]]:
    return parse_unit(AGENT_UNIT)


@pytest.fixture(scope="module")
def cluster_unit() -> dict[str, list[str]]:
    return parse_unit(CLUSTER_UNIT)


def enabled_models(registry: ModelRegistry) -> list[ModelDefinition]:
    return sorted(registry.list_enabled(), key=lambda m: m.id)


# ── Cohérence table de profils ↔ registre ─────────────────────────────────────


def test_every_registry_model_has_a_memory_profile(registry: ModelRegistry) -> None:
    """Un modèle ajouté au registre sans profil mémoire fait échouer le test."""
    missing = sorted(m.id for m in registry.list_all() if m.id not in MEMORY_PROFILES)
    assert not missing, (
        f"Modèles sans profil mémoire hôte : {missing}. Ajouter une entrée dans "
        f"MEMORY_PROFILES ({Path(__file__).name}) ET dans la table "
        f"« modèle → RAM hôte requise » de docs/deployment.md §15 avant "
        f"d'activer le modèle."
    )


def test_profile_vram_matches_registry(registry: ModelRegistry) -> None:
    """La table de profils ne doit pas dériver du vram_gb du registre."""
    drift = {
        m.id: (m.vram_gb, MEMORY_PROFILES[m.id].vram_gb)
        for m in registry.list_all()
        if m.id in MEMORY_PROFILES
        and abs(m.vram_gb - MEMORY_PROFILES[m.id].vram_gb) > 0.01
    }
    assert not drift, (
        f"vram_gb divergent entre models.yaml et MEMORY_PROFILES {drift}. "
        f"Mettre les deux à jour ensemble (cf. AGENTS.md : vram_gb et docs "
        f"changent dans le même commit)."
    )


def test_profile_resident_ram_is_consistent_with_cpu_moe(registry: ModelRegistry) -> None:
    """
    Invariant d'architecture : un modèle `cpu_moe: true` garde une part
    substantielle de son GGUF en RAM hôte ; un modèle entièrement offloadé non.
    Protège contre un profil recopié à l'aveugle.
    """
    for model in registry.list_all():
        profile = MEMORY_PROFILES[model.id]
        if model.llama_params.cpu_moe:
            assert profile.host_ram_resident_gb >= 0.5 * profile.gguf_size_gb, (
                f"[{model.id}] cpu_moe: true mais host_ram_resident_gb="
                f"{profile.host_ram_resident_gb} Go pour un GGUF de "
                f"{profile.gguf_size_gb} Go : les experts FFN restent lus depuis "
                f"le mmap à chaque token, ils sont résidents."
            )
        else:
            assert profile.host_ram_resident_gb <= 4.0, (
                f"[{model.id}] offload total attendu (pas de cpu_moe) : la RAM "
                f"hôte résidente devrait rester le surcoût de processus, pas "
                f"{profile.host_ram_resident_gb} Go."
            )


# ── Politique mémoire des unités qui hébergent llama-server ───────────────────


@pytest.mark.parametrize("unit_name", ["local", "agent"])
def test_llama_hosting_units_declare_the_memory_policy(
    unit_name: str,
    local_unit: dict[str, list[str]],
    agent_unit: dict[str, list[str]],
) -> None:
    """
    Les deux unités dans le cgroup desquelles tournent des llama-server (gateway
    en mode local, node-agent en mode cluster) doivent déclarer explicitement
    leur politique mémoire. Une unité muette est le défaut COR-007 dans l'autre
    sens : personne ne sait quel profil elle autorise.
    """
    directives = local_unit if unit_name == "local" else agent_unit

    for key in ("MemoryHigh", "MemoryMax", "MemorySwapMax", "OOMPolicy", "TasksMax"):
        assert last_value(directives, key) is not None, (
            f"Unité {unit_name} : directive {key} absente. Les llama-server "
            f"vivent dans ce cgroup, la politique mémoire doit être explicite."
        )

    assert last_value(directives, "MemorySwapMax") == "0", (
        "MemorySwapMax doit valoir 0 : swapper une allocation anonyme de "
        "llama.cpp coûte une écriture puis une lecture et dégrade durablement le "
        "TTFT, alors que recycler une page mmap propre ne coûte qu'un refault."
    )

    high = memory_allowance_gb(
        last_value(directives, "MemoryHigh") or "infinity", REFERENCE_HOST_RAM_GB
    )
    hard = memory_allowance_gb(
        last_value(directives, "MemoryMax") or "infinity", REFERENCE_HOST_RAM_GB
    )
    if high is not None and hard is not None:
        assert high <= hard, (
            f"Unité {unit_name} : MemoryHigh ({high} Go) doit rester ≤ MemoryMax "
            f"({hard} Go), sinon la pression douce ne précède plus la limite dure."
        )

    tasks = last_value(directives, "TasksMax")
    assert tasks == "infinity" or int(tasks) >= 512, (
        f"Unité {unit_name} : TasksMax={tasks} est trop bas — un llama-server "
        f"consomme ~64 tâches (threads + threads_http + threads CUDA) et "
        f"MAX_LOADED_MODELS vaut 5 par défaut."
    )


def test_local_unit_does_not_grant_memlock(local_unit: dict[str, list[str]]) -> None:
    """
    `build_llama_cmd` ne passe pas `--mlock` : le GGUF est lu via mmap et ses
    pages restent réclamables. Relever LimitMEMLOCK n'est donc justifié par aucun
    besoin de modèle, et le faire rendrait MemoryMax un plafond réellement dur
    (pages non réclamables → OOM-kill certain au lieu du thrashing).
    """
    assert last_value(local_unit, "LimitMEMLOCK") is None, (
        "LimitMEMLOCK a été ajouté à llm-gateway.service. Cela ne se justifie "
        "que si llama-server est lancé avec --mlock, et dans ce cas le modèle "
        "entier doit tenir en RAM : revoir docs/deployment.md §15 d'abord."
    )


# ── Invariant central : profil de modèles ↔ limite mémoire ────────────────────


def test_each_enabled_model_fits_the_local_memory_limit(
    registry: ModelRegistry, local_unit: dict[str, list[str]]
) -> None:
    """
    Critère d'acceptation COR-007 : aucun modèle activé n'est incompatible avec
    la limite mémoire de l'unité locale sur l'hôte de référence.
    """
    limit = last_value(local_unit, "MemoryHigh") or "infinity"
    violations: list[str] = []
    for model in enabled_models(registry):
        profile = MEMORY_PROFILES[model.id]
        needed_ram = required_physical_ram_gb(profile.host_ram_resident_gb, limit)
        if needed_ram > REFERENCE_HOST_RAM_GB:
            violations.append(
                f"{model.id}: working set RAM hôte {profile.host_ram_resident_gb} Go "
                f"(+ {BASELINE_HOST_RAM_GB} Go de baseline) exige un hôte de "
                f"{needed_ram:.0f} Go avec MemoryHigh={limit}, or l'hôte de "
                f"référence a {REFERENCE_HOST_RAM_GB:.0f} Go"
            )
    assert not violations, (
        "Modèle(s) activé(s) incompatibles avec les limites mémoire de "
        f"{LOCAL_UNIT.name} :\n  - " + "\n  - ".join(violations) + "\n"
        "Corriger en désactivant le modèle dans models.yaml, ou en documentant "
        "un hôte de référence plus grand dans docs/deployment.md §15 (et non en "
        "relevant la limite au-delà de la RAM réellement installée)."
    )


def test_enabled_profile_as_a_whole_fits_the_local_memory_limit(
    registry: ModelRegistry, local_unit: dict[str, list[str]]
) -> None:
    """
    Borne haute conservatrice : tous les modèles activés résidents en même temps.
    Le budget VRAM limite en pratique la co-résidence, donc ce total est un
    majorant — s'il passe, aucune combinaison ne peut dépasser la limite.
    """
    limit = last_value(local_unit, "MemoryHigh") or "infinity"
    total_resident = sum(
        MEMORY_PROFILES[m.id].host_ram_resident_gb for m in enabled_models(registry)
    )
    needed_ram = required_physical_ram_gb(total_resident, limit)
    assert needed_ram <= REFERENCE_HOST_RAM_GB, (
        f"Profil activé complet : {total_resident} Go résidents + "
        f"{BASELINE_HOST_RAM_GB} Go de baseline exigent {needed_ram:.0f} Go de RAM "
        f"avec MemoryHigh={limit}, or l'hôte de référence a "
        f"{REFERENCE_HOST_RAM_GB:.0f} Go. Réduire le nombre de modèles activés "
        f"simultanément (surtout ceux en cpu_moe)."
    )


def test_minimax_profile_is_explicitly_handled(registry: ModelRegistry) -> None:
    """
    COR-007 exige que le profil MiniMax soit traité explicitement. Son working
    set (~236 Go d'experts FFN résidents) dépasse la RAM de l'hôte de référence :
    la seule issue correcte est `enabled: false`, pas un MemoryMax relevé.
    """
    minimax = registry.get("minimax-m2.7")
    if minimax is None:
        pytest.skip("minimax-m2.7 retiré du registre — plus rien à arbitrer.")

    profile = MEMORY_PROFILES["minimax-m2.7"]
    assert profile.host_ram_resident_gb > REFERENCE_HOST_RAM_GB, (
        "Le profil MiniMax n'est plus censé dépasser l'hôte de référence : si la "
        "taille du GGUF ou le mode d'offload a changé, revoir la table et la "
        "raison d'être de ce test."
    )
    assert not minimax.enabled, (
        "minimax-m2.7 est activé alors que son working set RAM hôte est de "
        f"~{profile.host_ram_resident_gb:.0f} Go (experts FFN via cpu_moe) pour un "
        f"hôte de référence de {REFERENCE_HOST_RAM_GB:.0f} Go. Ce n'est pas un "
        "problème de VRAM et ce n'est pas réparable en relevant MemoryMax : les "
        "pages mmap seraient réclamées en boucle (thrashing NVMe, TTFT effondré) "
        "y compris au détriment des autres modèles. Activer uniquement sur un "
        "hôte ≥ 320 Go de RAM, en mettant à jour docs/deployment.md §15 et "
        "MEMORY_PROFILES."
    )


# ── Topologie cluster ─────────────────────────────────────────────────────────


def test_each_enabled_model_fits_the_node_agent_memory_limit(
    registry: ModelRegistry, agent_unit: dict[str, list[str]]
) -> None:
    """
    En mode cluster, les llama-server tournent sur les nœuds sous le node-agent :
    c'est la limite de CETTE unité qui doit couvrir le profil de modèles.
    """
    limit = last_value(agent_unit, "MemoryHigh") or "infinity"
    violations = [
        f"{m.id}: {MEMORY_PROFILES[m.id].host_ram_resident_gb} Go résidents → "
        f"{required_physical_ram_gb(MEMORY_PROFILES[m.id].host_ram_resident_gb, limit):.0f} Go de RAM nœud"
        for m in enabled_models(registry)
        if required_physical_ram_gb(
            MEMORY_PROFILES[m.id].host_ram_resident_gb, limit
        )
        > REFERENCE_HOST_RAM_GB
    ]
    assert not violations, (
        f"Modèle(s) activé(s) incompatibles avec {AGENT_UNIT.name} "
        f"(MemoryHigh={limit}) :\n  - " + "\n  - ".join(violations)
    )


def test_cluster_orchestrator_hosts_no_llama_server(
    cluster_unit: dict[str, list[str]]
) -> None:
    """
    L'unité orchestrateur peut garder des limites basses et absolues PARCE QUE
    aucun llama-server ne vit dans son cgroup. Ce test verrouille cette
    hypothèse : si l'orchestrateur gagnait un accès GPU ou aux répertoires de
    modèles, ses limites mémoire devraient être redimensionnées.
    """
    assert last_value(cluster_unit, "PrivateDevices") == "true", (
        "L'orchestrateur cluster doit rester sans accès aux devices : c'est ce "
        "qui garantit qu'aucun llama-server ne tourne dans son cgroup."
    )
    assert "DeviceAllow" not in cluster_unit, (
        "DeviceAllow apparaît dans l'unité orchestrateur : si le GPU devient "
        "accessible, MemoryHigh/MemoryMax=4G/8G ne couvrent plus rien."
    )
    read_write = " ".join(cluster_unit.get("ReadWritePaths", []))
    assert "models" not in read_write, (
        "L'orchestrateur ne doit pas monter de répertoire de modèles en écriture."
    )
    for key in ("MemoryHigh", "MemoryMax"):
        value = last_value(cluster_unit, key)
        assert value is not None and not value.endswith("%"), (
            f"{key} de l'orchestrateur doit rester une valeur absolue et basse : "
            f"sa consommation ne dépend pas de models.yaml."
        )


def test_enabled_model_directories_are_declared_in_the_local_unit(
    registry: ModelRegistry, local_unit: dict[str, list[str]]
) -> None:
    """
    `ProtectSystem=strict` + `ReadWritePaths` : tout répertoire de modèles utilisé
    par un modèle activé doit apparaître dans l'unité, préfixé `-` s'il peut être
    absent (un ReadWritePaths non préfixé vers un chemin inexistant fait échouer
    le démarrage de l'unité). Force la revue de l'unité quand un modèle est
    déclaré dans un nouvel emplacement.
    """
    declared: set[str] = set()
    for entry in local_unit.get("ReadWritePaths", []):
        for token in entry.split():
            declared.add(token.lstrip("-+!:"))

    missing = {
        m.id: str(m.path.parent)
        for m in enabled_models(registry)
        if not any(
            str(m.path).startswith(path.rstrip("/") + "/") for path in declared
        )
    }
    assert not missing, (
        f"Répertoires de modèles absents de ReadWritePaths de {LOCAL_UNIT.name} : "
        f"{missing}. Ajouter le répertoire (préfixé `-` s'il n'est pas créé par "
        f"install.sh) et documenter le chemin dans docs/deployment.md §15."
    )

# ── Script de sauvegarde Linux/macOS (issue #29) ────────────────────────────

def _env(tmp_path: Path, system: str, *, home: bool = True, **extra: str) -> dict[str, str]:
    fake_bin = tmp_path / f"fake-bin-{system}"
    fake_bin.mkdir(exist_ok=True)
    uname = fake_bin / "uname"
    uname.write_text(f"#!/bin/sh\necho {system}\n", encoding="utf-8")
    uname.chmod(0o755)
    env = {
        k: v for k, v in os.environ.items()
        if k not in {"HOME", "DB_PATH", "BACKUP_DIR", "BACKUP_RETENTION_DAYS"}
    }
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
    if home:
        env["HOME"] = str(tmp_path / "home")
    env.update(extra)
    return env


def _run(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(BACKUP_SCRIPT)], capture_output=True, text=True, timeout=60, env=env
    )


def _db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
    return path


@requires_sqlite3
def test_macos_sans_home_avec_surcharges_sauvegarde(tmp_path):
    db = _db(tmp_path / "data" / "gateway.db")
    backups = tmp_path / "backups"
    proc = _run(_env(tmp_path, "Darwin", home=False, DB_PATH=str(db), BACKUP_DIR=str(backups)))
    assert proc.returncode == 0, proc.stderr
    assert "unbound variable" not in proc.stderr
    assert len(list(backups.glob("gateway-*.db"))) == 1


@requires_sqlite3
def test_macos_sans_home_ni_surcharge_echoue_clairement(tmp_path):
    proc = _run(_env(tmp_path, "Darwin", home=False))
    assert proc.returncode == 1
    assert "HOME n'est pas défini" in proc.stderr
    assert "unbound variable" not in proc.stderr


@requires_sqlite3
def test_macos_sans_home_backup_dir_manquant_est_nomme(tmp_path):
    db = _db(tmp_path / "data" / "gateway.db")
    proc = _run(_env(tmp_path, "Darwin", home=False, DB_PATH=str(db)))
    assert proc.returncode == 1
    assert "BACKUP_DIR" in proc.stderr and "HOME n'est pas défini" in proc.stderr


@requires_sqlite3
def test_macos_avec_home_utilise_le_layout_utilisateur(tmp_path):
    proc = _run(_env(tmp_path, "Darwin"))
    expected = tmp_path / "home" / "Library" / "Application Support" / "evaruntime" / "data" / "gateway.db"
    assert proc.returncode == 1
    assert f"Base introuvable : {expected}" in proc.stderr


@requires_sqlite3
def test_linux_defauts_inchanges_meme_sans_home(tmp_path):
    """Les défauts Linux restent /var/lib/llm-gateway/{gateway.db,backups}."""
    proc = _run(_env(tmp_path, "Linux", home=False))
    assert proc.returncode == 1
    assert "Base introuvable : /var/lib/llm-gateway/gateway.db" in proc.stderr

    # BACKUP_DIR par défaut : un faux `mkdir` révèle le chemin sans rien créer.
    fake_mkdir = tmp_path / "fake-bin-Linux" / "mkdir"
    fake_mkdir.write_text('#!/bin/sh\necho "MKDIR $*" >&2\nexit 1\n', encoding="utf-8")
    fake_mkdir.chmod(0o755)
    db = tmp_path / "gateway.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
    proc = _run(_env(tmp_path, "Linux", home=False, DB_PATH=str(db)))
    assert "MKDIR -p /var/lib/llm-gateway/backups" in proc.stderr
