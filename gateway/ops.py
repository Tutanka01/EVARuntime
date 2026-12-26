"""
Exploitation d'une installation EVARuntime — ce que font `evaruntime start`,
`stop`, `restart`, `logs`, `update`, `uninstall`, `smoke`, `version` et la
partie « service » de `status`.

Contexte d'installation
-----------------------
Le lanceur `evaruntime` (écrit par install.sh, réécrit par update.sh) exporte
les variables EVARUNTIME_* avant de lancer `cli.py`. Elles disent OÙ vit
l'installation et COMMENT la piloter. Sans elles, aucune installation n'est
désignée : ces commandes refusent (`OpsError`) plutôt que de deviner.

Pilotage du service
-------------------
Linux : systemd, unité `llm-gateway.service`. Tout (re)démarrage est précédé
d'un `systemctl reset-failed` (COR-017, même règle que install.sh/update.sh) :
une unité qui a atteint son start-limit refuse sinon tout démarrage.
macOS : launchd, LaunchDaemon `system/com.evaruntime.gateway`, via sudo — le
domaine `system` exige root.

Ce module bloque (sous-processus, HTTP) : il sert la CLI, jamais un chemin de
requête de la gateway.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import os
import plistlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, Sequence
from xml.parsers.expat import ExpatError

from llama_version import probe_llama_version

ENV_FILE_VARIABLE = "EVARUNTIME_ENV_FILE"
DEFAULT_GATEWAY_HOST = "127.0.0.1"
DEFAULT_GATEWAY_PORT = 8000
DEFAULT_LLAMA_SERVER_BIN = Path("/opt/llama.cpp/current/llama-server")

PLATFORM_LINUX = "linux-systemd"
PLATFORM_MACOS = "macos-launchd"

SYSTEMD_UNIT = "llm-gateway.service"
LAUNCHD_LABEL = "com.evaruntime.gateway"
LAUNCHD_TARGET = f"system/{LAUNCHD_LABEL}"
LAUNCHD_PLIST = Path("/Library/LaunchDaemons") / f"{LAUNCHD_LABEL}.plist"

# États rendus par `service_state()` qui signifient « le service tourne ».
ACTIVE_STATES = frozenset({"active", "running"})

# La gateway locale répond en millisecondes : au-delà, mieux vaut afficher
# « injoignable » que figer `status`.
PROBE_TIMEOUT_S = 2.0
# Borne des petites commandes de lecture (launchctl print, git rev-parse…).
QUERY_TIMEOUT_S = 5.0
# Attente de la fin réelle d'un arrêt launchd : au-delà d'ExitTimeOut (480 s,
# com.evaruntime.gateway.plist), launchd a déjà tué le processus lui-même.
LAUNCHD_STOP_WAIT_S = 500.0

# À afficher avant un arrêt ou un redémarrage : il peut durer, et ce n'est pas
# un blocage (--timeout-graceful-shutdown des unités livrées).
STOP_NOTICE = "Les réponses en cours ont jusqu'à 5 min pour se terminer ; nouvelles requêtes refusées d'ici là."


class OpsError(RuntimeError):
    """Opération impossible ; le message s'adresse à l'opérateur, en français."""


@dataclass(frozen=True)
class InstallContext:
    """Installation désignée par les variables EVARUNTIME_* du lanceur."""
    home: Path
    env_file: Path
    src: Path | None
    platform: str           # PLATFORM_LINUX | PLATFORM_MACOS
    service_user: str       # "" sur macOS


def install_context() -> InstallContext:
    """Lit les variables du lanceur ; `OpsError` hors du lanceur `evaruntime`."""
    env = os.environ
    home = env.get("EVARUNTIME_HOME", "").strip()
    env_file = env.get("EVARUNTIME_ENV_FILE", "").strip()
    platform = env.get("EVARUNTIME_PLATFORM", "").strip()
    if not (home and env_file and platform):
        raise OpsError(
            "cette commande pilote une installation : lancez-la avec `evaruntime`, "
            "le lanceur posé par install.sh (EVARUNTIME_HOME, EVARUNTIME_ENV_FILE ou "
            "EVARUNTIME_PLATFORM absent). Depuis un checkout de développement, "
            "utilisez systemctl/launchctl et les scripts de gateway/deploy directement."
        )
    if platform not in (PLATFORM_LINUX, PLATFORM_MACOS):
        raise OpsError(
            f"EVARUNTIME_PLATFORM inconnu : {platform!r} (attendu {PLATFORM_LINUX} ou "
            f"{PLATFORM_MACOS}). Relancez install.sh pour régénérer le lanceur."
        )
    src = env.get("EVARUNTIME_SRC", "").strip()
    return InstallContext(
        home=Path(home),
        env_file=Path(env_file),
        src=Path(src) if src else None,
        platform=platform,
        service_user=env.get("EVARUNTIME_SERVICE_USER", "").strip(),
    )


def __getattr__(name: str):
    """Compatibilité paresseuse pour `ops.settings` sans charger `config` à l'import."""
    if name == "settings":
        import config as config_module
        return config_module.settings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ── Lecture paresseuse d'une clé de configuration ─────────────────────────────

_ENV_LINE_RE = re.compile(
    r"^[ \t]*(?:export[ \t]+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*(?P<val>.*)$"
)


def _strip_env_value(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    if " #" in val:
        val = val.split(" #", 1)[0].rstrip()
    return val


def read_env_setting(key: str) -> str | None:
    """
    Lit une clé unique depuis l'environnement ou `$EVARUNTIME_ENV_FILE` sans
    importer `config.Settings`. Ne lève jamais (fichier absent, illisible ou
    valeurs voisines invalides).
    """
    direct = os.environ.get(key)
    if direct is not None and direct.strip():
        return direct.strip()
    env_file = os.environ.get(ENV_FILE_VARIABLE, "").strip()
    if not env_file:
        return None
    try:
        text = Path(env_file).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found: str | None = None
    target = key.upper()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENV_LINE_RE.match(line)
        if match and match.group("key").upper() == target:
            found = _strip_env_value(match.group("val"))
    return found if found else None


def _loaded_settings():
    """Retourne `config.settings` uniquement si `config` est déjà importé."""
    config_module = sys.modules.get("config")
    return getattr(config_module, "settings", None) if config_module is not None else None


# ── Sous-processus ────────────────────────────────────────────────────────────

def _as_root(argv: list[str]) -> list[str]:
    """Préfixe sudo, sauf si l'on est déjà root (systemctl / launchd `system`)."""
    return argv if os.geteuid() == 0 else ["sudo", *argv]


def _run(argv: list[str], accepted: tuple[int, ...] = (0,)) -> None:
    """Commande de pilotage : sortie visible de l'opérateur, échec → OpsError."""
    try:
        completed = subprocess.run(argv, check=False)
    except OSError as exc:
        raise OpsError(f"impossible d'exécuter {argv[0]} : {exc}") from exc
    if completed.returncode not in accepted:
        raise OpsError(f"`{' '.join(argv)}` a échoué (code {completed.returncode}).")


def _query(argv: list[str]) -> subprocess.CompletedProcess | None:
    """Commande de lecture, bornée et muette. None si elle n'a pas pu tourner."""
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=QUERY_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None


def exec_argv(argv: Sequence[str], cwd: Path | None = None) -> NoReturn:
    """
    Remplace la CLI par la commande (exec) : code de sortie, terminal et Ctrl-C
    restent ceux du script.

    Pas `subprocess.run` : sur Ctrl-C, il tue l'enfant par SIGKILL après 0,25 s,
    ce qui couperait le piège de restauration d'update.sh en plein rollback.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if cwd is not None:
        os.chdir(cwd)
    try:
        os.execvp(argv[0], list(argv))
    except OSError as exc:
        raise OpsError(f"impossible d'exécuter {argv[0]} : {exc}") from exc


# ── Service ───────────────────────────────────────────────────────────────────

def _launchd_print() -> subprocess.CompletedProcess | None:
    # Lecture seule : `launchctl print system/…` ne demande pas root.
    return _query(["launchctl", "print", LAUNCHD_TARGET])


def _launchd_loaded() -> bool:
    printed = _launchd_print()
    return printed is not None and printed.returncode == 0


def _systemd_reset_failed() -> None:
    # COR-017 : no-op sur une unité saine, indispensable après un start-limit.
    _query(_as_root(["systemctl", "reset-failed", SYSTEMD_UNIT]))


def service_start() -> None:
    """Démarre la gateway (idempotent)."""
    if install_context().platform == PLATFORM_LINUX:
        _systemd_reset_failed()
        _run(_as_root(["systemctl", "start", SYSTEMD_UNIT]))
    elif _launchd_loaded():
        _run(_as_root(["launchctl", "kickstart", LAUNCHD_TARGET]))
    else:
        _run(_as_root(["launchctl", "bootstrap", "system", str(LAUNCHD_PLIST)]))


def service_stop() -> None:
    """Arrête la gateway (idempotent)."""
    if install_context().platform == PLATFORM_LINUX:
        _run(_as_root(["systemctl", "stop", SYSTEMD_UNIT]))
    elif _launchd_loaded():
        # bootout, pas kill : KeepAlive relancerait aussitôt un processus tué.
        # 36 (EINPROGRESS) : arrêt accepté, encore en cours — on l'attend.
        _run(_as_root(["launchctl", "bootout", LAUNCHD_TARGET]), accepted=(0, 36))
        _wait_launchd_gone()


def _wait_launchd_gone() -> None:
    """
    Attend que le job launchd ait disparu. `bootout` rend la main avant la fin
    du processus : un `start` lancé aussitôt échouerait sur un job encore chargé.
    (`kickstart -k`, lui, attend la fin de l'ancien processus.)
    """
    deadline = time.monotonic() + LAUNCHD_STOP_WAIT_S
    while True:
        printed = _launchd_print()
        # None = launchctl n'a pas répondu : on ne sait pas, on redemande.
        if printed is not None and printed.returncode != 0:
            return
        if time.monotonic() >= deadline:
            raise OpsError(f"{LAUNCHD_LABEL} toujours en cours d'arrêt après {LAUNCHD_STOP_WAIT_S:.0f} s.")
        time.sleep(0.5)


def service_restart() -> None:
    """Redémarre la gateway, ou la démarre si elle était arrêtée."""
    if install_context().platform == PLATFORM_LINUX:
        _systemd_reset_failed()
        _run(_as_root(["systemctl", "restart", SYSTEMD_UNIT]))
    elif _launchd_loaded():
        _run(_as_root(["launchctl", "kickstart", "-k", LAUNCHD_TARGET]))
    else:
        _run(_as_root(["launchctl", "bootstrap", "system", str(LAUNCHD_PLIST)]))


def service_state() -> str:
    """
    État brut du gestionnaire de service : `active`, `inactive`, `failed`…
    (systemd) ; `running`, `not running`, `non chargé`… (launchd) ; `inconnu`
    si la commande n'a pas pu répondre.
    """
    if install_context().platform == PLATFORM_LINUX:
        result = _query(["systemctl", "is-active", SYSTEMD_UNIT])
        state = result.stdout.strip() if result is not None else ""
        return state or "inconnu"
    printed = _launchd_print()
    if printed is None:
        return "inconnu"
    if printed.returncode != 0:
        return "non chargé"
    for line in printed.stdout.splitlines():
        key, sep, value = line.strip().partition(" = ")
        if sep and key == "state":
            return value.strip()
    return "inconnu"


def service_is_active() -> bool:
    return service_state() in ACTIVE_STATES


# ── HTTP local ────────────────────────────────────────────────────────────────

# Sans proxy : un http_proxy d'environnement ne doit pas détourner 127.0.0.1.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _normalize_probe_host(host: str | None) -> str:
    raw = (host or "").strip()
    if raw in ("", "0.0.0.0", "::", "[::]"):
        return DEFAULT_GATEWAY_HOST
    if ":" in raw and not (raw.startswith("[") and raw.endswith("]")):
        return f"[{raw}]"
    return raw


def _resolve_gateway_host(host: str | None = None) -> str:
    if host is not None:
        return _normalize_probe_host(host)
    raw = read_env_setting("GATEWAY_HOST")
    if raw is not None:
        return _normalize_probe_host(raw)
    loaded = _loaded_settings()
    if loaded is not None:
        return _normalize_probe_host(getattr(loaded, "gateway_host", None))
    return DEFAULT_GATEWAY_HOST


def _resolve_gateway_port(port: int | None = None) -> int:
    if port is not None:
        return port
    raw = read_env_setting("GATEWAY_PORT")
    if raw is not None:
        try:
            parsed = int(raw)
            if 1 <= parsed <= 65535:
                return parsed
        except ValueError:
            pass
    loaded = _loaded_settings()
    if loaded is not None:
        loaded_port = getattr(loaded, "gateway_port", None)
        if isinstance(loaded_port, int) and 1 <= loaded_port <= 65535:
            return loaded_port
    return DEFAULT_GATEWAY_PORT


def gateway_url(port: int | None = None, host: str | None = None) -> str:
    return f"http://{_resolve_gateway_host(host)}:{_resolve_gateway_port(port)}"


def _json_body(raw: bytes) -> dict:
    try:
        decoded = json.loads(raw)
    except ValueError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def http_get(
    path: str,
    timeout_s: float = PROBE_TIMEOUT_S,
    port: int | None = None,
    host: str | None = None,
) -> tuple[int, dict] | None:
    """GET anonyme sur la gateway locale (aucun secret). None si injoignable."""
    try:
        with _LOCAL_OPENER.open(gateway_url(port=port, host=host) + path, timeout=timeout_s) as response:
            return response.status, _json_body(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, _json_body(exc.read())
    except (OSError, http.client.HTTPException, ValueError):
        return None


def wait_healthy(
    timeout_s: float = 90.0,
    port: int | None = None,
    host: str | None = None,
) -> bool:
    """Interroge GET /health jusqu'à un 200 ou l'échéance."""
    deadline = time.monotonic() + timeout_s
    while True:
        probe = http_get("/health", port=port, host=host)
        if probe is not None and probe[0] == 200:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(1.0, remaining))


# ── Versions et runtime ───────────────────────────────────────────────────────

def runtime_in_use(binary: Path) -> str:
    """Release désignée par le lien `current` (…/current/llama-server), sinon le binaire résolu."""
    current = binary.parent
    try:
        target = current.resolve() if current.name == "current" and current.is_symlink() else binary.resolve()
        return str(target) if target.exists() else f"{target} (introuvable)"
    except OSError as exc:  # répertoire non traversable sans root, etc.
        return f"{binary} (illisible : {exc.strerror or exc})"


def checkout_commit(src: Path) -> str | None:
    """Commit court du checkout, ou None (pas un dépôt git, git absent…)."""
    # safe.directory : sous sudo, un checkout appartenant à l'opérateur serait
    # refusé (« dubious ownership ») ; la lecture du HEAD ne présente aucun risque.
    result = _query([
        "git", "-c", f"safe.directory={src}", "-C", str(src), "rev-parse", "--short", "HEAD",
    ])
    if result is None or result.returncode != 0:
        return None
    return result.stdout.strip() or None


def llama_server_version(binary: Path) -> str:
    """`llama-server --version` (timeout court, jamais fatal), résumé sur une ligne."""
    probe = asyncio.run(probe_llama_version(binary))
    if probe.build is not None:
        return f"b{probe.build}" + (f" ({probe.commit})" if probe.commit else "")
    first_line = probe.raw.splitlines()[0] if probe.raw else ""
    return f"illisible — {first_line}" if first_line else "illisible"


# ── Commandes déléguées ───────────────────────────────────────────────────────

def _script(path: Path, hint: str) -> str:
    if not path.is_file():
        raise OpsError(f"{path} introuvable : {hint}")
    return str(path)


def update_argv(context: InstallContext, args: Sequence[str]) -> list[str]:
    if context.src is None:
        raise OpsError(
            "EVARUNTIME_SRC est vide : la mise à jour part du checkout git d'où "
            "l'installation a été faite. Relancez install.sh depuis ce checkout."
        )
    tree = "deploy" if context.platform == PLATFORM_LINUX else "deploy-macos"
    script = _script(
        context.src / "gateway" / tree / "update.sh",
        "EVARUNTIME_SRC ne désigne plus un checkout EVARuntime.",
    )
    return ["bash", script, *args]


def uninstall_argv(context: InstallContext, args: Sequence[str]) -> list[str]:
    script = _script(
        context.home / "deploy" / "uninstall.sh",
        "installation incomplète, relancez `evaruntime update`.",
    )
    return ["bash", script, *args]


def smoke_argv(context: InstallContext, args: Sequence[str]) -> list[str]:
    script = _script(
        context.home / "deploy" / "smoke_test.sh",
        "installation incomplète, relancez `evaruntime update`.",
    )
    return ["bash", script, *args]


def doctor_macos_argv(context: InstallContext) -> list[str]:
    if context.src is None:
        raise OpsError(
            "EVARUNTIME_SRC est vide : doctor-macos.sh vit dans le checkout. "
            "Relancez install.sh depuis ce checkout."
        )
    script = _script(
        context.src / "gateway" / "deploy-macos" / "doctor-macos.sh",
        "EVARUNTIME_SRC ne désigne plus un checkout EVARuntime.",
    )
    return ["bash", script]


def launchd_log_files(plist_path: Path = LAUNCHD_PLIST) -> list[Path]:
    """Fichiers StandardOutPath/StandardErrorPath déclarés par le plist installé."""
    try:
        with plist_path.open("rb") as handle:
            declared = plistlib.load(handle)
    except FileNotFoundError:
        raise OpsError(f"{plist_path} introuvable : le service launchd n'est pas installé.") from None
    except (OSError, ValueError, ExpatError) as exc:
        raise OpsError(f"{plist_path} illisible : {exc}") from exc
    paths: list[Path] = []
    for key in ("StandardOutPath", "StandardErrorPath"):
        value = declared.get(key) if isinstance(declared, dict) else None
        if isinstance(value, str) and value.strip() and Path(value) not in paths:
            paths.append(Path(value))
    if not paths:
        raise OpsError(f"{plist_path} ne déclare ni StandardOutPath ni StandardErrorPath.")
    return paths


def logs_argv(
    context: InstallContext, *, follow: bool, lines: int, plist_path: Path = LAUNCHD_PLIST
) -> list[str]:
    if context.platform == PLATFORM_LINUX:
        argv = ["journalctl", "-u", SYSTEMD_UNIT, "--no-pager", "-n", str(lines)]
        return argv + (["-f"] if follow else [])
    # -F suit aussi un fichier recréé (rotation, premier démarrage).
    return [
        "tail", "-n", str(lines), *(["-F"] if follow else []),
        *(str(p) for p in launchd_log_files(plist_path)),
    ]
