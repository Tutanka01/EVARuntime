"""
Canal entre la console d'administration et l'unité root de mise à jour du runtime.

La gateway tourne sans privilège et ne peut pas écrire dans le runtime
(`ProtectSystem=strict`). Elle dépose donc une DEMANDE dans
`<répertoire de données>/runtime-update/request.json` ; l'unité systemd
`evaruntime-runtime-update.path` la voit et lance, en root,
`evaruntime runtime update --from-console`, qui consomme la demande et publie
son avancement dans `status.json`, lu par la console.

Frontière de privilège : le répertoire appartient au compte de service, et
root y lit et y écrit. Côté root, tout passe par un descripteur du répertoire
ouvert sans suivre de lien (`O_NOFOLLOW`) : un lien symbolique posé à la place
du répertoire, de la demande ou du statut ne détourne ni la lecture ni
l'écriture. La demande ne porte qu'une action parmi `ACTIONS`, bornée en
taille ; rien d'autre n'est lu (ni version, ni URL, ni chemin).
"""
from __future__ import annotations

import fcntl
import json
import os
import secrets
import stat
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

CHANNEL_DIR_NAME = "runtime-update"
REQUEST_FILE = "request.json"
STATUS_FILE = "status.json"
LOCK_FILE = ".channel.lock"

ACTION_UPDATE = "update"
ACTION_ROLLBACK = "rollback"
ACTIONS = (ACTION_UPDATE, ACTION_ROLLBACK)

STATE_PENDING = "pending"
STATE_RUNNING = "running"
STATE_SUCCEEDED = "succeeded"
STATE_FAILED = "failed"

# TimeoutStartSec=45min de l'unité systemd + 5 min de marge.
RUNNING_STALE_SECONDS = 50 * 60

MAX_REQUEST_BYTES = 1024
MAX_STATUS_BYTES = 64 * 1024
MAX_STEPS = 40
MAX_LINE_CHARS = 600


class ChannelError(RuntimeError):
    """Canal absent, demande illisible ou déjà en cours ; le message s'adresse à l'opérateur."""


class ChannelBusy(ChannelError):
    """Une demande attend déjà, ou une mise à jour tourne."""


def channel_dir(db_path: Path) -> Path:
    """Le canal vit à côté de la base : `/var/lib/llm-gateway/runtime-update` par défaut."""
    return Path(db_path).parent / CHANNEL_DIR_NAME


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def _open_dir(directory: Path) -> Iterator[int]:
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError as exc:
        raise ChannelError(f"{directory} absent : l'unité de mise à jour n'est pas installée") from exc
    except OSError as exc:
        raise ChannelError(f"{directory} inaccessible ou n'est pas un répertoire : {exc}") from exc
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _channel_lock(dir_fd: int) -> Iterator[None]:
    """
    Verrou exclusif partagé entre la gateway (compte de service) et l'unité root.

    Ouvert en `O_RDONLY` avec le mode `0644` : sous Linux et macOS, `flock(2)`
    fonctionne en `LOCK_EX` sur un descripteur en lecture seule, ce qui évite
    qu'un verrou créé par root ne bloque le compte de service.
    """
    try:
        try:
            fd = os.open(LOCK_FILE, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
        except FileNotFoundError:
            try:
                fd = os.open(LOCK_FILE, os.O_RDONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=dir_fd)
            except FileExistsError:
                fd = os.open(LOCK_FILE, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError as exc:
        raise ChannelError(f"{LOCK_FILE} inaccessible : {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ChannelError(f"{LOCK_FILE} n'est pas un fichier ordinaire")
        if stat.S_IMODE(info.st_mode) != 0o644:
            try:
                os.fchmod(fd, 0o644)
            except OSError:
                pass
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _unlink_quietly(dir_fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=dir_fd)
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        pass


def _read_bounded(dir_fd: int, name: str, limit: int) -> bytes | None:
    """Contenu d'un fichier ORDINAIRE du répertoire, None s'il n'existe pas."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:   # ELOOP : un lien à la place du fichier
        raise ChannelError(f"{name} illisible : {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ChannelError(f"{name} n'est pas un fichier ordinaire")
        if info.st_size > limit:
            raise ChannelError(f"{name} dépasse {limit} octets")
        return os.read(fd, limit + 1)[:limit]
    finally:
        os.close(fd)


def _write_atomic(dir_fd: int, name: str, payload: dict[str, Any]) -> None:
    """Fichier temporaire exclusif (jamais un lien) puis renommage, dans le même répertoire."""
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    temporary = f".{name}.{secrets.token_hex(8)}.tmp"
    fd = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=dir_fd,
    )
    try:
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("écriture incomplète sur le canal")
                view = view[written:]
            os.fchmod(fd, 0o644)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=dir_fd)
        except OSError:
            pass
        raise


def _parse_json(raw: bytes, what: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ChannelError(f"{what} illisible") from exc
    if not isinstance(value, dict):
        raise ChannelError(f"{what} illisible")
    return value


def is_stale_running(status: dict[str, Any] | None, *, now: datetime | None = None) -> bool:
    """
    Vrai si `status` est resté figé en `running` au-delà de `RUNNING_STALE_SECONDS`
    (ou si `started_at` est absent/illisible, pour éviter un blocage permanent).
    """
    if not status or status.get("state") != STATE_RUNNING:
        return False
    started_at = status.get("started_at")
    if not isinstance(started_at, str) or not started_at:
        return True
    try:
        parsed = datetime.fromisoformat(started_at)
    except ValueError:
        return True
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    reference = now if now is not None else datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    return (reference - parsed).total_seconds() > RUNNING_STALE_SECONDS


# ── Côté gateway (compte de service) ──────────────────────────────────────────

def read_status(directory: Path) -> dict[str, Any] | None:
    """Dernier statut publié, ou None (canal absent, rien encore publié, fichier invalide)."""
    try:
        with _open_dir(directory) as dir_fd:
            raw = _read_bounded(dir_fd, STATUS_FILE, MAX_STATUS_BYTES)
        return None if raw is None else _parse_json(raw, STATUS_FILE)
    except ChannelError:
        return None


def request_pending(directory: Path) -> bool:
    try:
        with _open_dir(directory) as dir_fd:
            os.stat(REQUEST_FILE, dir_fd=dir_fd, follow_symlinks=False)
        return True
    except (ChannelError, FileNotFoundError):
        return False


def available(directory: Path) -> bool:
    """Le canal existe et la gateway peut y déposer une demande."""
    return directory.is_dir() and not directory.is_symlink() and os.access(directory, os.W_OK | os.X_OK)


def submit(directory: Path, action: str) -> dict[str, Any]:
    """Dépose une demande ; `ChannelBusy` si une autre attend ou si une mise à jour tourne."""
    if action not in ACTIONS:
        raise ChannelError(f"action inconnue : {action!r}")
    with _open_dir(directory) as dir_fd, _channel_lock(dir_fd):
        try:
            os.stat(REQUEST_FILE, dir_fd=dir_fd, follow_symlinks=False)
            raise ChannelBusy("une demande attend déjà d'être prise en charge")
        except FileNotFoundError:
            pass
        raw = _read_bounded(dir_fd, STATUS_FILE, MAX_STATUS_BYTES)
        status = _parse_json(raw, STATUS_FILE) if raw is not None else None
        if status is not None and status.get("state") == STATE_RUNNING and not is_stale_running(status):
            raise ChannelBusy("une mise à jour du runtime est déjà en cours")
        request = {"action": action, "requested_at": now_iso()}
        _write_atomic(dir_fd, REQUEST_FILE, request)
    return request


# ── Côté root (unité de mise à jour) ──────────────────────────────────────────

def _take_request_locked(dir_fd: int) -> str:
    try:
        raw = _read_bounded(dir_fd, REQUEST_FILE, MAX_REQUEST_BYTES)
    except ChannelError:
        _unlink_quietly(dir_fd, REQUEST_FILE)
        raise
    if raw is None:
        raise ChannelError("aucune demande en attente")
    _unlink_quietly(dir_fd, REQUEST_FILE)
    action = _parse_json(raw, REQUEST_FILE).get("action")
    if action not in ACTIONS:
        raise ChannelError(f"action demandée inconnue : {action!r}")
    return action


def take_request(directory: Path) -> str:
    """
    Lit puis SUPPRIME la demande ; rend son action.

    Supprimée avant d'agir : une demande invalide ou un échec ne relance pas
    l'unité en boucle (`PathExists=`).
    """
    with _open_dir(directory) as dir_fd, _channel_lock(dir_fd):
        return _take_request_locked(dir_fd)


def take_request_and_start(directory: Path) -> tuple[str, str]:
    """
    Sous verrou du canal : lit et supprime `request.json`, valide son action,
    puis publie immédiatement `state=running` dans `status.json`.

    Ferme la fenêtre TOCTOU entre la suppression de la demande et l'annonce
    du démarrage.
    """
    with _open_dir(directory) as dir_fd, _channel_lock(dir_fd):
        action = _take_request_locked(dir_fd)
        started_at = now_iso()
        _write_atomic(dir_fd, STATUS_FILE, _status_payload(
            action=action, state=STATE_RUNNING, started_at=started_at, steps=[], message="",
        ))
    return action, started_at


def _line(text: Any) -> str:
    value = " ".join(str(text).split())
    return value if len(value) <= MAX_LINE_CHARS else value[: MAX_LINE_CHARS - 1] + "…"


def _status_payload(
    *,
    action: str,
    state: str,
    started_at: str,
    steps: list[str],
    message: str = "",
    finished_at: str | None = None,
) -> dict[str, Any]:
    return {
        "action": action,
        "state": state,
        "started_at": started_at,
        "finished_at": finished_at,
        "message": _line(message),
        "steps": [_line(step) for step in steps[-MAX_STEPS:]],
    }


def publish_status(
    directory: Path,
    *,
    action: str,
    state: str,
    started_at: str,
    steps: list[str],
    message: str = "",
    finished_at: str | None = None,
) -> None:
    """Écrit `status.json` (0644, lisible par la gateway) ; `ChannelError`/`OSError` si impossible."""
    payload = _status_payload(
        action=action, state=state, started_at=started_at,
        steps=steps, message=message, finished_at=finished_at,
    )
    with _open_dir(directory) as dir_fd, _channel_lock(dir_fd):
        _write_atomic(dir_fd, STATUS_FILE, payload)
