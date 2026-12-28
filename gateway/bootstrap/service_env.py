"""Publication atomique de réglages dans l'EnvironmentFile systemd.

Le runtime n'est réellement raccordé que lorsque la gateway et l'applicateur
désignent le même lien ``current``. Ce module retouche uniquement les clés
qu'il gère — les deux du runtime, et ``DOWNLOAD_PROXY`` tant qu'il est vide ;
les secrets et les choix d'exploitation voisins restent byte-for-byte inchangés.
"""
from __future__ import annotations

import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path


class ServiceEnvError(ValueError):
    """L'EnvironmentFile ne peut pas être modifié sans risque."""


@dataclass(frozen=True)
class RuntimeEnvironmentUpdate:
    path: Path
    binary: Path
    min_build: int
    changed: bool


DOWNLOAD_PROXY_KEY = "DOWNLOAD_PROXY"
_ASSIGNMENT_RE = re.compile(
    r"^[ \t]*(?:export[ \t]+)?(?P<key>[A-Z][A-Z0-9_]*)[ \t]*="
)


def _read_regular(path: Path) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ServiceEnvError(f"EnvironmentFile illisible ({path}) : {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ServiceEnvError("l'EnvironmentFile doit être un fichier régulier")
        if info.st_uid not in {0, os.geteuid()}:
            raise ServiceEnvError(
                "l'EnvironmentFile n'appartient ni à root ni à l'utilisateur courant"
            )
        if info.st_mode & 0o027:
            raise ServiceEnvError(
                f"permissions trop ouvertes sur l'EnvironmentFile ({info.st_mode & 0o777:04o})"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks), info
    finally:
        os.close(descriptor)


def _decode(original_bytes: bytes) -> str:
    try:
        return original_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ServiceEnvError("l'EnvironmentFile n'est pas un document UTF-8") from exc


def _replace_if_changed(
    target: Path, original_bytes: bytes, original_info: os.stat_result, rendered: str,
) -> bool:
    """Remplace atomiquement le fichier (mode et propriétaire conservés) ; False si rien ne change."""
    if rendered.encode("utf-8") == original_bytes:
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.bootstrap-", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, stat.S_IMODE(original_info.st_mode))
        os.fchown(descriptor, original_info.st_uid, original_info.st_gid)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            descriptor = -1
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())

        current_bytes, current_info = _read_regular(target)
        identity_before = (
            original_info.st_dev,
            original_info.st_ino,
            original_info.st_uid,
            original_info.st_gid,
            stat.S_IMODE(original_info.st_mode),
        )
        identity_now = (
            current_info.st_dev,
            current_info.st_ino,
            current_info.st_uid,
            current_info.st_gid,
            stat.S_IMODE(current_info.st_mode),
        )
        if current_bytes != original_bytes or identity_now != identity_before:
            raise ServiceEnvError(
                "l'EnvironmentFile a muté concurremment ; aucune valeur n'a été écrasée"
            )

        os.replace(temporary, target)
        directory = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
    return True


def _render(original: str, values: dict[str, str], header: str) -> str:
    seen: dict[str, int] = {key: 0 for key in values}
    rendered: list[str] = []
    for line in original.splitlines(keepends=True):
        match = _ASSIGNMENT_RE.match(line)
        key = match.group("key") if match else None
        if key not in values:
            rendered.append(line)
            continue
        seen[key] += 1
        if seen[key] > 1:
            raise ServiceEnvError(f"clé {key} dupliquée dans l'EnvironmentFile")
        ending = "\n" if line.endswith("\n") else ""
        rendered.append(f"{key}={values[key]}{ending}")

    missing = [key for key, count in seen.items() if count == 0]
    if missing:
        if rendered and not rendered[-1].endswith("\n"):
            rendered[-1] += "\n"
        rendered.append(f"\n# {header}\n")
        rendered.extend(f"{key}={values[key]}\n" for key in missing)
    return "".join(rendered)


def harden_runtime_environment(
    path: Path,
    *,
    binary: Path,
    min_build: int,
) -> RuntimeEnvironmentUpdate:
    """Raccorde atomiquement le runtime publié et son plancher de sécurité."""
    target = Path(path)
    published = Path(binary)
    if not published.is_absolute():
        raise ServiceEnvError("LLAMA_SERVER_BIN doit être un chemin absolu")
    # Espace intérieur admis : la racine macOS est « ~/Library/Application Support/… ».
    # Tout autre blanc, un caractère de contrôle, un blanc de bord (rogné par le
    # parseur) ou « # » (commentaire en ligne d'un .env) reste refusé.
    text = str(published)
    if (
        text != text.strip()
        or "#" in text
        or any((character.isspace() and character != " ") or ord(character) < 32 for character in text)
    ):
        raise ServiceEnvError("LLAMA_SERVER_BIN contient un caractère non sûr")
    if not isinstance(min_build, int) or isinstance(min_build, bool) or min_build <= 0:
        raise ServiceEnvError(
            "LLAMA_SERVER_MIN_BUILD doit être strictement positif pour une application réelle"
        )

    original_bytes, original_info = _read_regular(target)
    original = _decode(original_bytes)
    rendered = _render(
        original,
        {
            "LLAMA_SERVER_BIN": str(published),
            "LLAMA_SERVER_MIN_BUILD": str(min_build),
        },
        "Runtime attesté par evaruntime setup",
    )
    changed = _replace_if_changed(target, original_bytes, original_info, rendered)
    return RuntimeEnvironmentUpdate(target, published, min_build, changed=changed)


def _assigned_value(line: str, match: re.Match[str]) -> str:
    """Valeur d'une affectation, sans guillemets ; un commentaire seul vaut une valeur vide."""
    value = line[match.end():].strip()
    if value.startswith("#"):
        return ""
    return value.strip("'\"").strip()


def record_download_proxy(path: Path, proxy: str) -> bool:
    """
    Pose `DOWNLOAD_PROXY` pour le service, s'il n'en a pas déjà un ; True si le fichier change.

    Le proxy qu'une commande de l'opérateur a suivi (`https_proxy` de son shell)
    n'existe pas pour le service : systemd ne lui transmet ni /etc/environment
    ni le profil du shell, et la console d'administration téléchargerait en
    direct. Une valeur déjà posée n'est jamais remplacée — c'est le choix de
    l'opérateur ; une clé vide l'est.
    """
    target = Path(path)
    text = str(proxy)
    if (
        not text
        or text != text.strip()
        or any(character.isspace() or ord(character) < 32 for character in text)
        or any(character in text for character in "#'\"\\")
    ):
        raise ServiceEnvError(f"{DOWNLOAD_PROXY_KEY} contient un caractère non sûr")

    original_bytes, original_info = _read_regular(target)
    original = _decode(original_bytes)
    for line in original.splitlines():
        match = _ASSIGNMENT_RE.match(line)
        if match and match.group("key") == DOWNLOAD_PROXY_KEY and _assigned_value(line, match):
            return False
    rendered = _render(
        original, {DOWNLOAD_PROXY_KEY: text}, "Proxy sortant des téléchargements, relevé par evaruntime",
    )
    return _replace_if_changed(target, original_bytes, original_info, rendered)


__all__ = [
    "DOWNLOAD_PROXY_KEY",
    "RuntimeEnvironmentUpdate",
    "ServiceEnvError",
    "harden_runtime_environment",
    "record_download_proxy",
]
