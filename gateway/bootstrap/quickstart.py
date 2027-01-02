"""
Parcours « premier token » d'`evaruntime setup` : runtime, modèle, utilisateur.

Ce module assemble les briques éprouvées du paquet : extraction défensive et
transport de `runtime_installer`,
téléchargement vérifié de `downloader`, entrée de registre de `registry_writer`,
réécriture atomique de l'EnvironmentFile de `service_env`. Pas de plan, pas de
calibration : la seule preuve exigée est la recette du premier token
(`deploy/smoke_test.sh`), qui exerce le vrai chemin public.

Invariants tenus ici
--------------------
- une archive n'est extraite qu'après contrôle de sa taille ET de son SHA-256
  contre `runtime_pins` ; un écart la détruit, rien n'est extrait ;
- `current` bascule par un unique renommage atomique, l'ancienne release reste ;
- un modèle n'est laissé activé qu'après un premier token prouvé : l'activation
  de la recette est provisoire et en mémoire (`bootstrap-sync`), le disque reste
  `enabled: false` jusqu'au PATCH final — un crash laisse donc le modèle désactivé ;
- ADMIN_SECRET ne circule que dans un en-tête HTTP vers loopback ; la clé brute
  d'un utilisateur est rendue à l'appelant, jamais journalisée ni écrite.

Les interactions (questions, affichage) appartiennent à `quickstart_cli` ; ce
module ne lit pas le terminal. Réseau, sous-processus et horloge sont injectables.
"""
from __future__ import annotations

import asyncio
import getpass
import hashlib
import ipaddress
import json
import logging
import math
import os
import pwd
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

import httpx

from llama_version import parse_llama_build

from . import catalog as catalog_mod
from . import downloader, execution, gguf_meta, hub, inventory, public_https, registry_writer
from . import runtime_installer, schema
from . import service_env
from .runtime_pins import (
    BACKEND_CPU,
    BACKEND_CUDA_12,
    BACKEND_CUDA_13,
    BACKEND_METAL,
    BACKEND_VULKAN,
    BUILD_HINT,
    PINNED,
    RELEASE_BUILD,
    RELEASE_COMMIT,
    RELEASE_REPOSITORY,
    RELEASE_TAG,
    Release,
    RuntimePin,
    Selection,
    parse_driver_major,
    parse_version_pair,
    select_runtime,
)

PLATFORM_LINUX = "linux-systemd"
PLATFORM_MACOS = "macos-launchd"

# Contrat §4 : racines fixes sous Linux ; sous macOS, voisines de l'installation
# (~/Library/Application Support/evaruntime/{gateway,llama.cpp,models}).
LINUX_RUNTIME_ROOT = Path("/opt/llama.cpp")
LINUX_MODELS_DIR = Path("/models")

BINARY_NAME = "llama-server"
CURRENT_LINK = "current"
PREVIOUS_LINK = "previous"
RELEASES_DIR = "releases"

_GIB = 1024 ** 3
_MIB = 1024 ** 2

# Backends de la compilation locale (`runtime build`).
BUILD_CUDA = "cuda"
BUILD_METAL = "metal"
BUILD_CPU = "cpu"

# Plafond par défaut des jobs parallèles de compilation : évite l'OOM de `nvcc`
# sur les serveurs 64+ cœurs tout en laissant un `jobs` explicite libre.
DEFAULT_MAX_BUILD_JOBS = 8

log = logging.getLogger(__name__)

PROBE_TIMEOUT_S = 60.0

# Préfixe des périphériques ggml de chaque backend GPU, lu dans les sources de
# llama.cpp au tag épinglé : GGML_CUDA_NAME "CUDA" (ggml/include/ggml-cuda.h) et
# GGML_VK_NAME "Vulkan" (ggml/include/ggml-vulkan.h) suivis de l'index, "MTL%d"
# (ggml/src/ggml-metal/ggml-metal-device.m). Le CPU n'a rien à prouver.
DEVICE_KINDS = {
    BACKEND_CUDA_13: "CUDA",
    BACKEND_CUDA_12: "CUDA",
    BUILD_CUDA: "CUDA",
    BACKEND_VULKAN: "Vulkan",
    BACKEND_METAL: "MTL",
}
# Ligne de common_print_available_devices (common/arg.cpp) : « NOM: DESCRIPTION (T MiB, L MiB free) ».
_DEVICE_LINE = re.compile(r"^\s+(\S+): .*\(\d+ MiB, \d+ MiB free\)\s*$")
# Une archive CUDA décompressée pèse 2 à 3 fois sa taille : la borne reste finie
# (bombe de décompression) sans mordre sur les bibliothèques cuBLAS réelles.
MAX_EXTRACTED_BYTES = 8 * _GIB
MAX_ARCHIVE_ENTRIES = 4096

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{2,64}$")
_LOCAL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")
SETUP_KEY_NAME = "evaruntime-setup"


class QuickstartError(RuntimeError):
    """Une étape ne peut pas aboutir ; le message dit quoi faire."""


# ── Emplacements ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Layout:
    platform: str
    home: Path
    env_file: Path
    service_user: str
    runtime_root: Path
    models_dir: Path

    @property
    def binary(self) -> Path:
        """Chemin publié dans LLAMA_SERVER_BIN : il traverse toujours `current`."""
        return self.runtime_root / CURRENT_LINK / BINARY_NAME

    @property
    def smoke_script(self) -> Path:
        return self.home / "deploy" / "smoke_test.sh"


def _inside(path: Path, root: Path) -> bool:
    a, b = Path(os.path.normpath(path)), Path(os.path.normpath(root))
    return a == b or a.is_relative_to(b)


def choose_models_dir(default: Path, allowed_model_dirs: Sequence[str | Path]) -> Path:
    """Le répertoire par défaut s'il est autorisé, sinon le premier de ALLOWED_MODEL_DIRS."""
    roots = [Path(str(item).strip()) for item in allowed_model_dirs if str(item).strip()]
    if not roots or any(_inside(default, root) for root in roots):
        return default
    return roots[0]


def layout_for(context: Any, allowed_model_dirs: Sequence[str | Path]) -> Layout:
    """`context` est un `ops.InstallContext` (home, env_file, platform, service_user)."""
    home = Path(context.home)
    if context.platform == PLATFORM_LINUX:
        runtime_root, default_models = LINUX_RUNTIME_ROOT, LINUX_MODELS_DIR
    elif context.platform == PLATFORM_MACOS:
        runtime_root, default_models = home.parent / "llama.cpp", home.parent / "models"
    else:
        raise QuickstartError(f"plateforme d'installation inconnue : {context.platform!r}")
    return Layout(
        platform=context.platform,
        home=home,
        env_file=Path(context.env_file),
        service_user=str(context.service_user or ""),
        runtime_root=runtime_root,
        models_dir=choose_models_dir(default_models, allowed_model_dirs),
    )


# ── Hôte ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HostFacts:
    """Ce que la sélection du runtime et la recommandation de modèle lisent de l'hôte."""
    system: str
    machine: str
    glibc: tuple[int, int] | None
    driver_major: int | None
    compute_capabilities: tuple[tuple[int, int], ...]
    gpu_probe_failed: bool
    gpu_names: tuple[str, ...]
    vram_total_bytes: int
    ram_total_bytes: int
    # GB10 / DGX Spark, Jetson : pas de VRAM propre, `vram_total_bytes` est la RAM de l'hôte.
    unified_memory: bool = False

    def summary(self) -> str:
        ram = f"{self.ram_total_bytes / _GIB:.0f} Go de RAM"
        if self.system == "darwin":
            return f"macOS {self.machine} · {self.ram_total_bytes / _GIB:.0f} Go de mémoire unifiée"
        if self.gpu_names:
            caps = ", ".join(f"{a}.{b}" for a, b in sorted(set(self.compute_capabilities))) or "?"
            if self.unified_memory:
                return (
                    f"{self.gpu_names[0]} · {self.vram_total_bytes / _GIB:.0f} Go de mémoire "
                    f"unifiée · pilote {self.driver_major} · CC {caps}"
                )
            return (
                f"{len(self.gpu_names)}× {self.gpu_names[0]} · {self.vram_total_bytes / _GIB:.0f} Go "
                f"de VRAM · pilote {self.driver_major} · CC {caps} · {ram}"
            )
        if self.gpu_probe_failed:
            return f"Linux {self.machine} · nvidia-smi en échec · {ram}"
        return f"Linux {self.machine} · aucun GPU NVIDIA · {ram}"


def _existing_ancestor(path: Path) -> Path:
    candidate = Path(path)
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def host_glibc() -> tuple[int, int] | None:
    try:
        return parse_version_pair(os.confstr("CS_GNU_LIBC_VERSION"))
    except (AttributeError, ValueError, OSError):
        return None


def facts_from_profile(
    profile: inventory.HardwareProfile, *, system: str, glibc: tuple[int, int] | None
) -> HostFacts:
    nvidia = [g for g in profile.visible_gpus if g.vendor == inventory.VENDOR_NVIDIA]
    drivers = [d for d in (parse_driver_major(g.driver_version) for g in nvidia) if d is not None]
    caps = tuple(c for c in (parse_version_pair(g.compute_capability) for g in nvidia) if c is not None)
    return HostFacts(
        system=system.lower(),
        machine=profile.arch,
        glibc=glibc,
        driver_major=min(drivers) if drivers else None,
        compute_capabilities=caps,
        gpu_probe_failed=any(f.code == "gpu_probe_failed" for f in profile.findings),
        gpu_names=tuple(g.model for g in nvidia),
        vram_total_bytes=sum(g.vram_total_bytes for g in nvidia),
        ram_total_bytes=profile.ram_total_bytes,
        unified_memory=bool(nvidia) and any(f.code == "gpu_unified_memory" for f in profile.findings),
    )


def detect_host(models_dir: Path, *, cuda_visible_devices: str | None = None) -> HostFacts:
    """Inventaire réel (`inventory.collect_hardware`, nvidia-smi compris)."""
    env: Mapping[str, str] | None = None
    if cuda_visible_devices is not None and cuda_visible_devices.strip():
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": cuda_visible_devices.strip()}
    options = inventory.InventoryOptions(models_dir=_existing_ancestor(models_dir), env=env)
    profile = inventory.collect_hardware(options=options)
    return facts_from_profile(profile, system=os.uname().sysname, glibc=host_glibc())


def select_for_host(
    host: HostFacts, requested: str, *, allow_no_gpu: bool, pins: Sequence[RuntimePin] | None = None,
) -> Selection:
    extra = {} if pins is None else {"pins": pins}
    return select_runtime(
        system=host.system,
        machine=host.machine,
        driver_major=host.driver_major,
        compute_capabilities=host.compute_capabilities,
        glibc=host.glibc,
        allow_no_gpu=allow_no_gpu,
        gpu_probe_failed=host.gpu_probe_failed,
        requested=requested,
        **extra,
    )


# ── Proxy sortant des téléchargements ─────────────────────────────────────────

PROXY_ENV_VARS = ("https_proxy", "HTTPS_PROXY")      # même ordre que curl
DOWNLOAD_PROXY_SOURCE = "DOWNLOAD_PROXY"              # origine annoncée d'un proxy déjà posé pour le service


def outbound_proxy(
    configured: str, environ: Mapping[str, str],
) -> tuple[public_https.Proxy, str] | None:
    """
    Le proxy des téléchargements et d'où il vient, ou None (connexion directe).

    `DOWNLOAD_PROXY` du fichier d'environnement d'abord : il survit à `sudo`,
    qui efface `https_proxy`. Sinon le `https_proxy` de l'opérateur, celui que
    git et pip ont déjà suivi pendant l'installation. Une valeur inutilisable
    arrête la commande : l'ignorer mènerait à un délai dépassé inexpliqué.
    """
    candidates = [(DOWNLOAD_PROXY_SOURCE, configured)]
    candidates += [(name, environ.get(name, "")) for name in PROXY_ENV_VARS]
    for name, value in candidates:
        if not (value or "").strip():
            continue
        source = name if name == DOWNLOAD_PROXY_SOURCE else f"{name} de l'environnement"
        try:
            return public_https.parse_proxy(value), source
        except public_https.PublicHttpsError as exc:
            remedy = (
                "corrigez-la dans le fichier d'environnement du service" if name == DOWNLOAD_PROXY_SOURCE
                else "renseignez DOWNLOAD_PROXY=http://hôte:port dans le fichier d'environnement "
                     f"du service, ou retirez {name} pour une connexion directe"
            )
            raise QuickstartError(f"{source} : {exc} — {remedy}") from exc
    return None


def persist_download_proxy(env_file: Path, proxy: public_https.Proxy) -> bool:
    """
    `DOWNLOAD_PROXY` ← le proxy suivi par la commande, s'il n'y en a pas déjà un.

    Le service ne voit pas le `https_proxy` de l'opérateur (systemd ne lit ni
    /etc/environment ni le profil du shell) : sans cette clé, la console
    d'administration (`/admin/hub/*`) téléchargerait en direct. True si le
    fichier a changé — le service doit alors redémarrer pour la lire.
    """
    try:
        return service_env.record_download_proxy(env_file, str(proxy))
    except service_env.ServiceEnvError as exc:
        raise QuickstartError(f"{env_file} non modifié : {exc}") from exc


def runtime_transport(proxy: public_https.Proxy | None) -> Any | None:
    """Transport des archives du runtime ; None = celui par défaut (direct, épinglé)."""
    return None if proxy is None else runtime_installer.UrllibTransport(proxy=proxy)


def model_transport(proxy: public_https.Proxy | None, *, timeout: float | None = None) -> Any | None:
    """Transport des modèles et de l'API du Hub ; None = celui par défaut (direct, épinglé)."""
    if proxy is None:
        return None
    options = {} if timeout is None else {"timeout": timeout}
    return downloader.UrllibTransport(proxy=proxy, **options)


# ── Runtime : vérification, publication ───────────────────────────────────────

Probe = Callable[[Path, str], "tuple[int, str]"]   # (binaire, option) → (code de sortie, sortie)


def run_probe(binary: Path, option: str, *, user: str = "", timeout: float = PROBE_TIMEOUT_S) -> tuple[int, str]:
    """
    `llama-server --version` ou `--list-devices`, sous l'identité du service quand on est root.

    Lancer la sonde en `llmservice` prouve au passage que le service peut
    traverser la release et exécuter le binaire — une release posée en 0700 par
    root échouerait ici plutôt qu'au premier chargement de modèle — et, avec
    `--list-devices`, qu'il ouvre bien le GPU.
    """
    identity: dict[str, Any] = {}
    if user and os.geteuid() == 0:
        try:
            entry = pwd.getpwnam(user)
        except KeyError as exc:
            raise QuickstartError(f"utilisateur de service introuvable : {user}") from exc
        identity = {
            "user": entry.pw_uid,
            "group": entry.pw_gid,
            "extra_groups": os.getgrouplist(user, entry.pw_gid),
        }
    try:
        proc = subprocess.run(
            [str(binary), option],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, cwd="/", check=False, **identity,
        )
    except subprocess.TimeoutExpired as exc:
        raise QuickstartError(f"{binary} {option} n'a pas répondu en {timeout:.0f} s") from exc
    except OSError as exc:
        raise QuickstartError(f"{binary} ne peut pas être exécuté : {exc}") from exc
    return proc.returncode, proc.stdout.decode("utf-8", errors="replace")


def _tail(text: str, lines: int = 6) -> str:
    kept = [line for line in text.strip().splitlines() if line.strip()][-lines:]
    return " | ".join(kept)[:600] or "<aucune sortie>"


def find_devices(output: str, kind: str) -> list[str]:
    """Lignes `<kind><n>: …` de `llama-server --list-devices` (« MTL0: Apple M5 Pro (…) »)."""
    return [
        line.strip() for line in output.splitlines()
        if (match := _DEVICE_LINE.match(line)) and re.fullmatch(rf"{re.escape(kind)}\d+", match.group(1))
    ]


def check_devices(binary: Path, probe: Probe, backend: str) -> str:
    """
    Le backend GPU se charge-t-il vraiment ? Rend la ligne du premier périphérique vu.

    `--version` ne le prouve pas : les releases chargent leurs backends ggml
    dynamiquement, et une libcudart/libcublas absente ou incompatible, une
    archive compagnon mal aplatie ou un pilote défaillant font retomber
    llama.cpp EN SILENCE sur le CPU — la recette passerait alors sur CPU pendant
    que l'admission compte de la VRAM. `--list-devices` charge les backends
    comme le serveur et liste ce qu'ils voient.
    """
    if backend == BACKEND_CPU:
        return ""
    kind = DEVICE_KINDS[backend]
    try:
        code, output = probe(binary, "--list-devices")
    except QuickstartError as exc:   # délai dépassé, binaire inexécutable
        code, output = None, str(exc)
    found = find_devices(output, kind) if code == 0 else []
    if found:
        return found[0]
    status = "" if code in (0, None) else f"code {code} · "
    raise QuickstartError(
        f"{BINARY_NAME} --list-devices ne voit aucun périphérique {kind} ({status}{_tail(output)}) : "
        f"le backend {backend} ne se charge pas et llama.cpp retomberait sur le CPU. Vérifiez le "
        "pilote GPU et les bibliothèques du backend (libcudart/libcublas à côté du binaire, chargeur "
        f"Vulkan), ou {BUILD_HINT}"
    )


def verify_release(release: Path, probe: Probe, backend: str, expected: Release = PINNED) -> str:
    """
    Le binaire de la release répond-il exactement le build attendu (l'épinglé par
    défaut, celui d'une release plus récente pour `runtime update`), et voit-il
    le GPU de son backend ? Rend sa ligne de version, suivie du périphérique trouvé.
    """
    binary = release / BINARY_NAME
    if binary.is_symlink() or not binary.is_file():
        raise QuickstartError(f"{binary} absent ou n'est pas un fichier ordinaire")
    _code, output = probe(binary, "--version")
    build, commit = parse_llama_build(output)
    if build is None:
        raise QuickstartError(
            f"version de {BINARY_NAME} illisible ({_tail(output)}) : le binaire ne démarre "
            f"pas sur cet hôte — {BUILD_HINT}"
        )
    if build <= 1:
        raise QuickstartError(
            f"{BINARY_NAME} se déclare build {build} : signature d'un clone git superficiel "
            "sans numéro de build injecté, pas d'un binaire ancien"
        )
    if build != expected.build:
        raise QuickstartError(
            f"{BINARY_NAME} annonce le build {build} alors que {expected.build} est attendu"
        )
    if commit and expected.commit and not expected.commit.startswith(commit.lower()):
        raise QuickstartError(
            f"{BINARY_NAME} annonce le commit {commit}, {expected.commit[:12]} est attendu"
        )
    version = next(
        (line.strip() for line in output.splitlines() if "build" in line and "version" in line.lower()),
        f"build {build}",
    )
    device = check_devices(binary, probe, backend)
    return f"{version} · {device}" if device else version


def check_floor(current_floor: int) -> None:
    """Refuse d'installer un build que le plancher LLAMA_SERVER_MIN_BUILD rejetterait au démarrage."""
    if current_floor > RELEASE_BUILD:
        raise QuickstartError(
            f"LLAMA_SERVER_MIN_BUILD={current_floor} dépasse le build épinglé {RELEASE_BUILD} : "
            "la gateway refuserait de démarrer. Abaissez ce plancher en connaissance de cause."
        )


def publish_runtime_env(env_file: Path, binary: Path, *, min_build: int | None = None) -> bool:
    """
    LLAMA_SERVER_BIN → `current/llama-server` et LLAMA_SERVER_MIN_BUILD → `max(min_build, RELEASE_BUILD)`.

    `service_env` ne réécrit que ces deux clés, atomiquement, en conservant mode,
    propriétaire et tout le reste du fichier ; rien n'est écrit si rien ne change.
    Le plancher est sûr : la release publiée ET `runtime build` (qui injecte le
    numéro de build) répondent tous deux au moins le build épinglé.
    """
    floor = RELEASE_BUILD if min_build is None else max(int(min_build), RELEASE_BUILD)
    try:
        update = service_env.harden_runtime_environment(env_file, binary=binary, min_build=floor)
    except service_env.ServiceEnvError as exc:
        raise QuickstartError(f"{env_file} non modifié : {exc}") from exc
    return update.changed


def _make_dir(path: Path) -> None:
    if not path.is_dir():
        path.mkdir(parents=True)
        os.chmod(path, 0o755)


def _prepare_runtime_root(root: Path) -> Path:
    _make_dir(root)
    releases = root / RELEASES_DIR
    _make_dir(releases)
    current = root / CURRENT_LINK
    if current.exists() and not current.is_symlink():
        raise QuickstartError(
            f"{current} existe et n'est pas un lien symbolique : il n'est pas remplacé. "
            "Déplacez-le, puis relancez."
        )
    return releases


def _points_to(link: Path, target: Path) -> bool:
    return link.is_symlink() and (link.parent / os.readlink(link)).resolve() == target.resolve()


def set_link(root: Path, name: str, target: Path) -> bool:
    """Pointe `root/name` vers `target` par lien temporaire + renommage atomique. False si déjà fait."""
    link = root / name
    if _points_to(link, target):
        return False
    temporary = root / f".{name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    os.symlink(os.path.relpath(target, root), temporary)
    os.replace(temporary, link)
    return True


def switch_current(root: Path, target: Path) -> bool:
    """Bascule `current` vers `target` par lien temporaire + renommage atomique. False si déjà fait."""
    return set_link(root, CURRENT_LINK, target)


def switch_keeping_previous(root: Path, target: Path) -> bool:
    """
    Bascule `current` vers `target` et garde l'ancienne cible dans `previous`.

    `runtime rollback` repart de `previous` : deux retours successifs alternent
    entre les deux releases. `previous` n'est posé que vers une release reconnue.
    """
    current = root / CURRENT_LINK
    if _points_to(current, target):
        return False
    found = release_link(root)
    if found is not None and found[0] != target.resolve():
        set_link(root, PREVIOUS_LINK, found[0])
    return switch_current(root, target)


def prune_releases(root: Path) -> list[str]:
    """
    Supprime les releases OFFICIELLES ni `current` ni `previous` ; rend leurs noms.

    Une release CUDA pèse près d'1 Gio : sans ménage, chaque mise à jour en
    ajoute une. Les compilations locales (`-local`) et tout répertoire au nom
    inconnu ne sont jamais touchés.
    """
    keep = {found[0] for link in (CURRENT_LINK, PREVIOUS_LINK) if (found := release_link(root, link))}
    releases = root / RELEASES_DIR
    removed: list[str] = []
    for entry in sorted(releases.iterdir()) if releases.is_dir() else ():
        name = parse_release_name(entry.name)
        if name is None or name.local or entry.is_symlink() or not entry.is_dir():
            continue
        if entry.resolve() in keep:
            continue
        shutil.rmtree(entry)
        removed.append(entry.name)
    return removed


def _normalize_modes(release: Path) -> None:
    """Répertoires 0755, binaire 0755 ; les fichiers restent 0644 (posés par l'extraction)."""
    os.chmod(release, 0o755)
    for directory, subdirs, _files in os.walk(release):
        for name in subdirs:
            path = Path(directory) / name
            if not path.is_symlink():
                os.chmod(path, 0o755)
    binary = release / BINARY_NAME
    if binary.is_file() and not binary.is_symlink():
        os.chmod(binary, 0o755)
    if os.uname().sysname == "Darwin" and shutil.which("xattr"):
        # Gatekeeper refuse un binaire marqué « téléchargé » ; Python n'en pose
        # pas, mais une archive recopiée à la main pourrait en porter.
        subprocess.run(
            ["xattr", "-dr", "com.apple.quarantine", str(release)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )


def _reusable(release: Path, probe: Probe, backend: str, expected: Release = PINNED) -> str | None:
    if release.is_symlink() or not release.is_dir():
        return None
    try:
        return verify_release(release, probe, backend, expected)
    except QuickstartError:
        return None


def _promote(incoming: Path, target: Path, probe: Probe, backend: str, expected: Release = PINNED) -> str:
    """Renomme la release préparée à sa place définitive, puis la vérifie depuis là."""
    previous: Path | None = None
    if target.exists() or target.is_symlink():
        previous = Path(tempfile.mkdtemp(prefix=f".replaced-{target.name}-", dir=target.parent))
        previous.rmdir()
        os.replace(target, previous)
    os.replace(incoming, target)
    try:
        version = verify_release(target, probe, backend, expected)
    except QuickstartError:
        shutil.rmtree(target, ignore_errors=True)
        if previous is not None:
            os.replace(previous, target)
        raise
    if previous is not None:
        shutil.rmtree(previous, ignore_errors=True)
    return version


def _require_space(root: Path, needed: int, what: str) -> None:
    free = shutil.disk_usage(root).free
    if free < needed:
        raise QuickstartError(
            f"espace disque insuffisant sous {root} pour {what} : {needed / _GIB:.1f} Gio "
            f"requis, {free / _GIB:.1f} Gio libres"
        )


@dataclass(frozen=True)
class RuntimeOutcome:
    release: Path
    version: str
    installed: bool   # False : release déjà présente et vérifiée, rien téléchargé ni construit
    switched: bool    # `current` a changé de cible


def _fetch_verified(asset: Any, staging: Path, transport: Any) -> Path:
    destination = staging / asset.name
    try:
        written = asyncio.run(transport.fetch(asset.url, destination, max_bytes=asset.size))
    except runtime_installer.InstallError as exc:
        raise QuickstartError(f"téléchargement de {asset.name} impossible : {exc}") from exc
    except OSError as exc:      # réseau : délai dépassé, connexion ou tunnel refusé
        hint = public_https.connection_hint(getattr(transport, "proxy", None))
        raise QuickstartError(f"téléchargement de {asset.name} impossible : {exc}{hint}") from exc
    if written != asset.size:
        destination.unlink(missing_ok=True)
        raise QuickstartError(
            f"{asset.name} : {written} octets reçus, {asset.size} attendus — archive détruite, "
            "rien n'a été extrait"
        )
    digest = runtime_installer.sha256_file(destination)
    if digest != asset.sha256:
        destination.unlink(missing_ok=True)
        raise QuickstartError(
            f"{asset.name} : SHA-256 {digest} différent de l'empreinte épinglée {asset.sha256} — "
            "archive détruite, rien n'a été extrait"
        )
    return destination


def _is_license_file(path: Path) -> bool:
    return (
        not path.is_symlink()
        and path.is_file()
        and (path.name == "LICENSE" or path.name.startswith("LICENSE."))
    )


def _extract_flat(archive: Path, release: Path, scratch: Path, archive_bytes: int) -> None:
    """Extraction défensive, puis remontée du répertoire de tête dans la release."""
    limits = runtime_installer.ArchiveLimits(
        max_archive_bytes=archive_bytes,
        max_extracted_bytes=MAX_EXTRACTED_BYTES,
        max_entries=MAX_ARCHIVE_ENTRIES,
    )
    try:
        runtime_installer.extract_archive(archive, scratch, limits=limits)
    except runtime_installer.InstallError as exc:
        raise QuickstartError(f"archive {archive.name} refusée : {exc}") from exc
    entries = list(scratch.iterdir())
    root = entries[0] if len(entries) == 1 and entries[0].is_dir() and not entries[0].is_symlink() else scratch
    for child in list(root.iterdir()):
        destination = release / child.name
        if destination.exists() or destination.is_symlink():
            if (
                _is_license_file(child)
                and _is_license_file(destination)
                and child.read_bytes() == destination.read_bytes()
            ):
                child.unlink()
                continue
            raise QuickstartError(f"« {child.name} » figure dans deux archives : aplatissement refusé")
        os.replace(child, destination)
    shutil.rmtree(scratch)


STAGING_PREFIX = ".download-"       # répertoire de téléchargement d'une installation en cours


def staging_names(runtime_root: Path) -> frozenset[str]:
    """Répertoires de téléchargement déjà là (exécution tuée) : à ne pas compter dans l'avancement."""
    try:
        return frozenset(p.name for p in runtime_root.iterdir() if p.name.startswith(STAGING_PREFIX))
    except OSError:
        return frozenset()


def staged_bytes(runtime_root: Path, ignore: frozenset[str] = frozenset()) -> int:
    """Octets d'archives reçus par l'installation en cours : l'avancement affiché."""
    total = 0
    for name in staging_names(runtime_root) - ignore:
        try:
            total += sum(p.stat().st_size for p in (runtime_root / name).iterdir() if p.is_file())
        except OSError:              # répertoire retiré entre-temps : l'installation se termine
            continue
    return total


def install_prebuilt(
    pin: RuntimePin,
    runtime_root: Path,
    *,
    probe: Probe,
    transport: Any | None = None,
    switch: bool = True,
) -> RuntimeOutcome:
    """
    Pose `releases/<tag>-<backend>` depuis les archives épinglées, puis bascule `current`.

    Idempotent : une release déjà présente et qui répond le bon build n'est ni
    retéléchargée ni réécrite ; seule la bascule est (re)faite si besoin.
    `switch=False` (`runtime update`) : la release est posée et vérifiée, la
    bascule reste à l'appelant, qui contrôle d'abord les flags.
    """
    releases = _prepare_runtime_root(runtime_root)
    target = releases / pin.release_name
    version = _reusable(target, probe, pin.backend, pin.release)
    if version is not None:
        switched = switch_current(runtime_root, target) if switch else False
        return RuntimeOutcome(target, version, installed=False, switched=switched)

    _require_space(runtime_root, 4 * pin.download_bytes + 512 * _MIB, f"le runtime {pin.backend}")
    transport = transport if transport is not None else runtime_installer.UrllibTransport()
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=runtime_root))
    incoming: Path | None = None
    try:
        archives = [_fetch_verified(asset, staging, transport) for asset in pin.assets]
        incoming = Path(tempfile.mkdtemp(prefix=".incoming-", dir=releases))
        for index, (asset, archive) in enumerate(zip(pin.assets, archives)):
            _extract_flat(archive, incoming, staging / f"extract-{index}", asset.size)
            archive.unlink()
        _normalize_modes(incoming)
        version = _promote(incoming, target, probe, pin.backend, pin.release)
        incoming = None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if incoming is not None:
            shutil.rmtree(incoming, ignore_errors=True)
    switched = switch_current(runtime_root, target) if switch else False
    return RuntimeOutcome(target, version, installed=True, switched=switched)


@dataclass(frozen=True)
class ReleaseName:
    """Nom d'un répertoire `releases/<tag>-<backend>[-local]` décomposé."""
    release: Release
    backend: str
    local: bool


_RELEASE_DIR_RE = re.compile(r"^b(?P<build>\d{1,9})-(?P<backend>[a-z0-9.]+(?:-[0-9.]+)?)(?P<local>-local)?$")


def parse_release_name(name: str) -> ReleaseName | None:
    """`b13468-cuda-13.5` → (release b13468, cuda-13.5, officielle) ; None si inconnu."""
    match = _RELEASE_DIR_RE.match(name)
    if match is None:
        return None
    backend = match.group("backend")
    if backend != BACKEND_CPU and backend not in DEVICE_KINDS:
        return None
    build = int(match.group("build"))
    commit = RELEASE_COMMIT if build == RELEASE_BUILD else ""
    return ReleaseName(Release(f"b{build}", build, commit), backend, bool(match.group("local")))


def release_link(runtime_root: Path, link: str = CURRENT_LINK) -> tuple[Path, ReleaseName] | None:
    """Cible d'un lien (`current`, `previous`) si c'est une release reconnue sous `releases/`."""
    path = runtime_root / link
    if not path.is_symlink():
        return None
    target = path.resolve()
    name = parse_release_name(target.name)
    if target.parent != (runtime_root / RELEASES_DIR).resolve() or name is None:
        return None
    return target, name


def current_release(runtime_root: Path, probe: Probe) -> RuntimeOutcome | None:
    """
    La release que désigne `current`, si elle est du tag épinglé ou plus récente
    et passe encore `verify_release`.

    `setup --backend auto` la garde au lieu de resélectionner le binaire officiel :
    après un `runtime build` réussi (glibc trop ancienne, pilote sous 570, Jetson),
    ce binaire serait refusé de nouveau et `setup` s'arrêterait là (COR-034) ;
    après un `runtime update`, `setup` reviendrait sinon à la release épinglée.
    """
    found = release_link(runtime_root)
    if found is None:
        return None
    target, name = found
    if name.release.build < RELEASE_BUILD:
        return None
    version = _reusable(target, probe, name.backend, name.release)
    return None if version is None else RuntimeOutcome(target, version, installed=False, switched=False)


# ── Runtime : compilation locale (repli) ──────────────────────────────────────

def build_backend_for(host: HostFacts) -> str:
    if host.system == "darwin":
        return BUILD_METAL if host.machine.lower() in ("arm64", "aarch64") else BUILD_CPU
    if host.driver_major is not None or host.gpu_probe_failed:
        return BUILD_CUDA
    return BUILD_CPU


@dataclass(frozen=True)
class BuildPrerequisites:
    missing: tuple[str, ...]          # une ligne par manque, avec la commande d'installation
    cmake_args: tuple[str, ...]


def _linux_hint(package: str) -> str:
    return f"sudo apt-get install -y {package}   (ou l'équivalent de votre distribution)"


def build_prerequisites(
    backend: str,
    *,
    system: str,
    which: Callable[[str], str | None] = shutil.which,
    xcode_ready: Callable[[], bool] | None = None,
    cuda_default: Path = Path("/usr/local/cuda/bin/nvcc"),
) -> BuildPrerequisites:
    """Ce qui manque pour compiler llama-server, avec la commande exacte pour l'obtenir."""
    mac = system == "darwin"
    missing: list[str] = []
    args: list[str] = []
    if mac:
        ready = xcode_ready() if xcode_ready is not None else _xcode_ready()
        if not ready:
            missing.append("Outils de ligne de commande Xcode : xcode-select --install")
    if not which("git"):
        missing.append("git : " + ("xcode-select --install" if mac else _linux_hint("git")))
    if not which("cmake"):
        missing.append("cmake : " + ("brew install cmake" if mac else _linux_hint("cmake")))
    if not (which("c++") or which("g++") or which("clang++")) or not (which("make") or which("ninja")):
        missing.append(
            "compilateur C++ et make : "
            + ("xcode-select --install" if mac else _linux_hint("build-essential"))
        )
    if backend == BUILD_CUDA:
        nvcc = which("nvcc") or (str(cuda_default) if cuda_default.is_file() else None)
        if nvcc:
            args.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
        else:
            missing.append(
                "nvcc (CUDA Toolkit) : " + _linux_hint("nvidia-cuda-toolkit")
                + ", ou le paquet cuda-toolkit de NVIDIA (https://developer.nvidia.com/cuda-downloads)"
            )
    return BuildPrerequisites(tuple(missing), tuple(args))


def _xcode_ready() -> bool:
    try:
        return subprocess.run(
            ["xcode-select", "-p"], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        ).returncode == 0
    except OSError:
        return False


def cmake_configure_args(backend: str, extra: Sequence[str] = ()) -> list[str]:
    """
    Options de configuration du build local.

    llama.cpp tire son numéro de build de `git rev-list --count HEAD`
    (cmake/build-info.cmake) : un clone superficiel rendrait « build 1 » et ferait
    refuser le binaire par LLAMA_SERVER_MIN_BUILD. Le CMakeLists racine accepte
    `LLAMA_BUILD_NUMBER`/`LLAMA_BUILD_COMMIT` déjà définis : on y injecte les
    valeurs épinglées, et le clone reste superficiel (vérifié par son commit).
    Binaire statique (pas de bibliothèque à côté), sans UI web ni client HTTPS :
    la gateway n'utilise que l'API, et le build ne télécharge rien.
    """
    args = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_OPENSSL=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        f"-DLLAMA_BUILD_NUMBER={RELEASE_BUILD}",
        f"-DLLAMA_BUILD_COMMIT={RELEASE_COMMIT[:9]}",
    ]
    if backend == BUILD_CUDA:
        # GGML_CUDA_FA_ALL_QUANTS active les kernels Flash Attention CUDA pour
        # les caches KV quantifiés (q8_0, q4_0…), essentiels en production.
        args += ["-DGGML_CUDA=ON", "-DGGML_CUDA_FA_ALL_QUANTS=ON"]
    elif backend == BUILD_METAL:
        args += ["-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON"]
    return args + list(extra)


Runner = Callable[..., "subprocess.CompletedProcess[Any]"]


def _run_checked(run: Runner, command: Sequence[str], what: str, **kwargs: Any) -> "subprocess.CompletedProcess[Any]":
    try:
        result = run(list(command), check=False, stdin=subprocess.DEVNULL, **kwargs)
    except OSError as exc:
        raise QuickstartError(f"{what} : {exc}") from exc
    if result.returncode != 0:
        raise QuickstartError(f"{what} a échoué (code {result.returncode}) — voir la sortie ci-dessus")
    return result


def build_from_source(
    runtime_root: Path,
    backend: str,
    *,
    probe: Probe,
    extra_cmake_args: Sequence[str] = (),
    run: Runner = subprocess.run,
    jobs: int | None = None,
) -> RuntimeOutcome:
    """
    Compile llama-server au tag épinglé et le publie comme une release ordinaire.

    La sortie de git et cmake défile dans le terminal (rien n'y est secret). Le
    source reste en place après un échec, pour la reprise et le diagnostic ; il
    est retiré après un succès.
    """
    releases = _prepare_runtime_root(runtime_root)
    target = releases / f"{RELEASE_TAG}-{backend}-local"
    version = _reusable(target, probe, backend)
    if version is not None:
        return RuntimeOutcome(target, version, installed=False, switched=switch_current(runtime_root, target))

    _require_space(runtime_root, (8 if backend == BUILD_CUDA else 3) * _GIB, "la compilation")
    source = runtime_root / f".src-{RELEASE_TAG}"
    if not (source / ".git").is_dir():
        shutil.rmtree(source, ignore_errors=True)
        _run_checked(run, [
            "git", "clone", "--depth", "1", "--branch", RELEASE_TAG, "--single-branch",
            f"{RELEASE_REPOSITORY}.git", str(source),
        ], "git clone")
    head = _run_checked(
        run, ["git", "-C", str(source), "rev-parse", "HEAD"], "git rev-parse", stdout=subprocess.PIPE,
    ).stdout
    head = (head.decode() if isinstance(head, bytes) else str(head or "")).strip()
    if head != RELEASE_COMMIT:
        raise QuickstartError(
            f"le tag {RELEASE_TAG} désigne {head or '?'} et non le commit épinglé {RELEASE_COMMIT} : "
            f"source refusée. Supprimez {source} si vous l'avez modifié, puis relancez."
        )
    build_dir = source / f"build-{backend}"
    _run_checked(run, ["cmake", "-S", str(source), "-B", str(build_dir),
                       *cmake_configure_args(backend, extra_cmake_args)], "cmake (configuration)")
    parallel_jobs = jobs if jobs is not None else min(os.cpu_count() or 2, DEFAULT_MAX_BUILD_JOBS)
    _run_checked(run, ["cmake", "--build", str(build_dir), "--config", "Release",
                       "--target", BINARY_NAME, "-j", str(parallel_jobs)], "cmake (compilation)")
    built = build_dir / "bin" / BINARY_NAME
    if not built.is_file():
        raise QuickstartError(f"compilation terminée mais {built} est absent")

    incoming = Path(tempfile.mkdtemp(prefix=".incoming-", dir=releases))
    try:
        shutil.copyfile(built, incoming / BINARY_NAME)
        if (source / "LICENSE").is_file():
            shutil.copyfile(source / "LICENSE", incoming / "LICENSE")
            os.chmod(incoming / "LICENSE", 0o644)
        _normalize_modes(incoming)
        version = _promote(incoming, target, probe, backend)
    except BaseException:
        shutil.rmtree(incoming, ignore_errors=True)
        raise
    shutil.rmtree(source, ignore_errors=True)
    return RuntimeOutcome(target, version, installed=True, switched=switch_current(runtime_root, target))


# ── Modèles : budget et recommandation ────────────────────────────────────────

def vram_budget_gb(host: HostFacts, *, service_budget_gb: float, overhead_gb: float) -> float:
    """
    Budget que la recommandation respecte : celui du service, borné par l'hôte réel.

    `TOTAL_VRAM_GB` peut être une valeur de gabarit : la VRAM NVIDIA visible (ou la
    moitié de la RAM sur un hôte CPU) le borne. Sur macOS, le gabarit est déjà
    dérivé de la mémoire unifiée.
    """
    budget = float(service_budget_gb)
    if host.vram_total_bytes > 0:
        budget = min(budget, host.vram_total_bytes / _GIB - overhead_gb)
    elif host.system != "darwin" and host.ram_total_bytes > 0:
        budget = min(budget, host.ram_total_bytes / _GIB * 0.5)
    return max(budget, 0.0)


def fits(entry: catalog_mod.CatalogEntry, budget_gb: float) -> bool:
    """
    Sans marge supplémentaire : l'estimation du catalogue inclut déjà ×1,2 et 1 Gio
    de surcoût, et le budget du service retire déjà VRAM_OVERHEAD_GB et la marge
    de sécurité. Empiler une marge de plus priverait une carte 24 Go du 27B Q4_K_M.
    """
    return entry.resources.initial_vram_gb <= budget_gb


def recommend_model(
    catalog: catalog_mod.Catalog, budget_gb: float, *, smallest: bool = False,
) -> catalog_mod.CatalogEntry | None:
    """
    Le plus gros modèle épinglé, sous licence permissive, dont l'estimation tient.

    `smallest=True` (backend CPU) : le plus petit — sur CPU, la taille qui tient en
    RAM n'est pas celle qui répond en temps utile ; les autres restent à un
    `evaruntime models pull` près.
    """
    candidates = [
        entry for entry in catalog.plannable_entries()
        if entry.license.permissive and fits(entry, budget_gb)
    ]
    if not candidates:
        return None

    def size(entry: catalog_mod.CatalogEntry) -> tuple[float, int, str]:
        return (entry.resources.initial_vram_gb, entry.files.total_bytes or 0, entry.id)
    return min(candidates, key=size) if smallest else max(candidates, key=size)


def weights_present(entry: catalog_mod.CatalogEntry, models_dir: Path) -> bool:
    """Présence des fichiers sous leur nom définitif (le téléchargeur ne promeut qu'après SHA-256)."""
    return all((models_dir / item.name).is_file() for item in entry.files)


# ── Modèles hors catalogue (Hugging Face) ─────────────────────────────────────

def resolve_hub_model(
    reference: str, catalog: catalog_mod.Catalog, *, transport: Any | None = None,
) -> hub.Resolution:
    """`org/nom[:quantisation]` → entrée épinglée à l'instant. Lève `hub.HubError`."""
    options: dict[str, Any] = {} if transport is None else {"transport": transport}
    return asyncio.run(hub.resolve(hub.parse_reference(reference), catalog, **options))


def hub_sizing(resolution: hub.Resolution, *, transport: Any | None = None) -> hub.Sizing:
    """Coût KV du dépôt, lu sur l'en-tête GGUF distant ; grossier si l'en-tête est illisible."""
    options: dict[str, Any] = {} if transport is None else {"transport": transport}
    header = asyncio.run(hub.probe_header(resolution.source, resolution.variant, **options))
    return hub.sizing_of(header, resolution.source)


def hub_projector_check(
    resolution: hub.Resolution, projector: hub.Projector, *, transport: Any | None = None,
) -> hub.ProjectorCheck:
    """Compatibilité d'un projecteur avec le modèle texte, lue sur les deux en-têtes distants."""
    options: dict[str, Any] = {} if transport is None else {"transport": transport}

    async def run() -> hub.ProjectorCheck:
        text, image = await asyncio.gather(
            hub.probe_header(resolution.source, resolution.variant, **options),
            hub.probe_projector(resolution.source, projector, **options),
        )
        return hub.check_projector(image, text.embedding_length if text else None)

    return asyncio.run(run())


def _weights_name(files: Sequence[Any]) -> str | None:
    """Le fichier que charge llama-server : le GGUF, ou le premier shard de la série."""
    names = sorted(str(getattr(f, "name", "")) for f in files if getattr(f, "role", "") != "mmproj")
    return names[0] if names else None


def local_hub_reference(entry_id: str, models_dir: Path) -> str | None:
    """
    Référence Hugging Face d'un modèle hors catalogue déjà téléchargé, lue dans son
    manifeste de provenance : `evaruntime models pull <id>` reste ainsi utilisable.
    """
    if not _LOCAL_ID_RE.match(entry_id) or ".." in entry_id:
        return None
    try:
        document = json.loads(downloader.provenance_path(models_dir, entry_id).read_text(encoding="utf-8"))
        repo_id = document["source"]["repo_id"]
        names = sorted(f["name"] for f in document["files"] if f.get("role") != "mmproj")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not isinstance(repo_id, str) or not names or not isinstance(names[0], str):
        return None
    return f"{repo_id}:{names[0]}"


def refine_estimate(entry: catalog_mod.CatalogEntry, models_dir: Path) -> catalog_mod.CatalogEntry:
    """
    Hors catalogue : remplace l'estimation grossière par celle de l'en-tête du GGUF vérifié.

    Même structure que le catalogue — (poids + cache KV + 1 Gio) × 1,2 — avec le
    contexte borné à celui du modèle. En-tête illisible ou cache KV non estimable :
    l'estimation grossière reste.
    """
    if entry.resources.estimation_basis != hub.ESTIMATION_ROUGH:
        return entry
    name = _weights_name(tuple(entry.files))
    defaults = entry.runtime.defaults
    try:
        header = gguf_meta.inspect_gguf(models_dir / str(name))
        ctx_size = min(defaults.ctx_size, header.context_length or defaults.ctx_size)
        estimate = gguf_meta.estimate_footprint(header, gguf_meta.EstimationInputs(
            ctx_size=ctx_size, parallel=defaults.parallel,
            cache_type_k=defaults.cache_type_k, cache_type_v=defaults.cache_type_v,
            runtime_overhead_bytes=_GIB,
        ))
    except (gguf_meta.GgufError, ValueError):
        return entry
    if estimate.kv_cache_bytes is None:
        return entry
    weights = entry.files.total_bytes or header.file_size
    total = (weights + estimate.kv_cache_bytes + estimate.runtime_overhead_bytes) * (1 + estimate.safety_margin)
    estimated_gb = math.ceil(total / _GIB * 10) / 10
    return replace(
        entry,
        runtime=replace(entry.runtime, defaults=replace(defaults, ctx_size=ctx_size)),
        resources=replace(
            entry.resources, initial_vram_gb=estimated_gb, initial_ram_gb=estimated_gb,
            estimation_basis="gguf_header",
        ),
    )


# ── Modèles : licence et téléchargement ───────────────────────────────────────

def _single_entry_catalog(catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry) -> catalog_mod.Catalog:
    """Deux quantisations d'un même dépôt partagent `repo@révision` : on lève l'ambiguïté."""
    return catalog_mod.Catalog(
        version=catalog.version, downloader=catalog.downloader,
        entries=(entry,), source_path=catalog.source_path,
    )


def _no_token() -> str | None:
    """Les téléchargements du Hub passent par des dépôts publics : jamais de jeton."""
    return None


def _execute(action: str, target: str, config: downloader.DownloadConfig) -> execution.StepResult:
    step = schema.PlanStep(order=1, action=action, target=target, detail="evaruntime")
    context = execution.ExecutionContext(
        execution.ExecutionMode.APPLY, allowed_roots=(config.models_dir,),
    )
    try:
        return asyncio.run(downloader.make_executors(config)[action](step, context))
    except (schema.PlanError, catalog_mod.CatalogError) as exc:
        # Refus levés avant le téléchargement (entrée non épinglée, racine hors
        # périmètre…) : même traitement qu'un échec rendu dans le StepResult.
        raise QuickstartError(str(exc)) from exc


def _failure(result: execution.StepResult) -> str:
    details = [f.message for f in result.findings if f.level == "fail"]
    return result.error or " ; ".join(details) or result.summary


def license_recorded(catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry, models_dir: Path) -> bool:
    """Une acceptation valide est-elle déjà enregistrée à côté des poids ?"""
    if not entry.license.operator_acceptance_required:
        return True
    if not models_dir.is_dir():
        return False
    config = downloader.DownloadConfig(
        catalog=_single_entry_catalog(catalog, entry),
        models_dir=models_dir,
        token_provider=_no_token,
    )
    result = _execute(schema.ACTION_ACCEPT_LICENSE, entry.id, config)
    return result.status == execution.STEP_ALREADY_SATISFIED


def record_license(
    catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry, models_dir: Path, *, reference: str,
) -> None:
    """Enregistre l'acceptation que l'opérateur vient de donner. `reference` n'est jamais un nom de personne."""
    if not entry.license.operator_acceptance_required:
        return
    _make_dir(models_dir)
    acceptance = downloader.LicenseAcceptance(
        entry_id=entry.id,
        base_model_license=entry.license.base_model.id,
        fine_tune_license=entry.license.fine_tune.id,
        operator_reference=reference,
        accepted_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        accepted=True,
    )
    config = downloader.DownloadConfig(
        catalog=_single_entry_catalog(catalog, entry), models_dir=models_dir,
        acceptances=(acceptance,), token_provider=_no_token,
    )
    result = _execute(schema.ACTION_ACCEPT_LICENSE, entry.id, config)
    if result.status not in (execution.STEP_DONE, execution.STEP_ALREADY_SATISFIED):
        raise QuickstartError(_failure(result))


def download_model(
    catalog: catalog_mod.Catalog,
    entry: catalog_mod.CatalogEntry,
    models_dir: Path,
    *,
    transport: Any | None = None,
) -> bool:
    """Télécharge l'ensemble de fichiers (révision figée, SHA-256, reprise). True si des octets ont été écrits."""
    _make_dir(models_dir)
    options: dict[str, Any] = {} if transport is None else {"transport": transport}
    config = downloader.DownloadConfig(
        catalog=_single_entry_catalog(catalog, entry), models_dir=models_dir,
        token_provider=_no_token, **options,
    )
    result = _execute(schema.ACTION_DOWNLOAD_MODEL, f"{entry.repo_id}@{entry.revision}", config)
    if result.status == execution.STEP_FAILED:
        raise QuickstartError(_failure(result))
    return result.status == execution.STEP_DONE


def downloaded_bytes(entry: catalog_mod.CatalogEntry, models_dir: Path) -> int:
    """Octets déjà sur disque pour cette entrée (fichiers définitifs ou `.part` en cours) : l'avancement affiché."""
    total = 0
    for item in entry.files:
        final = models_dir / item.name
        for path in (final, final.with_name(final.name + downloader.PART_SUFFIX)):
            try:
                total += path.stat().st_size
                break
            except OSError:
                continue
    return total


def chown_model_files(entry: catalog_mod.CatalogEntry, models_dir: Path, user: str) -> None:
    """Sous Linux (root), rend les poids et leurs preuves au compte du service."""
    if not user or os.geteuid() != 0:
        return
    try:
        account = pwd.getpwnam(user)
    except KeyError as exc:
        raise QuickstartError(f"utilisateur de service introuvable : {user}") from exc
    paths = [models_dir / item.name for item in entry.files]
    paths += [downloader.provenance_path(models_dir, entry.id), downloader.acceptance_path(models_dir, entry.id)]
    for path in paths:
        if path.is_file() and not path.is_symlink():
            os.chown(path, account.pw_uid, account.pw_gid)


def registry_entry_for(
    entry: catalog_mod.CatalogEntry, models_dir: Path, allowed_model_dirs: Sequence[str | Path],
    *, catalogued: bool = True,
) -> dict[str, Any]:
    """Corps de POST /admin/models, dérivé du catalogue par `registry_writer` (toujours enabled: false)."""
    roots = tuple(Path(str(p)) for p in allowed_model_dirs if str(p).strip()) or (models_dir,)
    try:
        body = registry_writer.build_registry_entry(
            entry.to_dict(), models_dir=models_dir, allowed_model_dirs=roots,
        )
    except (registry_writer.RegistryWriterError, execution.ExecutionError) as exc:
        raise QuickstartError(f"entrée de registre impossible pour « {entry.id} » : {exc}") from exc
    if not catalogued:
        # `registry_writer` écrit « issu du catalogue » : faux pour une entrée du Hub.
        body["description"] = (
            f"{entry.display_name} — hors catalogue EVARuntime "
            f"({entry.repo_id}@{str(entry.revision)[:12]}), épinglé au téléchargement"
        )
    body["description"] = str(body.get("description", ""))[:200]
    return body


# ── Gateway : API d'administration (loopback uniquement) ──────────────────────

class AdminError(QuickstartError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _require_loopback(url: str) -> str:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if parts.scheme != "http" or not loopback:
        raise QuickstartError(
            f"URL d'administration refusée ({parts.scheme}://{host}) : ADMIN_SECRET ne quitte "
            "jamais l'hôte, seule la gateway locale en http://127.0.0.1 est admise"
        )
    return url.rstrip("/")


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(body, dict):
        detail = body.get("detail", body.get("error", body))
        return str(detail)[:400]
    return str(body)[:400]


class AdminClient:
    """Client synchrone minimal de /admin/*. Le secret ne vit que dans l'en-tête du client."""

    def __init__(
        self, base_url: str, admin_secret: str, *,
        timeout: float = 30.0, transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not admin_secret:
            raise QuickstartError("ADMIN_SECRET absent du fichier d'environnement")
        self._client = httpx.Client(
            base_url=_require_loopback(base_url),
            headers={"Authorization": f"Bearer {admin_secret}"},
            timeout=timeout, trust_env=False, follow_redirects=False, transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "AdminClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _call(
        self, method: str, path: str, *, json: Any = None,
        expected: Sequence[int] = (200,), timeout: float | None = None,
    ) -> httpx.Response:
        try:
            response = self._client.request(
                method, path, json=json, **({} if timeout is None else {"timeout": timeout}),
            )
        except httpx.HTTPError as exc:
            raise AdminError(f"{method} {path} : gateway injoignable ({type(exc).__name__})") from exc
        if response.status_code not in expected:
            raise AdminError(
                f"{method} {path} → HTTP {response.status_code} : {_detail(response)}",
                status=response.status_code,
            )
        return response

    def models(self) -> list[dict[str, Any]]:
        body = self._call("GET", "/admin/models").json()
        return [m for m in body if isinstance(m, dict)] if isinstance(body, list) else []

    def model(self, model_id: str) -> dict[str, Any] | None:
        return next((m for m in self.models() if m.get("id") == model_id), None)

    def register_model(self, body: Mapping[str, Any]) -> None:
        self._call("POST", "/admin/models", json=dict(body), expected=(201,))

    def bootstrap_sync(self, model_id: str, payload: Mapping[str, Any], *, timeout: float = 60.0) -> None:
        self._call("POST", f"/admin/models/{model_id}/bootstrap-sync", json=dict(payload), timeout=timeout)

    def enable_model(self, model_id: str) -> None:
        self._call("PATCH", f"/admin/models/{model_id}", json={"enabled": True})

    def user_exists(self, username: str) -> bool:
        return self._call("GET", f"/admin/users/{username}", expected=(200, 404)).status_code == 200

    def create_user(self, username: str) -> None:
        self._call("POST", "/admin/users", json={"username": username}, expected=(201,))

    def create_key(self, username: str, name: str = SETUP_KEY_NAME) -> str:
        body = self._call("POST", f"/admin/users/{username}/keys", json={"name": name}, expected=(201,)).json()
        key = body.get("api_key") if isinstance(body, dict) else None
        if not isinstance(key, str) or not key:
            raise AdminError("la gateway n'a pas rendu de clé API")
        return key


# ── Modèles : enregistrement, recette, activation ─────────────────────────────

@dataclass(frozen=True)
class SmokeResult:
    returncode: int
    output: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


SmokeRunner = Callable[[str], SmokeResult]

_SMOKE_EXIT_MEANING = {
    1: "échec fonctionnel (pas de contenu généré, erreur upstream ou chargement impossible)",
    2: "erreur d'usage ou configuration inexploitable",
    3: "préflight /health ou /ready en échec",
    4: "TTFT au-dessus du seuil",
    5: "compte technique ou clé éphémère non créés, ou clé non révoquée",
    6: "modèle de recette non déchargé",
}


# Le piège de smoke_test.sh enchaîne au plus deux appels d'administration
# (révocation de la clé éphémère, déchargement), chacun borné par
# ADMIN_TIMEOUT (30 s par défaut) : on lui laisse de quoi les mener à terme.
SMOKE_ADMIN_TIMEOUT_S = 30.0
SMOKE_CLEANUP_GRACE_S = 4 * SMOKE_ADMIN_TIMEOUT_S
SMOKE_KILL_GRACE_S = 5.0


def _stop(proc: "subprocess.Popen[bytes]", grace: float) -> bool:
    """SIGTERM (le piège nettoie), `grace` secondes, puis SIGKILL. True si SIGKILL a été nécessaire."""
    try:
        proc.terminate()
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    finally:
        killed = proc.poll() is None
        if killed:
            proc.kill()
            proc.wait()
    return killed


def _smoke_residue() -> str:
    tmp = os.environ.get("TMPDIR") or "/tmp"
    return (
        "recette arrêtée de force, nettoyage peut-être inachevé : révoquez la clé active du compte "
        "evaruntime-smoke (evaruntime list-keys evaruntime-smoke, puis evaruntime revoke-key "
        "PRÉFIXE ; elle expire sinon sous 24 h) et "
        f"supprimez {tmp.rstrip('/')}/evaruntime-smoke.* (il contient ADMIN_SECRET)"
    )


def run_smoke_test(
    script: Path, env_file: Path, model_id: str, *, timeout: float,
    load_timeout: int | None = None,
    no_unload: bool = False,
    notify: Callable[[str], None] | None = None,
) -> SmokeResult:
    """
    La recette éprouvée de `deploy/` ; ADMIN_SECRET y est lu dans l'EnvironmentFile, jamais passé en argv.

    Son piège (EXIT/INT/TERM) révoque la clé éphémère, décharge le modèle (sauf
    `--no-unload`) et détruit le répertoire temporaire qui porte `admin.curl` :
    il doit pouvoir finir. Pas de `subprocess.run`, qui
    tue l'enfant par SIGKILL 0,25 s après un Ctrl-C et aussitôt après un
    dépassement. L'enfant reste dans notre groupe de processus — le Ctrl-C du
    terminal lui parvient — et on attend la fin de son nettoyage ; un second
    Ctrl-C, ou le délai épuisé, passe à SIGTERM puis SIGKILL, puis l'interruption
    est relancée. Un dépassement passe d'abord par SIGTERM. `notify` informe
    l'opérateur pendant l'attente.
    """
    say = notify or (lambda _message: None)
    argv = ["bash", str(script), "--model", model_id, "--env-file", str(env_file)]
    if load_timeout is not None:
        argv += ["--load-timeout", str(int(load_timeout))]
    if no_unload:
        argv.append("--no-unload")
    with tempfile.TemporaryFile() as sink:   # fichier anonyme : pas de tube qu'un petit-enfant garderait ouvert
        def output() -> str:
            sink.seek(0)
            return sink.read().decode("utf-8", errors="replace")

        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            return SmokeResult(127, f"<recette non lancée : {exc}>")
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            killed = _stop(proc, SMOKE_CLEANUP_GRACE_S)
            note = f"\n<recette interrompue après {timeout:.0f} s>" + (f"\n<{_smoke_residue()}>" if killed else "")
            return SmokeResult(124, output() + note)
        except KeyboardInterrupt:
            say(
                f"Interruption : la recette révoque sa clé éphémère (jusqu'à "
                f"{SMOKE_CLEANUP_GRACE_S:.0f} s). Ctrl-C de nouveau pour forcer l'arrêt."
            )
            try:
                proc.wait(timeout=SMOKE_CLEANUP_GRACE_S)
                forced = False
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                _stop(proc, SMOKE_KILL_GRACE_S)   # le piège est coupé, même si SIGTERM a suffi
                forced = True
            tail = "\n".join(output().strip().splitlines()[-8:])
            if tail:
                say(tail)
            if forced:
                say(_smoke_residue())
            raise
        return SmokeResult(returncode, output())


def registry_digest(path: Path) -> str:
    """SHA-256 du models.yaml publié : le jeton de concurrence de bootstrap-sync."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        raise QuickstartError(f"registre illisible ({path}) : {exc}") from exc


def lease_seconds_for(load_timeout_seconds: int) -> int:
    return max(120, min(3600, int(load_timeout_seconds) + 600))


@dataclass(frozen=True)
class Activation:
    state: str    # "enabled" | "already_enabled" | "registered_disabled"
    detail: str


class SmokeFailed(QuickstartError):
    def __init__(self, model_id: str, result: SmokeResult, *, rollback_error: str | None = None) -> None:
        meaning = _SMOKE_EXIT_MEANING.get(result.returncode, "échec")
        message = (
            f"recette du premier token en échec pour « {model_id} » (code {result.returncode} : "
            f"{meaning}). Le modèle reste enregistré mais DÉSACTIVÉ."
        )
        if rollback_error:
            message += f" Note : le rollback de l'activation provisoire a aussi échoué ({rollback_error})."
        super().__init__(message)
        self.result = result


def activate_model(
    client: AdminClient,
    body: Mapping[str, Any],
    *,
    registry_path: Path,
    smoke: SmokeRunner | None,
    lease_seconds: int,
) -> Activation:
    """
    Enregistre le modèle désactivé, prouve un premier token, puis l'active.

    La recette tourne sous une activation PROVISOIRE en mémoire (bootstrap-sync
    `activate`), le disque restant `enabled: false`. Quelle que soit l'issue, cette
    activation est annulée (`rollback`) ; seul un succès est suivi du PATCH
    `enabled: true` qui persiste. Un crash de la CLI laisse le modèle désactivé
    (la lease expire côté gateway). `smoke=None` (--skip-smoke) s'arrête à
    l'enregistrement : pas de preuve, pas d'activation.
    """
    model_id = str(body["id"])
    existing = client.model(model_id)
    if existing is not None and existing.get("enabled"):
        return Activation("already_enabled", "déjà enregistré et activé")
    if existing is None:
        client.register_model(body)
        vram_gb = float(body["vram_gb"])
    else:
        if os.path.realpath(str(existing.get("path", ""))) != os.path.realpath(str(body["path"])):
            raise QuickstartError(
                f"« {model_id} » est déjà enregistré avec un autre fichier ({existing.get('path')}) : "
                "il n'est pas remplacé. Corrigez ou supprimez cette entrée, puis relancez."
            )
        vram_gb = float(existing.get("vram_gb") or body["vram_gb"])
    if smoke is None:
        return Activation(
            "registered_disabled",
            "enregistré DÉSACTIVÉ (recette sautée) — relancez « evaruntime models pull "
            f"{model_id} » pour le prouver et l'activer",
        )

    digest = registry_digest(registry_path)
    client.bootstrap_sync(model_id, {
        "action": "activate", "digest": digest, "vram_gb": vram_gb, "lease_seconds": lease_seconds,
    })
    try:
        result = smoke(model_id)
    except BaseException:
        try:
            client.bootstrap_sync(model_id, {"action": "rollback", "digest": digest}, timeout=120.0)
        except AdminError as rollback_exc:
            log.warning(
                "Échec du rollback de l'activation provisoire de « %s » après interruption : %s",
                model_id, rollback_exc,
            )
        raise
    if not result.ok:
        rollback_error: str | None = None
        try:
            client.bootstrap_sync(model_id, {"action": "rollback", "digest": digest}, timeout=120.0)
        except AdminError as rollback_exc:
            rollback_error = str(rollback_exc)
            log.warning(
                "Échec du rollback de l'activation provisoire de « %s » après échec de recette : %s",
                model_id, rollback_exc,
            )
        raise SmokeFailed(model_id, result, rollback_error=rollback_error)
    client.bootstrap_sync(model_id, {"action": "rollback", "digest": digest}, timeout=120.0)
    client.enable_model(model_id)
    return Activation("enabled", "premier token prouvé, modèle activé")


# ── Premier utilisateur ───────────────────────────────────────────────────────

def default_login() -> str:
    """Le compte qui a lancé la commande (SUDO_USER sous sudo), s'il fait un nom valide."""
    for candidate in (os.environ.get("SUDO_USER"), _getuser()):
        if candidate and candidate != "root" and USERNAME_RE.match(candidate):
            return candidate
    return ""


def _getuser() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return ""


def validate_username(name: str) -> str:
    if not USERNAME_RE.match(name or ""):
        raise QuickstartError(
            "nom d'utilisateur invalide : 2 à 64 caractères parmi lettres, chiffres, « . », « _ », « - »"
        )
    return name


@dataclass(frozen=True)
class FirstUser:
    created: bool
    api_key: str | None = field(default=None, repr=False)


def ensure_first_user(client: AdminClient, username: str, *, issue_key: bool) -> FirstUser:
    """Crée l'utilisateur et UNE clé. Un utilisateur existant n'est pas touché (idempotence)."""
    validate_username(username)
    if client.user_exists(username):
        return FirstUser(created=False)
    client.create_user(username)
    return FirstUser(created=True, api_key=client.create_key(username) if issue_key else None)


__all__ = [
    "Activation",
    "AdminClient",
    "AdminError",
    "FirstUser",
    "HostFacts",
    "Layout",
    "QuickstartError",
    "RuntimeOutcome",
    "SmokeFailed",
    "SmokeResult",
    "activate_model",
    "build_from_source",
    "check_devices",
    "check_floor",
    "current_release",
    "detect_host",
    "download_model",
    "ensure_first_user",
    "find_devices",
    "install_prebuilt",
    "layout_for",
    "publish_runtime_env",
    "recommend_model",
    "record_license",
    "registry_entry_for",
    "run_probe",
    "run_smoke_test",
    "select_for_host",
    "verify_release",
]
