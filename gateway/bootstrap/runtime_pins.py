"""
Runtime llama.cpp épinglé pour `evaruntime setup` et `evaruntime runtime install`.

Une seule release, des empreintes relevées à la source, une règle de choix
pure. Ce module ne télécharge rien, ne lance rien et ne lit pas l'hôte : il dit
QUOI installer et POURQUOI, ou pourquoi pas. `bootstrap.quickstart` applique.

Provenance des valeurs (voir `EVIDENCE`) : aucune n'est recopiée d'ailleurs ni
devinée. Changer de release, c'est relever à nouveau TOUTES les lignes de la
table — tailles, SHA-256, glibc de build, architectures CUDA — puis mettre à
jour les tests qui figent la règle de sélection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

RELEASE_TAG = "b13079"
RELEASE_BUILD = 13079
RELEASE_COMMIT = "b8d5e8434b814a3c8b5618a180cae522a4507488"
RELEASE_PUBLISHED_AT = "2026-12-08T20:01:13Z"
RELEASE_REPOSITORY = "https://github.com/ggml-org/llama.cpp"
RELEASE_DOWNLOAD_URL = f"{RELEASE_REPOSITORY}/releases/download/{RELEASE_TAG}/"

EVIDENCE = (
    "Tailles et SHA-256 relevés le 2026-12-08 sur l'API GitHub "
    "(GET /repos/ggml-org/llama.cpp/releases/tags/b13079, assets[].size et assets[].digest). "
    "Chaque archive porte une attestation de provenance de build GitHub (in-toto), "
    "vérifiable par GET /repos/ggml-org/llama.cpp/attestations/sha256:<digest>. "
    "Glibc de build, architectures CUDA et contenu des archives lus dans "
    ".github/workflows/release.yml au tag b13079 (CUDA : conteneurs nvidia/cuda "
    "<12.8.2|13.5.0>-devel-ubuntu24.04 ; CPU/Vulkan x64 : ubuntu-22.04 ; arm64 : ubuntu-24.04-arm)."
)

BACKEND_AUTO = "auto"
BACKEND_CUDA_13 = "cuda-13.5"
BACKEND_CUDA_12 = "cuda-12.8"
BACKEND_CPU = "cpu"
BACKEND_VULKAN = "vulkan"
BACKEND_METAL = "metal"
BACKENDS: tuple[str, ...] = (
    BACKEND_CUDA_13, BACKEND_CUDA_12, BACKEND_CPU, BACKEND_VULKAN, BACKEND_METAL,
)
BACKEND_CHOICES: tuple[str, ...] = (BACKEND_AUTO, *BACKENDS)

SYSTEM_LINUX = "linux"
SYSTEM_DARWIN = "darwin"
ARCH_X64 = "x64"
ARCH_ARM64 = "arm64"

# Pilotes minimaux des branches CUDA embarquées (compatibilité « minor version »
# de NVIDIA : 570 pour CUDA 12.8, 580 pour CUDA 13.x).
CUDA_12_MIN_DRIVER = 570
CUDA_13_MIN_DRIVER = 580
# Le build 13.5 abandonne tout ce qui est sous Turing (7.5) ; le build 12.8
# garde Maxwell (5.0), Pascal et Volta en PTX.
CUDA_13_MIN_COMPUTE = (7, 5)
CUDA_12_MIN_COMPUTE = (5, 0)

GLIBC_JAMMY = (2, 35)   # ubuntu-22.04
GLIBC_NOBLE = (2, 39)   # ubuntu-24.04

BUILD_HINT = "compilez localement : evaruntime runtime build"


@dataclass(frozen=True)
class Asset:
    """Une archive de la release, avec ce que GitHub en publie."""
    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return RELEASE_DOWNLOAD_URL + self.name


@dataclass(frozen=True)
class RuntimePin:
    """
    Un binaire installable : un backend, une plateforme, ses archives.

    Les archives CUDA vont par deux : `llama-…` ne contient ni libcudart ni
    libcublas, `cudart-…` les apporte et doit être extrait À CÔTÉ des binaires
    (rpath `$ORIGIN`). Seul le pilote NVIDIA (libcuda.so.1) reste requis sur l'hôte.
    """
    backend: str
    system: str
    arch: str
    assets: tuple[Asset, ...]
    build_glibc: tuple[int, int] | None = None
    min_driver: int | None = None
    min_compute: tuple[int, int] | None = None

    @property
    def release_name(self) -> str:
        return f"{RELEASE_TAG}-{self.backend}"

    @property
    def download_bytes(self) -> int:
        return sum(asset.size for asset in self.assets)


def _asset(name: str, size: int, sha256: str) -> Asset:
    return Asset(name=name, size=size, sha256=sha256)


PINS: tuple[RuntimePin, ...] = (
    RuntimePin(
        BACKEND_CUDA_13, SYSTEM_LINUX, ARCH_X64,
        (
            _asset("llama-b13079-bin-ubuntu-cuda-13.5-x64.tar.gz", 234223338,
                   "0898d2428ad615be9fe89d296f71fa39526b3390da16fce2f800284fee877cb7"),
            _asset("cudart-llama-b13079-bin-ubuntu-cuda-13.5-x64.tar.gz", 444078911,
                   "b45d594118f618c8572efbaff7b0bb562d4e4697e9c913ac1526ffe5e4b0e5de"),
        ),
        build_glibc=GLIBC_NOBLE, min_driver=CUDA_13_MIN_DRIVER, min_compute=CUDA_13_MIN_COMPUTE,
    ),
    RuntimePin(
        BACKEND_CUDA_12, SYSTEM_LINUX, ARCH_X64,
        (
            _asset("llama-b13079-bin-ubuntu-cuda-12.8-x64.tar.gz", 230504640,
                   "be6030b53fc99df685c7f75b43f350f01f8f5160d8055a1fc4ac255789318d2f"),
            _asset("cudart-llama-b13079-bin-ubuntu-cuda-12.8-x64.tar.gz", 594373580,
                   "e20f7552f705318a19eaf35dc6abf679e0b07154da349f2e49e1e3f91e56a4cf"),
        ),
        build_glibc=GLIBC_NOBLE, min_driver=CUDA_12_MIN_DRIVER, min_compute=CUDA_12_MIN_COMPUTE,
    ),
    RuntimePin(
        BACKEND_CUDA_13, SYSTEM_LINUX, ARCH_ARM64,
        (
            _asset("llama-b13079-bin-ubuntu-cuda-13.5-arm64.tar.gz", 229176630,
                   "00263e20de002acb95dd33f8a700a36b147aed9200ba3b5a3370678b64b9abd3"),
            _asset("cudart-llama-b13079-bin-ubuntu-cuda-13.5-arm64.tar.gz", 559873913,
                   "5e533d5754b1c541344346cf678d22558628c21e3c0053bbf69c5409eb69be5c"),
        ),
        build_glibc=GLIBC_NOBLE, min_driver=CUDA_13_MIN_DRIVER, min_compute=CUDA_13_MIN_COMPUTE,
    ),
    RuntimePin(
        BACKEND_CPU, SYSTEM_LINUX, ARCH_X64,
        (_asset("llama-b13079-bin-ubuntu-x64.tar.gz", 23832126,
                "742e40c34b43a76844d6062d3f044111f8027737ebf14bd45c52da02382e0e26"),),
        build_glibc=GLIBC_JAMMY,
    ),
    RuntimePin(
        BACKEND_CPU, SYSTEM_LINUX, ARCH_ARM64,
        (_asset("llama-b13079-bin-ubuntu-arm64.tar.gz", 19371165,
                "14df1b884ff2925faad60ba9b37c0e7274477d96c71f7be4e2bd72eaa7dc0673"),),
        build_glibc=GLIBC_NOBLE,
    ),
    RuntimePin(
        BACKEND_VULKAN, SYSTEM_LINUX, ARCH_X64,
        (_asset("llama-b13079-bin-ubuntu-vulkan-x64.tar.gz", 36644903,
                "b97df4310af3ac6fb989489d88c072f4ee009d357a428fa732648c05ffecd566"),),
        build_glibc=GLIBC_JAMMY,
    ),
    RuntimePin(
        BACKEND_VULKAN, SYSTEM_LINUX, ARCH_ARM64,
        (_asset("llama-b13079-bin-ubuntu-vulkan-arm64.tar.gz", 29397849,
                "851c19db40a50baec50e1a18e76e908d8a40e9b2419e2d72376aab80d985514f"),),
        build_glibc=GLIBC_NOBLE,
    ),
    RuntimePin(
        BACKEND_METAL, SYSTEM_DARWIN, ARCH_ARM64,
        (_asset("llama-b13079-bin-macos-arm64.tar.gz", 17200260,
                "975aea204077af1bd300d0503ead15d325821fec82cdf58eca79b91d871a421b"),),
    ),
)


def find_pin(system: str, arch: str, backend: str) -> RuntimePin | None:
    for pin in PINS:
        if (pin.system, pin.arch, pin.backend) == (system, arch, backend):
            return pin
    return None


# ── Normalisation des faits d'hôte ────────────────────────────────────────────

_VERSION_PAIR_RE = re.compile(r"(\d+)\.(\d+)")
_LEADING_INT_RE = re.compile(r"^\s*(\d+)")


def normalize_arch(machine: str) -> str | None:
    """`uname -m` → nom d'archive (`x64`, `arm64`), ou None si rien n'est publié."""
    value = (machine or "").strip().lower()
    if value in {"x86_64", "amd64", "x64"}:
        return ARCH_X64
    if value in {"aarch64", "arm64"}:
        return ARCH_ARM64
    return None


def parse_version_pair(text: str | None) -> tuple[int, int] | None:
    """« glibc 2.39 », « 2.39 », « 8.9 » → (2, 39), (8, 9). None si illisible."""
    match = _VERSION_PAIR_RE.search(text or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def parse_driver_major(text: str | None) -> int | None:
    """« 580.65.06 » → 580."""
    match = _LEADING_INT_RE.match(text or "")
    return int(match.group(1)) if match else None


def _fmt(pair: tuple[int, int]) -> str:
    return f"{pair[0]}.{pair[1]}"


# ── Règle de sélection ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Selection:
    """Un binaire et la raison du choix, ou aucune et la raison du refus."""
    pin: RuntimePin | None
    reason: str

    @property
    def ok(self) -> bool:
        return self.pin is not None

    @property
    def buildable(self) -> bool:
        """Refus qu'une compilation locale lève : la raison porte `BUILD_HINT`."""
        return self.pin is None and BUILD_HINT in self.reason


def _refuse(reason: str) -> Selection:
    return Selection(None, reason)


def select_runtime(
    *,
    system: str,
    machine: str,
    driver_major: int | None,
    compute_capabilities: Sequence[tuple[int, int]] = (),
    glibc: tuple[int, int] | None = None,
    allow_no_gpu: bool = False,
    gpu_probe_failed: bool = False,
    requested: str = BACKEND_AUTO,
) -> Selection:
    """
    Choisit le binaire épinglé pour cet hôte, ou refuse en disant quoi faire.

    `driver_major` vaut None quand aucun GPU NVIDIA n'est visible.
    `compute_capabilities` ne liste que les GPU visibles ; vide = inconnu.
    Règle `auto` (Linux NVIDIA) : pilote ≥ 580 et toutes les compute capabilities
    connues ≥ 7.5 → CUDA 13.5 ; sinon pilote ≥ 570 → CUDA 12.8 ; sinon refus.
    Sans GPU : CPU seulement si l'absence est assumée (ALLOW_NO_GPU). Jamais de
    repli silencieux vers le CPU quand une sonde GPU échoue.
    """
    if requested not in BACKEND_CHOICES:
        return _refuse(
            f"backend inconnu « {requested} » (attendu : {', '.join(BACKEND_CHOICES)})"
        )
    system = (system or "").strip().lower()
    arch = normalize_arch(machine)

    if system == SYSTEM_DARWIN:
        if requested not in (BACKEND_AUTO, BACKEND_METAL):
            return _refuse(f"sur macOS, seul le backend metal est publié (demandé : {requested})")
        if arch != ARCH_ARM64:
            return _refuse(
                f"Mac {machine or '?'} : llama.cpp ne publie de binaire macOS que pour "
                f"Apple Silicon — {BUILD_HINT}"
            )
        pin = find_pin(SYSTEM_DARWIN, ARCH_ARM64, BACKEND_METAL)
        return Selection(pin, "Apple Silicon → Metal")

    if system != SYSTEM_LINUX:
        return _refuse(f"système « {system or '?'} » non pris en charge (Linux ou macOS attendus)")
    if arch is None:
        return _refuse(f"architecture « {machine or '?'} » sans binaire publié — {BUILD_HINT}")

    if requested == BACKEND_AUTO:
        if gpu_probe_failed:
            return _refuse(
                "nvidia-smi est présent mais échoue : pilote NVIDIA cassé ou incomplet. "
                "Réparez-le (nvidia-smi doit répondre) puis relancez — aucun repli CPU "
                "silencieux n'est fait sur un hôte qui a un GPU."
            )
        if driver_major is None:
            if not allow_no_gpu:
                return _refuse(
                    "aucun GPU NVIDIA détecté. Installez le pilote NVIDIA (nvidia-smi doit "
                    "répondre), ou assumez un hôte sans GPU : ALLOW_NO_GPU=true "
                    "(install.sh --allow-no-gpu) ou --backend cpu|vulkan."
                )
            backend, why = BACKEND_CPU, "aucun GPU, absence assumée (ALLOW_NO_GPU) → CPU"
        elif driver_major >= CUDA_13_MIN_DRIVER and compute_capabilities and all(
            cc >= CUDA_13_MIN_COMPUTE for cc in compute_capabilities
        ):
            backend, why = BACKEND_CUDA_13, (
                f"pilote {driver_major} ≥ {CUDA_13_MIN_DRIVER} et compute capability "
                f"≥ {_fmt(CUDA_13_MIN_COMPUTE)} → CUDA 13.5"
            )
        elif driver_major >= CUDA_12_MIN_DRIVER:
            backend, why = BACKEND_CUDA_12, f"pilote {driver_major} ≥ {CUDA_12_MIN_DRIVER} → CUDA 12.8"
        else:
            return _refuse(
                f"pilote NVIDIA {driver_major} trop ancien pour les binaires épinglés "
                f"({CUDA_12_MIN_DRIVER} minimum pour CUDA 12.8, {CUDA_13_MIN_DRIVER} pour "
                f"CUDA 13.5) : mettez le pilote à jour, ou {BUILD_HINT}"
            )
    else:
        backend, why = requested, f"--backend {requested}"

    pin = find_pin(SYSTEM_LINUX, arch, backend)
    if pin is None:
        return _refuse(f"aucun binaire {backend} publié pour Linux {arch} — {BUILD_HINT}")

    if pin.min_driver is not None:
        if driver_major is None:
            return _refuse(f"le backend {backend} exige un GPU NVIDIA visible (nvidia-smi)")
        if driver_major < pin.min_driver:
            return _refuse(
                f"le backend {backend} exige un pilote NVIDIA ≥ {pin.min_driver} "
                f"(détecté : {driver_major}) : mettez le pilote à jour, ou {BUILD_HINT}"
            )
    if pin.min_compute is not None:
        too_old = sorted({cc for cc in compute_capabilities if cc < pin.min_compute})
        if too_old:
            return _refuse(
                f"le backend {backend} ne vise pas les GPU de compute capability "
                f"{', '.join(_fmt(cc) for cc in too_old)} (minimum {_fmt(pin.min_compute)}) — "
                + ("essayez --backend cuda-12.8, ou " if backend == BACKEND_CUDA_13 else "")
                + BUILD_HINT
            )
    if pin.build_glibc is not None:
        if glibc is None:
            return _refuse(
                f"glibc introuvable sur cet hôte (musl ?) alors que le binaire {backend} "
                f"exige glibc ≥ {_fmt(pin.build_glibc)} — {BUILD_HINT}"
            )
        if glibc < pin.build_glibc:
            return _refuse(
                f"glibc {_fmt(glibc)} trop ancienne : le binaire {backend} est construit "
                f"contre glibc {_fmt(pin.build_glibc)} — mettez l'OS à jour, ou {BUILD_HINT}"
            )
    return Selection(pin, why)


__all__ = [
    "Asset",
    "BACKENDS",
    "BACKEND_CHOICES",
    "EVIDENCE",
    "PINS",
    "RELEASE_BUILD",
    "RELEASE_COMMIT",
    "RELEASE_TAG",
    "RuntimePin",
    "Selection",
    "find_pin",
    "normalize_arch",
    "parse_driver_major",
    "parse_version_pair",
    "select_runtime",
]
