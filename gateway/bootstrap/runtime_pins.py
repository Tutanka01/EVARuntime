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

RELEASE_TAG = "b13468"
RELEASE_BUILD = 13468
RELEASE_COMMIT = "87a9305f08205364d0b1c3fcee77ef72f6477501"
RELEASE_PUBLISHED_AT = "2026-12-18T22:00:33Z"
RELEASE_REPOSITORY = "https://github.com/ggml-org/llama.cpp"
RELEASE_DOWNLOAD_URL = f"{RELEASE_REPOSITORY}/releases/download/{RELEASE_TAG}/"

EVIDENCE = (
    "Tailles et SHA-256 relevés le 2026-12-18 sur l'API GitHub "
    "(GET /repos/ggml-org/llama.cpp/releases/tags/b13468, assets[].size et assets[].digest). "
    "Chaque archive porte une attestation de provenance de build GitHub (in-toto), "
    "vérifiable par GET /repos/ggml-org/llama.cpp/attestations/sha256:<digest>. "
    "Glibc de build, architectures CUDA et contenu des archives lus dans "
    ".github/workflows/release.yml au tag b13468 (CUDA : conteneurs nvidia/cuda "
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
class Release:
    """Une release officielle de llama.cpp : tag `bNNNNN`, build, commit."""
    tag: str
    build: int
    commit: str     # SHA-1 complet ; "" = inconnu (release locale d'un tag non épinglé)

    @property
    def download_url(self) -> str:
        return f"{RELEASE_REPOSITORY}/releases/download/{self.tag}/"


# La release épinglée : socle de `setup` et de `runtime install`, plancher de
# sécurité (LLAMA_SERVER_MIN_BUILD). `runtime update` peut installer plus récent.
PINNED = Release(RELEASE_TAG, RELEASE_BUILD, RELEASE_COMMIT)


@dataclass(frozen=True)
class Asset:
    """Une archive de la release, avec ce que GitHub en publie."""
    name: str
    size: int
    sha256: str
    tag: str = RELEASE_TAG

    @property
    def url(self) -> str:
        return f"{RELEASE_REPOSITORY}/releases/download/{self.tag}/{self.name}"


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
    release: Release = PINNED

    @property
    def release_name(self) -> str:
        return f"{self.release.tag}-{self.backend}"

    @property
    def download_bytes(self) -> int:
        return sum(asset.size for asset in self.assets)


def _asset(name: str, size: int, sha256: str) -> Asset:
    return Asset(name=name, size=size, sha256=sha256)


PINS: tuple[RuntimePin, ...] = (
    RuntimePin(
        BACKEND_CUDA_13, SYSTEM_LINUX, ARCH_X64,
        (
            _asset("llama-b13468-bin-ubuntu-cuda-13.5-x64.tar.gz", 230959194,
                   "0e17530c2630c3b6987c52d2d99312d7263c51aa3bf22b517bc421c2dfbc636c"),
            _asset("cudart-llama-b13468-bin-ubuntu-cuda-13.5-x64.tar.gz", 444078928,
                   "f5e6222a01d7bc09458ec5ed7fdbe03cd2ef0a11637f7fd6f5150bccd699c9a2"),
        ),
        build_glibc=GLIBC_NOBLE, min_driver=CUDA_13_MIN_DRIVER, min_compute=CUDA_13_MIN_COMPUTE,
    ),
    RuntimePin(
        BACKEND_CUDA_12, SYSTEM_LINUX, ARCH_X64,
        (
            _asset("llama-b13468-bin-ubuntu-cuda-12.8-x64.tar.gz", 246080950,
                   "c09ce103b527ce6692c755b1bb18e17556d17de6c0bed94c7421fb743fff3c4d"),
            _asset("cudart-llama-b13468-bin-ubuntu-cuda-12.8-x64.tar.gz", 594379594,
                   "a948f26ea9c8696c548778de76bd15af3680e74b0de7e2a71484aa1fe0c70531"),
        ),
        build_glibc=GLIBC_NOBLE, min_driver=CUDA_12_MIN_DRIVER, min_compute=CUDA_12_MIN_COMPUTE,
    ),
    RuntimePin(
        BACKEND_CUDA_13, SYSTEM_LINUX, ARCH_ARM64,
        (
            _asset("llama-b13468-bin-ubuntu-cuda-13.5-arm64.tar.gz", 226132232,
                   "594c76e7a27a1ecc2ae0188086788b5ab9733927af990970921f233391fa7c38"),
            _asset("cudart-llama-b13468-bin-ubuntu-cuda-13.5-arm64.tar.gz", 559873913,
                   "9c0324c57b6699d2df2bfddf92dc959c21ad97b1b2c2b6a95ce8d89942dfd011"),
        ),
        build_glibc=GLIBC_NOBLE, min_driver=CUDA_13_MIN_DRIVER, min_compute=CUDA_13_MIN_COMPUTE,
    ),
    RuntimePin(
        BACKEND_CPU, SYSTEM_LINUX, ARCH_X64,
        (_asset("llama-b13468-bin-ubuntu-x64.tar.gz", 24768758,
                "2f6ea9c46364f656f37def5a3ca20ff08b6cc9bda67b5551cdf0d6ac48f4a126"),),
        build_glibc=GLIBC_JAMMY,
    ),
    RuntimePin(
        BACKEND_CPU, SYSTEM_LINUX, ARCH_ARM64,
        (_asset("llama-b13468-bin-ubuntu-arm64.tar.gz", 20162293,
                "5c621ff49278ff72c5f925353b0055b0c29e8c1248bbd18d9eea1b0fb1936eb7"),),
        build_glibc=GLIBC_NOBLE,
    ),
    RuntimePin(
        BACKEND_VULKAN, SYSTEM_LINUX, ARCH_X64,
        (_asset("llama-b13468-bin-ubuntu-vulkan-x64.tar.gz", 29338912,
                "a8fc6238ae7864d6b7ad700f2da635add4c841b894db6b954c8ef7cc860344c9"),),
        build_glibc=GLIBC_JAMMY,
    ),
    RuntimePin(
        BACKEND_VULKAN, SYSTEM_LINUX, ARCH_ARM64,
        (_asset("llama-b13468-bin-ubuntu-vulkan-arm64.tar.gz", 24712519,
                "e2ebbf2b99a0e6a04efeb03f8d82c5fb15e13cfd9dfda6ec9da57c9a5308d084"),),
        build_glibc=GLIBC_NOBLE,
    ),
    RuntimePin(
        BACKEND_METAL, SYSTEM_DARWIN, ARCH_ARM64,
        (_asset("llama-b13468-bin-macos-arm64.tar.gz", 17826253,
                "933d0ac3a2725b55c5a672f616f2169a35ef071d559323f1de818e7eaeb99b3e"),),
    ),
)


def find_pin(
    system: str, arch: str, backend: str, pins: Sequence[RuntimePin] = PINS,
) -> RuntimePin | None:
    for pin in pins:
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
    pins: Sequence[RuntimePin] = PINS,
) -> Selection:
    """
    Choisit le binaire épinglé pour cet hôte, ou refuse en disant quoi faire.

    `driver_major` vaut None quand aucun GPU NVIDIA n'est visible.
    `pins` : la table épinglée par défaut, ou celle d'une release plus récente
    dérivée par `runtime_update` (mêmes contraintes de build, autres archives).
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
        pin = find_pin(SYSTEM_DARWIN, ARCH_ARM64, BACKEND_METAL, pins)
        if pin is None:
            return _refuse(f"aucun binaire metal publié pour macOS arm64 — {BUILD_HINT}")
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

    pin = find_pin(SYSTEM_LINUX, arch, backend, pins)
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
    "PINNED",
    "PINS",
    "RELEASE_BUILD",
    "RELEASE_COMMIT",
    "RELEASE_TAG",
    "Release",
    "RuntimePin",
    "Selection",
    "find_pin",
    "normalize_arch",
    "parse_driver_major",
    "parse_version_pair",
    "select_runtime",
]
