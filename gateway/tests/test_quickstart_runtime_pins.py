"""
Runtime épinglé d'`evaruntime setup` : la table et la règle `auto` (`bootstrap/runtime_pins.py`).

La règle est pure : chaque cas fixe des faits d'hôte et attend un backend précis
ou un refus qui dit quoi faire. Un refus est aussi important qu'un choix : un
binaire CUDA 13 posé sur un pilote 570 ne démarre pas, et un repli CPU silencieux
sur un hôte au GPU cassé servirait des modèles cent fois trop lentement sans que
personne ne le voie.
"""
from __future__ import annotations

import re

import pytest

from bootstrap import runtime_pins as rp

NOBLE = (2, 39)
JAMMY = (2, 35)


def select(**facts):
    defaults = dict(system="linux", machine="x86_64", driver_major=None, compute_capabilities=(), glibc=NOBLE)
    defaults.update(facts)
    return rp.select_runtime(**defaults)


# ── La table ──────────────────────────────────────────────────────────────────

def test_table_is_consistent_and_pinned():
    seen = set()
    for pin in rp.PINS:
        key = (pin.system, pin.arch, pin.backend)
        assert key not in seen, f"doublon dans la table : {key}"
        seen.add(key)
        assert pin.release_name == f"{rp.RELEASE_TAG}-{pin.backend}"
        assert pin.assets, pin
        for asset in pin.assets:
            assert re.fullmatch(r"[0-9a-f]{64}", asset.sha256), asset
            assert asset.size > 0
            assert rp.RELEASE_TAG in asset.name
            assert asset.url == f"{rp.RELEASE_REPOSITORY}/releases/download/{rp.RELEASE_TAG}/{asset.name}"
        assert pin.download_bytes == sum(a.size for a in pin.assets)
    assert len(seen) == 8
    digests = [a.sha256 for p in rp.PINS for a in p.assets]
    assert len(digests) == len(set(digests))


def test_cuda_pins_ship_their_cudart_companion():
    cuda = [p for p in rp.PINS if p.backend.startswith("cuda-")]
    assert {p.backend for p in cuda} == {rp.BACKEND_CUDA_13, rp.BACKEND_CUDA_12}
    for pin in cuda:
        names = [a.name for a in pin.assets]
        assert len(names) == 2
        assert sum(n.startswith("cudart-") for n in names) == 1, names
        assert pin.min_driver is not None and pin.min_compute is not None and pin.build_glibc == NOBLE
    for pin in rp.PINS:
        if not pin.backend.startswith("cuda-"):
            assert len(pin.assets) == 1 and pin.min_driver is None


def test_build_number_matches_the_tag():
    assert rp.RELEASE_TAG == f"b{rp.RELEASE_BUILD}"
    assert re.fullmatch(r"[0-9a-f]{40}", rp.RELEASE_COMMIT)


# ── macOS ─────────────────────────────────────────────────────────────────────

def test_apple_silicon_gets_metal():
    choice = select(system="Darwin", machine="arm64", glibc=None)
    assert choice.ok and choice.pin.backend == rp.BACKEND_METAL
    assert choice.pin.assets[0].name == "llama-b13079-bin-macos-arm64.tar.gz"


def test_intel_mac_is_refused_with_build_hint():
    choice = select(system="darwin", machine="x86_64", glibc=None)
    assert not choice.ok and "evaruntime runtime build" in choice.reason


def test_mac_rejects_cuda_backend():
    choice = select(system="darwin", machine="arm64", requested=rp.BACKEND_CUDA_13)
    assert not choice.ok and "metal" in choice.reason


# ── Linux NVIDIA, règle auto ──────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("driver", "caps", "expected"),
    [
        (580, ((8, 9),), rp.BACKEND_CUDA_13),
        (590, ((7, 5), (12, 0)), rp.BACKEND_CUDA_13),
        (580, ((7, 0),), rp.BACKEND_CUDA_12),          # Volta : hors CUDA 13
        (580, ((8, 6), (6, 1)), rp.BACKEND_CUDA_12),   # un seul GPU ancien suffit
        (580, (), rp.BACKEND_CUDA_12),                 # capacité inconnue : prudence
        (575, ((8, 9),), rp.BACKEND_CUDA_12),
        (570, ((5, 2),), rp.BACKEND_CUDA_12),
    ],
)
def test_auto_nvidia_matrix(driver, caps, expected):
    choice = select(driver_major=driver, compute_capabilities=caps)
    assert choice.ok, choice.reason
    assert choice.pin.backend == expected
    assert choice.pin.arch == rp.ARCH_X64


def test_auto_arm64_nvidia_gets_cuda13_arm64():
    choice = select(machine="aarch64", driver_major=580, compute_capabilities=((9, 0),))
    assert choice.ok and choice.pin.backend == rp.BACKEND_CUDA_13 and choice.pin.arch == rp.ARCH_ARM64


def test_auto_arm64_old_driver_has_no_cuda12_build():
    choice = select(machine="aarch64", driver_major=575, compute_capabilities=((8, 7),))
    assert not choice.ok and "runtime build" in choice.reason


def test_too_old_driver_is_refused():
    choice = select(driver_major=560, compute_capabilities=((8, 9),))
    assert not choice.ok
    assert "560" in choice.reason and "evaruntime runtime build" in choice.reason


def test_broken_nvidia_smi_never_falls_back_to_cpu():
    choice = select(gpu_probe_failed=True, allow_no_gpu=True)
    assert not choice.ok and "nvidia-smi" in choice.reason


def test_no_gpu_without_waiver_is_refused():
    choice = select()
    assert not choice.ok and "ALLOW_NO_GPU" in choice.reason


def test_no_gpu_with_waiver_gets_cpu():
    choice = select(allow_no_gpu=True, glibc=JAMMY)
    assert choice.ok and choice.pin.backend == rp.BACKEND_CPU and choice.pin.arch == rp.ARCH_X64


def test_cpu_arm64_needs_noble_glibc():
    assert select(machine="arm64", allow_no_gpu=True, glibc=NOBLE).ok
    refused = select(machine="arm64", allow_no_gpu=True, glibc=JAMMY)
    assert not refused.ok and "glibc 2.35" in refused.reason


# ── glibc et architectures ────────────────────────────────────────────────────

def test_cuda_needs_noble_glibc():
    choice = select(driver_major=580, compute_capabilities=((8, 9),), glibc=JAMMY)
    assert not choice.ok and "2.39" in choice.reason and "runtime build" in choice.reason


def test_musl_host_is_refused():
    choice = select(driver_major=580, compute_capabilities=((8, 9),), glibc=None)
    assert not choice.ok and "musl" in choice.reason


def test_unknown_arch_is_refused():
    choice = select(machine="riscv64", allow_no_gpu=True)
    assert not choice.ok and "runtime build" in choice.reason


# ── --backend explicite ───────────────────────────────────────────────────────

def test_explicit_cuda13_on_pascal_suggests_cuda12():
    choice = select(driver_major=580, compute_capabilities=((6, 1),), requested=rp.BACKEND_CUDA_13)
    assert not choice.ok and "cuda-12.8" in choice.reason and "6.1" in choice.reason


def test_explicit_cuda_without_gpu_is_refused():
    choice = select(requested=rp.BACKEND_CUDA_12)
    assert not choice.ok and "GPU NVIDIA visible" in choice.reason


def test_explicit_cuda13_on_old_driver_is_refused():
    choice = select(driver_major=575, compute_capabilities=((8, 9),), requested=rp.BACKEND_CUDA_13)
    assert not choice.ok and "580" in choice.reason


def test_explicit_vulkan_and_cpu_need_no_nvidia():
    vulkan = select(requested=rp.BACKEND_VULKAN, glibc=JAMMY)
    cpu = select(requested=rp.BACKEND_CPU, glibc=JAMMY)
    assert vulkan.ok and vulkan.pin.backend == rp.BACKEND_VULKAN
    assert cpu.ok and cpu.pin.backend == rp.BACKEND_CPU


def test_explicit_metal_on_linux_is_refused():
    choice = select(requested=rp.BACKEND_METAL, allow_no_gpu=True)
    assert not choice.ok and "runtime build" in choice.reason


def test_only_refusals_a_local_build_lifts_are_buildable():
    """`setup` propose la compilation sur `buildable` : jamais pour un pilote cassé ou un GPU absent."""
    assert select(driver_major=550).buildable                      # pilote trop ancien
    assert select(driver_major=580, glibc=JAMMY).buildable         # Ubuntu 22.04
    assert select(system="darwin", machine="x86_64", glibc=None).buildable
    assert not select(driver_major=580).buildable                  # binaire officiel retenu
    assert select(driver_major=580).ok
    assert not select(driver_major=None).buildable                 # aucun GPU : rien à compiler
    assert not select(gpu_probe_failed=True).buildable             # pilote cassé : à réparer


def test_unknown_backend_is_refused():
    choice = select(requested="rocm")
    assert not choice.ok and "rocm" in choice.reason


# ── Analyse des faits d'hôte ──────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("machine", "arch"),
    [("x86_64", "x64"), ("AMD64", "x64"), ("aarch64", "arm64"), ("arm64", "arm64"), ("ppc64le", None), ("", None)],
)
def test_normalize_arch(machine, arch):
    assert rp.normalize_arch(machine) == arch


def test_parsers():
    assert rp.parse_driver_major("580.65.06") == 580
    assert rp.parse_driver_major("") is None
    assert rp.parse_version_pair("glibc 2.39") == (2, 39)
    assert rp.parse_version_pair("12.0") == (12, 0)
    assert rp.parse_version_pair(None) is None
