"""
Parcours « premier token » (`bootstrap/quickstart.py`) : runtime, modèle, utilisateur.

Aucun test ne touche le réseau ni un chemin réel : les archives sont fabriquées
dans `tmp_path`, le transport est injecté, l'API d'administration est un
`httpx.MockTransport`. Le binaire synthétique est un vrai script exécutable : la
sonde est donc la vraie (`run_probe`), ce qui vérifie au passage
que l'installation rend `llama-server` exécutable (l'extraction pose 0644).

Chaque test d'absence (« rien n'est extrait », « pas de PATCH », « pas de clé »)
s'appuie sur un contrôle positif qui prouve que la même sonde voit l'événement
quand il a lieu.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import stat
import tarfile
import threading
import time
from pathlib import Path

import httpx
import pytest

from bootstrap import catalog as catalog_mod
from bootstrap import quickstart as qs
from bootstrap import runtime_installer
from bootstrap import runtime_pins as rp

GOOD_VERSION = f"version: 1.1.1-dev (build {rp.RELEASE_BUILD}, commit {rp.RELEASE_COMMIT[:9]})"


# ── Archives synthétiques ─────────────────────────────────────────────────────

# Un périphérique de chaque sorte : le même binaire synthétique sert tous les backends.
ALL_DEVICES = (
    "Available devices:\n"
    "  CUDA0: NVIDIA L40S (45589 MiB, 45101 MiB free)\n"
    "  Vulkan0: NVIDIA L40S (45589 MiB, 45101 MiB free)\n"
    "  MTL0: Apple M5 Pro (18186 MiB, 18185 MiB free)\n"
)
NO_DEVICE = "Available devices:\n  (none)\n"


def _script(version_line: str, devices: str = ALL_DEVICES) -> bytes:
    return (
        '#!/bin/sh\n'
        f'if [ "$1" = "--list-devices" ]; then printf \'%s\' \'{devices}\'; exit 0; fi\n'
        f'echo "{version_line}"\necho "built with test-cc" >&2\n'
    ).encode()


def make_tarball(top: str, files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        directory = tarfile.TarInfo(top)
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        tar.addfile(directory)
        for name, data in files.items():
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size = len(data)
            info.mode = 0o755 if name == "llama-server" else 0o644
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def asset_for(name: str, data: bytes, *, sha: str | None = None) -> rp.Asset:
    return rp.Asset(name=name, size=len(data), sha256=sha or hashlib.sha256(data).hexdigest())


class FakeTransport:
    """Transport de `runtime_installer` : sert des octets par nom d'archive, compte les appels."""

    def __init__(self, bodies: dict[str, bytes], *, truncate: dict[str, int] | None = None) -> None:
        self.bodies = bodies
        self.truncate = truncate or {}
        self.urls: list[str] = []

    async def fetch(self, url: str, destination: Path, *, max_bytes: int) -> int:
        self.urls.append(url)
        name = url.rsplit("/", 1)[-1]
        data = self.bodies[name][: self.truncate.get(name, max_bytes)]
        Path(destination).write_bytes(data)
        return len(data)


def two_archive_pin(version_line: str = GOOD_VERSION, backend: str = rp.BACKEND_CPU, devices: str = ALL_DEVICES):
    main = make_tarball("llama-b13079-bin-test", {
        "llama-server": _script(version_line, devices),
        "libllama.so": os.urandom(2048),
        "LICENSE": b"MIT\n",
    })
    cudart = make_tarball("cudart-llama-b13079-bin-test", {"libcudart.so.13": os.urandom(4096)})
    bodies = {"llama-test.tar.gz": main, "cudart-test.tar.gz": cudart}
    pin = rp.RuntimePin(
        backend, rp.SYSTEM_LINUX, rp.ARCH_X64,
        (asset_for("llama-test.tar.gz", main), asset_for("cudart-test.tar.gz", cudart)),
    )
    return pin, bodies


@pytest.fixture
def extract_spy(monkeypatch):
    """Enregistre chaque extraction tout en laissant la vraie fonction travailler."""
    calls: list[Path] = []
    real = runtime_installer.extract_archive

    def spy(archive, destination, *, limits=None):
        calls.append(Path(archive))
        return real(archive, destination, limits=limits)
    monkeypatch.setattr(runtime_installer, "extract_archive", spy)
    return calls


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _leftovers(root: Path) -> list[str]:
    hidden = [p.name for p in root.iterdir() if p.name.startswith(".")]
    releases = root / "releases"
    if releases.is_dir():
        hidden += [p.name for p in releases.iterdir() if p.name.startswith(".")]
    return hidden


# ── Runtime : installation ────────────────────────────────────────────────────

def test_install_flattens_both_archives_and_switches_current(tmp_path, extract_spy):
    pin, bodies = two_archive_pin()
    transport = FakeTransport(bodies)
    root = tmp_path / "llama.cpp"

    outcome = qs.install_prebuilt(pin, root, probe=qs.run_probe, transport=transport)

    release = root / "releases" / "b13079-cpu"
    assert outcome.release == release and outcome.installed and outcome.switched
    assert outcome.version == GOOD_VERSION
    assert sorted(p.name for p in release.iterdir()) == ["LICENSE", "libcudart.so.13", "libllama.so", "llama-server"]
    current = root / "current"
    assert current.is_symlink() and os.readlink(current) == "releases/b13079-cpu"
    assert _mode(release / "llama-server") == 0o755
    assert _mode(release) == 0o755 and _mode(root / "releases") == 0o755
    assert _mode(release / "libllama.so") == 0o644
    assert len(extract_spy) == 2
    assert _leftovers(root) == []
    assert qs.run_probe(root / "current" / "llama-server", "--version")[1].startswith(GOOD_VERSION)


def test_install_is_idempotent(tmp_path, extract_spy):
    pin, bodies = two_archive_pin()
    transport = FakeTransport(bodies)
    root = tmp_path / "llama.cpp"
    qs.install_prebuilt(pin, root, probe=qs.run_probe, transport=transport)
    assert len(transport.urls) == 2 and len(extract_spy) == 2

    again = qs.install_prebuilt(pin, root, probe=qs.run_probe, transport=transport)

    assert not again.installed and not again.switched
    assert len(transport.urls) == 2 and len(extract_spy) == 2


def test_switch_keeps_previous_release(tmp_path):
    root = tmp_path / "llama.cpp"
    cpu_pin, cpu_bodies = two_archive_pin(backend=rp.BACKEND_CPU)
    vulkan_pin, vulkan_bodies = two_archive_pin(backend=rp.BACKEND_VULKAN)
    qs.install_prebuilt(cpu_pin, root, probe=qs.run_probe, transport=FakeTransport(cpu_bodies))
    qs.install_prebuilt(vulkan_pin, root, probe=qs.run_probe, transport=FakeTransport(vulkan_bodies))
    assert os.readlink(root / "current") == "releases/b13079-vulkan"
    assert (root / "releases" / "b13079-cpu" / "llama-server").is_file()

    silent = FakeTransport({})
    back = qs.install_prebuilt(cpu_pin, root, probe=qs.run_probe, transport=silent)

    assert back.switched and not back.installed and silent.urls == []
    assert os.readlink(root / "current") == "releases/b13079-cpu"


def test_sha_mismatch_refuses_before_extraction(tmp_path, extract_spy):
    pin, bodies = two_archive_pin()
    bad = rp.Asset(pin.assets[1].name, pin.assets[1].size, "0" * 64)
    pin = rp.RuntimePin(pin.backend, pin.system, pin.arch, (pin.assets[0], bad))
    root = tmp_path / "llama.cpp"

    with pytest.raises(qs.QuickstartError, match="rien n'a été extrait"):
        qs.install_prebuilt(pin, root, probe=qs.run_probe, transport=FakeTransport(bodies))

    assert extract_spy == []                # contrôle positif : test_install_flattens… en voit 2
    assert not (root / "current").exists() and not (root / "current").is_symlink()
    assert list((root / "releases").iterdir()) == []
    assert _leftovers(root) == []


def test_truncated_download_refuses_before_extraction(tmp_path, extract_spy):
    pin, bodies = two_archive_pin()
    transport = FakeTransport(bodies, truncate={"llama-test.tar.gz": 100})
    with pytest.raises(qs.QuickstartError, match="100 octets reçus"):
        qs.install_prebuilt(pin, tmp_path / "rt", probe=qs.run_probe, transport=transport)
    assert extract_spy == []


def test_release_reporting_build_1_is_refused_and_current_untouched(tmp_path):
    root = tmp_path / "llama.cpp"
    good, good_bodies = two_archive_pin(backend=rp.BACKEND_CPU)
    qs.install_prebuilt(good, root, probe=qs.run_probe, transport=FakeTransport(good_bodies))
    shallow, bodies = two_archive_pin("version: 1.1.1-dev (build 1, commit b8d5e84)", backend=rp.BACKEND_VULKAN)

    with pytest.raises(qs.QuickstartError, match="clone git superficiel"):
        qs.install_prebuilt(shallow, root, probe=qs.run_probe, transport=FakeTransport(bodies))

    assert os.readlink(root / "current") == "releases/b13079-cpu"
    assert not (root / "releases" / "b13079-vulkan").exists()
    assert _leftovers(root) == []


def test_broken_existing_release_is_replaced(tmp_path):
    root = tmp_path / "llama.cpp"
    stale = root / "releases" / "b13079-cpu"
    stale.mkdir(parents=True)
    (stale / "llama-server").write_bytes(_script("version: 1.0.0 (build 12000, commit deadbeef)"))
    os.chmod(stale / "llama-server", 0o755)
    pin, bodies = two_archive_pin()

    outcome = qs.install_prebuilt(pin, root, probe=qs.run_probe, transport=FakeTransport(bodies))

    assert outcome.installed and outcome.version == GOOD_VERSION
    assert (stale / "libcudart.so.13").is_file()
    assert _leftovers(root) == []


def test_staged_bytes_follow_the_archives_of_the_running_install_only(tmp_path):
    """L'avancement affiché par `setup` : octets reçus par CETTE installation, rien d'autre."""
    root = tmp_path / "llama.cpp"
    stale = root / f"{qs.STAGING_PREFIX}tuee"                # reste d'une exécution tuée
    stale.mkdir(parents=True)
    (stale / "ancienne.tar.gz").write_bytes(b"x" * 999)
    ignore = qs.staging_names(root)
    pin, bodies = two_archive_pin()
    seen: list[int] = []

    class Watching(FakeTransport):
        async def fetch(self, url, destination, *, max_bytes):
            seen.append(qs.staged_bytes(root, ignore))
            return await super().fetch(url, destination, max_bytes=max_bytes)

    qs.install_prebuilt(pin, root, probe=qs.run_probe, transport=Watching(bodies))

    assert seen == [0, pin.assets[0].size], "la seconde archive part quand la première est reçue"
    assert qs.staged_bytes(root, ignore) == 0, "répertoire de téléchargement retiré après installation"
    assert qs.staged_bytes(root) == 999                      # contrôle : sans `ignore`, le reste compterait
    assert qs.staged_bytes(tmp_path / "absent") == 0 and qs.staging_names(tmp_path / "absent") == frozenset()


def test_current_that_is_a_directory_is_not_replaced(tmp_path):
    root = tmp_path / "llama.cpp"
    (root / "current").mkdir(parents=True)
    pin, bodies = two_archive_pin()
    transport = FakeTransport(bodies)
    with pytest.raises(qs.QuickstartError, match="n'est pas un lien symbolique"):
        qs.install_prebuilt(pin, root, probe=qs.run_probe, transport=transport)
    assert transport.urls == []


def test_same_name_in_both_archives_is_refused(tmp_path):
    first = make_tarball("a", {"llama-server": _script(GOOD_VERSION)})
    second = make_tarball("b", {"llama-server": _script(GOOD_VERSION)})
    pin = rp.RuntimePin(
        rp.BACKEND_CPU, rp.SYSTEM_LINUX, rp.ARCH_X64,
        (asset_for("a.tar.gz", first), asset_for("b.tar.gz", second)),
    )
    transport = FakeTransport({"a.tar.gz": first, "b.tar.gz": second})
    with pytest.raises(qs.QuickstartError, match="deux archives"):
        qs.install_prebuilt(pin, tmp_path / "rt", probe=qs.run_probe, transport=transport)
    assert not (tmp_path / "rt" / "current").is_symlink()


def test_identical_license_files_in_paired_archives_are_allowed(tmp_path):
    first = make_tarball("a", {
        "llama-server": _script(GOOD_VERSION),
        "LICENSE": b"MIT\n",
        "LICENSE.txt": b"MIT\n",
    })
    second = make_tarball("b", {
        "libcudart.so.13": os.urandom(128),
        "LICENSE": b"MIT\n",
        "LICENSE.txt": b"MIT\n",
    })
    pin = rp.RuntimePin(
        rp.BACKEND_CPU, rp.SYSTEM_LINUX, rp.ARCH_X64,
        (asset_for("a.tar.gz", first), asset_for("b.tar.gz", second)),
    )
    outcome = qs.install_prebuilt(
        pin, tmp_path / "rt", probe=qs.run_probe, transport=FakeTransport({"a.tar.gz": first, "b.tar.gz": second}),
    )
    assert outcome.installed and outcome.switched
    assert (outcome.release / "LICENSE").read_bytes() == b"MIT\n"
    assert (outcome.release / "LICENSE.txt").read_bytes() == b"MIT\n"
    assert (outcome.release / "libcudart.so.13").is_file()


def test_differing_license_files_in_paired_archives_are_refused(tmp_path):
    first = make_tarball("a", {"llama-server": _script(GOOD_VERSION), "LICENSE": b"MIT\n"})
    second = make_tarball("b", {"libcudart.so.13": os.urandom(128), "LICENSE": b"Apache-2.0\n"})
    pin = rp.RuntimePin(
        rp.BACKEND_CPU, rp.SYSTEM_LINUX, rp.ARCH_X64,
        (asset_for("a.tar.gz", first), asset_for("b.tar.gz", second)),
    )
    with pytest.raises(qs.QuickstartError, match="deux archives"):
        qs.install_prebuilt(
            pin, tmp_path / "rt", probe=qs.run_probe,
            transport=FakeTransport({"a.tar.gz": first, "b.tar.gz": second}),
        )
    assert not (tmp_path / "rt" / "current").is_symlink()


# ── Runtime : version et plancher ─────────────────────────────────────────────

def _release_with(tmp_path: Path, output: str) -> tuple[Path, object]:
    release = tmp_path / "rel"
    release.mkdir()
    (release / "llama-server").write_bytes(b"")
    return release, (lambda _binary, _option: (0, output))


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ("version: 1.1.1-dev (build 1, commit b8d5e84)", "clone git superficiel"),
        ("version: 1.1.1-dev (build 13078, commit b8d5e8434)", "13078"),
        ("version: 1.1.1-dev (build 13079, commit 0123456)", "0123456"),
        ("dyld: Library not loaded: libcudart.so.13", "runtime build"),
    ],
)
def test_verify_release_refusals(tmp_path, output, message):
    release, probe = _release_with(tmp_path, output)
    with pytest.raises(qs.QuickstartError, match=message):
        qs.verify_release(release, probe, rp.BACKEND_CPU)


def test_verify_release_accepts_pinned_build(tmp_path):
    release, probe = _release_with(tmp_path, f"ggml_metal_init: ok\n{GOOD_VERSION}\nbuilt with clang")
    assert qs.verify_release(release, probe, rp.BACKEND_CPU) == GOOD_VERSION


def test_verify_release_refuses_symlinked_binary(tmp_path):
    release = tmp_path / "rel"
    release.mkdir()
    (tmp_path / "elsewhere").write_bytes(b"")
    (release / "llama-server").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(qs.QuickstartError, match="fichier ordinaire"):
        qs.verify_release(release, lambda _b, _o: (0, GOOD_VERSION), rp.BACKEND_CPU)


# ── Runtime : périphériques du backend ────────────────────────────────────────

# Sortie réelle du binaire officiel b13079 macOS (Apple M5 Pro), relevée sur l'hôte du lead.
METAL_OUTPUT = (
    "Available devices:\n"
    "  MTL0: Apple M5 Pro (18186 MiB, 18185 MiB free)\n"
    "  BLAS: Accelerate (0 MiB, 0 MiB free)\n"
)
# Format de common_print_available_devices au tag épinglé, précédé des journaux
# ggml (stderr fusionné) qui ne doivent pas être pris pour des périphériques.
CUDA_OUTPUT = (
    "load_backend: loaded CUDA backend from /opt/llama.cpp/current/libggml-cuda.so\n"
    "ggml_cuda_init: found 2 CUDA devices (Total VRAM: 48160 MiB):\n"
    "  Device 0: NVIDIA GeForce RTX 4090, compute capability 8.9, VMM: yes, VRAM: 24080 MiB\n"
    "  Device 1: NVIDIA GeForce RTX 4090, compute capability 8.9, VMM: yes, VRAM: 24080 MiB\n"
    "Available devices:\n"
    "  CUDA0: NVIDIA GeForce RTX 4090 (24080 MiB, 23664 MiB free)\n"
    "  CUDA1: NVIDIA GeForce RTX 4090 (24080 MiB, 23950 MiB free)\n"
)
VULKAN_OUTPUT = (
    "ggml_vulkan: Found 1 Vulkan devices:\n"
    "ggml_vulkan: 0 = AMD Radeon RX 7900 XTX (RADV NAVI31) (radv) | uma: 0 | fp16: 1 | bf16: 0\n"
    "Available devices:\n"
    "  Vulkan0: AMD Radeon RX 7900 XTX (RADV NAVI31) (24560 MiB, 24000 MiB free)\n"
)
# libcudart absente : le backend CUDA ne se charge pas, llama.cpp retomberait sur le CPU.
CPU_FALLBACK_OUTPUT = (
    "load_backend: failed to load /opt/llama.cpp/current/libggml-cuda.so: "
    "libcudart.so.13: cannot open shared object file\n" + NO_DEVICE
)


def _devices_probe(code: int, output: str):
    calls: list[str] = []

    def probe(_binary, option):
        calls.append(option)
        return code, output
    return probe, calls


@pytest.mark.parametrize(
    ("output", "backend", "device"),
    [
        (METAL_OUTPUT, rp.BACKEND_METAL, "MTL0: Apple M5 Pro (18186 MiB, 18185 MiB free)"),
        (CUDA_OUTPUT, rp.BACKEND_CUDA_13, "CUDA0: NVIDIA GeForce RTX 4090 (24080 MiB, 23664 MiB free)"),
        (CUDA_OUTPUT, rp.BACKEND_CUDA_12, "CUDA0: NVIDIA GeForce RTX 4090 (24080 MiB, 23664 MiB free)"),
        (CUDA_OUTPUT, qs.BUILD_CUDA, "CUDA0: NVIDIA GeForce RTX 4090 (24080 MiB, 23664 MiB free)"),
        (VULKAN_OUTPUT, rp.BACKEND_VULKAN,
         "Vulkan0: AMD Radeon RX 7900 XTX (RADV NAVI31) (24560 MiB, 24000 MiB free)"),
    ],
)
def test_device_check_finds_the_backend_device(output, backend, device):
    probe, calls = _devices_probe(0, output)
    assert qs.check_devices(Path("/x/llama-server"), probe, backend) == device
    assert calls == ["--list-devices"]


@pytest.mark.parametrize(
    ("code", "output", "backend", "detail"),
    [
        (0, CPU_FALLBACK_OUTPUT, rp.BACKEND_CUDA_13, "(none)"),             # repli CPU silencieux
        (0, METAL_OUTPUT, rp.BACKEND_VULKAN, "BLAS: Accelerate"),         # BLAS n'est pas un GPU
        (0, CUDA_OUTPUT.replace("CUDA0", "ROCm0").replace("CUDA1", "ROCm1"), rp.BACKEND_CUDA_13, "ROCm0"),
        (0, "", rp.BACKEND_METAL, "aucune sortie"),
        (134, CUDA_OUTPUT, rp.BACKEND_CUDA_13, "code 134"),               # plantage après la liste
    ],
)
def test_device_check_refusals(code, output, backend, detail):
    probe, _calls = _devices_probe(code, output)
    with pytest.raises(qs.QuickstartError) as excinfo:
        qs.check_devices(Path("/x/llama-server"), probe, backend)
    message = str(excinfo.value)
    assert detail in message and "pilote GPU" in message and "evaruntime runtime build" in message


def test_device_check_timeout_is_a_refusal(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\nexec sleep 5\n", encoding="utf-8")
    os.chmod(binary, 0o755)
    probe = lambda b, option: qs.run_probe(b, option, timeout=0.3)  # noqa: E731
    with pytest.raises(qs.QuickstartError, match="n'a pas répondu en 0 s.*runtime build"):
        qs.check_devices(binary, probe, rp.BACKEND_METAL)


def test_cpu_backend_lists_no_device():
    probe, calls = _devices_probe(0, NO_DEVICE)
    assert qs.check_devices(Path("/x/llama-server"), probe, rp.BACKEND_CPU) == ""
    assert calls == []
    gpu_probe, gpu_calls = _devices_probe(0, NO_DEVICE)                     # contrôle positif
    with pytest.raises(qs.QuickstartError):
        qs.check_devices(Path("/x/llama-server"), gpu_probe, rp.BACKEND_METAL)
    assert gpu_calls == ["--list-devices"]


def test_release_without_gpu_device_is_refused_and_current_untouched(tmp_path):
    root = tmp_path / "llama.cpp"
    good, good_bodies = two_archive_pin(backend=rp.BACKEND_CPU, devices=NO_DEVICE)
    qs.install_prebuilt(good, root, probe=qs.run_probe, transport=FakeTransport(good_bodies))
    fallback, bodies = two_archive_pin(backend=rp.BACKEND_VULKAN, devices=NO_DEVICE)

    with pytest.raises(qs.QuickstartError, match="aucun périphérique Vulkan"):
        qs.install_prebuilt(fallback, root, probe=qs.run_probe, transport=FakeTransport(bodies))

    assert os.readlink(root / "current") == "releases/b13079-cpu"
    assert not (root / "releases" / "b13079-vulkan").exists()
    assert _leftovers(root) == []


def test_installed_release_reports_its_device(tmp_path):
    pin, bodies = two_archive_pin(backend=rp.BACKEND_CUDA_13)
    outcome = qs.install_prebuilt(pin, tmp_path / "rt", probe=qs.run_probe, transport=FakeTransport(bodies))
    assert outcome.switched and outcome.version == f"{GOOD_VERSION} · CUDA0: NVIDIA L40S (45589 MiB, 45101 MiB free)"


def test_floor_above_pinned_build_is_refused():
    qs.check_floor(0)
    qs.check_floor(rp.RELEASE_BUILD)
    with pytest.raises(qs.QuickstartError, match="LLAMA_SERVER_MIN_BUILD"):
        qs.check_floor(rp.RELEASE_BUILD + 1)


# ── Runtime : EnvironmentFile ─────────────────────────────────────────────────

ENV_BEFORE = (
    "# Gabarit EVARuntime — commentaire conservé\n"
    "ADMIN_SECRET=ne-pas-toucher-0123456789abcdef0123456789\n"
    "\n"
    "LLAMA_SERVER_BIN=/opt/homebrew/bin/llama-server   \n"
    "GATEWAY_PORT=8000\n"
    "export ODD_KEY=\"valeur avec espaces\"\n"
)


def test_env_rewrite_touches_only_runtime_keys(tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text(ENV_BEFORE, encoding="utf-8")
    os.chmod(env_file, 0o600)
    binary = tmp_path / "Application Support" / "evaruntime" / "llama.cpp" / "current" / "llama-server"

    assert qs.publish_runtime_env(env_file, binary) is True
    after = env_file.read_text(encoding="utf-8").splitlines()
    before = ENV_BEFORE.splitlines()

    changed = [(b, a) for b, a in zip(before, after) if b != a]
    assert changed == [("LLAMA_SERVER_BIN=/opt/homebrew/bin/llama-server   ", f"LLAMA_SERVER_BIN={binary}")]
    appended = after[len(before):]
    assert [line for line in appended if not line.startswith("#") and line] == [
        f"LLAMA_SERVER_MIN_BUILD={rp.RELEASE_BUILD}"
    ]
    assert _mode(env_file) == 0o600

    snapshot = env_file.read_bytes()
    assert qs.publish_runtime_env(env_file, binary) is False
    assert env_file.read_bytes() == snapshot


def test_env_path_with_space_round_trips_through_settings(tmp_path):
    from doctor import load_settings_from_env_file, parse_env_file

    env_file = tmp_path / "env"
    env_file.write_text(
        "ADMIN_SECRET=ne-pas-toucher-0123456789abcdef0123456789\nLLAMA_SERVER_MIN_BUILD=0\n", encoding="utf-8",
    )
    os.chmod(env_file, 0o600)
    binary = tmp_path / "Application Support" / "llama.cpp" / "current" / "llama-server"
    qs.publish_runtime_env(env_file, binary)

    assert parse_env_file(env_file)["LLAMA_SERVER_BIN"] == str(binary)
    loaded = load_settings_from_env_file(env_file)
    assert Path(loaded.llama_server_bin) == binary
    assert loaded.llama_server_min_build == rp.RELEASE_BUILD


@pytest.mark.parametrize("bad", ["/opt/a\tb/llama-server", "/opt/a#b/llama-server", "/opt/a\nb"])
def test_env_rewrite_still_refuses_unsafe_paths(tmp_path, bad):
    env_file = tmp_path / "env"
    env_file.write_text(ENV_BEFORE, encoding="utf-8")
    os.chmod(env_file, 0o600)
    with pytest.raises(qs.QuickstartError, match="caractère non sûr"):
        qs.publish_runtime_env(env_file, Path(bad))
    assert env_file.read_text(encoding="utf-8") == ENV_BEFORE
    assert qs.publish_runtime_env(env_file, Path("/opt/a b/llama-server"))      # contrôle positif


# ── Runtime : compilation locale ──────────────────────────────────────────────

def test_cmake_args_pin_the_build_number():
    args = qs.cmake_configure_args(qs.BUILD_METAL, ["-DX=1"])
    assert f"-DLLAMA_BUILD_NUMBER={rp.RELEASE_BUILD}" in args
    assert f"-DLLAMA_BUILD_COMMIT={rp.RELEASE_COMMIT[:9]}" in args
    assert "-DGGML_METAL=ON" in args and "-DGGML_CUDA=ON" not in args
    assert "-DLLAMA_USE_PREBUILT_UI=OFF" in args and "-DBUILD_SHARED_LIBS=OFF" in args
    assert args[-1] == "-DX=1"
    assert "-DGGML_CUDA=ON" in qs.cmake_configure_args(qs.BUILD_CUDA)
    cpu = qs.cmake_configure_args(qs.BUILD_CPU)
    assert not any(a.startswith(("-DGGML_CUDA", "-DGGML_METAL")) for a in cpu)


class FakeRunner:
    """Simule git et cmake : le « build » pose un llama-server qui répond `version_line`."""

    def __init__(
        self, *, head: str = rp.RELEASE_COMMIT, version_line: str = GOOD_VERSION, devices: str = ALL_DEVICES,
    ) -> None:
        self.head = head
        self.version_line = version_line
        self.devices = devices
        self.commands: list[list[str]] = []

    def __call__(self, command, **kwargs):
        import subprocess
        self.commands.append(list(command))
        stdout = b""
        if command[:2] == ["git", "clone"]:
            source = Path(command[-1])
            (source / ".git").mkdir(parents=True)
            (source / "LICENSE").write_text("MIT\n")
        elif command[:2] == ["git", "-C"]:
            stdout = (self.head + "\n").encode()
        elif command[:2] == ["cmake", "--build"]:
            binary = Path(command[2]) / "bin" / "llama-server"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(_script(self.version_line, self.devices))
            os.chmod(binary, 0o700)
        return subprocess.CompletedProcess(command, 0, stdout=stdout)


def test_build_from_source_installs_like_a_release(tmp_path):
    root = tmp_path / "llama.cpp"
    runner = FakeRunner()

    outcome = qs.build_from_source(root, qs.BUILD_METAL, probe=qs.run_probe, run=runner, jobs=2)

    clone = runner.commands[0]
    assert clone[:6] == ["git", "clone", "--depth", "1", "--branch", rp.RELEASE_TAG]
    configure = next(c for c in runner.commands if c[:2] == ["cmake", "-S"])
    assert f"-DLLAMA_BUILD_NUMBER={rp.RELEASE_BUILD}" in configure
    build = next(c for c in runner.commands if c[:2] == ["cmake", "--build"])
    assert build[build.index("--target") + 1] == "llama-server"
    assert outcome.release.name == "b13079-metal-local" and outcome.installed and outcome.switched
    assert os.readlink(root / "current") == "releases/b13079-metal-local"
    assert _mode(outcome.release / "llama-server") == 0o755
    assert (outcome.release / "LICENSE").is_file()
    assert not (root / f".src-{rp.RELEASE_TAG}").exists()

    again = qs.build_from_source(root, qs.BUILD_METAL, probe=qs.run_probe, run=FakeRunner())
    assert not again.installed and not again.switched


def test_build_refuses_a_tag_that_moved(tmp_path):
    runner = FakeRunner(head="f" * 40)
    with pytest.raises(qs.QuickstartError, match="commit épinglé"):
        qs.build_from_source(tmp_path / "rt", qs.BUILD_CPU, probe=qs.run_probe, run=runner)
    assert not any(c[0] == "cmake" for c in runner.commands)
    assert any(c[:2] == ["git", "-C"] for c in runner.commands)       # contrôle positif


def test_build_without_injected_number_is_refused(tmp_path):
    runner = FakeRunner(version_line="version: 1.1.1-dev (build 1, commit b8d5e84)")
    with pytest.raises(qs.QuickstartError, match="clone git superficiel"):
        qs.build_from_source(tmp_path / "rt", qs.BUILD_CPU, probe=qs.run_probe, run=runner)
    assert not (tmp_path / "rt" / "current").is_symlink()


def test_local_build_without_gpu_device_is_refused(tmp_path):
    root = tmp_path / "rt"
    with pytest.raises(qs.QuickstartError, match="aucun périphérique MTL"):
        qs.build_from_source(root, qs.BUILD_METAL, probe=qs.run_probe, run=FakeRunner(devices=NO_DEVICE))
    assert not (root / "current").is_symlink()
    assert not (root / "releases" / "b13079-metal-local").exists()
    cpu = qs.build_from_source(root, qs.BUILD_CPU, probe=qs.run_probe, run=FakeRunner(devices=NO_DEVICE))
    assert cpu.switched                                                     # contrôle positif : CPU sans GPU


def test_build_from_source_caps_default_jobs_and_honors_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    runner_default = FakeRunner()
    qs.build_from_source(tmp_path / "rt1", qs.BUILD_CPU, probe=qs.run_probe, run=runner_default)
    build_default = next(c for c in runner_default.commands if c[:2] == ["cmake", "--build"])
    assert build_default[build_default.index("-j") + 1] == str(qs.DEFAULT_MAX_BUILD_JOBS)

    runner_explicit = FakeRunner()
    qs.build_from_source(tmp_path / "rt2", qs.BUILD_CPU, probe=qs.run_probe, run=runner_explicit, jobs=16)
    build_explicit = next(c for c in runner_explicit.commands if c[:2] == ["cmake", "--build"])
    assert build_explicit[build_explicit.index("-j") + 1] == "16"


def test_build_backend_for_handles_intel_and_apple_silicon_mac():
    assert qs.build_backend_for(_host(system="darwin", machine="arm64", driver_major=None)) == qs.BUILD_METAL
    assert qs.build_backend_for(_host(system="darwin", machine="x86_64", driver_major=None)) == qs.BUILD_CPU
    assert qs.build_backend_for(_host(system="linux", machine="x86_64", driver_major=580)) == qs.BUILD_CUDA
    assert qs.build_backend_for(_host(system="linux", machine="x86_64", driver_major=None)) == qs.BUILD_CPU


def test_unified_memory_gpu_gets_the_official_arm64_cuda_binary():
    """Lenovo PGX / GB10 : `nvidia-smi` sans `memory.total` — setup y voyait « aucun GPU NVIDIA »."""
    from tests.test_bootstrap_inventory import NVIDIA_CSV_GB10, raw_host
    profile = qs.inventory.collect_hardware(raw=raw_host(
        machine="aarch64",
        nvidia=qs.inventory.NvidiaSmiProbe(qs.inventory.NVIDIA_OK, stdout=NVIDIA_CSV_GB10),
        env={"CUDA_VISIBLE_DEVICES": "0"},
    ))
    host = qs.facts_from_profile(profile, system="Linux", glibc=(2, 39))

    assert host.unified_memory and host.driver_major == 580 and host.compute_capabilities == ((12, 1),)
    assert host.vram_total_bytes == host.ram_total_bytes
    assert "NVIDIA GB10" in host.summary() and "mémoire unifiée" in host.summary()
    selection = qs.select_for_host(host, "auto", allow_no_gpu=False)
    assert selection.ok and (selection.pin.backend, selection.pin.arch) == ("cuda-13.5", "arm64")
    # Le budget du service borne toujours la recommandation ; la mémoire de l'hôte ne le gonfle pas.
    assert qs.vram_budget_gb(host, service_budget_gb=43.6, overhead_gb=2.0) == 43.6


def test_detect_host_passes_cuda_visible_devices_to_inventory(tmp_path, monkeypatch):
    captured: list[qs.inventory.InventoryOptions] = []

    def fake_collect(*, raw=None, options=None):
        captured.append(options)
        return qs.inventory.HardwareProfile(
            os="linux", os_version="24.04", arch="x86_64", cpu_model="x", cpu_flags=(),
            ram_total_bytes=16 * 1024 ** 3, ram_available_bytes=8 * 1024 ** 3,
            disk_available_bytes=100 * 1024 ** 3, disk_path=str(tmp_path),
            gpus=(), backend_candidates=("cpu",),
        )

    monkeypatch.setattr(qs.inventory, "collect_hardware", fake_collect)
    qs.detect_host(tmp_path, cuda_visible_devices="1,2")
    qs.detect_host(tmp_path)
    qs.detect_host(tmp_path, cuda_visible_devices="   ")
    assert captured[0].env is not None and captured[0].env["CUDA_VISIBLE_DEVICES"] == "1,2"
    assert captured[1].env is None
    assert captured[2].env is None


# ── Runtime : `current` déjà en place (COR-034) ───────────────────────────────

def place_release(root: Path, name: str, script: bytes, *, current: bool = True) -> Path:
    release = root / "releases" / name
    release.mkdir(parents=True)
    (release / "llama-server").write_bytes(script)
    os.chmod(release / "llama-server", 0o755)
    if current:
        (root / "current").symlink_to(f"releases/{name}")
    return release


def test_current_local_build_is_kept(tmp_path):
    root = tmp_path / "rt"
    release = place_release(root, "b13079-cuda-local", _script(GOOD_VERSION))
    kept = qs.current_release(root, qs.run_probe)
    assert kept is not None and kept.release == release.resolve()
    assert not kept.installed and not kept.switched
    assert kept.version == f"{GOOD_VERSION} · CUDA0: NVIDIA L40S (45589 MiB, 45101 MiB free)"


@pytest.mark.parametrize(
    ("name", "script"),
    [
        ("b13079-cuda-local", _script(GOOD_VERSION, NO_DEVICE)),             # repli CPU
        ("b13079-metal", _script("version: 1.1.1-dev (build 1, commit b8d5e84)")),
        ("b12000-cuda-local", _script(GOOD_VERSION)),                        # autre tag
        ("b13079-rocm-local", _script(GOOD_VERSION)),                        # backend inconnu
    ],
)
def test_current_that_fails_verification_is_not_kept(tmp_path, name, script):
    root = tmp_path / "rt"
    place_release(root, name, script)
    assert qs.current_release(root, qs.run_probe) is None


def test_no_current_means_nothing_to_keep(tmp_path):
    root = tmp_path / "rt"
    assert qs.current_release(root, qs.run_probe) is None
    place_release(root, "b13079-cpu", _script(GOOD_VERSION), current=False)
    assert qs.current_release(root, qs.run_probe) is None


def test_build_prerequisites_give_exact_hints(tmp_path):
    def nothing(_name):
        return None

    mac = qs.build_prerequisites(qs.BUILD_METAL, system="darwin", which=nothing, xcode_ready=lambda: False)
    text = "\n".join(mac.missing)
    assert "xcode-select --install" in text and "brew install cmake" in text

    linux = qs.build_prerequisites(qs.BUILD_CUDA, system="linux", which=nothing, cuda_default=tmp_path / "nvcc")
    text = "\n".join(linux.missing)
    assert "apt-get install -y cmake" in text and "build-essential" in text and "nvcc" in text

    def everything(name):
        return f"/usr/bin/{name}"
    ready = qs.build_prerequisites(qs.BUILD_CUDA, system="linux", which=everything)
    assert ready.missing == () and ready.cmake_args == ("-DCMAKE_CUDA_COMPILER=/usr/bin/nvcc",)


# ── Modèles : budget et recommandation ────────────────────────────────────────

def _host(**overrides) -> qs.HostFacts:
    base = dict(
        system="linux", machine="x86_64", glibc=(2, 39), driver_major=580, compute_capabilities=((8, 9),),
        gpu_probe_failed=False, gpu_names=("GPU",), vram_total_bytes=0, ram_total_bytes=64 * 1024 ** 3,
    )
    base.update(overrides)
    return qs.HostFacts(**base)


def _eligible(catalog):
    return [e for e in catalog.plannable_entries() if e.license.permissive]


def test_recommendation_adds_no_margin_over_the_catalog_estimate():
    catalog = catalog_mod.load_catalog()
    eligible = _eligible(catalog)
    assert len(eligible) >= 2
    for entry in eligible:
        chosen = qs.recommend_model(catalog, entry.resources.initial_vram_gb)
        assert chosen is not None
        assert chosen.resources.initial_vram_gb == entry.resources.initial_vram_gb


def test_recommendation_is_the_largest_that_fits():
    catalog = catalog_mod.load_catalog()
    eligible = _eligible(catalog)
    for budget in (0.5, 4.0, 5.6, 8.0, 20.8, 30.0, 45.6, 1000.0):
        fitting = [e for e in eligible if e.resources.initial_vram_gb <= budget]
        chosen = qs.recommend_model(catalog, budget)
        if not fitting:
            assert chosen is None
            continue
        assert chosen.resources.initial_vram_gb == max(e.resources.initial_vram_gb for e in fitting)


def test_cpu_recommendation_is_the_smallest():
    catalog = catalog_mod.load_catalog()
    eligible = _eligible(catalog)
    smallest = qs.recommend_model(catalog, 1000.0, smallest=True)
    largest = qs.recommend_model(catalog, 1000.0)
    assert smallest.resources.initial_vram_gb == min(e.resources.initial_vram_gb for e in eligible)
    assert largest.resources.initial_vram_gb > smallest.resources.initial_vram_gb


def test_budget_is_bounded_by_visible_vram():
    host = _host(vram_total_bytes=24 * 1024 ** 3)
    assert qs.vram_budget_gb(host, service_budget_gb=45.6, overhead_gb=2.0) == pytest.approx(22.0)
    assert qs.vram_budget_gb(host, service_budget_gb=20.8, overhead_gb=2.0) == pytest.approx(20.8)
    cpu = _host(driver_major=None, gpu_names=(), ram_total_bytes=16 * 1024 ** 3)
    assert qs.vram_budget_gb(cpu, service_budget_gb=45.6, overhead_gb=2.0) == pytest.approx(8.0)
    mac = _host(system="darwin", machine="arm64", driver_major=None, gpu_names=())
    assert qs.vram_budget_gb(mac, service_budget_gb=13.6, overhead_gb=2.0) == pytest.approx(13.6)


def test_registry_entry_is_disabled_and_confined(tmp_path):
    catalog = catalog_mod.load_catalog()
    entry = _eligible(catalog)[0]
    models = tmp_path / "models"
    body = qs.registry_entry_for(entry, models, [str(models)])
    assert body["enabled"] is False and body["id"] == entry.id
    assert Path(body["path"]).parent == models.resolve()
    assert len(body["description"]) <= 200
    with pytest.raises(qs.QuickstartError, match="hors des racines"):
        qs.registry_entry_for(entry, models, [str(tmp_path / "ailleurs")])


# ── API d'administration : activation prouvée ─────────────────────────────────

SECRET = "secret-admin-de-test-0123456789abcdef"


class FakeGateway:
    """Gateway simulée : enregistre chaque appel, rend un état configurable."""

    def __init__(self, models=None, users=()) -> None:
        self.models = list(models or [])
        self.users = set(users)
        self.calls: list[tuple[str, str, object]] = []
        self.headers: list[httpx.Headers] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, body))
        self.headers.append(request.headers)
        path, method = request.url.path, request.method
        if (method, path) == ("GET", "/admin/models"):
            return httpx.Response(200, json=self.models)
        if (method, path) == ("POST", "/admin/models"):
            self.models.append({**body, "enabled": False})
            return httpx.Response(201, json=body)
        if path.endswith("/bootstrap-sync"):
            return httpx.Response(200, json={"status": "ok"})
        if method == "PATCH" and path.startswith("/admin/models/"):
            return httpx.Response(200, json={})
        if method == "GET" and path.startswith("/admin/users/"):
            return httpx.Response(200 if path.rsplit("/", 1)[-1] in self.users else 404, json={})
        if (method, path) == ("POST", "/admin/users"):
            self.users.add(body["username"])
            return httpx.Response(201, json={})
        if method == "POST" and path.endswith("/keys"):
            return httpx.Response(201, json={"api_key": "sk-cle-brute-de-test", "key_prefix": "sk-cle"})
        return httpx.Response(404, json={"detail": "inconnu"})

    def client(self) -> qs.AdminClient:
        return qs.AdminClient("http://127.0.0.1:8000", SECRET, transport=httpx.MockTransport(self.handler))

    def actions(self) -> list[str]:
        out = []
        for method, path, body in self.calls:
            if path.endswith("/bootstrap-sync"):
                out.append(f"sync:{body['action']}")
            else:
                out.append(f"{method} {path}")
        return out


BODY = {"id": "m1", "path": "/models/m1.gguf", "vram_gb": 1.6, "enabled": False}


@pytest.fixture
def registry(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text("models: []\n", encoding="utf-8")
    return path


def test_activation_proves_then_enables(registry):
    gateway = FakeGateway()
    seen = []

    def smoke(model_id):
        seen.append((model_id, gateway.actions()[-1]))
        return qs.SmokeResult(0, "ok")

    with gateway.client() as client:
        result = qs.activate_model(client, BODY, registry_path=registry, smoke=smoke, lease_seconds=900)

    assert result.state == "enabled"
    assert seen == [("m1", "sync:activate")]
    assert gateway.actions() == [
        "GET /admin/models", "POST /admin/models", "sync:activate", "sync:rollback", "PATCH /admin/models/m1",
    ]
    activate = gateway.calls[2][2]
    digest = hashlib.sha256(registry.read_bytes()).hexdigest()
    assert activate == {"action": "activate", "digest": digest, "vram_gb": 1.6, "lease_seconds": 900}
    assert gateway.calls[4][2] == {"enabled": True}


def test_failed_smoke_rolls_back_and_leaves_model_disabled(registry):
    gateway = FakeGateway()
    with gateway.client() as client, pytest.raises(qs.SmokeFailed) as caught:
        qs.activate_model(
            client, BODY, registry_path=registry, smoke=lambda _m: qs.SmokeResult(4, "ttft"), lease_seconds=900,
        )
    assert "DÉSACTIVÉ" in str(caught.value) and caught.value.result.returncode == 4
    assert gateway.actions()[-2:] == ["sync:activate", "sync:rollback"]
    assert not any(a.startswith("PATCH") for a in gateway.actions())


def test_crashing_smoke_still_rolls_back(registry):
    gateway = FakeGateway()

    def boom(_model_id):
        raise KeyboardInterrupt

    with gateway.client() as client, pytest.raises(KeyboardInterrupt):
        qs.activate_model(client, BODY, registry_path=registry, smoke=boom, lease_seconds=900)
    assert gateway.actions()[-1] == "sync:rollback"
    assert not any(a.startswith("PATCH") for a in gateway.actions())


class _FailingRollbackGateway(FakeGateway):
    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/bootstrap-sync"):
            body = json.loads(request.content) if request.content else None
            if isinstance(body, dict) and body.get("action") == "rollback":
                self.calls.append((request.method, request.url.path, body))
                return httpx.Response(503, json={"detail": "rollback indisponible"})
        return super().handler(request)


def test_rollback_failure_does_not_mask_smoke_failed(registry):
    gateway = _FailingRollbackGateway()
    with gateway.client() as client, pytest.raises(qs.SmokeFailed) as caught:
        qs.activate_model(
            client, BODY, registry_path=registry, smoke=lambda _m: qs.SmokeResult(1, "no_content"), lease_seconds=900,
        )
    assert caught.value.result.returncode == 1
    assert "DÉSACTIVÉ" in str(caught.value)
    assert "rollback" in str(caught.value) and "503" in str(caught.value)
    assert gateway.actions()[-2:] == ["sync:activate", "sync:rollback"]
    assert not any(a.startswith("PATCH") for a in gateway.actions())


def test_rollback_failure_does_not_mask_keyboard_interrupt(registry):
    gateway = _FailingRollbackGateway()

    def boom(_model_id):
        raise KeyboardInterrupt

    with gateway.client() as client, pytest.raises(KeyboardInterrupt):
        qs.activate_model(client, BODY, registry_path=registry, smoke=boom, lease_seconds=900)
    assert gateway.actions()[-2:] == ["sync:activate", "sync:rollback"]
    assert not any(a.startswith("PATCH") for a in gateway.actions())


def test_rollback_failure_after_ok_smoke_still_fails_closed(registry):
    gateway = _FailingRollbackGateway()
    with gateway.client() as client, pytest.raises(qs.AdminError) as caught:
        qs.activate_model(
            client, BODY, registry_path=registry, smoke=lambda _m: qs.SmokeResult(0, "ok"), lease_seconds=900,
        )
    assert caught.value.status == 503
    assert not any(a.startswith("PATCH") for a in gateway.actions())


def test_activate_model_integration_with_real_admin_provisional_guard(tmp_path, monkeypatch):
    """
    Intégration réelle `activate_model` ↔ `admin.py` :
    - pendant l'activation provisoire (`bootstrap-sync activate`), `POST /admin/models/{id}/unload`
      répond 409 (d'où `--no-unload` sur `smoke_test.sh`) ;
    - sans déchargement côté smoke, `bootstrap-sync rollback` décharge le modèle et ferme la
      transition, puis `PATCH enabled: true` persiste l'activation sur `models.yaml`.
    """
    import yaml
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import admin
    from model_registry import ModelRegistry

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    gguf = models_dir / "m1.gguf"
    gguf.write_bytes(b"GGUF")
    registry_path = tmp_path / "models.yaml"
    registry_path.write_text("models: []\n", encoding="utf-8")
    real_registry = ModelRegistry(registry_path)

    class _LiveManager:
        supports_unload_force = True

        def __init__(self, reg: ModelRegistry) -> None:
            self.registry = reg
            self.loaded = False
            self.unload_calls = 0
            self.blocked: set[str] = set()

        def is_model_loaded(self, model_id: str) -> bool:
            return self.loaded

        def block_bootstrap_admission(self, model_id: str) -> None:
            self.blocked.add(model_id)

        def unblock_bootstrap_admission(self, model_id: str) -> None:
            self.blocked.discard(model_id)

        async def ensure_model_loaded(self, model_id: str) -> None:
            model = self.registry.get(model_id)
            if model is None:
                raise LookupError(model_id)
            if not model.enabled:
                raise PermissionError(model_id)
            self.loaded = True

        async def unload_model(self, model_id: str, *, force: bool = False) -> None:
            self.unload_calls += 1
            self.loaded = False

        def status(self) -> dict:
            return {
                "models": [
                    {
                        "id": m.id,
                        "description": m.description,
                        "enabled": m.enabled,
                        "vram_gb": m.vram_gb,
                        "capabilities": list(m.capabilities),
                        "state": "ready" if self.loaded else "unloaded",
                        "path": str(m.path),
                        "pid": None,
                        "port": None,
                        "uptime_seconds": None,
                        "idle_seconds": None,
                        "llama_params": None,
                    }
                    for m in self.registry.memory_models().values()
                ],
            }

    manager = _LiveManager(real_registry)
    monkeypatch.setattr(admin, "model_manager", manager)
    monkeypatch.setattr(admin.settings, "cluster_mode", "local")
    monkeypatch.setattr(admin.settings, "total_vram_gb", 48.0)
    monkeypatch.setattr(admin.settings, "allowed_model_dirs", [str(models_dir)])
    monkeypatch.setattr(admin.settings, "admin_secret", SECRET)

    app = FastAPI()
    app.include_router(admin.router)
    body = {
        "id": "m1",
        "path": str(gguf),
        "description": "modele de recette",
        "vram_gb": 1.6,
        "enabled": False,
        "capabilities": ["text_generation"],
    }

    try:
        with TestClient(app, base_url="http://127.0.0.1:8000") as tc:
            headers = {"Authorization": f"Bearer {SECRET}"}
            unload_statuses: list[int] = []

            def smoke_under_provisional(model_id: str) -> qs.SmokeResult:
                load_resp = tc.post(f"/admin/models/{model_id}/load", headers=headers)
                assert load_resp.status_code == 200, load_resp.text
                assert manager.loaded is True
                # Preuve directe du garde 409 pendant la transition provisoire :
                unload_resp = tc.post(f"/admin/models/{model_id}/unload", headers=headers)
                unload_statuses.append(unload_resp.status_code)
                # Avec --no-unload, smoke_test.sh n'appelle pas /unload et conclut OK :
                return qs.SmokeResult(0, "ok")

            with qs.AdminClient("http://127.0.0.1:8000", SECRET, transport=tc._transport) as client:
                activation = qs.activate_model(
                    client, body, registry_path=registry_path, smoke=smoke_under_provisional, lease_seconds=300,
                )

        assert unload_statuses == [409]
        assert activation.state == "enabled"
        assert manager.loaded is False
        assert manager.unload_calls == 1
        assert real_registry.get("m1").enabled is True
        persisted = yaml.safe_load(registry_path.read_text(encoding="utf-8"))["models"]
        assert persisted[0]["id"] == "m1" and persisted[0]["enabled"] is True
    finally:
        for key, state in list(admin._bootstrap_sync_states.items()):
            if key[0] == id(manager):
                admin._cancel_bootstrap_watchdog(state)
                admin._bootstrap_sync_states.pop(key, None)
                admin._bootstrap_sync_locks.pop(key, None)


def test_skip_smoke_registers_disabled_only(registry):
    gateway = FakeGateway()
    with gateway.client() as client:
        result = qs.activate_model(client, BODY, registry_path=registry, smoke=None, lease_seconds=900)
    assert result.state == "registered_disabled"
    assert gateway.actions() == ["GET /admin/models", "POST /admin/models"]


def test_already_enabled_model_is_left_alone(registry):
    gateway = FakeGateway(models=[{**BODY, "enabled": True}])
    with gateway.client() as client:
        result = qs.activate_model(
            client, BODY, registry_path=registry, smoke=lambda _m: qs.SmokeResult(0), lease_seconds=900,
        )
    assert result.state == "already_enabled" and gateway.actions() == ["GET /admin/models"]


def test_existing_disabled_model_is_proven_without_reregistering(registry):
    gateway = FakeGateway(models=[{**BODY, "vram_gb": 2.5}])
    with gateway.client() as client:
        qs.activate_model(client, BODY, registry_path=registry, smoke=lambda _m: qs.SmokeResult(0), lease_seconds=900)
    assert "POST /admin/models" not in gateway.actions()
    assert gateway.calls[1][2]["vram_gb"] == 2.5


def test_existing_entry_with_other_file_is_refused(registry):
    gateway = FakeGateway(models=[{**BODY, "path": "/models/other.gguf"}])
    with gateway.client() as client, pytest.raises(qs.QuickstartError, match="autre fichier"):
        qs.activate_model(client, BODY, registry_path=registry, smoke=lambda _m: qs.SmokeResult(0), lease_seconds=900)
    assert gateway.actions() == ["GET /admin/models"]


def test_secret_travels_only_in_the_authorization_header():
    gateway = FakeGateway()
    with gateway.client() as client:
        client.models()
    assert gateway.headers[0]["authorization"] == f"Bearer {SECRET}"
    assert SECRET not in str(gateway.calls)


@pytest.mark.parametrize(
    "url", ["http://10.0.0.5:8000", "https://127.0.0.1:8000", "http://example.org", "http://127.0.0.1.nip.io"],
)
def test_admin_client_refuses_non_loopback(url):
    with pytest.raises(qs.QuickstartError, match="ne quitte jamais l'hôte"):
        qs.AdminClient(url, SECRET)
    qs.AdminClient("http://127.0.0.1:8000", SECRET).close()     # contrôle positif
    qs.AdminClient("http://[::1]:8000", SECRET).close()


def test_lease_bounds():
    assert qs.lease_seconds_for(300) == 900
    assert qs.lease_seconds_for(0) == 600
    assert qs.lease_seconds_for(10_000) == 3600


# ── Premier utilisateur ───────────────────────────────────────────────────────

def test_first_user_gets_one_key():
    gateway = FakeGateway()
    with gateway.client() as client:
        result = qs.ensure_first_user(client, "alice", issue_key=True)
    assert result.created and result.api_key == "sk-cle-brute-de-test"
    assert "sk-cle-brute-de-test" not in repr(result)
    posts = [a for a in gateway.actions() if a.startswith("POST")]
    assert posts == ["POST /admin/users", "POST /admin/users/alice/keys"]


def test_existing_user_is_untouched():
    gateway = FakeGateway(users={"alice"})
    with gateway.client() as client:
        result = qs.ensure_first_user(client, "alice", issue_key=True)
    assert not result.created and result.api_key is None
    assert gateway.actions() == ["GET /admin/users/alice"]


def test_no_terminal_means_no_key():
    gateway = FakeGateway()
    with gateway.client() as client:
        result = qs.ensure_first_user(client, "alice", issue_key=False)
    assert result.created and result.api_key is None
    assert "POST /admin/users" in gateway.actions()
    assert not any(a.endswith("/keys") for a in gateway.actions())


@pytest.mark.parametrize("name", ["a", "root user", "x" * 65, "../etc", ""])
def test_invalid_usernames(name):
    with pytest.raises(qs.QuickstartError):
        qs.validate_username(name)


def test_default_login_prefers_sudo_user(monkeypatch):
    monkeypatch.setenv("SUDO_USER", "operateur")
    assert qs.default_login() == "operateur"
    monkeypatch.setenv("SUDO_USER", "root")
    monkeypatch.setattr(qs, "_getuser", lambda: "root")
    assert qs.default_login() == ""


# ── Recette ───────────────────────────────────────────────────────────────────

def test_smoke_runner_passes_no_secret_in_argv(tmp_path):
    script = tmp_path / "smoke.sh"
    script.write_text('printf "%s\\n" "$@"\nexit 3\n', encoding="utf-8")
    result = qs.run_smoke_test(script, tmp_path / "env", "m1", timeout=30)
    assert result.returncode == 3 and not result.ok
    assert result.output.split() == ["--model", "m1", "--env-file", str(tmp_path / "env")]


def test_smoke_runner_forwards_no_unload_and_load_timeout(tmp_path):
    script = tmp_path / "smoke.sh"
    script.write_text('printf "%s\\n" "$@"\n', encoding="utf-8")
    result = qs.run_smoke_test(
        script, tmp_path / "env", "m1", timeout=30, load_timeout=420, no_unload=True,
    )
    assert result.ok
    assert result.output.split() == [
        "--model", "m1", "--env-file", str(tmp_path / "env"),
        "--load-timeout", "420", "--no-unload",
    ]


def trapping_smoke(tmp_path: Path, *, stubborn: bool = False) -> Path:
    """
    Doublure de smoke_test.sh : mêmes pièges (EXIT, INT → 130, TERM → 143), un
    nettoyage qui dure 1 s puis pose un marqueur. `stubborn` : le piège INT ne
    rend jamais la main et TERM est ignoré — seul SIGKILL l'arrête.
    """
    script = tmp_path / "smoke.sh"
    if stubborn:
        body = "trap '' TERM\ntrap 'while :; do sleep 0.1; done' INT\n"
    else:
        body = (
            "on_exit() {\n"
            "    rc=$?\n"
            "    trap - EXIT INT TERM\n"
            '    kill "$sleeper" 2>/dev/null\n'
            "    sleep 1\n"
            '    echo "Identité éphémère nettoyée"\n'
            f'    : > "{tmp_path / "cleaned"}"\n'
            '    exit "$rc"\n'
            "}\n"
            "trap on_exit EXIT\ntrap 'exit 130' INT\ntrap 'exit 143' TERM\n"
        )
    script.write_text(
        body + f'echo "$$" > "{tmp_path / "pid"}"\n'
        + ("while :; do sleep 0.1; done\n" if stubborn else "sleep 30 &\nsleeper=$!\nwait $sleeper\n"),
        encoding="utf-8",
    )
    return script


def ctrl_c_once_started(tmp_path: Path) -> threading.Thread:
    """Ctrl-C du terminal : SIGINT à la recette ET au fil principal (même groupe de processus)."""
    main = threading.main_thread().ident

    def press() -> None:
        pid_file = tmp_path / "pid"
        deadline = time.monotonic() + 10
        while not (pid_file.is_file() and pid_file.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(0.02)
        os.kill(int(pid_file.read_text()), signal.SIGINT)
        signal.pthread_kill(main, signal.SIGINT)
    thread = threading.Thread(target=press, daemon=True)
    thread.start()
    return thread


def test_interrupted_smoke_waits_for_its_cleanup(tmp_path):
    script = trapping_smoke(tmp_path)
    notes: list[str] = []
    started = time.monotonic()
    thread = ctrl_c_once_started(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        qs.run_smoke_test(script, tmp_path / "env", "m1", timeout=30, notify=notes.append)
    thread.join()

    assert (tmp_path / "cleaned").is_file()
    assert time.monotonic() - started >= 1.0                       # le piège a eu sa seconde
    assert "nettoie son identité éphémère" in notes[0]
    assert any("Identité éphémère nettoyée" in note for note in notes)
    assert not any("arrêtée de force" in note for note in notes)


def test_smoke_timeout_terminates_then_lets_the_trap_finish(tmp_path):
    script = trapping_smoke(tmp_path)
    result = qs.run_smoke_test(script, tmp_path / "env", "m1", timeout=0.5)
    assert (tmp_path / "cleaned").is_file()
    assert result.returncode == 124 and not result.ok
    assert "Identité éphémère nettoyée" in result.output and "<recette interrompue après" in result.output
    assert "arrêtée de force" not in result.output


def test_stuck_cleanup_is_killed_after_the_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(qs, "SMOKE_CLEANUP_GRACE_S", 0.3)
    monkeypatch.setattr(qs, "SMOKE_KILL_GRACE_S", 0.3)
    script = trapping_smoke(tmp_path, stubborn=True)
    notes: list[str] = []
    started = time.monotonic()
    thread = ctrl_c_once_started(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        qs.run_smoke_test(script, tmp_path / "env", "m1", timeout=30, notify=notes.append)
    thread.join()

    assert time.monotonic() - started < 10
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)
    assert "arrêtée de force" in notes[-1] and "evaruntime-smoke" in notes[-1]


def test_fetch_uses_the_pinned_url(tmp_path):
    pin, bodies = two_archive_pin()
    transport = FakeTransport(bodies)
    qs.install_prebuilt(pin, tmp_path / "rt", probe=qs.run_probe, transport=transport)
    assert transport.urls == [a.url for a in pin.assets]


def test_downloader_refusal_becomes_a_quickstart_error(tmp_path):
    catalog = catalog_mod.load_catalog()
    entry = catalog.plannable_entries()[0]
    outside = tmp_path / "models"
    with pytest.raises(qs.QuickstartError):
        qs._execute(
            qs.schema.ACTION_DOWNLOAD_MODEL, "organisation/absente@" + "0" * 40,
            qs.downloader.DownloadConfig(catalog=qs._single_entry_catalog(catalog, entry), models_dir=outside),
        )
