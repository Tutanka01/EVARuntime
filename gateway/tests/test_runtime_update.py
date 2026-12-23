"""
`runtime update` / `runtime rollback` : dernière release officielle, vérifiée,
flags contrôlés, bascule avec retour arrière, et canal de la console.

Réseau, binaires et service sont des doublures ; les scripts `llama-server`
synthétiques répondent `--version`, `--list-devices` et `--help` comme le vrai.
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

import quickstart_cli as qc
from bootstrap import quickstart as qs
from bootstrap import runtime_channel as channel
from bootstrap import runtime_pins as rp
from bootstrap import runtime_update as ru
from tests.test_quickstart import ALL_DEVICES, place_release
from tests.test_quickstart_cli import run, wired  # noqa: F401 — fixture

NEW_BUILD = 99999
NEW_TAG = f"b{NEW_BUILD}"
NEW_COMMIT = "9" * 40


# ── Doublures ─────────────────────────────────────────────────────────────────

def _help(*entries: str) -> str:
    """Sortie `--help` minimale au format de llama-server (description en colonne 40)."""
    lines = []
    for names, desc in [("-h,    --help, --usage", "print usage and exit"), *[(e, "x") for e in entries]]:
        lines.append(names.ljust(40) + desc)
        lines.append(" " * 40 + "(env: LLAMA_ARG_X)")
    return "\n".join(lines) + "\n"


HELP_OK = _help("-m,    --model FNAME", "-a,    --alias STRING")


def _runtime_script(build: int, commit: str = NEW_COMMIT, help_text: str = HELP_OK) -> bytes:
    return (
        "#!/bin/sh\n"
        'case "$1" in\n'
        f"  --list-devices) printf '%s' '{ALL_DEVICES}'; exit 0;;\n"
        f"  --help) printf '%s' '{help_text}'; exit 0;;\n"
        "esac\n"
        f'echo "version: 1.1.1-dev (build {build}, commit {commit[:9]})"\n'
    ).encode()


def _latest(build: int = NEW_BUILD) -> ru.LatestRelease:
    release = rp.Release(f"b{build}", build, "")
    published = {
        ru._expected_name(asset.name, release.tag): (123, "a" * 64)
        for pin in rp.PINS for asset in pin.assets
    }
    return ru.LatestRelease(release, "2026-12-19T08:00:00Z", ru.derive_pins(release, published))


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"", headers: dict | None = None) -> None:
        self.status = status
        self.headers = headers or {}
        self._body = body

    async def chunks(self):
        yield self._body

    async def close(self) -> None:
        pass


class FakeGitHub:
    """`downloader.HttpTransport` : URL → réponse, et trace des URL demandées."""

    def __init__(self, routes: dict[str, FakeResponse]) -> None:
        self.routes = routes
        self.urls: list[str] = []

    async def open(self, url, headers):
        self.urls.append(url)
        assert headers.get("User-Agent") == "EVARuntime"
        return self.routes[url]


def _release_doc(tag: str, *, assets: list[dict] | None = None, draft: bool = False) -> dict:
    return {"tag_name": tag, "draft": draft, "prerelease": True, "published_at": "2026-12-19T08:00:00Z",
            "assets": assets if assets is not None else _assets(tag)}


def _assets(tag: str, *, skip: str = "") -> list[dict]:
    names = [ru._expected_name(a.name, tag) for pin in rp.PINS for a in pin.assets]
    return [
        {"name": name, "size": 1000 + i, "digest": f"sha256:{i:064x}", "state": "uploaded",
         "browser_download_url": f"{rp.RELEASE_REPOSITORY}/releases/download/{tag}/{name}"}
        for i, name in enumerate(names) if not (skip and skip in name)
    ]


def _json(value) -> FakeResponse:
    return FakeResponse(200, json.dumps(value).encode())


# ── Résolution de la dernière release ─────────────────────────────────────────

def test_latest_ignores_non_build_tags_drafts_and_older_than_the_pin():
    docs = [
        _release_doc("v1.2.0", assets=[]),                     # « latest » de GitHub : pas un build
        _release_doc(f"b{rp.RELEASE_BUILD + 2}", draft=True),
        _release_doc(f"b{rp.RELEASE_BUILD + 1}"),
        _release_doc(rp.RELEASE_TAG),
        _release_doc(f"b{rp.RELEASE_BUILD - 1}"),
    ]
    found = asyncio.run(ru.latest_releases(FakeGitHub({ru.RELEASES_URL: _json(docs)})))
    assert [item.release.tag for item in found] == [f"b{rp.RELEASE_BUILD + 1}", rp.RELEASE_TAG]
    first = found[0]
    assert len(first.pins) == len(rp.PINS)
    pin = first.pins[0]
    assert pin.release.tag == first.release.tag and pin.release_name.startswith(first.release.tag)
    assert pin.assets[0].url == (
        f"{rp.RELEASE_REPOSITORY}/releases/download/{first.release.tag}/{pin.assets[0].name}"
    )
    assert pin.assets[0].sha256 == f"{0:064x}" and pin.assets[0].size == 1000


def test_a_backend_with_a_missing_or_untrusted_archive_is_dropped():
    tag = f"b{rp.RELEASE_BUILD + 1}"
    assets = _assets(tag, skip="vulkan-x64")
    assets[0]["browser_download_url"] = "https://evil.example/llama.tar.gz"     # autre origine
    assets[1]["digest"] = "sha1:abc"                                            # empreinte illisible
    found = asyncio.run(ru.latest_releases(
        FakeGitHub({ru.RELEASES_URL: _json([_release_doc(tag, assets=assets)])}), limit=1,
    ))
    backends = {(pin.backend, pin.arch) for pin in found[0].pins}
    # Les deux premières archives sont celles du pin CUDA 13.5 x64 (principale + cudart).
    assert (rp.BACKEND_CUDA_13, rp.ARCH_X64) not in backends
    assert (rp.BACKEND_VULKAN, rp.ARCH_X64) not in backends
    # Contrôle positif : le reste de la table est dérivé.
    assert (rp.BACKEND_CPU, rp.ARCH_X64) in backends and (rp.BACKEND_METAL, rp.ARCH_ARM64) in backends


def test_oversized_or_unfinished_archives_are_ignored():
    tag = f"b{rp.RELEASE_BUILD + 1}"
    assets = _assets(tag)
    metal = next(a for a in assets if "macos-arm64" in a["name"])
    metal["size"] = ru.MAX_ASSET_BYTES + 1
    cpu = next(a for a in assets if a["name"].endswith("-bin-ubuntu-x64.tar.gz"))
    cpu["state"] = "starter"
    found = asyncio.run(ru.latest_releases(FakeGitHub({ru.RELEASES_URL: _json([_release_doc(tag, assets=assets)])})))
    backends = {(pin.backend, pin.arch) for pin in found[0].pins}
    assert (rp.BACKEND_METAL, rp.ARCH_ARM64) not in backends
    assert (rp.BACKEND_CPU, rp.ARCH_X64) not in backends
    assert (rp.BACKEND_CPU, rp.ARCH_ARM64) in backends


def test_nothing_published_since_the_pin_is_an_error():
    github = FakeGitHub({ru.RELEASES_URL: _json([_release_doc(f"b{rp.RELEASE_BUILD - 5}")])})
    with pytest.raises(ru.UpdateError, match="aucune release"):
        asyncio.run(ru.latest_releases(github))


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (FakeResponse(302, headers={"location": "https://evil.example/x"}), "redirection inattendue"),
        (FakeResponse(403, headers={"x-ratelimit-remaining": "0"}), "quota"),
        (FakeResponse(429, headers={"retry-after": "120"}), "120 s"),
        (FakeResponse(403), "accès refusé"),
        (FakeResponse(500), "HTTP 500"),
        (FakeResponse(200, b"<html>"), "illisible"),
    ],
)
def test_github_api_failures_are_explained(response, message):
    with pytest.raises(ru.UpdateError, match=message):
        asyncio.run(ru.latest_releases(FakeGitHub({ru.RELEASES_URL: response})))


def test_with_commit_reads_the_tag_and_refuses_annotated_tags():
    tag = f"b{rp.RELEASE_BUILD + 1}"
    latest = _latest(rp.RELEASE_BUILD + 1)
    url = f"{ru.API_ROOT}/git/ref/tags/{tag}"
    github = FakeGitHub({url: _json({"object": {"type": "commit", "sha": NEW_COMMIT}})})
    resolved = asyncio.run(ru.with_commit(latest, github))
    assert resolved.release.commit == NEW_COMMIT
    assert all(pin.release.commit == NEW_COMMIT for pin in resolved.pins)
    with pytest.raises(ru.UpdateError, match="ne désigne pas directement"):
        asyncio.run(ru.with_commit(latest, FakeGitHub({url: _json({"object": {"type": "tag", "sha": NEW_COMMIT}})})))


def test_tag_commit_rejects_invalid_tag():
    github = FakeGitHub({})
    with pytest.raises(ru.UpdateError, match="tag inattendu"):
        asyncio.run(ru.tag_commit("../evil", github))
    assert github.urls == []


class _Model:
    def __init__(self, model_id: str, flags: list[str]) -> None:
        self.id = model_id
        self._flags = flags

    def build_llama_cmd(self, binary, host, port, log_path):
        return [str(binary), *self._flags]


def test_flag_problems_names_the_model_and_the_removed_flag():
    help_text = _help("-m,    --model FNAME", "--draft-max N")
    removed = help_text.replace(
        "--draft-max N".ljust(40) + "x",
        "--draft-max N".ljust(40) + "the argument has been removed",
    )
    ok = _Model("ok", ["--model", "/m.gguf"])
    spec = _Model("spec", ["--model", "/m.gguf", "--draft-max", "8"])
    assert ru.flag_problems(help_text, [ok, spec]) == []                   # contrôle positif
    problems = ru.flag_problems(removed, [ok, spec])
    assert problems[0] == "spec : --draft-max : flag retiré de llama-server"
    assert all(problem.startswith("spec : ") for problem in problems)
    assert ru.flag_problems("garbage", [ok]) and "illisible" in ru.flag_problems("garbage", [ok])[0]


# ── Releases, liens et ménage ─────────────────────────────────────────────────

@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("b13468-cuda-13.5", ("b13468", "cuda-13.5", False)),
        ("b99999-cpu", ("b99999", "cpu", False)),
        ("b13468-metal-local", ("b13468", "metal", True)),
        ("b13468-cuda-local", ("b13468", "cuda", True)),
        ("b13468-rocm-local", None),
        ("v1.2.0-cpu", None),
        (".incoming-xyz", None),
    ],
)
def test_parse_release_name(name, expected):
    parsed = qs.parse_release_name(name)
    if expected is None:
        assert parsed is None
    else:
        assert (parsed.release.tag, parsed.backend, parsed.local) == expected


def _probe(binary: Path, option: str):
    return qs.run_probe(binary, option)


def test_setup_keeps_a_newer_official_release(tmp_path):
    root = tmp_path / "rt"
    place_release(root, f"{NEW_TAG}-metal", _runtime_script(NEW_BUILD))
    kept = qs.current_release(root, _probe)
    assert kept is not None and kept.release.name == f"{NEW_TAG}-metal"
    # Contrôle positif : un build plus ancien que le pin n'est pas gardé.
    older = tmp_path / "old"
    place_release(older, "b100-metal", _runtime_script(100))
    assert qs.current_release(older, _probe) is None


def test_switch_keeps_previous_and_prune_spares_current_previous_and_local(tmp_path):
    root = tmp_path / "rt"
    first = place_release(root, "b13000-cpu", _runtime_script(13000))
    second = place_release(root, "b13100-cpu", _runtime_script(13100), current=False)
    local = place_release(root, "b13000-cpu-local", _runtime_script(13000), current=False)
    third = place_release(root, "b13200-cpu", _runtime_script(13200), current=False)
    (root / "releases" / "mine").mkdir()                                     # inconnu : jamais touché

    assert qs.switch_keeping_previous(root, second) is True
    assert qs.switch_keeping_previous(root, third) is True
    assert qs.switch_keeping_previous(root, third) is False                 # idempotent
    assert (root / "current").resolve() == third.resolve()
    assert (root / "previous").resolve() == second.resolve()

    assert qs.prune_releases(root) == ["b13000-cpu"]
    assert not first.exists() and second.is_dir() and third.is_dir() and local.is_dir()
    assert (root / "releases" / "mine").is_dir()


def test_install_without_switch_leaves_current_alone(tmp_path):
    from tests.test_quickstart import FakeTransport, make_tarball

    root = tmp_path / "rt"
    old = place_release(root, "b13000-cpu", _runtime_script(13000))
    tarball = make_tarball(f"llama-{NEW_TAG}-bin-test", {"llama-server": _runtime_script(NEW_BUILD)})
    release = rp.Release(NEW_TAG, NEW_BUILD, NEW_COMMIT)
    pin = rp.RuntimePin(
        rp.BACKEND_CPU, rp.SYSTEM_LINUX, rp.ARCH_X64,
        (rp.Asset("a.tar.gz", len(tarball), __import__("hashlib").sha256(tarball).hexdigest(), tag=NEW_TAG),),
        release=release,
    )
    transport = FakeTransport({"a.tar.gz": tarball})
    outcome = qs.install_prebuilt(pin, root, probe=_probe, transport=transport, switch=False)
    assert outcome.installed and not outcome.switched
    assert outcome.release.name == f"{NEW_TAG}-cpu" and str(NEW_BUILD) in outcome.version
    assert (root / "current").resolve() == old.resolve()
    assert transport.urls == [f"{rp.RELEASE_REPOSITORY}/releases/download/{NEW_TAG}/a.tar.gz"]


# ── Canal console ─────────────────────────────────────────────────────────────

def test_channel_round_trip_and_busy_states(tmp_path):
    directory = tmp_path / "runtime-update"
    assert not channel.available(directory)
    with pytest.raises(channel.ChannelError, match="absent"):
        channel.submit(directory, "update")
    directory.mkdir()
    assert channel.available(directory)

    channel.submit(directory, "update")
    assert channel.request_pending(directory)
    with pytest.raises(channel.ChannelBusy):
        channel.submit(directory, "rollback")
    assert channel.take_request(directory) == "update"
    assert not channel.request_pending(directory)

    channel.publish_status(directory, action="update", state="running", started_at=channel.now_iso(), steps=["✓ a"])
    with pytest.raises(channel.ChannelBusy, match="en cours"):
        channel.submit(directory, "update")
    channel.publish_status(directory, action="update", state="succeeded", started_at="t0", steps=["✓ a"],
                           message="ok", finished_at="t1")
    assert channel.read_status(directory)["state"] == "succeeded"
    channel.submit(directory, "rollback")                                    # plus rien en cours
    assert oct(os.stat(directory / channel.STATUS_FILE).st_mode & 0o777) == "0o644"


def test_channel_refuses_symlinks_and_bad_requests(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("x", encoding="utf-8")
    directory = tmp_path / "runtime-update"
    directory.mkdir()

    (directory / channel.REQUEST_FILE).symlink_to(secret)
    with pytest.raises(channel.ChannelError):
        channel.take_request(directory)
    assert secret.read_text(encoding="utf-8") == "x"
    assert not (directory / channel.REQUEST_FILE).is_symlink()               # lien retiré (pas de boucle PathExists)

    fifo = directory / channel.REQUEST_FILE
    os.mkfifo(fifo)
    with pytest.raises(channel.ChannelError, match="fichier ordinaire"):
        channel.take_request(directory)
    assert not fifo.exists()                                                 # FIFO retirée

    # Le statut remplace un lien posé à sa place, sans écrire dans sa cible.
    (directory / channel.STATUS_FILE).symlink_to(secret)
    channel.publish_status(directory, action="update", state="running", started_at="t0", steps=[])
    assert secret.read_text(encoding="utf-8") == "x"
    assert not (directory / channel.STATUS_FILE).is_symlink()

    (directory / channel.REQUEST_FILE).write_text('{"action": "rm -rf /"}', encoding="utf-8")
    with pytest.raises(channel.ChannelError, match="inconnue"):
        channel.take_request(directory)
    assert not (directory / channel.REQUEST_FILE).exists()                  # consommée quand même

    (directory / channel.REQUEST_FILE).write_text("x" * (channel.MAX_REQUEST_BYTES + 1), encoding="utf-8")
    with pytest.raises(channel.ChannelError, match="dépasse"):
        channel.take_request(directory)
    assert not (directory / channel.REQUEST_FILE).exists()                  # trop volumineuse retirée

    linked = tmp_path / "linked"
    linked.symlink_to(directory)
    with pytest.raises(channel.ChannelError):
        channel.take_request(linked)
    assert not channel.available(linked)


def test_channel_stale_running_recovery_and_atomic_start(tmp_path):
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    recent = (now - timedelta(minutes=10)).isoformat()
    old = (now - timedelta(seconds=channel.RUNNING_STALE_SECONDS + 1)).isoformat()

    assert channel.is_stale_running(None, now=now) is False
    assert channel.is_stale_running({"state": "succeeded", "started_at": old}, now=now) is False
    assert channel.is_stale_running({"state": "running", "started_at": recent}, now=now) is False
    assert channel.is_stale_running({"state": "running", "started_at": old}, now=now) is True
    assert channel.is_stale_running({"state": "running", "started_at": "invalid"}, now=now) is True
    assert channel.is_stale_running({"state": "running"}, now=now) is True

    directory = tmp_path / "runtime-update"
    directory.mkdir()
    channel.publish_status(directory, action="update", state="running", started_at=old, steps=["✓ a"])
    # Statut obsolète : submit() autorise la reprise au lieu de bloquer définitivement.
    channel.submit(directory, "update")
    action, started_at = channel.take_request_and_start(directory)
    assert action == "update"
    assert not channel.request_pending(directory)
    status = channel.read_status(directory)
    assert status["state"] == "running" and status["started_at"] == started_at and status["steps"] == []


def test_channel_concurrent_submit_only_one_succeeds(tmp_path):
    import threading

    directory = tmp_path / "runtime-update"
    directory.mkdir()
    barrier = threading.Barrier(6)
    outcomes: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        try:
            channel.submit(directory, "update")
            result = "ok"
        except channel.ChannelBusy:
            result = "busy"
        with lock:
            outcomes.append(result)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count("ok") == 1 and outcomes.count("busy") == 5


def test_channel_write_atomic_loops_on_short_writes(tmp_path, monkeypatch):
    directory = tmp_path / "runtime-update"
    directory.mkdir()
    real_write = os.write
    calls = 0

    def short_write(fd, data):
        nonlocal calls
        calls += 1
        chunk = bytes(data[:7])
        return real_write(fd, chunk)

    monkeypatch.setattr(os, "write", short_write)
    channel.publish_status(directory, action="update", state="succeeded", started_at="t0", steps=["✓ ok"])
    assert calls > 1
    assert channel.read_status(directory)["steps"] == ["✓ ok"]


# ── CLI : runtime update / rollback ──────────────────────────────────────────

def _root(tmp_path: Path) -> Path:
    return tmp_path / "evaruntime" / "llama.cpp"            # layout macOS du montage `wired`


@pytest.fixture
def updatable(wired, tmp_path, monkeypatch):  # noqa: F811
    """`current` = release épinglée Metal ; GitHub annonce b99999 ; l'installation pose son script."""
    root = _root(tmp_path)
    place_release(root, f"{rp.RELEASE_TAG}-metal", _runtime_script(rp.RELEASE_BUILD, rp.RELEASE_COMMIT))
    wired.latest = _latest()
    wired.new_script = _runtime_script(NEW_BUILD)
    wired.installs = []

    async def latest_releases(transport, *, limit=5):
        return [wired.latest]

    async def with_commit(latest, transport):
        release = replace(latest.release, commit=NEW_COMMIT)
        return ru.LatestRelease(release, latest.published_at, tuple(replace(p, release=release) for p in latest.pins))
    monkeypatch.setattr(ru, "latest_releases", latest_releases)
    monkeypatch.setattr(ru, "with_commit", with_commit)

    def install(pin, runtime_root, *, probe, transport=None, switch=True):
        assert switch is False
        wired.installs.append(pin.release_name)
        target = runtime_root / "releases" / pin.release_name
        target.mkdir(parents=True, exist_ok=True)
        (target / "llama-server").write_bytes(wired.new_script)
        os.chmod(target / "llama-server", 0o755)
        version = qs.verify_release(target, probe, pin.backend, pin.release)
        return qs.RuntimeOutcome(target, version, installed=True, switched=False)
    monkeypatch.setattr(qs, "install_prebuilt", install)
    wired.root = root
    return wired


def test_update_installs_beside_checks_flags_switches_and_restarts(updatable):
    result = run("runtime", "update")
    assert result.exit_code == 0, result.output
    root = updatable.root
    assert updatable.installs == [f"{NEW_TAG}-metal"]
    assert (root / "current").resolve().name == f"{NEW_TAG}-metal"
    assert (root / "previous").resolve().name == f"{rp.RELEASE_TAG}-metal"
    assert updatable.events.count("restart") == 1
    for label in ("Dernière release llama.cpp", f"Runtime llama.cpp {NEW_TAG}", "Flags llama-server", "Bascule"):
        assert f"✓ {label}" in result.output, label
    assert "rollback" in result.output


def test_update_is_a_no_op_when_already_on_the_latest(updatable):
    updatable.latest = _latest(rp.RELEASE_BUILD)
    result = run("runtime", "update")
    assert result.exit_code == 0, result.output
    assert "Déjà à jour" in result.output
    assert updatable.installs == [] and "restart" not in updatable.events


def test_update_check_changes_nothing(updatable):
    result = run("runtime", "update", "--check")
    assert result.exit_code == 0, result.output
    assert f"Disponible : {NEW_TAG}-metal" in result.output
    assert updatable.installs == [] and "restart" not in updatable.events
    assert (updatable.root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"


def test_update_refuses_to_switch_when_a_flag_was_removed(updatable, tmp_path):
    registry = Path(updatable.settings.models_config_path)
    models_dir = Path(updatable.settings.allowed_model_dirs[0])
    models_dir.mkdir(parents=True, exist_ok=True)
    gguf = models_dir / "m.gguf"
    gguf.write_bytes(b"GGUF")
    registry.write_text(
        f"models:\n  - id: m\n    path: {gguf}\n    vram_gb: 1\n    enabled: false\n", encoding="utf-8",
    )
    updatable.new_script = _runtime_script(NEW_BUILD, help_text=_help("-m,    --model FNAME"))  # --alias absent
    result = run("runtime", "update")
    assert result.exit_code == 1
    assert "✗ Flags llama-server" in result.output and "--alias" in result.output
    assert (updatable.root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"
    assert "restart" not in updatable.events


def test_update_reverts_when_the_gateway_does_not_come_back(updatable):
    answers = iter([False, True])
    qc._ops().wait_healthy = lambda *, port=None, host=None: next(answers)
    result = run("runtime", "update")
    assert result.exit_code == 1
    assert "✗ Bascule" in result.output and f"retour à {rp.RELEASE_TAG}-metal" in result.output
    assert (updatable.root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"
    assert not (updatable.root / "previous").exists()
    assert updatable.events.count("restart") == 2


def test_rollback_returns_to_previous_and_toggles(updatable):
    assert run("runtime", "update").exit_code == 0
    result = run("runtime", "rollback")
    assert result.exit_code == 0, result.output
    root = updatable.root
    assert (root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"
    assert (root / "previous").resolve().name == f"{NEW_TAG}-metal"
    assert "✓ Release précédente" in result.output


def test_rollback_without_previous_fails_cleanly(updatable):
    result = run("runtime", "rollback")
    assert result.exit_code == 1 and "aucune release précédente" in result.output
    assert "restart" not in updatable.events


def test_console_request_runs_and_publishes_its_status(updatable, tmp_path):
    directory = tmp_path / "runtime-update"
    directory.mkdir()
    channel.submit(directory, "update")
    result = run("runtime", "update", "--from-console", str(directory))
    assert result.exit_code == 0, result.output
    status = channel.read_status(directory)
    assert status["state"] == "succeeded" and status["action"] == "update"
    assert f"{NEW_TAG}-metal actif" in status["message"]
    assert any(step.startswith("✓ Bascule") for step in status["steps"])
    assert not channel.request_pending(directory)

    channel.submit(directory, "rollback")
    assert run("runtime", "update", "--from-console", str(directory)).exit_code == 0
    assert channel.read_status(directory)["action"] == "rollback"
    assert (updatable.root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"


def test_console_request_failure_is_published_and_consumed(updatable, tmp_path):
    directory = tmp_path / "runtime-update"
    directory.mkdir()
    channel.submit(directory, "rollback")                                    # aucun previous
    result = run("runtime", "update", "--from-console", str(directory))
    assert result.exit_code == 1
    status = channel.read_status(directory)
    assert status["state"] == "failed" and "aucune release précédente" in status["message"]
    assert not channel.request_pending(directory)


def test_console_without_request_does_nothing(updatable, tmp_path):
    directory = tmp_path / "runtime-update"
    directory.mkdir()
    result = run("runtime", "update", "--from-console", str(directory))
    assert result.exit_code == 1 and "aucune demande" in result.output
    assert channel.read_status(directory) is None and updatable.installs == []


def test_update_error_is_reported_cleanly_in_cli_and_console(updatable, monkeypatch, tmp_path):
    async def fail(transport, *, limit=5):
        raise ru.UpdateError("API GitHub : accès refusé (HTTP 403)")

    monkeypatch.setattr(ru, "latest_releases", fail)
    result = run("runtime", "update")
    assert result.exit_code == 1
    assert "✗ Dernière release llama.cpp" in result.output and "accès refusé" in result.output
    assert "inattendue" not in result.output

    directory = tmp_path / "runtime-update"
    directory.mkdir()
    channel.submit(directory, "update")
    console_result = run("runtime", "update", "--from-console", str(directory))
    assert console_result.exit_code == 1
    status = channel.read_status(directory)
    assert status["state"] == "failed" and "accès refusé" in status["message"]
    assert "UpdateError" not in status["message"]


def test_min_build_above_pinned_is_preserved_on_update_and_enforced_on_rollback(updatable, monkeypatch):
    seen_min_builds: list[int | None] = []

    def capture_publish(_env_file, _binary, *, min_build=None):
        seen_min_builds.append(min_build)
        return False

    monkeypatch.setattr(qs, "publish_runtime_env", capture_publish)
    custom_floor = rp.RELEASE_BUILD + 500
    updatable.settings.llama_server_min_build = custom_floor

    result = run("runtime", "update")
    assert result.exit_code == 0, result.output
    assert seen_min_builds == [custom_floor]

    # `previous` est désormais la release épinglée, inférieure à custom_floor.
    rb = run("runtime", "rollback")
    assert rb.exit_code == 1
    assert f"LLAMA_SERVER_MIN_BUILD={custom_floor}" in rb.output
    assert (updatable.root / "current").resolve().name == f"{NEW_TAG}-metal"


def test_switch_rolls_back_links_and_env_on_publish_restart_and_health_failure(updatable, monkeypatch, tmp_path):
    real_publish = qs.publish_runtime_env
    monkeypatch.setattr(qs, "publish_runtime_env", real_publish)
    env_file = tmp_path / "env"
    original_env = (
        f"LLAMA_SERVER_BIN={updatable.root / 'current' / 'llama-server'}\n"
        f"LLAMA_SERVER_MIN_BUILD={rp.RELEASE_BUILD}\n"
    )
    env_file.write_text(original_env, encoding="utf-8")
    os.chmod(env_file, 0o600)
    custom_floor = rp.RELEASE_BUILD + 200
    updatable.settings.llama_server_min_build = custom_floor

    # 1. Échec de service_restart() → restauration des liens et de env_file + redémarrage de secours.
    restarts = []

    def flaky_restart():
        restarts.append("call")
        updatable.events.append("restart")
        if len(restarts) == 1:
            raise qc._ops().OpsError("systemctl failed")

    real_restart = qc._ops().service_restart
    qc._ops().service_restart = flaky_restart
    env_file.write_text(
        f"LLAMA_SERVER_BIN=/old/llama-server\nLLAMA_SERVER_MIN_BUILD={custom_floor}\n",
        encoding="utf-8",
    )
    expected_before_restart = env_file.read_text(encoding="utf-8")
    res = run("runtime", "update")
    assert res.exit_code == 1 and "redémarrage impossible" in res.output
    assert (updatable.root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"
    assert not (updatable.root / "previous").exists()
    assert env_file.read_text(encoding="utf-8") == expected_before_restart
    assert len(restarts) == 2

    # 2. Échec de /health → restauration des liens et de env_file.
    qc._ops().service_restart = real_restart
    answers = iter([False, True])
    qc._ops().wait_healthy = lambda *, port=None, host=None: next(answers)
    res2 = run("runtime", "update")
    assert res2.exit_code == 1 and f"retour à {rp.RELEASE_TAG}-metal" in res2.output
    assert (updatable.root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"
    assert not (updatable.root / "previous").exists()
    assert env_file.read_text(encoding="utf-8") == expected_before_restart

    # 3. Échec de publish_runtime_env() → restauration des liens sans redémarrage.
    before_events = len(updatable.events)

    def fail_publish(_e, _b, *, min_build=None):
        raise qs.QuickstartError("env verrouillé")

    monkeypatch.setattr(qs, "publish_runtime_env", fail_publish)
    res3 = run("runtime", "update")
    assert res3.exit_code == 1 and "env verrouillé" in res3.output
    assert (updatable.root / "current").resolve().name == f"{rp.RELEASE_TAG}-metal"
    assert not (updatable.root / "previous").exists()
    assert "restart" not in updatable.events[before_events:]


def test_console_publishes_running_steps_live(updatable, monkeypatch, tmp_path):
    directory = tmp_path / "runtime-update"
    directory.mkdir()
    channel.submit(directory, "update")
    snapshots: list[dict] = []
    real_publish = channel.publish_status

    def spy_publish(path, **kwargs):
        real_publish(path, **kwargs)
        snapshots.append(dict(kwargs))

    monkeypatch.setattr(channel, "publish_status", spy_publish)
    result = run("runtime", "update", "--from-console", str(directory))
    assert result.exit_code == 0, result.output
    running_with_steps = [s for s in snapshots if s["state"] == "running" and s["steps"]]
    assert running_with_steps
    assert any(any("Dernière release" in line for line in s["steps"]) for s in running_with_steps)
    assert snapshots[-1]["state"] == "succeeded"
    assert qc._JOURNAL is None and qc._JOURNAL_CALLBACK is None
