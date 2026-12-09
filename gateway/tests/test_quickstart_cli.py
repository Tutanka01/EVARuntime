"""
`evaruntime setup`, `runtime`, `models` (`quickstart_cli.py`) : le parcours vu du terminal.

Les étapes lourdes (téléchargement, binaire, recette) sont remplacées par des
doublures ; ce qui est testé ici, c'est ce que l'opérateur voit et ce que la
commande s'autorise : pas de question sans terminal, la clé brute écrite une
seule fois et seulement sur le terminal, le refus du mode cluster, l'ordre des
étapes et le résumé final.
"""
from __future__ import annotations

import dataclasses
import io
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import typer
from typer.testing import CliRunner

import doctor
import quickstart_cli as qc
from bootstrap import catalog as catalog_mod
from bootstrap import quickstart as qs
from bootstrap import runtime_pins as rp
from tests.test_quickstart import GOOD_VERSION, NO_DEVICE, SECRET, FakeGateway, _script, place_release

RAW_KEY = "sk-cle-brute-de-test"


def make_app() -> typer.Typer:
    app = typer.Typer()

    @app.callback()
    def _root() -> None:
        """Racine de test."""

    qc.register(app)
    return app


class OpsError(RuntimeError):
    pass


MAC = qs.HostFacts(
    system="darwin", machine="arm64", glibc=None, driver_major=None, compute_capabilities=(),
    gpu_probe_failed=False, gpu_names=(), vram_total_bytes=0, ram_total_bytes=24 * 1024 ** 3,
)
LINUX_NO_GPU = qs.HostFacts(
    system="linux", machine="x86_64", glibc=(2, 39), driver_major=None, compute_capabilities=(),
    gpu_probe_failed=False, gpu_names=(), vram_total_bytes=0, ram_total_bytes=64 * 1024 ** 3,
)
# Pilote 550 : aucun binaire CUDA officiel ne tourne, seul `runtime build` sauve l'hôte.
LINUX_OLD_DRIVER = qs.HostFacts(
    system="linux", machine="x86_64", glibc=(2, 39), driver_major=550, compute_capabilities=((8, 6),),
    gpu_probe_failed=False, gpu_names=("NVIDIA RTX A5000",), vram_total_bytes=24 * 1024 ** 3,
    ram_total_bytes=64 * 1024 ** 3,
)


@pytest.fixture
def wired(monkeypatch, tmp_path):
    """Une installation macOS simulée de bout en bout, sans réseau ni service."""
    home = tmp_path / "evaruntime" / "gateway"
    home.mkdir(parents=True)
    models = tmp_path / "evaruntime" / "models"
    registry = tmp_path / "models.yaml"
    registry.write_text("models: []\n", encoding="utf-8")
    events: list[str] = []
    state = SimpleNamespace(
        license=False, references=[], downloads=[], pins=[], smoke_code=0, tty=[], terminal=True,
        smoke_kwargs=[], detect_cuda=[], wait_healthy_calls=[], admin_urls=[],
        settings=SimpleNamespace(
            cluster_mode="local", allowed_model_dirs=[str(models)], admin_secret=SECRET,
            llama_server_min_build=0, vram_overhead_gb=2.0, effective_vram_budget_gb=lambda: 13.6,
            model_load_timeout_seconds=300, models_config_path=str(registry),
            gateway_host="127.0.0.1", gateway_port=8000, cuda_visible_devices="0",
        ),
        env_values={}, host=MAC, gateway=FakeGateway(),
    )

    def wait_healthy(*, port=None, host=None):
        state.wait_healthy_calls.append((host, port))
        return True

    ops = SimpleNamespace(
        OpsError=OpsError,
        install_context=lambda: events.append("install_context") or SimpleNamespace(
            home=home, env_file=tmp_path / "env", src=None, platform=qs.PLATFORM_MACOS, service_user="",
        ),
        service_restart=lambda: events.append("restart"),
        service_start=lambda: events.append("start"),
        service_is_active=lambda: True,
        wait_healthy=wait_healthy,
        gateway_url=lambda *, port=None, host=None: f"http://{host or '127.0.0.1'}:{port or 8000}",
    )
    monkeypatch.setattr(qc, "_ops", lambda: ops)
    monkeypatch.setattr(qc, "_interactive", lambda: False)
    monkeypatch.setattr(doctor, "load_settings_from_env_file", lambda _p: state.settings)
    monkeypatch.setattr(doctor, "parse_env_file", lambda _p: state.env_values)

    def detect_host(_d, *, cuda_visible_devices=None):
        state.detect_cuda.append(cuda_visible_devices)
        return state.host
    monkeypatch.setattr(qs, "detect_host", detect_host)

    def install(pin, root, *, probe, transport=None):
        state.pins.append(pin.backend)
        release = root / "releases" / pin.release_name
        return qs.RuntimeOutcome(release, f"version: 1.1.1-dev (build {rp.RELEASE_BUILD})", True, True)
    monkeypatch.setattr(qs, "install_prebuilt", install)
    monkeypatch.setattr(qs, "publish_runtime_env", lambda _e, _b: False)
    monkeypatch.setattr(qs, "license_recorded", lambda _c, _e, _d: state.license)

    def record(_c, _e, _d, *, reference):
        state.references.append(reference)
        state.license = True
    monkeypatch.setattr(qs, "record_license", record)

    def download(_c, entry, _d, *, transport=None):
        state.downloads.append(entry.id)
        return True
    monkeypatch.setattr(qs, "download_model", download)

    def run_smoke(_s, _e, _m, *, timeout, load_timeout=None, no_unload=False, notify=None):
        state.smoke_kwargs.append({"load_timeout": load_timeout, "no_unload": no_unload})
        return qs.SmokeResult(state.smoke_code, "ligne de recette")
    monkeypatch.setattr(qs, "run_smoke_test", run_smoke)
    real_client = qs.AdminClient

    def client(url, secret, **kwargs):
        state.admin_urls.append(url)
        kwargs["transport"] = httpx.MockTransport(state.gateway.handler)
        return real_client(url, secret, **kwargs)
    monkeypatch.setattr(qs, "AdminClient", client)
    monkeypatch.setattr(qc, "_terminal_writer", lambda: state.tty.append if state.terminal else None)
    state.events = events
    return state


def run(*args: str):
    return CliRunner().invoke(make_app(), list(args))


def _smallest(catalog: catalog_mod.Catalog) -> catalog_mod.CatalogEntry:
    return qs.recommend_model(catalog, 1000.0, smallest=True)


# ── Branchement ──────────────────────────────────────────────────────────────

def test_register_places_commands_in_their_panels():
    app = make_app()
    commands = {c.name: c.rich_help_panel for c in app.registered_commands}
    groups = {g.name: g.rich_help_panel for g in app.registered_groups}
    assert commands == {"setup": "Installation"}
    assert groups == {"runtime": "Installation", "models": "Modèles"}
    runtime = {c.name for c in qc.runtime_app.registered_commands}
    models = {c.name for c in qc.models_app.registered_commands}
    assert runtime == {"install", "build"} and models == {"list", "pull"}


# ── setup : parcours complet ──────────────────────────────────────────────────

def test_setup_prints_the_key_once_and_only_on_the_terminal(wired, caplog):
    caplog.set_level(logging.DEBUG)
    result = run("setup", "--yes", "--user", "alice")

    assert result.exit_code == 0, result.output
    assert sum(line.count(RAW_KEY) for line in wired.tty) == 1
    assert RAW_KEY not in result.output
    assert RAW_KEY not in caplog.text
    logging.getLogger("quickstart-test").warning("controle-positif")
    assert "controle-positif" in caplog.text
    assert any(a.endswith("/keys") for a in wired.gateway.actions())

    assert SECRET not in result.output and SECRET not in caplog.text
    for label in ("Matériel détecté", "Runtime llama.cpp", "Service", "Téléchargement", "Activation",
                  "Premier utilisateur"):
        assert f"✓ {label}" in result.output, label
    assert "✗" not in result.output
    assert "export OPENAI_BASE_URL=http://127.0.0.1:8000/v1" in result.output
    assert "curl -N" in result.output and '"stream": true' in result.output
    assert "evaruntime status" in result.output and "evaruntime models list" in result.output


def test_setup_runs_the_steps_in_order_and_enables_after_proof(wired):
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    catalog = catalog_mod.load_catalog()
    recommended = qs.recommend_model(catalog, 13.6)
    assert wired.pins == [rp.BACKEND_METAL]
    assert wired.downloads == [recommended.id]
    assert wired.references == ["evaruntime --yes (licence permissive)"]
    actions = wired.gateway.actions()
    assert actions.index("sync:activate") < actions.index("sync:rollback") < actions.index(
        f"PATCH /admin/models/{recommended.id}"
    )
    assert "restart" in wired.events               # current a basculé
    assert f"Modèle      : {recommended.id}" in result.output


def test_setup_is_idempotent_for_existing_user_and_enabled_model(wired):
    catalog = catalog_mod.load_catalog()
    recommended = qs.recommend_model(catalog, 13.6)
    wired.license = True
    wired.gateway = FakeGateway(models=[{"id": recommended.id, "enabled": True}], users={"alice"})

    result = run("setup", "--yes", "--user", "alice")

    assert result.exit_code == 0, result.output
    assert not any(a.startswith(("POST", "PATCH")) or a.startswith("sync") for a in wired.gateway.actions())
    assert wired.tty == [] and wired.references == []
    assert "existe déjà" in result.output and "<votre clé>" in result.output


def test_setup_without_terminal_creates_user_but_no_key(wired):
    wired.terminal = False
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert "POST /admin/users" in wired.gateway.actions()
    assert not any(a.endswith("/keys") for a in wired.gateway.actions())
    assert "evaruntime create-key alice" in result.output


def test_setup_skip_smoke_leaves_model_disabled(wired):
    result = run("setup", "--yes", "--user", "alice", "--skip-smoke")
    assert result.exit_code == 0, result.output
    assert not any(a.startswith("PATCH") or a.startswith("sync") for a in wired.gateway.actions())
    assert "reste désactivé" in result.output and "evaruntime models pull" in result.output


def test_setup_smoke_failure_stops_with_model_disabled(wired):
    wired.smoke_code = 1
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 1
    assert "✗ Activation" in result.output and "DÉSACTIVÉ" in result.output
    actions = wired.gateway.actions()
    assert "sync:rollback" in actions and not any(a.startswith("PATCH") for a in actions)
    assert not any(a.startswith("POST /admin/users") for a in actions)
    assert wired.tty == []


def test_setup_on_cpu_backend_recommends_the_smallest_model(wired):
    wired.host = LINUX_NO_GPU
    wired.env_values = {"ALLOW_NO_GPU": "true"}
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert wired.pins == [rp.BACKEND_CPU]
    smallest = _smallest(catalog_mod.load_catalog())
    assert wired.downloads == [smallest.id]
    assert "evaruntime models list" in result.output


def test_setup_explicit_model_wins(wired):
    catalog = catalog_mod.load_catalog()
    smallest = _smallest(catalog)
    result = run("setup", "--model", smallest.id, "--user", "alice", "--yes")
    assert result.exit_code == 0, result.output
    assert wired.downloads == [smallest.id]


# ── Sans terminal : pas de question, code 2 ───────────────────────────────────

def test_setup_without_terminal_and_without_choice_exits_2(wired):
    result = run("setup")
    assert result.exit_code == 2
    assert "--yes" in result.output and "--model" in result.output
    assert wired.events == [] and wired.downloads == []


def test_setup_rejects_unknown_backend_and_model(wired):
    assert run("setup", "--yes", "--backend", "rocm").exit_code == 2
    unknown = run("setup", "--model", "nexiste-pas", "--user", "alice")
    assert unknown.exit_code == 2 and "catalogue" in unknown.output
    assert wired.pins == []


def test_pull_without_terminal_needs_yes_for_license(wired):
    entry = _smallest(catalog_mod.load_catalog())
    result = run("models", "pull", entry.id)
    assert result.exit_code == 2 and "--yes" in result.output
    assert wired.downloads == [] and wired.references == []


def _non_permissive_catalog(monkeypatch) -> catalog_mod.CatalogEntry:
    catalog = catalog_mod.load_catalog()
    entry = _smallest(catalog)
    lic = entry.license
    restricted = dataclasses.replace(
        entry, license=dataclasses.replace(lic, base_model=dataclasses.replace(lic.base_model, id="llama3.1")),
    )
    assert not restricted.license.permissive
    synthetic = catalog_mod.Catalog(
        version=catalog.version, downloader=catalog.downloader, entries=(restricted,), source_path=catalog.source_path,
    )
    monkeypatch.setattr(qc, "_load_catalog", lambda: synthetic)
    return restricted


def test_yes_never_accepts_a_non_permissive_license(wired, monkeypatch):
    entry = _non_permissive_catalog(monkeypatch)
    result = run("models", "pull", entry.id, "--yes")
    assert result.exit_code == 2 and "non permissive" in result.output
    assert wired.downloads == [] and wired.references == []


def test_interactive_license_refusal_downloads_nothing(wired, monkeypatch):
    entry = _smallest(catalog_mod.load_catalog())
    monkeypatch.setattr(qc, "_interactive", lambda: True)
    result = CliRunner().invoke(make_app(), ["models", "pull", entry.id], input="n\n")
    assert result.exit_code == 1 and "licence refusée" in result.output
    assert wired.downloads == [] and wired.references == []


def test_interactive_license_acceptance_is_recorded(wired, monkeypatch):
    entry = _smallest(catalog_mod.load_catalog())
    monkeypatch.setattr(qc, "_interactive", lambda: True)
    result = CliRunner().invoke(make_app(), ["models", "pull", entry.id], input="y\n")
    assert result.exit_code == 0, result.output
    assert wired.references == ["evaruntime : acceptation interactive"]
    assert wired.downloads == [entry.id]
    assert f"PATCH /admin/models/{entry.id}" in wired.gateway.actions()


# ── Garde-fous de contexte ────────────────────────────────────────────────────

def test_cluster_mode_is_refused(wired):
    wired.settings.cluster_mode = "cluster"
    for args in (("setup", "--yes"), ("runtime", "install"), ("models", "list")):
        result = run(*args)
        assert result.exit_code == 2 and "CLUSTER_MODE=cluster" in result.output, args
    assert wired.pins == [] and wired.downloads == []


def test_placeholder_admin_secret_is_refused(wired):
    wired.settings.admin_secret = "change-me"
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 2 and "ADMIN_SECRET" in result.output
    assert wired.pins == []


def test_runtime_install_refusal_is_a_failed_step(wired):
    wired.host = LINUX_NO_GPU
    result = run("runtime", "install")
    assert result.exit_code == 1
    assert "✗ Runtime" in result.output and "ALLOW_NO_GPU" in result.output
    assert wired.pins == []


def test_runtime_install_does_not_restart_when_nothing_changed(wired, monkeypatch):
    def unchanged(pin, root, *, probe, transport=None):
        return qs.RuntimeOutcome(root / "releases" / pin.release_name, "version", False, False)
    monkeypatch.setattr(qs, "install_prebuilt", unchanged)
    result = run("runtime", "install")
    assert result.exit_code == 0, result.output
    assert "restart" not in wired.events and "déjà en place" in result.output


def _runtime_root(tmp_path: Path) -> Path:
    return tmp_path / "evaruntime" / "llama.cpp"          # layout macOS du montage `wired`


def test_setup_keeps_a_verified_local_build_when_the_prebuilt_is_refused(wired, tmp_path):
    """COR-034 : après `runtime build`, setup va jusqu'au premier token sans retélécharger."""
    wired.host = LINUX_OLD_DRIVER
    place_release(_runtime_root(tmp_path), "b13079-cuda-local", _script(GOOD_VERSION))

    result = run("setup", "--yes", "--user", "alice")

    assert result.exit_code == 0, result.output
    assert wired.pins == []
    assert "✓ Runtime llama.cpp" in result.output and "b13079-cuda-local déjà en place" in result.output
    assert "CUDA0" in result.output and "✓ Premier utilisateur" in result.output
    # Contrôle positif : `runtime install` reste explicite et resélectionne, donc refuse.
    explicit = run("runtime", "install")
    assert explicit.exit_code == 1 and "✗ Runtime" in explicit.output and "pilote" in explicit.output


def test_setup_reselects_when_current_fails_verification(wired, tmp_path):
    place_release(_runtime_root(tmp_path), "b13079-metal-local", _script(GOOD_VERSION, NO_DEVICE))
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert wired.pins == [rp.BACKEND_METAL] and "déjà en place" not in result.output


def test_setup_with_explicit_backend_ignores_current(wired, tmp_path):
    place_release(_runtime_root(tmp_path), "b13079-metal-local", _script(GOOD_VERSION))
    result = run("setup", "--yes", "--user", "alice", "--backend", "metal")
    assert result.exit_code == 0, result.output
    assert wired.pins == [rp.BACKEND_METAL]


def test_models_list_marks_the_recommendation(wired):
    catalog = catalog_mod.load_catalog()
    recommended = qs.recommend_model(catalog, 13.6)
    result = CliRunner().invoke(make_app(), ["models", "list"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert f"evaruntime models pull {recommended.id}" in result.output
    for entry in catalog.entries:
        assert entry.id in result.output


def test_models_list_degrades_on_weak_admin_secret(wired):
    wired.settings.admin_secret = "CHANGE_ME_ADMIN_SECRET"
    result = CliRunner().invoke(make_app(), ["models", "list"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    assert "état du registre inconnu" in result.output
    assert wired.gateway.actions() == []


def test_setup_passes_no_unload_load_timeout_and_cuda_scope(wired):
    wired.settings.model_load_timeout_seconds = 420
    wired.settings.cuda_visible_devices = "1,2"
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert wired.smoke_kwargs == [{"load_timeout": 420, "no_unload": True}]
    assert wired.detect_cuda == ["1,2"]

    list_res = CliRunner().invoke(make_app(), ["models", "list"], env={"COLUMNS": "200"})
    assert list_res.exit_code == 0, list_res.output
    assert wired.detect_cuda == ["1,2", "1,2"]


def test_cli_uses_env_settings_host_and_port(wired):
    wired.settings.gateway_host = "0.0.0.0"
    wired.settings.gateway_port = 9123
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert wired.wait_healthy_calls == [("127.0.0.1", 9123)]
    assert wired.admin_urls and set(wired.admin_urls) == {"http://127.0.0.1:9123"}
    assert "export OPENAI_BASE_URL=http://127.0.0.1:9123/v1" in result.output

    wired.admin_urls.clear()
    wired.settings.gateway_host = "::1"
    wired.settings.gateway_port = 9456
    list_res = CliRunner().invoke(make_app(), ["models", "list"], env={"COLUMNS": "200"})
    assert list_res.exit_code == 0, list_res.output
    assert wired.admin_urls == ["http://[::1]:9456"]


# ── Terminal ──────────────────────────────────────────────────────────────────

class _NotATty(io.StringIO):
    def isatty(self) -> bool:
        return False


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_terminal_writer_without_any_terminal_is_none(monkeypatch):
    monkeypatch.setattr(sys, "stdout", _NotATty())

    def no_tty(*_a, **_k):
        raise OSError("pas de terminal")
    monkeypatch.setattr(qc, "open", no_tty, raising=False)
    assert qc._terminal_writer() is None


def test_terminal_writer_uses_stdout_when_it_is_a_tty(monkeypatch):
    fake = _Tty()
    monkeypatch.setattr(sys, "stdout", fake)
    writer = qc._terminal_writer()
    writer("ligne")
    assert fake.getvalue() == "ligne\n"


def test_terminal_writer_falls_back_to_dev_tty(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "stdout", _NotATty())
    target = tmp_path / "tty"
    target.write_text("")
    real_open = open

    def fake_open(path, *args, **kwargs):
        assert Path(path) == Path("/dev/tty")
        return real_open(target, *args, **kwargs)
    monkeypatch.setattr(qc, "open", fake_open, raising=False)
    writer = qc._terminal_writer()
    writer("cle")
    assert target.read_text() == "cle\n"
    assert sys.stdout.getvalue() == ""


def test_os_error_is_a_failed_step_not_a_traceback(wired, monkeypatch):
    def denied(pin, root, *, probe, transport=None):
        raise PermissionError(13, "Permission denied", str(root))
    monkeypatch.setattr(qs, "install_prebuilt", denied)
    result = run("runtime", "install")
    assert result.exit_code == 1 and "✗ Runtime" in result.output and "Permission denied" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
