"""
`evaruntime setup`, `runtime`, `models` (`quickstart_cli.py`) : le parcours vu du terminal.

Les étapes lourdes (téléchargement, binaire, recette) sont remplacées par des
doublures ; ce qui est testé ici, c'est ce que l'opérateur voit et ce que la
commande s'autorise : pas de question sans terminal, la clé brute écrite une
seule fois et seulement sur le terminal, le refus du mode cluster, l'ordre des
étapes et le résumé final.
"""
from __future__ import annotations

import asyncio
import dataclasses
import io
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import typer
from typer.testing import CliRunner

import doctor
import quickstart_cli as qc
from bootstrap import catalog as catalog_mod
from bootstrap import hub
from bootstrap import quickstart as qs
from bootstrap import runtime_pins as rp
from tests.test_bootstrap_hub import BASE, MMPROJ_F16, FakeHub, gguf_bytes, repo, seer, sibling, tiny_hub
from tests.test_quickstart import GOOD_VERSION, NO_DEVICE, SECRET, FakeGateway, _script, place_release

RAW_KEY = "sk-cle-brute-de-test"
_REAL_PERSIST_PROXY = qs.persist_download_proxy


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
    for name in qs.PROXY_ENV_VARS:                 # le proxy du poste ne décide pas des tests
        monkeypatch.delenv(name, raising=False)
    state = SimpleNamespace(
        proxies={},                                # étape → proxy du transport reçu (None : direct)
        license=False, references=[], downloads=[], pins=[], smoke_code=0, tty=[], terminal=True,
        smoke_kwargs=[], detect_cuda=[], wait_healthy_calls=[], admin_urls=[],
        settings=SimpleNamespace(
            cluster_mode="local", allowed_model_dirs=[str(models)], admin_secret=SECRET,
            llama_server_min_build=0, vram_overhead_gb=2.0, effective_vram_budget_gb=lambda: 13.6,
            model_load_timeout_seconds=300, models_config_path=str(registry),
            gateway_host="127.0.0.1", gateway_port=8000, cuda_visible_devices="0",
        ),
        env_values={}, host=MAC, gateway=FakeGateway(),
        persisted=[], persist_result=False,          # DOWNLOAD_PROXY posé pour le service
    )

    def wait_healthy(*, port=None, host=None):
        state.wait_healthy_calls.append((host, port))
        return True

    ops = SimpleNamespace(
        OpsError=OpsError,
        STOP_NOTICE="arrêt en cours",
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
        state.proxies["runtime"] = getattr(transport, "proxy", None)
        state.pins.append(pin.backend)
        release = root / "releases" / pin.release_name
        return qs.RuntimeOutcome(release, f"version: 1.1.1-dev (build {rp.RELEASE_BUILD})", True, True)
    monkeypatch.setattr(qs, "install_prebuilt", install)
    monkeypatch.setattr(qs, "publish_runtime_env", lambda _e, _b, *, min_build=None: False)

    def persist(env_file, proxy):
        state.persisted.append((env_file, str(proxy)))
        return state.persist_result
    monkeypatch.setattr(qs, "persist_download_proxy", persist)
    monkeypatch.setattr(qs, "license_recorded", lambda _c, _e, _d: state.license)

    def record(_c, _e, _d, *, reference):
        state.references.append(reference)
        state.license = True
    monkeypatch.setattr(qs, "record_license", record)

    def download(_c, entry, _d, *, transport=None):
        state.proxies["model"] = getattr(transport, "proxy", None)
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
    assert runtime == {"install", "build", "update", "rollback"} and models == {"list", "pull"}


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


# ── setup : la liste, puis le choix ───────────────────────────────────────────

WIDE = {"COLUMNS": "200"}


def ask(args: list[str], answers: str):
    return CliRunner().invoke(make_app(), args, input=answers, env=WIDE)


@pytest.fixture
def terminal(wired, monkeypatch):
    """Un opérateur devant son terminal, et un Hub simulé (`wired.hub`) à la place de huggingface.co."""
    monkeypatch.setattr(qc, "_interactive", lambda: True)
    wired.hub = tiny_hub()

    def resolve(reference, catalog, *, transport=None):
        wired.proxies["hub"] = getattr(transport, "proxy", None)
        return asyncio.run(hub.resolve(hub.parse_reference(reference), catalog, transport=wired.hub))

    def sizing(resolution, *, transport=None):
        header = asyncio.run(hub.probe_header(resolution.source, resolution.variant, transport=wired.hub))
        return hub.sizing_of(header, resolution.source)
    real_projector_check = qs.hub_projector_check

    def projector_check(resolution, projector, *, transport=None):
        return real_projector_check(resolution, projector, transport=wired.hub)
    monkeypatch.setattr(qs, "resolve_hub_model", resolve)
    monkeypatch.setattr(qs, "hub_sizing", sizing)
    monkeypatch.setattr(qs, "hub_projector_check", projector_check)
    return wired


def test_setup_shows_the_catalogue_before_asking(terminal):
    catalog = catalog_mod.load_catalog()
    recommended = qs.recommend_model(catalog, 13.6)
    result = ask(["setup", "--user", "alice"], "\ny\n")

    assert result.exit_code == 0, result.output
    listing, _, rest = result.output.partition("Modèle à installer")
    assert rest, "la question doit suivre la liste"
    for entry in catalog.entries:
        assert entry.id in listing
    assert f"{recommended.id} ★" in listing and "Hugging Face" in listing and "org/nom" in listing
    assert terminal.downloads == [recommended.id]


def test_setup_accepts_a_number_from_the_list(terminal):
    first = catalog_mod.load_catalog().plannable_entries()[0]
    result = ask(["setup", "--user", "alice"], "1\ny\n")
    assert result.exit_code == 0, result.output
    assert terminal.downloads == [first.id]


def test_setup_asks_again_after_a_refused_answer(terminal):
    catalog = catalog_mod.load_catalog()
    second = catalog.plannable_entries()[1]
    result = ask(["setup", "--user", "alice"], f"nexiste-pas\n99\nQwen/Absent\n{second.id}\ny\n")
    assert result.exit_code == 0, result.output
    assert "ni un modèle du catalogue" in result.output and "numéro hors liste" in result.output
    assert "introuvable sur Hugging Face" in result.output
    assert result.output.count("Modèle à installer") == 4
    assert terminal.downloads == [second.id]


def test_setup_lists_the_catalogue_when_nothing_fits(terminal):
    terminal.settings.effective_vram_budget_gb = lambda: 0.5
    result = ask(["setup", "--user", "alice"], "1\ny\n")
    assert result.exit_code == 0, result.output
    assert "Aucun modèle permissif du catalogue ne tient" in result.output
    assert "le chargement peut échouer" in result.output
    assert len(terminal.downloads) == 1


def test_setup_installs_a_hugging_face_model_and_lets_pick_the_quantisation(terminal):
    result = ask(["setup", "--user", "alice"], "Qwen/Tiny-1B\nQ8_0\ny\n")

    assert result.exit_code == 0, result.output
    assert "Qwen/Tiny-1B → ggml-org/Tiny-1B-GGUF" in result.output and "Hors catalogue" in result.output
    # ★ : la plus fidèle qui tient (Q8_0), estimée d'après l'en-tête GGUF lu à distance.
    assert "Quantisations de ggml-org/Tiny-1B-GGUF" in result.output and "Q8_0 ★" in result.output
    assert "Mémoire est. (8192 tokens)" in result.output and "conseillée" in result.output
    assert "En-tête GGUF illisible" not in result.output
    assert terminal.downloads == ["tiny-1b-q8_0"]
    assert terminal.references == ["evaruntime : acceptation interactive"]
    registered = next(
        body for method, path, body in terminal.gateway.calls if (method, path) == ("POST", "/admin/models")
    )
    assert registered["id"] == "tiny-1b-q8_0" and registered["enabled"] is False
    assert "hors catalogue" in registered["description"]
    assert "PATCH /admin/models/tiny-1b-q8_0" in terminal.gateway.actions()
    assert "Modèle      : tiny-1b-q8_0" in result.output


def test_named_quantisation_is_not_asked_again(terminal):
    result = ask(["setup", "--user", "alice"], "Qwen/Tiny-1B:Q8_0\ny\n")
    assert result.exit_code == 0, result.output
    assert "Quantisations de" not in result.output
    assert terminal.downloads == ["tiny-1b-q8_0"]


def test_third_party_conversion_is_only_used_when_the_operator_picks_it(terminal):
    third = repo("unsloth/Tiny-1B-GGUF", [sibling("Tiny-1B-Q4_K_M.gguf")], base="Qwen/Tiny-1B")
    terminal.hub = FakeHub(BASE, third, search=[{"id": "unsloth/Tiny-1B-GGUF", "tags": ["gguf"]}])

    declined = ask(["setup", "--user", "alice"], "Qwen/Tiny-1B\n0\n1\ny\n")
    assert declined.exit_code == 0, declined.output
    assert "non vérifiées par EVARuntime" in declined.output and "1. unsloth/Tiny-1B-GGUF" in declined.output
    assert terminal.downloads == [catalog_mod.load_catalog().plannable_entries()[0].id]

    terminal.downloads.clear()
    terminal.license = False
    accepted = ask(["models", "pull", "Qwen/Tiny-1B"], "1\ny\n")
    assert accepted.exit_code == 0, accepted.output
    assert terminal.downloads == ["tiny-1b-q4_k_m"]

    terminal.downloads.clear()
    scripted = run("models", "pull", "Qwen/Tiny-1B", "--yes")
    assert scripted.exit_code == 1 and "unsloth/Tiny-1B-GGUF" in scripted.output
    assert terminal.downloads == []


def test_hugging_face_model_without_terminal(terminal, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: False)
    result = run("setup", "--model", "Qwen/Tiny-1B", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert terminal.downloads == ["tiny-1b-q4_0"]                   # quantisation par défaut, sans question
    assert terminal.references == ["evaruntime --yes (licence permissive)"]

    pulled = run("models", "pull", "ggml-org/Tiny-1B-GGUF:Q8_0", "--yes")
    assert pulled.exit_code == 0, pulled.output
    assert terminal.downloads == ["tiny-1b-q4_0", "tiny-1b-q8_0"]


def test_hugging_face_failures_exit_cleanly_without_terminal(terminal, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: False)
    absent = run("setup", "--model", "Qwen/Absent", "--yes", "--user", "alice")
    assert absent.exit_code == 1 and "introuvable sur Hugging Face" in absent.output
    malformed = run("models", "pull", "a/b/c/d", "--yes")
    assert malformed.exit_code == 2 and "référence Hugging Face" in malformed.output
    assert terminal.downloads == [] and terminal.pins == []


def test_yes_never_accepts_an_unreviewed_non_permissive_hub_license(terminal, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: False)
    terminal.hub = FakeHub(repo("a/m-GGUF", [sibling("m-Q4_K_M.gguf")], license="tiny-research-1.0"))
    result = run("models", "pull", "a/m-GGUF", "--yes")
    assert result.exit_code == 2 and "non permissive" in result.output
    assert terminal.downloads == [] and terminal.references == []


def test_pull_by_id_reuses_the_provenance_of_a_hub_model(terminal, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: False)
    monkeypatch.setattr(
        qs, "local_hub_reference",
        lambda entry_id, _dir: "ggml-org/Tiny-1B-GGUF:Tiny-1B-Q8_0.gguf" if entry_id == "tiny-1b-q8_0" else None,
    )
    result = run("models", "pull", "tiny-1b-q8_0", "--yes")
    assert result.exit_code == 0, result.output
    assert terminal.downloads == ["tiny-1b-q8_0"]


def test_models_list_shows_registered_models_outside_the_catalogue(wired):
    wired.gateway = FakeGateway(models=[{"id": "tiny-1b-q8_0", "enabled": True, "vram_gb": 1.4}])
    result = CliRunner().invoke(make_app(), ["models", "list"], env=WIDE)
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "tiny-1b-q8_0" in line)
    assert "hors catalogue" in row and "activé" in row and "1.4 Go" in row
    assert "models pull org/nom" in result.output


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
    place_release(_runtime_root(tmp_path), "b13468-cuda-local", _script(GOOD_VERSION))

    result = run("setup", "--yes", "--user", "alice")

    assert result.exit_code == 0, result.output
    assert wired.pins == []
    assert "✓ Runtime llama.cpp" in result.output and "b13468-cuda-local déjà en place" in result.output
    assert "CUDA0" in result.output and "✓ Premier utilisateur" in result.output
    # Contrôle positif : `runtime install` reste explicite et resélectionne, donc refuse.
    explicit = run("runtime", "install")
    assert explicit.exit_code == 1 and "✗ Runtime" in explicit.output and "pilote" in explicit.output


def test_setup_reselects_when_current_fails_verification(wired, tmp_path):
    place_release(_runtime_root(tmp_path), "b13468-metal-local", _script(GOOD_VERSION, NO_DEVICE))
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert wired.pins == [rp.BACKEND_METAL] and "déjà en place" not in result.output


def test_setup_with_explicit_backend_ignores_current(wired, tmp_path):
    place_release(_runtime_root(tmp_path), "b13468-metal-local", _script(GOOD_VERSION))
    result = run("setup", "--yes", "--user", "alice", "--backend", "metal")
    assert result.exit_code == 0, result.output
    assert wired.pins == [rp.BACKEND_METAL]


# ── setup : compilation locale proposée quand le binaire officiel est écarté ──

@pytest.fixture
def buildable(wired, monkeypatch):
    """Pilote 550, rien dans `current`, chaîne de compilation présente (`wired.builds` trace les appels)."""
    wired.host = LINUX_OLD_DRIVER
    wired.builds = []
    wired.missing = ()
    monkeypatch.setattr(
        qs, "build_prerequisites",
        lambda backend, *, system: qs.BuildPrerequisites(wired.missing, ("-DCMAKE_CUDA_COMPILER=/opt/nvcc",)),
    )

    def build(root, backend, *, probe, extra_cmake_args=()):
        wired.builds.append((backend, tuple(extra_cmake_args)))
        release = root / "releases" / f"{rp.RELEASE_TAG}-{backend}-local"
        return qs.RuntimeOutcome(release, f"version: 1.1.1-dev (build {rp.RELEASE_BUILD})", True, True)
    monkeypatch.setattr(qs, "build_from_source", build)
    return wired


def test_setup_asks_before_building_then_goes_to_the_first_token(buildable, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: True)
    entry = _smallest(catalog_mod.load_catalog())

    result = ask(["setup", "--model", entry.id, "--user", "alice"], "y\ny\n")

    assert result.exit_code == 0, result.output
    question, _, rest = result.output.partition("Compiler llama.cpp")
    assert "pilote NVIDIA 550" in question, "la raison précède la question"
    assert "✓ Compilation llama.cpp" in rest and "b13468-cuda-local compilé" in rest
    assert buildable.builds == [(qs.BUILD_CUDA, ("-DCMAKE_CUDA_COMPILER=/opt/nvcc",))]
    assert buildable.pins == [] and "✗" not in result.output
    assert "restart" in buildable.events and buildable.downloads == [entry.id]
    assert "✓ Premier utilisateur" in result.output


def test_setup_build_refusal_changes_nothing(buildable, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: True)
    entry = _smallest(catalog_mod.load_catalog())
    result = ask(["setup", "--model", entry.id, "--user", "alice"], "n\n")
    assert result.exit_code == 1 and "compilation refusée" in result.output
    assert buildable.builds == [] and buildable.pins == [] and buildable.downloads == []
    assert buildable.gateway.actions() == []


def test_setup_yes_builds_without_asking(buildable):
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert "--yes" in result.output and "✓ Compilation llama.cpp" in result.output
    assert [backend for backend, _ in buildable.builds] == [qs.BUILD_CUDA]


def test_setup_lists_missing_build_prerequisites_before_any_question(buildable, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: True)
    buildable.missing = ("nvcc (CUDA Toolkit) : sudo apt-get install -y nvidia-cuda-toolkit",)
    result = ask(["setup", "--user", "alice"], "")
    assert result.exit_code == 1
    assert "Prérequis manquants pour une compilation cuda" in result.output and "nvcc" in result.output
    assert "relancez « evaruntime setup »" in result.output
    assert "Modèle à installer" not in result.output and buildable.builds == []


def test_setup_never_builds_without_consent_or_instead_of_an_explicit_backend(buildable):
    """Sans terminal ni --yes, et avec un --backend explicite : le refus d'avant, rien de compilé."""
    entry = _smallest(catalog_mod.load_catalog())
    buildable.license = True                          # déjà acceptée : sans terminal, rien à demander
    silent = run("setup", "--model", entry.id, "--user", "alice")
    explicit = run("setup", "--yes", "--user", "alice", "--backend", rp.BACKEND_CUDA_12)
    for result in (silent, explicit):
        assert result.exit_code == 1 and "✗ Runtime" in result.output and "runtime build" in result.output
    assert buildable.builds == []


def test_setup_does_not_offer_a_build_the_host_does_not_need(buildable):
    """Contrôle : binaire officiel retenu, ou GPU absent (rien à compiler) — aucune compilation."""
    buildable.host = MAC
    assert run("setup", "--yes", "--user", "alice").exit_code == 0
    buildable.host = LINUX_NO_GPU
    refused = run("setup", "--yes", "--user", "alice")
    assert refused.exit_code == 1 and "ALLOW_NO_GPU" in refused.output
    assert buildable.builds == [] and buildable.pins == [rp.BACKEND_METAL]


# ── Barre d'avancement ────────────────────────────────────────────────────────

def test_download_progress_never_goes_backwards_and_relabels_when_complete(monkeypatch):
    """Runtime : les archives sont retirées après extraction — la barre ne doit pas repartir."""
    updates: list[dict] = []
    enough = threading.Event()

    class FakeProgress:
        def __init__(self, *_columns, **_options): ...
        def __enter__(self): return self
        def __exit__(self, *_exc): return False
        def add_task(self, description, total): return 1

        def update(self, _task, **fields):
            updates.append(fields)
            if fields.get("description"):
                enough.set()

    measures = iter([100, 400, 150, 1000, 0])
    monkeypatch.setattr(qc, "Progress", FakeProgress)
    monkeypatch.setattr(qc, "_PROGRESS_INTERVAL_S", 0.001)
    with qc._download_progress("b13468-cpu", 1000, lambda: next(measures, 0), then="extraction…"):
        assert enough.wait(5), "la barre doit annoncer l'extraction une fois tout reçu"

    completed = [u["completed"] for u in updates if "completed" in u]
    assert completed[:4] == [100, 400, 400, 1000] and completed == sorted(completed)
    assert {"description": "extraction…"} in updates


# ── Proxy sortant ─────────────────────────────────────────────────────────────

PROXY_URL = "http://proxy.example.test:3128"


def test_setup_downloads_through_the_configured_proxy(terminal, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: False)
    terminal.settings.download_proxy = PROXY_URL
    result = run("setup", "--model", "Qwen/Tiny-1B", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert f"Proxy sortant des téléchargements : {PROXY_URL} (DOWNLOAD_PROXY)" in result.output
    assert {step: str(proxy) for step, proxy in terminal.proxies.items()} == {
        "hub": PROXY_URL, "runtime": PROXY_URL, "model": PROXY_URL,
    }


def test_setup_follows_https_proxy_of_the_environment_and_says_so(wired, monkeypatch):
    monkeypatch.setenv("https_proxy", PROXY_URL)
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert f"{PROXY_URL} (https_proxy de l'environnement)" in result.output
    assert str(wired.proxies["runtime"]) == str(wired.proxies["model"]) == PROXY_URL


def test_setup_without_proxy_stays_direct(wired):
    """Contrôle : rien de désigné, rien d'annoncé, transports par défaut."""
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert "Proxy sortant" not in result.output
    assert wired.proxies == {"runtime": None, "model": None}


def _unchanged_runtime(monkeypatch, wired) -> None:
    """Runtime déjà en place : seul le proxy peut décider d'un redémarrage."""
    def install(pin, root, *, probe, transport=None):
        wired.pins.append(pin.backend)
        return qs.RuntimeOutcome(root / "releases" / pin.release_name, "version: 1 (build 1)", False, False)
    monkeypatch.setattr(qs, "install_prebuilt", install)


def test_environment_proxy_is_saved_for_the_service_which_restarts(wired, monkeypatch, tmp_path):
    """Le service ne voit pas le https_proxy de la VM : la commande le lui pose, puis le redémarre."""
    _unchanged_runtime(monkeypatch, wired)
    monkeypatch.setenv("https_proxy", PROXY_URL)
    wired.persist_result = True
    result = run("runtime", "install")
    assert result.exit_code == 0, result.output
    assert wired.persisted == [(tmp_path / "env", PROXY_URL)]
    assert "restart" in wired.events and "✓ Service — redémarré" in result.output


def test_already_saved_proxy_restarts_nothing(wired, monkeypatch):
    """Contrôle du précédent : même commande, DOWNLOAD_PROXY déjà en place → pas de redémarrage."""
    _unchanged_runtime(monkeypatch, wired)
    monkeypatch.setenv("https_proxy", PROXY_URL)
    result = run("runtime", "install")
    assert result.exit_code == 0, result.output
    assert len(wired.persisted) == 1 and "restart" not in wired.events


def test_configured_proxy_is_not_written_again(wired):
    wired.settings.download_proxy = PROXY_URL
    result = run("runtime", "install")
    assert result.exit_code == 0, result.output
    assert "(DOWNLOAD_PROXY)" in result.output and wired.persisted == []


def test_models_pull_saves_the_proxy_for_real_but_leaves_served_models_alone(wired, monkeypatch, tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text("ADMIN_SECRET=x\n# DOWNLOAD_PROXY=http://proxy.example.org:3128\n", encoding="utf-8")
    env_file.chmod(0o600)
    monkeypatch.setattr(qs, "persist_download_proxy", _REAL_PERSIST_PROXY)
    monkeypatch.setenv("https_proxy", PROXY_URL)
    entry = _smallest(catalog_mod.load_catalog())

    result = run("models", "pull", entry.id, "--yes")

    assert result.exit_code == 0, result.output
    assert env_file.read_text(encoding="utf-8").endswith(f"DOWNLOAD_PROXY={PROXY_URL}\n")
    assert f"DOWNLOAD_PROXY={PROXY_URL} enregistré dans {env_file}" in result.output
    assert "restart" not in wired.events and "evaruntime restart" in result.output


def test_proxy_that_cannot_be_saved_warns_but_the_command_goes_on(wired, monkeypatch):
    def refused(env_file, proxy):
        raise qs.QuickstartError(f"{env_file} non modifié : permissions trop ouvertes")
    monkeypatch.setattr(qs, "persist_download_proxy", refused)
    monkeypatch.setenv("https_proxy", PROXY_URL)
    result = run("setup", "--yes", "--user", "alice")
    assert result.exit_code == 0, result.output
    assert "DOWNLOAD_PROXY non enregistré" in result.output and "en direct" in result.output
    assert str(wired.proxies["model"]) == PROXY_URL


def test_unusable_proxy_stops_download_commands_only(wired, monkeypatch):
    monkeypatch.setenv("https_proxy", "http://alice:s3cret@proxy.example.test:3128")
    for command in (["setup", "--yes", "--user", "alice"], ["runtime", "install"]):
        result = run(*command)
        assert result.exit_code == 2 and "identifiants" in result.output and "DOWNLOAD_PROXY" in result.output
        assert "s3cret" not in result.output
    assert wired.pins == [] and wired.downloads == []
    # Une commande qui ne télécharge rien ne lit pas le proxy.
    assert CliRunner().invoke(make_app(), ["models", "list"], env=WIDE).exit_code == 0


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


# ── Vision : le projecteur multimodal d'un dépôt Hugging Face ────────────────

def _registered(terminal) -> dict:
    return next(body for method, path, body in terminal.gateway.calls if (method, path) == ("POST", "/admin/models"))


@pytest.fixture
def vision_hub(terminal):
    terminal.hub = FakeHub(
        seer(MMPROJ_F16), repo("acme/Plain-GGUF", [sibling("Plain-Q4_K_M.gguf", gguf_bytes(4096))]),
    )
    return terminal


def test_pull_asks_for_vision_when_the_repo_publishes_a_projector(vision_hub):
    result = ask(["models", "pull", "acme/Seer-4B-GGUF:Q4_K_M"], "y\ny\n")

    assert result.exit_code == 0, result.output
    assert "Activer la vision" in result.output and "Vision : projecteur F16" in result.output
    body = _registered(vision_hub)
    assert "vision" in body["capabilities"] and body["mmproj_path"].endswith("acme-seer-4b-gguf-mmproj-F16.gguf")
    assert body["mmproj_sha256"] == MMPROJ_F16["lfs"]["sha256"]


def test_vision_declined_or_disabled_keeps_the_model_text_only(vision_hub):
    declined = ask(["models", "pull", "acme/Seer-4B-GGUF:Q4_K_M"], "n\ny\n")
    assert declined.exit_code == 0, declined.output
    assert "vision" not in _registered(vision_hub)["capabilities"]

    vision_hub.gateway.calls.clear()
    disabled = ask(["models", "pull", "acme/Seer-4B-GGUF:Q8_0", "--no-vision"], "y\n")
    assert disabled.exit_code == 0, disabled.output
    assert "Activer la vision" not in disabled.output
    assert "mmproj_path" not in _registered(vision_hub)


def test_without_terminal_vision_follows_the_repo_and_is_refused_where_absent(vision_hub, monkeypatch):
    monkeypatch.setattr(qc, "_interactive", lambda: False)
    scripted = run("models", "pull", "acme/Seer-4B-GGUF:Q4_K_M", "--yes")
    assert scripted.exit_code == 0, scripted.output
    assert "vision" in _registered(vision_hub)["capabilities"]

    absent = run("models", "pull", "acme/Plain-GGUF", "--yes", "--vision")
    assert absent.exit_code == 1 and "aucun projecteur" in absent.output
    assert vision_hub.downloads == ["seer-4b-q4_k_m"]


def test_a_projector_that_is_not_one_is_set_aside_without_a_question(terminal):
    """Tiny publie un « mmproj » qui n'est pas un projecteur (architecture qwen2) : texte seul, sans question."""
    result = ask(["models", "pull", "ggml-org/Tiny-1B-GGUF:Q4_0"], "y\n")
    assert result.exit_code == 0, result.output
    assert "écarté" in result.output and "Activer la vision" not in result.output
    assert "vision" not in _registered(terminal)["capabilities"]
