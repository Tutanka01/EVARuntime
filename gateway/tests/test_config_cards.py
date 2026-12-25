"""
Fiches de configuration mesurées : export (identité, configuration, mesures,
vie privée), schéma strict et essai A/B d'une fiche importée par le chemin
ordinaire du labo.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import admin
import config_cards
import config_cards_api
import main
import perf_api
import perf_lab
import perf_workload
from advisor import drafts, report
from benchmark import benchmark_runner
from config import settings
from model_registry import ModelRegistry
from schemas import ConfigCard
from tests.gguf_factory import Spec, vocab

_SECRET = "C" * 40
_HEADERS = {"Authorization": f"Bearer {_SECRET}"}
MODEL = "secret-model-id-xyz"
SHA = "a" * 64
_HARDWARE = {
    "total_vram_gb": 24.0, "unified_memory": False, "cpu_cores": 16,
    "gpu_name": "NVIDIA Test GPU", "platform_system": "linux",
}


def _stat(median: float) -> dict:
    return {"median": median, "min": median - 1, "max": median + 1, "n": 3, "spread_pct": 2.0}


def _benchmark(params: dict, speculative: dict | None = None, **extra: Any) -> dict:
    return {
        "job_id": "bench-1", "model_id": MODEL, "status": "completed", "phase": "done",
        "started_at": "2026-12-10T10:00:00+00:00", "finished_at": "2026-12-10T10:05:00+00:00",
        "decode_tokens_per_second": 50.0, "decode_spread_pct": 2.0, "foreign_requests": 0,
        "workload": {
            "decode_tps": _stat(50.0),
            "prefill": [{"tokens": 512, "requested_tokens": 512, "exact": True, "tps": _stat(900.0)}],
        },
        "memory": {"device_total_mib": 5000.0, "layers_offloaded": 36, "layers_total": 36,
                   "measured_at": "2026-12-10T10:00:00+00:00"},
        "llama_params": params, "speculative": speculative, **extra,
    }


def _experiment(params: dict, speculative: dict | None = None) -> dict:
    return {
        "experiment_id": "exp-1", "model_id": MODEL, "kind": "ab", "status": "completed",
        "started_at": "2026-12-10T11:00:00+00:00", "finished_at": "2026-12-10T11:30:00+00:00",
        "objective": {"key": "decode", "prompt_tokens": 1024, "completion_tokens": 256,
                      "cache_ratio": None, "description": "x"},
        "trials": [{
            "trial_id": "t0", "status": "completed",
            "workload": {"decode_tps": _stat(48.0), "prefill": [],
                         "concurrency": {"streams": 2, "aggregate_tps": 80.0}},
            "memory": {"device_total_mib": 5100.0, "layers_offloaded": 36, "layers_total": 36},
        }],
        "drift_pct": 1.5, "fidelity_floor_pct": 97.0,
        "llama_params": params, "speculative": speculative,
    }


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    allowed = tmp_path / "private-models-dir"
    target = Spec(name="Card 8B", tokens=vocab(300), pad_to=1024 * 1024).write(allowed, "card-8b.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        f"  - id: \"{MODEL}\"\n"
        f"    path: \"{target}\"\n"
        f"    sha256: \"{SHA}\"\n"
        "    vram_gb: 6.0\n"
        "    enabled: true\n"
        "    capabilities:\n"
        "      - text_generation\n"
        "    llama_params:\n"
        "      ctx_size: 8192\n"
        "      parallel: 2\n",
        encoding="utf-8",
    )
    registry = ModelRegistry(config_path=cfg, allowed_model_dirs=[str(allowed)])
    manager = SimpleNamespace(
        registry=registry, is_reserved=lambda _m: False, is_model_loaded=lambda _m: False,
        status=lambda: {"models": []},
    )
    model = registry.get(MODEL)
    runs: dict[str, list] = {"benchmark": [], "experiment": []}

    async def gather(model_id: str) -> report.Inputs:
        return report.Inputs(
            model_id=model_id, path=Path(model.path), vram_gb=model.vram_gb,
            llama_params={}, speculative=None, budget_gb=20.0, unified=False, hardware=_HARDWARE,
        )

    async def list_runs(model_id: str, kind: str, limit: int = 30) -> list:
        return runs[kind]

    async def probe(_binary):
        return SimpleNamespace(build=13079)

    monkeypatch.setattr(settings, "admin_secret", _SECRET)
    monkeypatch.setattr(settings, "cluster_mode", "local")
    for module in (perf_api, admin, config_cards_api):
        monkeypatch.setattr(module, "model_manager", manager)
    monkeypatch.setattr(config_cards_api, "gather_inputs", gather)
    monkeypatch.setattr(perf_api, "gather_inputs", gather)
    monkeypatch.setattr(perf_api, "local_gguf_files", lambda: [])
    monkeypatch.setattr(config_cards_api.db, "list_perf_runs", list_runs)
    monkeypatch.setattr(config_cards_api, "probe_llama_version", probe)
    perf_lab.perf_lab.reset()
    benchmark_runner.reset()
    yield {
        "client": TestClient(main.app), "model": model, "runs": runs, "dir": allowed,
        "params": model.to_dict()["llama_params"],
    }
    perf_lab.perf_lab.reset()
    benchmark_runner.reset()


def _url(suffix: str = "") -> str:
    return f"/admin/models/{MODEL}/config-card{suffix}"


def _export(env) -> dict:
    env["runs"]["benchmark"] = [_benchmark(env["params"])]
    resp = env["client"].get(_url(), headers=_HEADERS)
    assert resp.status_code == 200, resp.text
    return resp.json()


# ── Export ────────────────────────────────────────────────────────────────────

def test_fiche_d_un_modele_mesure(env) -> None:
    env["runs"]["experiment"] = [_experiment(env["params"])]
    card = _export(env)
    assert card["schema_version"] == 1 and card["created_at"]
    assert card["runtime"] == {"llama_cpp_release": "b13079"}
    assert card["hardware"] == {
        "gpu_names": ["NVIDIA Test GPU"], "total_vram_gb": 24.0, "unified_memory": False,
        "cpu_cores": 16, "os_family": "linux",
    }
    model = card["model"]
    assert (model["architecture"], model["general_name"], model["size_label"]) == ("qwen3", "Card 8B", "8B")
    assert model["basename"] == "Synthetic" and model["sha256"] == SHA
    assert model["file_size_bytes"] == env["model"].path.stat().st_size
    assert card["config"]["llama_params"] == env["params"]
    assert card["config"]["vram_gb"] == 6.0 and card["config"]["speculative"] is None
    sources = {m["source"]: m for m in card["measurements"]}
    assert set(sources) == {"benchmark", "experiment"}
    assert sources["benchmark"]["decode_tps"]["median"] == 50.0
    assert sources["benchmark"]["prefill"][0]["tokens"] == 512
    exp = sources["experiment"]
    assert (exp["drift_pct"], exp["fidelity_floor_pct"], exp["objective"]["key"]) == (1.5, 97.0, "decode")
    assert exp["aggregate_tps"] == 80.0 and exp["memory"]["device_total_mib"] == 5100.0


def _leaks(text: str, env) -> list[str]:
    forbidden = [MODEL, str(env["dir"]), str(env["model"].path), env["dir"].name]
    return [needle for needle in forbidden if needle in text]


def test_la_fiche_ne_contient_ni_chemin_ni_identifiant_de_modele(env) -> None:
    text = json.dumps(_export(env))
    assert _leaks(text, env) == []
    # Contrôle positif : ce que le registre contient bien, lui, est détecté.
    registry_view = json.dumps(env["model"].to_dict())
    assert set(_leaks(registry_view, env)) >= {MODEL, str(env["model"].path)}


def test_sha256_absent_de_la_fiche_sans_attestation(env, tmp_path: Path) -> None:
    model = {**env["model"].to_dict()}
    model.pop("sha256")
    header = drafts.cached_header(env["model"].path)
    card = config_cards.build(
        model=model, header=header, draft_header=None, hardware=_HARDWARE, runtime_release=None,
        benchmarks=[_benchmark(model["llama_params"])], experiments=[],
    )
    assert card.model.sha256 is None and card.runtime.llama_cpp_release is None


def test_speculative_a_draft_sans_chemin_ni_empreinte(env) -> None:
    draft = Spec(name="Draft 0.6B", size_label="0.6B", tokens=vocab(300)).write(env["dir"], "draft.gguf")
    spec = {"type": "draft", "draft_max": 8, "draft_min": 1, "draft_p_min": 0.5,
            "draft_path": str(draft), "draft_sha256": "b" * 64, "draft_gpu_layers": 99}
    model = {**env["model"].to_dict(), "speculative": spec}
    card = config_cards.build(
        model=model, header=drafts.cached_header(env["model"].path),
        draft_header=drafts.cached_header(draft), hardware=_HARDWARE, runtime_release=None,
        benchmarks=[_benchmark(model["llama_params"], spec)], experiments=[],
    )
    assert card.config.requires_draft is True
    assert card.config.draft.general_name == "Draft 0.6B" and card.config.draft.file_size_bytes
    text = card.model_dump_json()
    assert str(draft) not in text and "b" * 64 not in text and "draft.gguf" not in text
    assert card.config.speculative.draft_max == 8


def test_mtp_externe_marque_requires_draft_et_ne_fuit_pas_son_chemin(env) -> None:
    mtp = Spec(name="MTP Head", size_label="3.5B", tokens=vocab(300)).write(env["dir"], "mtp.gguf")
    spec = {
        "type": "mtp", "draft_max": 2, "draft_min": 0, "draft_p_min": 0.4,
        "draft_path": str(mtp), "draft_sha256": "c" * 64, "draft_gpu_layers": 999,
    }
    model = {**env["model"].to_dict(), "speculative": spec}
    card = config_cards.build(
        model=model, header=drafts.cached_header(env["model"].path),
        draft_header=drafts.cached_header(mtp), hardware=_HARDWARE, runtime_release=None,
        benchmarks=[_benchmark(model["llama_params"], spec)], experiments=[],
    )
    assert card.config.requires_draft is True
    assert card.config.draft is not None and card.config.draft.general_name == "MTP Head"
    text = card.model_dump_json()
    assert str(mtp) not in text and "c" * 64 not in text and "mtp.gguf" not in text


def test_409_sans_mesure_de_la_configuration_courante(env) -> None:
    resp = env["client"].get(_url(), headers=_HEADERS)
    assert resp.status_code == 409 and "mesure" in resp.json()["detail"]
    # Une mesure prise avec une autre configuration ne compte pas.
    env["runs"]["benchmark"] = [_benchmark({**env["params"], "ctx_size": 4096})]
    env["runs"]["experiment"] = [_experiment({**env["params"], "parallel": 1})]
    assert env["client"].get(_url(), headers=_HEADERS).status_code == 409
    # Ni un run non terminé.
    env["runs"]["benchmark"] = [_benchmark(env["params"], status="failed")]
    assert env["client"].get(_url(), headers=_HEADERS).status_code == 409


# ── Schéma strict ─────────────────────────────────────────────────────────────

def test_schema_strict(env) -> None:
    card = _export(env)
    ConfigCard.model_validate(card)  # l'export est lui-même un import valide

    def refused(mutate) -> None:
        bad = copy.deepcopy(card)
        mutate(bad)
        assert env["client"].post(_url("/trial"), headers=_HEADERS, json=bad).status_code == 422

    refused(lambda c: c.update(path="/etc/passwd"))
    refused(lambda c: c["model"].update(path="/x.gguf"))
    refused(lambda c: c["config"]["llama_params"].update({f"k{i}": 1 for i in range(60)}))
    refused(lambda c: c["config"]["llama_params"].update(nested={"a": 1}))
    refused(lambda c: c["model"].update(general_name="x" * 5000))
    refused(lambda c: c["model"].update(sha256="zz"))
    refused(lambda c: c.update(measurements=c["measurements"] * 5))
    refused(lambda c: c.update(measurements=[]))
    refused(lambda c: c.update(schema_version=2))


# ── Essai ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def started(env, monkeypatch) -> dict:
    seen: dict[str, Any] = {}

    async def start(manager, model_id, inputs, **kwargs):
        seen.update(kwargs)
        return perf_lab.Experiment(
            experiment_id="exp-card", model_id=model_id, kind=kwargs["kind"],
            objective=perf_workload.Objective("decode"), spec=perf_workload.WorkloadSpec(),
            max_trials=2,
        )

    monkeypatch.setattr(perf_api.perf_lab, "start", start)
    return seen


def test_essai_demarre_par_le_chemin_ab_ordinaire(env, started) -> None:
    card = _export(env)
    card["config"]["llama_params"] = {"ubatch_size": 1024}
    card["config"]["speculative"] = {"type": "ngram-simple", "draft_max": 8, "ngram_n": 4}
    resp = env["client"].post(_url("/trial"), headers=_HEADERS, json=card)
    assert resp.status_code == 202, resp.text
    assert started["kind"] == "ab" and started["objective"] == "auto"
    [variant] = started["variants"]
    assert variant.patch == {
        "llama_params": {"ubatch_size": 1024},
        "speculative": {"type": "ngram-simple", "draft_max": 8, "ngram_n": 4},
    }
    note = resp.json()["notes"][0]
    assert "llama_params" in note and "speculative (ngram-simple)" in note and "vram_gb" in note
    assert "Ignoré" in note
    # Rien n'est écrit au registre.
    assert env["model"].path.exists() and "ubatch" not in Path(
        env["model"].path.parent.parent / "models.yaml").read_text(encoding="utf-8")


def test_essai_avec_l_objectif_de_la_fiche(env, started) -> None:
    env["runs"]["experiment"] = [_experiment(env["params"])]
    card = _export(env)
    assert env["client"].post(_url("/trial"), headers=_HEADERS, json=card).status_code == 202
    assert started["objective"] == "decode"


def test_essai_sans_draft_signale_la_partie_ignoree(env, started) -> None:
    card = _export(env)
    card["config"]["llama_params"] = {"ubatch_size": 1024}
    card["config"]["speculative"] = {"type": "draft", "draft_max": 8}
    card["config"]["requires_draft"] = True
    resp = env["client"].post(_url("/trial"), headers=_HEADERS, json=card)
    assert resp.status_code == 202, resp.text
    [variant] = started["variants"]
    assert variant.patch == {"llama_params": {"ubatch_size": 1024}}
    note = resp.json()["notes"][0]
    assert "draft" in note and "essai sans sa partie speculative" in note


def test_essai_refuse_sur_sha256_different(env, started) -> None:
    card = _export(env)
    card["model"]["sha256"] = "c" * 64
    resp = env["client"].post(_url("/trial"), headers=_HEADERS, json=card)
    assert resp.status_code == 409 and "SHA-256" in resp.json()["detail"]
    assert started == {}


def test_essai_sans_preuve_par_hash_exige_architecture_et_taille(env, started, monkeypatch) -> None:
    # Sans empreinte attestée localement, l'identité repose sur l'architecture et la taille.
    unattested = SimpleNamespace(
        path=env["model"].path, sha256=None, enabled=True, to_dict=env["model"].to_dict,
    )
    registry = SimpleNamespace(get=lambda _id: unattested)
    manager = SimpleNamespace(registry=registry)
    monkeypatch.setattr(config_cards_api, "model_manager", manager)
    monkeypatch.setattr(perf_api, "model_manager", manager)
    card = _export(env)

    wrong_arch = copy.deepcopy(card)
    wrong_arch["model"]["architecture"] = "llama"
    resp = env["client"].post(_url("/trial"), headers=_HEADERS, json=wrong_arch)
    assert resp.status_code == 409 and "architecture" in resp.json()["detail"]

    wrong_size = copy.deepcopy(card)
    wrong_size["model"]["file_size_bytes"] += 1
    resp = env["client"].post(_url("/trial"), headers=_HEADERS, json=wrong_size)
    assert resp.status_code == 409 and "taille" in resp.json()["detail"]
    assert started == {}

    assert env["client"].post(_url("/trial"), headers=_HEADERS, json=card).status_code == 202


def test_variante_invalide_refusee_par_la_validation_du_labo(env) -> None:
    """Chemin réel du labo (pas de faux `start`) : la fiche ne contourne pas le registre."""
    card = _export(env)
    card["config"]["llama_params"] = {"ctx_size": -5}
    resp = env["client"].post(_url("/trial"), headers=_HEADERS, json=card)
    assert resp.status_code == 422 and "llama_params" in resp.json()["detail"]
    card["config"]["llama_params"] = {"flag_inconnu": 1}
    assert env["client"].post(_url("/trial"), headers=_HEADERS, json=card).status_code == 422
    assert perf_lab.perf_lab.list_for_model(MODEL) == []


def test_essai_sans_configuration_applicable(env, started) -> None:
    card = _export(env)
    card["config"]["llama_params"] = {}
    assert env["client"].post(_url("/trial"), headers=_HEADERS, json=card).status_code == 422


# ── Accès ─────────────────────────────────────────────────────────────────────

def test_routes_protegees_par_le_secret_admin(env) -> None:
    card = _export(env)
    c = env["client"]
    assert c.get(_url()).status_code in (401, 403)
    assert c.post(_url("/trial"), json=card).status_code in (401, 403)
    bad = {"Authorization": "Bearer " + "x" * 40}
    assert c.get(_url(), headers=bad).status_code in (401, 403)


def test_routes_refusees_en_cluster(env, monkeypatch) -> None:
    card = _export(env)
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    c = env["client"]
    assert c.get(_url(), headers=_HEADERS).status_code == 501
    assert c.post(_url("/trial"), headers=_HEADERS, json=card).status_code == 501


def test_modele_inconnu(env) -> None:
    card = _export(env)
    c = env["client"]
    assert c.get("/admin/models/nope/config-card", headers=_HEADERS).status_code == 404
    assert c.post("/admin/models/nope/config-card/trial", headers=_HEADERS, json=card).status_code == 404
