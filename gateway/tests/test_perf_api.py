"""
Routes de performance (/admin/…/benchmark, /admin/…/experiments), historique
persistant (table perf_runs, relevés load_reports) et garde-fous de l'admin
pendant une expérience.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import admin
import database as db
import load_report
import main
import perf_api
import perf_lab
import perf_workload
from benchmark import benchmark_runner
from config import settings
from model_registry import ModelRegistry

_SECRET = "B" * 40
_HEADERS = {"Authorization": f"Bearer {_SECRET}"}
MODEL = "perf-m"


class _Manager:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self.reserved = False

    def is_reserved(self, model_id: str) -> bool:
        return self.reserved

    def is_model_loaded(self, model_id: str) -> bool:
        return False

    def status(self) -> dict:
        return {"models": []}


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    gguf = tmp_path / "models" / "m.gguf"
    gguf.parent.mkdir()
    gguf.write_bytes(b"GGUF" + b"\0" * 64)
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        f"  - id: \"{MODEL}\"\n"
        f"    path: \"{gguf}\"\n"
        "    vram_gb: 4.0\n"
        "    enabled: true\n"
        "    capabilities:\n"
        "      - text_generation\n",
        encoding="utf-8",
    )
    registry = ModelRegistry(config_path=cfg, allowed_model_dirs=[str(gguf.parent)])
    manager = _Manager(registry)
    monkeypatch.setattr(settings, "admin_secret", _SECRET)
    monkeypatch.setattr(settings, "cluster_mode", "local")
    monkeypatch.setattr(perf_api, "model_manager", manager)
    monkeypatch.setattr(admin, "model_manager", manager)
    perf_lab.perf_lab.reset()
    benchmark_runner.reset()
    yield {"client": TestClient(main.app), "manager": manager, "cfg": cfg}
    perf_lab.perf_lab.reset()
    benchmark_runner.reset()


def _experiment(exp_id: str = "exp-1", *, started: str = "2026-12-10T10:00:00+00:00") -> dict:
    exp = perf_lab.Experiment(
        experiment_id=exp_id, model_id=MODEL, kind="baseline",
        objective=perf_workload.Objective("latency"), spec=perf_workload.WorkloadSpec(),
        max_trials=1, status="completed", phase="done", started_at=started,
    )
    exp.trials.append(perf_lab.Trial("t0", "Configuration actuelle", {}, "baseline", status="completed"))
    return exp.to_dict()


# ── Validation et modes ──────────────────────────────────────────────────────

def test_routes_refusees_en_cluster(env, monkeypatch) -> None:
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    c = env["client"]
    assert c.post(f"/admin/models/{MODEL}/benchmark", headers=_HEADERS).status_code == 501
    resp = c.post(f"/admin/models/{MODEL}/experiments", headers=_HEADERS, json={"kind": "baseline"})
    assert resp.status_code == 501


def test_routes_protegees_par_le_secret_admin(env) -> None:
    resp = env["client"].post(f"/admin/models/{MODEL}/experiments", json={"kind": "baseline"})
    assert resp.status_code in (401, 403)


def test_corps_d_experience_strict(env) -> None:
    c = env["client"]
    url = f"/admin/models/{MODEL}/experiments"
    assert c.post(url, headers=_HEADERS, json={"kind": "turbo"}).status_code == 422
    assert c.post(url, headers=_HEADERS, json={"kind": "ab", "oops": 1}).status_code == 422
    bad_patch = {"kind": "ab", "variants": [{"label": "x", "patch": {"path": "/etc/passwd"}}]}
    assert c.post(url, headers=_HEADERS, json=bad_patch).status_code == 422
    assert c.post(url, headers=_HEADERS, json={"kind": "autotune", "max_trials": 99}).status_code == 422
    assert c.post("/admin/models/nope/experiments", headers=_HEADERS,
                  json={"kind": "baseline"}).status_code == 404


def _stub_inputs(monkeypatch) -> None:
    async def gather(model_id: str) -> Any:
        from advisor import report
        return report.Inputs(
            model_id=model_id, path=Path("/x.gguf"), vram_gb=4.0, llama_params={},
            speculative=None, budget_gb=20.0, unified=False, hardware={},
        )

    monkeypatch.setattr(perf_api, "gather_inputs", gather)
    monkeypatch.setattr(perf_api, "local_gguf_files", lambda: [])


def test_variantes_transmises_telles_quelles_au_labo(env, monkeypatch) -> None:
    _stub_inputs(monkeypatch)
    seen: dict[str, Any] = {}

    async def start(manager, model_id, inputs, **kwargs):
        seen.update(kwargs)
        return perf_lab.Experiment(
            experiment_id="exp-x", model_id=model_id, kind=kwargs["kind"],
            objective=perf_workload.Objective("decode"), spec=perf_workload.WorkloadSpec(),
            max_trials=2,
        )

    monkeypatch.setattr(perf_api.perf_lab, "start", start)
    body = {
        "kind": "ab", "objective": "decode", "force": True,
        "variants": [
            {"label": "Sans speculative", "patch": {"speculative": None}},
            {"label": "ubatch", "patch": {"llama_params": {"ubatch_size": 1024}}},
        ],
    }
    resp = env["client"].post(f"/admin/models/{MODEL}/experiments", headers=_HEADERS, json=body)
    assert resp.status_code == 202, resp.text
    assert resp.json()["experiment_id"] == "exp-x"
    # `speculative: null` explicite = désactiver ; un champ absent n'est pas transmis.
    assert [v.patch for v in seen["variants"]] == [
        {"speculative": None}, {"llama_params": {"ubatch_size": 1024}},
    ]
    assert (seen["force"], seen["objective"], seen["other_measure"]) == (True, "decode", None)


@pytest.mark.parametrize(("exc", "status"), [
    (ValueError("llama_params invalide"), 422),
    (RuntimeError("Une expérience est déjà en cours"), 409),
    (PermissionError("désactivé"), 403),
    (LookupError("introuvable"), 404),
])
def test_erreurs_du_labo_traduites(env, monkeypatch, exc, status) -> None:
    _stub_inputs(monkeypatch)

    async def start(*args, **kwargs):
        raise exc

    monkeypatch.setattr(perf_api.perf_lab, "start", start)
    resp = env["client"].post(
        f"/admin/models/{MODEL}/experiments", headers=_HEADERS, json={"kind": "baseline"},
    )
    assert resp.status_code == status
    assert str(exc) in resp.json()["detail"]


# ── Historique fusionné mémoire + SQLite ─────────────────────────────────────

def test_historique_des_experiences_fusionne_et_filtre(env, monkeypatch) -> None:
    live = _experiment("exp-live", started="2026-12-11T09:00:00+00:00")
    perf_lab.perf_lab._experiments["exp-live"] = perf_lab.Experiment(
        experiment_id="exp-live", model_id=MODEL, kind="baseline",
        objective=perf_workload.Objective("latency"), spec=perf_workload.WorkloadSpec(),
        max_trials=1, status="running", phase="trial:t0", started_at=live["started_at"],
    )
    perf_lab.perf_lab._order.append("exp-live")
    stored = [
        {**live, "status": "completed"},  # doublon : la version en mémoire gagne
        _experiment("exp-old", started="2026-12-01T09:00:00+00:00"),
        {"experiment_id": "exp-broken", "started_at": "2026-12-05T00:00:00+00:00"},
    ]

    async def persisted(model_id: str, kind: str, limit: int = 30) -> list[dict]:
        assert (model_id, kind) == (MODEL, "experiment")
        return stored

    monkeypatch.setattr(perf_api.db, "list_perf_runs", persisted)
    resp = env["client"].get(f"/admin/models/{MODEL}/experiments", headers=_HEADERS)
    assert resp.status_code == 200, resp.text
    runs = resp.json()
    assert [r["experiment_id"] for r in runs] == ["exp-live", "exp-old"]
    assert runs[0]["status"] == "running"


def test_experience_et_benchmark_relus_depuis_la_base(env, monkeypatch) -> None:
    runs = {"exp-old": _experiment("exp-old")}

    async def get_run(run_id: str) -> dict | None:
        return runs.get(run_id)

    monkeypatch.setattr(perf_api.db, "get_perf_run", get_run)
    c = env["client"]
    assert c.get("/admin/experiments/exp-old", headers=_HEADERS).json()["experiment_id"] == "exp-old"
    assert c.get("/admin/experiments/nope", headers=_HEADERS).status_code == 404
    # Un identifiant d'expérience ne se lit pas comme un benchmark.
    assert c.get("/admin/benchmarks/exp-old", headers=_HEADERS).status_code == 404


def test_annulation(env) -> None:
    c = env["client"]
    assert c.post("/admin/experiments/nope/cancel", headers=_HEADERS).status_code == 404
    perf_lab.perf_lab._experiments["exp-done"] = perf_lab.Experiment(
        experiment_id="exp-done", model_id=MODEL, kind="baseline",
        objective=perf_workload.Objective("latency"), spec=perf_workload.WorkloadSpec(),
        max_trials=1, status="completed",
    )
    assert c.post("/admin/experiments/exp-done/cancel", headers=_HEADERS).status_code == 409


def test_benchmark_prend_la_taille_du_trafic_et_le_dernier_run_persiste(env, monkeypatch) -> None:
    async def traffic(model: str, period_hours: int = 168, limit: int = 20_000) -> list[dict]:
        return [{"timestamp": f"2026-12-10 10:00:{i % 60:02d}", "duration_ms": 3000,
                 "prompt_tokens": 6000, "completion_tokens": 300, "status_code": 200}
                for i in range(60)]

    previous = {
        "job_id": "bench-old", "model_id": MODEL, "status": "completed", "phase": "done",
        "started_at": "2026-12-01T00:00:00+00:00", "decode_tokens_per_second": 40.0,
    }

    async def persisted(model_id: str, kind: str, limit: int = 30) -> list[dict]:
        return [previous]

    captured: dict[str, Any] = {}

    def start(manager, model_id, *, representative_prompt=None):
        captured["representative"] = representative_prompt
        return benchmark_runner.get_job("bench-old")

    monkeypatch.setattr(perf_api.db, "get_model_traffic_samples", traffic)
    monkeypatch.setattr(perf_api.db, "list_perf_runs", persisted)
    monkeypatch.setattr(benchmark_runner, "start", start)
    resp = env["client"].post(f"/admin/models/{MODEL}/benchmark", headers=_HEADERS)
    assert resp.status_code == 202, resp.text
    assert captured["representative"] == 6000
    # Repris comme point de comparaison du prochain delta.
    assert benchmark_runner.get_job("bench-old") is not None


def test_benchmark_refuse_sur_un_modele_reserve(env) -> None:
    env["manager"].reserved = True
    resp = env["client"].post(f"/admin/models/{MODEL}/benchmark", headers=_HEADERS)
    assert resp.status_code == 409
    assert "labo" in resp.json()["detail"]


# ── Garde-fous de l'admin pendant une expérience ─────────────────────────────

def test_mutations_admin_refusees_pendant_une_experience(env) -> None:
    c = env["client"]
    before = env["cfg"].read_bytes()
    env["manager"].reserved = True
    calls = [
        c.patch(f"/admin/models/{MODEL}", headers=_HEADERS, json={"description": "x"}),
        c.delete(f"/admin/models/{MODEL}", headers=_HEADERS),
        c.post(f"/admin/models/{MODEL}/load", headers=_HEADERS),
        c.post(f"/admin/models/{MODEL}/unload", headers=_HEADERS),
    ]
    for resp in calls:
        assert resp.status_code == 409, resp.text
        assert "labo de performance" in resp.json()["detail"]
    assert env["cfg"].read_bytes() == before
    # Contrôle positif : sans réservation, la garde laisse passer.
    # (le faux gestionnaire n'a pas d'état live : seule l'écriture compte ici).
    env["manager"].reserved = False
    lenient = TestClient(main.app, raise_server_exceptions=False)
    resp = lenient.patch(f"/admin/models/{MODEL}", headers=_HEADERS, json={"description": "x"})
    assert resp.status_code != 409
    assert env["cfg"].read_bytes() != before


# ── Persistance SQLite ────────────────────────────────────────────────────────

@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "perf.db")
    return tmp_path / "perf.db"


@pytest.mark.anyio
async def test_perf_runs_persistes_bornes_et_relus(temp_db, monkeypatch) -> None:
    await db.init_db()
    monkeypatch.setattr(db, "PERF_RUNS_KEEP_PER_MODEL", 2)
    for day in (1, 2, 3):
        await db.save_perf_run("benchmark", {
            "job_id": f"bench-{day}", "model_id": MODEL, "status": "completed",
            "started_at": f"2026-12-0{day}T00:00:00+00:00",
        })
    await db.save_perf_run("experiment", _experiment("exp-1"))
    runs = await db.list_perf_runs(MODEL, "benchmark")
    assert [r["job_id"] for r in runs] == ["bench-3", "bench-2"]
    assert (await db.get_perf_run("exp-1"))["kind"] == "baseline"
    assert await db.get_perf_run("bench-1") is None
    with pytest.raises(ValueError):
        await db.save_perf_run("other", {"job_id": "x", "model_id": MODEL})


@pytest.mark.anyio
async def test_releves_memoire_rehydrates_et_persistes(temp_db, monkeypatch, env) -> None:
    await db.init_db()
    payload = {"report": {"device_total_mib": 5000.0}, "llama_params": {"ctx_size": 4096},
               "speculative": None, "measured_at": "2026-12-10T00:00:00+00:00"}
    await db.save_load_report(MODEL, payload["measured_at"], payload)
    await db.save_load_report("removed-model", payload["measured_at"], payload)
    load_report.forget(MODEL)
    try:
        await perf_api.start_persistence()
        assert load_report.latest(MODEL).report["device_total_mib"] == 5000.0
        assert load_report.latest("removed-model") is None

        # Deux relevés successifs : la base garde le dernier, quel que soit l'ordre.
        for mib in (6000.0, 7000.0):
            load_report.remember(MODEL, {"device_total_mib": mib}, llama_params={"ctx_size": 4096},
                                 speculative=None, measured_at=f"2026-12-11T00:00:0{int(mib) // 1000}+00:00")
        await asyncio.sleep(0)
        from background import drain_pending
        await drain_pending(5)
        stored = dict(await db.list_load_reports())
        assert stored[MODEL]["report"]["device_total_mib"] == 7000.0

        load_report.forget(MODEL)
        await drain_pending(5)
        assert MODEL not in dict(await db.list_load_reports())
    finally:
        perf_api.detach_persistence()
        load_report.forget(MODEL)
