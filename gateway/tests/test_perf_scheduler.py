"""
Auto-tune planifié (`perf_scheduler.py`) : décision pure (horloge et sondes
injectées, aucune attente), heures calmes et leur repli, intervalle et
changement de configuration, cession au trafic d'une mesure planifiée (et
seulement d'elle), arrêt en mode cluster, route d'état.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import main
import perf_api
import perf_lab
import perf_scheduler
from config import settings
from model_manager import ModelReservedError
from perf_scheduler import Candidate, Decision, Probes, decide, pick, quiet_hours
from schemas import ExperimentResponse
from tests.fake_llama import Rates
from tests.test_local_capacity_queue import (
    FakeModelDef,
    add_loaded,
    capacity_settings,  # noqa: F401 — fixture
    make_manager,
)
from model_registry import ModelRegistry
from tests import test_perf_lab
from tests.test_perf_lab import MODEL, LabManager, _finish, _inputs, _lab

NOW = datetime(2026, 12, 11, 3, 0, tzinfo=timezone.utc)
WEEK = timedelta(days=7)
QUIET = 30 * 60.0
_SECRET = "C" * 40


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    """Le registre du labo (`test_perf_lab`), sans réimporter sa fixture."""
    allowed = tmp_path / "models"
    target = test_perf_lab.Spec(
        name="Lab 8B", tokens=test_perf_lab.vocab(300), pad_to=64 * test_perf_lab._MIB,
    ).write(allowed, "lab-8b.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        f"  - id: \"{MODEL}\"\n"
        f"    path: \"{target}\"\n"
        "    vram_gb: 6.0\n"
        "    enabled: true\n"
        "    capabilities:\n"
        "      - text_generation\n"
        "    llama_params:\n"
        "      ctx_size: 8192\n"
        "      parallel: 2\n",
        encoding="utf-8",
    )
    test_perf_lab.load_report.forget(MODEL)
    yield ModelRegistry(config_path=cfg, allowed_model_dirs=[str(allowed)])
    test_perf_lab.load_report.forget(MODEL)


def _probes(**over: Any) -> Probes:
    base: dict[str, Any] = {
        "now": NOW,
        "idle_seconds": 3600.0,
        "busy_reason": None,
        "active_requests": False,
        "hourly_counts": None,
        "candidates": [Candidate("a")],
        "backoff_until": None,
    }
    return Probes(**{**base, **over})


def _decide(**over: Any) -> Decision:
    return decide(_probes(**over), quiet_seconds=QUIET, min_interval=WEEK)


# ── Heures calmes ────────────────────────────────────────────────────────────

def test_heures_calmes_les_six_moins_chargees() -> None:
    counts = {h: 100 + h for h in range(24)}  # 0 h la plus calme, 23 h la plus chargée
    assert quiet_hours(counts) == frozenset(range(6))


def test_heures_calmes_ex_aequo_incluses_et_heures_absentes_a_zero() -> None:
    # Trafic de bureau seulement : toutes les heures sans requête sont calmes.
    counts = {h: 50 for h in range(8, 18)}
    assert quiet_hours(counts) == frozenset(set(range(24)) - set(range(8, 18)))


def test_heures_calmes_repli_sans_historique() -> None:
    assert quiet_hours(None) is None
    assert quiet_hours({}) is None
    assert quiet_hours({3: perf_scheduler.MIN_HISTORY_REQUESTS - 1}) is None
    # Contrôle positif : à partir du seuil, l'histogramme décide.
    assert quiet_hours({12: perf_scheduler.MIN_HISTORY_REQUESTS}) is not None


# ── Décision ─────────────────────────────────────────────────────────────────

def test_lance_quand_tout_tient() -> None:
    d = _decide()
    assert d.model_id == "a" and d.next_model == "a"


@pytest.mark.parametrize(
    ("over", "fragment"),
    [
        ({"busy_reason": "une expérience tourne"}, "déjà en cours"),
        ({"backoff_until": NOW + timedelta(minutes=10)}, "Attente"),
        ({"idle_seconds": 60.0}, "Trafic récent"),
        ({"active_requests": True}, "requête est en cours"),
        ({"candidates": []}, "Aucun modèle éligible"),
    ],
)
def test_chaque_condition_bloque_le_lancement(over: dict, fragment: str) -> None:
    d = _decide(**over)
    assert d.model_id is None and fragment in d.reason


def test_heure_chargee_bloque_mais_pas_sans_historique() -> None:
    busy_at_3 = {h: (1000 if h == 3 else 10) for h in range(24)}
    d = _decide(hourly_counts=busy_at_3)
    assert d.model_id is None and "03 h UTC" in d.reason
    # Même heure, historique trop maigre : l'inactivité seule décide.
    assert _decide(hourly_counts={3: 5}).model_id == "a"
    # Heure calme : lancement.
    quiet_at_3 = {h: (0 if h == 3 else 1000) for h in range(24)}
    assert _decide(hourly_counts=quiet_at_3).model_id == "a"


def test_backoff_expire_relance() -> None:
    assert _decide(backoff_until=NOW - timedelta(seconds=1)).model_id == "a"


# ── Intervalle et changement de configuration ────────────────────────────────

def test_jamais_mesure_d_abord_puis_le_plus_ancien() -> None:
    old = Candidate("old", last_at=NOW - timedelta(days=30))
    older = Candidate("older", last_at=NOW - timedelta(days=60))
    never = Candidate("never")
    assert pick([old, older, never], NOW, WEEK).model_id == "never"
    assert pick([old, older], NOW, WEEK).model_id == "older"


def test_intervalle_respecte_sauf_configuration_changee() -> None:
    recent = Candidate("r", last_at=NOW - timedelta(days=2))
    assert pick([recent], NOW, WEEK) is None
    d = _decide(candidates=[recent])
    assert d.model_id is None and "mesurés récemment" in d.reason
    changed = Candidate("r", last_at=NOW - timedelta(days=2), config_changed=True)
    assert pick([changed], NOW, WEEK).model_id == "r"
    assert pick([Candidate("r", last_at=NOW - timedelta(days=8))], NOW, WEEK).model_id == "r"


def test_echec_planifie_recent_ecarte_le_modele() -> None:
    failed = Candidate("f", failed_at=NOW - timedelta(hours=1))
    assert pick([failed], NOW, WEEK) is None
    assert pick([Candidate("f", failed_at=NOW - timedelta(days=8))], NOW, WEEK).model_id == "f"


@pytest.mark.anyio
async def test_candidats_lus_de_l_historique(registry, monkeypatch) -> None:
    """Seul un auto-tune RÉUSSI compte ; ses paramètres sont comparés à ceux du registre."""
    model = registry.get(MODEL)
    params = model.to_dict()["llama_params"]
    finished = (NOW - timedelta(days=1)).isoformat()
    stored: list[dict] = []

    async def list_runs(model_id: str, kind: str, limit: int = 30) -> list[dict]:
        return list(stored)

    monkeypatch.setattr(perf_scheduler, "model_manager", SimpleNamespace(registry=registry))
    monkeypatch.setattr(perf_scheduler.db, "list_perf_runs", list_runs)
    monkeypatch.setattr(perf_scheduler.perf_lab, "list_for_model", lambda _m: [])
    monkeypatch.setattr(settings, "autotune_schedule_models", [])
    sched = perf_scheduler.AutotuneScheduler(clock=lambda: NOW)

    # Une mesure annulée (cession) ou en échec ne compte pas comme mesurée.
    stored[:] = [{"experiment_id": "x", "kind": "autotune", "status": "failed",
                  "started_at": finished, "llama_params": params}]
    [c] = await sched._gather_candidates()
    assert c.last_at is None

    stored[:] = [{"experiment_id": "e1", "kind": "autotune", "status": "completed",
                  "started_at": finished, "finished_at": finished, "llama_params": params,
                  "speculative": model.to_dict().get("speculative")}]
    [c] = await sched._gather_candidates()
    assert c.last_at is not None and c.last_origin == "manual" and not c.config_changed
    assert pick([c], NOW, WEEK) is None

    stored[0]["llama_params"] = {**params, "ctx_size": 4096}
    [c] = await sched._gather_candidates()
    assert c.config_changed and pick([c], NOW, WEEK).model_id == MODEL

    # Liste visée : un modèle absent n'est pas candidat.
    monkeypatch.setattr(settings, "autotune_schedule_models", ["autre"])
    assert await sched._gather_candidates() == []


# ── Tick complet (sondes branchées, labo factice) ─────────────────────────────

@dataclass
class _Inputs:
    model_id: str
    local_files: list = field(default_factory=list)


class _Lab:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.exp: Any = None

    def busy_reason(self) -> str | None:
        return None

    def list_for_model(self, model_id: str) -> list[dict]:
        return []

    async def start(self, manager, model_id, inputs, **kwargs) -> Any:
        self.calls.append({"model_id": model_id, **kwargs})
        self.exp = SimpleNamespace(
            experiment_id="exp-s", model_id=model_id, status="running", yielded=False,
            trials=[SimpleNamespace(status="running")],
        )
        return self.exp


@pytest.fixture
def wired(registry, monkeypatch):
    manager = SimpleNamespace(
        registry=registry,
        last_request_at=time.monotonic() - 7200,
        has_active_requests=lambda: False,
    )
    lab = _Lab()

    async def counts(hours: int = 168) -> dict:
        return {}

    async def no_runs(*_a, **_k) -> list:
        return []

    async def gather(model_id: str) -> _Inputs:
        return _Inputs(model_id)

    monkeypatch.setattr(perf_scheduler, "model_manager", manager)
    monkeypatch.setattr(perf_scheduler, "perf_lab", lab)
    monkeypatch.setattr(perf_scheduler, "benchmark_runner", SimpleNamespace(is_running=False))
    monkeypatch.setattr(perf_scheduler.db, "get_hourly_request_counts", counts)
    monkeypatch.setattr(perf_scheduler.db, "list_perf_runs", no_runs)
    monkeypatch.setattr(perf_scheduler, "gather_inputs", gather)
    monkeypatch.setattr(perf_scheduler, "local_gguf_files", lambda: [])
    monkeypatch.setattr(settings, "autotune_schedule_models", [])
    monkeypatch.setattr(settings, "autotune_schedule_quiet_minutes", 30)
    monkeypatch.setattr(settings, "autotune_schedule_min_interval_days", 7)
    return SimpleNamespace(manager=manager, lab=lab)


@pytest.mark.anyio
async def test_tick_lance_un_autotune_planifie(wired) -> None:
    sched = perf_scheduler.AutotuneScheduler(clock=lambda: NOW)
    d = await sched.tick()
    assert d.model_id == MODEL
    assert wired.lab.calls == [{"model_id": MODEL, "kind": "autotune", "origin": "scheduled"}]
    state = sched.state()
    assert state["current_experiment_id"] == "exp-s" and state["next_model"] == MODEL
    assert state["models"][0]["last_scheduled_status"] == "running"


@pytest.mark.anyio
async def test_tick_attend_apres_une_requete_recente(wired) -> None:
    wired.manager.last_request_at = time.monotonic()
    sched = perf_scheduler.AutotuneScheduler(clock=lambda: NOW)
    d = await sched.tick()
    assert d.model_id is None and "Trafic récent" in d.reason
    assert wired.lab.calls == []
    assert sched.state()["last_decision"] == d.reason


@pytest.mark.anyio
async def test_mesure_cedee_ni_mesuree_ni_relancee_aussitot(wired) -> None:
    clock = {"now": NOW}
    sched = perf_scheduler.AutotuneScheduler(clock=lambda: clock["now"])
    await sched.tick()
    wired.lab.exp.status, wired.lab.exp.yielded = "failed", True

    d = await sched.tick()
    assert d.model_id is None and "Attente" in d.reason
    assert len(wired.lab.calls) == 1
    # Cession : le modèle n'est pas en cause, il reste dû après le backoff.
    assert sched._failed_at == {}
    clock["now"] = NOW + timedelta(minutes=31)
    assert (await sched.tick()).model_id == MODEL
    assert len(wired.lab.calls) == 2


@pytest.mark.anyio
async def test_echec_reel_ecarte_le_modele_pour_l_intervalle(wired) -> None:
    clock = {"now": NOW}
    sched = perf_scheduler.AutotuneScheduler(clock=lambda: clock["now"])
    await sched.tick()
    wired.lab.exp.status = "failed"  # chargement impossible, pas une cession
    await sched.tick()
    clock["now"] = NOW + timedelta(hours=2)
    d = await sched.tick()
    assert d.model_id is None and "mesurés récemment" in d.reason
    assert len(wired.lab.calls) == 1


# ── Cession au trafic ────────────────────────────────────────────────────────

class _YieldingManager(LabManager):
    """LabManager qui garde le rappel de contention, comme LocalModelManager."""

    def __init__(self, registry) -> None:
        super().__init__(registry)
        self.on_contention: Any = None
        self.reserve_kwargs: dict | None = None

    async def reserve(self, model_id: str, token: object, *, force: bool = False, **kwargs) -> bool:
        self.reserve_kwargs = kwargs
        self.on_contention = kwargs.get("on_contention")
        return await super().reserve(model_id, token, force=force)


@pytest.mark.anyio
async def test_experience_planifiee_cede_au_premier_client(registry) -> None:
    manager = _YieldingManager(registry)
    blocked = asyncio.Event()

    async def hang_on_second(n: int) -> None:
        if n == 2:
            blocked.set()
            await asyncio.Event().wait()

    manager.load_hook = hang_on_second
    lab, _ = _lab(manager, lambda p: Rates())
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="decode",
        origin="scheduled",
    )
    await asyncio.wait_for(blocked.wait(), timeout=10)
    assert manager.on_contention is not None
    manager.on_contention()  # un client se heurte à la réservation
    manager.on_contention()  # un second, pendant l'annulation : sans effet
    await _finish(lab)

    assert exp.yielded and (exp.status, exp.phase) == ("failed", "cancelled")
    assert "un client a demandé le modèle" in (exp.error or "")
    assert manager.events[-1] == "release" and "ensure_loaded" not in manager.events
    assert exp.to_dict()["origin"] == "scheduled"


@pytest.mark.anyio
async def test_experience_manuelle_ne_cede_pas(registry) -> None:
    manager = _YieldingManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="baseline")
    await _finish(lab)
    # L'appel de réservation est celui d'avant : aucun rappel posé.
    assert manager.reserve_kwargs == {} and manager.on_contention is None
    assert exp.status == "completed" and not exp.yielded
    assert exp.to_dict()["origin"] == "manual"


def test_origine_au_contrat_et_runs_anciens() -> None:
    exp = perf_lab.Experiment(
        experiment_id="e", model_id=MODEL, kind="baseline",
        objective=perf_lab.perf_workload.Objective("latency"),
        spec=perf_lab.perf_workload.WorkloadSpec(), max_trials=1, origin="scheduled",
    )
    assert ExperimentResponse.model_validate(exp.to_dict()).origin == "scheduled"
    legacy = exp.to_dict()
    legacy.pop("origin")
    assert ExperimentResponse.model_validate(legacy).origin is None


@pytest.mark.anyio
async def test_origine_inconnue_refusee(registry) -> None:
    manager = _YieldingManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    with pytest.raises(ValueError):
        await lab.start(manager, MODEL, _inputs(registry), kind="baseline", origin="cron")
    assert manager.events == []


@pytest.mark.anyio
@pytest.mark.usefixtures("capacity_settings")
async def test_reservation_appelle_le_rappel_sur_un_client(monkeypatch) -> None:
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    add_loaded(manager, model)
    hits: list[str] = []

    before = manager.last_request_at
    token = object()
    await manager.reserve("m", token, on_contention=lambda: hits.append("hit"))
    with pytest.raises(ModelReservedError):
        await manager.ensure_model_loaded("m")
    assert hits == ["hit"]
    assert manager.last_request_at >= before
    await manager.release("m", token)

    # Réservation sans rappel (manuelle) : 503 identique, rien d'appelé.
    token = object()
    await manager.reserve("m", token)
    with pytest.raises(ModelReservedError):
        await manager.ensure_model_loaded("m")
    assert hits == ["hit"]
    await manager.release("m", token)
    # Le rappel ne survit pas à la libération.
    assert manager._contention_callbacks == {}


@pytest.mark.anyio
@pytest.mark.usefixtures("capacity_settings")
async def test_requetes_actives_visibles(monkeypatch) -> None:
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    assert not manager.has_active_requests()
    add_loaded(manager, model, active_requests=1)
    assert manager.has_active_requests()


# ── Cycle de vie et route d'état ─────────────────────────────────────────────

@pytest.mark.anyio
async def test_pas_de_demarrage_en_cluster(monkeypatch, caplog) -> None:
    monkeypatch.setattr(settings, "autotune_schedule_enabled", True)
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    sched = perf_scheduler.AutotuneScheduler()
    with caplog.at_level("INFO", logger="perf_scheduler"):
        sched.start()
    assert sched._task is None and "mode local" in (sched.state()["reason"] or "")
    assert any("CLUSTER_MODE=cluster" in r.getMessage() for r in caplog.records)

    # Contrôle positif : en local, la tâche démarre, puis s'arrête proprement.
    monkeypatch.setattr(settings, "cluster_mode", "local")
    sched.start()
    assert sched._task is not None and sched.state()["running"]
    await sched.stop()
    assert sched._task is None and not sched.state()["running"]


def test_desactive_par_defaut(monkeypatch) -> None:
    monkeypatch.setattr(settings, "autotune_schedule_enabled", False)
    sched = perf_scheduler.AutotuneScheduler()
    sched.start()
    assert sched._task is None and sched.state()["enabled"] is False


def test_route_d_etat_protegee(monkeypatch) -> None:
    monkeypatch.setattr(settings, "admin_secret", _SECRET)
    client = TestClient(main.app)
    assert client.get("/admin/autotune/schedule").status_code in (401, 403)
    resp = client.get(
        "/admin/autotune/schedule", headers={"Authorization": f"Bearer {_SECRET}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) >= {"enabled", "running", "last_decision", "next_model", "models"}
    assert perf_api.autotune_scheduler is perf_scheduler.scheduler


@pytest.mark.anyio
async def test_histogramme_horaire_sur_sept_jours(tmp_path, monkeypatch) -> None:
    import database as db

    monkeypatch.setattr(settings, "db_path", tmp_path / "sched.db")
    await db.init_db()
    user = await db.create_user(username="sched-test")
    async with db.get_db() as conn:
        for stamp in (
            datetime.now(timezone.utc).replace(hour=3, minute=5) - timedelta(days=1),
            datetime.now(timezone.utc).replace(hour=3, minute=40) - timedelta(days=2),
            datetime.now(timezone.utc).replace(hour=14) - timedelta(days=1),
            datetime.now(timezone.utc) - timedelta(days=30),  # hors fenêtre
        ):
            await conn.execute(
                "INSERT INTO usage_log (user_id, model, timestamp) VALUES (?, 'm', ?)",
                (user["id"], stamp.strftime("%Y-%m-%d %H:%M:%S")),
            )
        await conn.commit()
    counts = await db.get_hourly_request_counts(168)
    assert counts.get(3) == 2 and counts.get(14) == 1
    assert sum(counts.values()) == 3
