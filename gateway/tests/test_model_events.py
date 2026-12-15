"""
Journal des événements de modèle (`model_events.py`, `events_api.py`).

Couvre : migration d'une base existante, rétention bornée, sink en panne sans
effet sur un chargement, enregistrement des échecs, chargements, évictions et
crashs, routes admin (authentification, acquittement), résumé du statut,
compteurs Prometheus, règles du conseiller et absence de données personnelles.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import database as db
import events_api
import main
import model_events
import model_manager as model_manager_module
from advisor import rules
from config import settings
from request_context import set_request_id
from server_manager import ServerManager
from tests.test_local_capacity_queue import (
    FakeModelDef,
    add_loaded,
    capacity_settings,  # noqa: F401 — fixture réutilisée
    make_manager,
)
from tests.test_server_manager import FakeModelDef as RealFakeModelDef
from tests.test_server_manager import patch_process_and_health

_SECRET = "E" * 40
_HEADERS = {"Authorization": f"Bearer {_SECRET}"}


@pytest.fixture(autouse=True)
def _clean_events():
    model_events.reset()
    model_events.set_sink(None)
    yield
    model_events.reset()
    model_events.set_sink(None)
    # Les tests synchrones partagent le contexte du thread : ne rien y laisser.
    set_request_id("")
    model_events.set_load_source("unknown")


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    db_file = tmp_path / "events_test.db"
    monkeypatch.setattr(settings, "db_path", db_file)
    return db_file


def _event(model_id: str = "m1", kind: str = "crashed", created_at: str | None = None, **extra) -> dict:
    return {
        "model_id": model_id,
        "kind": kind,
        "source": extra.get("source", "watchdog"),
        "created_at": created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detail": extra.get("detail"),
        "data": extra.get("data", {}),
    }


# ── Migration ─────────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_migration_ajoute_la_table_sur_une_base_existante(temp_db):
    await db.init_db()
    # Base « v4 » : on retire la table et on recule la version, données conservées.
    user = await db.create_user(username="u-migration")
    conn = sqlite3.connect(temp_db)
    conn.execute("DROP TABLE model_events")
    conn.execute("PRAGMA user_version = 4")
    conn.commit()
    conn.close()

    await db.init_db()

    conn = sqlite3.connect(temp_db)
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kept = conn.execute("SELECT COUNT(*) FROM users WHERE id = ?", (user["id"],)).fetchone()[0]
    conn.close()
    assert version == db.SCHEMA_VERSION >= 5
    assert "model_events" in tables
    assert kept == 1


# ── Rétention ─────────────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_retention_par_age_et_par_modele(temp_db, monkeypatch):
    await db.init_db()
    monkeypatch.setattr(db, "MODEL_EVENTS_KEEP_PER_MODEL", 5)
    old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat(timespec="seconds")
    await db.save_model_event(_event("ancien", created_at=old))
    assert len(await db.list_model_events("ancien")) == 0  # purgé à sa propre insertion

    for _ in range(8):
        await db.save_model_event(_event("m1", kind="evicted"))
    await db.save_model_event(_event("m2"))
    rows = await db.list_model_events("m1", limit=50)
    assert len(rows) == 5
    assert rows[0]["id"] > rows[-1]["id"]  # le plus récent d'abord
    assert len(await db.list_model_events("m2")) == 1  # l'autre modèle est intact


# ── Enregistrement depuis le gestionnaire local ───────────────────────────────

@pytest.mark.anyio
async def test_sink_en_panne_ne_casse_pas_un_chargement(monkeypatch, capacity_settings):  # noqa: F811
    def broken_sink(event):
        raise RuntimeError("disque plein")

    model_events.set_sink(broken_sink)
    manager = make_manager(monkeypatch, [FakeModelDef("m1", 5.0)])
    server = await manager.ensure_model_loaded("m1")
    assert server.state.value == "ready"


@pytest.mark.anyio
async def test_echec_et_succes_de_chargement_journalises(monkeypatch, capacity_settings):  # noqa: F811
    seen: list[model_events.ModelEvent] = []
    model_events.set_sink(seen.append)
    model = FakeModelDef("m1", 5.0, fail_message="option refusée")
    manager = make_manager(monkeypatch, [model])

    model_events.set_load_source("admin")
    with pytest.raises(RuntimeError):
        await manager.ensure_model_loaded("m1")
    assert [(e.kind, e.source) for e in seen] == [("load_failed", "admin")]
    assert "option refusée" in seen[0].detail
    assert model_events.counter("load_failed", "m1") == 1
    summary = model_events.incident_summary("m1")
    assert summary["unacked_incidents"] == 1
    assert summary["last_incident"]["kind"] == "load_failed"
    # Le statut que la console interroge porte le résumé.
    entry = next(m for m in manager.status()["models"] if m["id"] == "m1")
    assert entry["unacked_incidents"] == 1

    model.fail_message = None
    seen.clear()
    model_events.set_load_source("v1")
    await asyncio.gather(*(manager.ensure_model_loaded("m1") for _ in range(3)))
    # Un seul chargement, donc un seul événement, malgré trois appelants.
    assert [(e.kind, e.source) for e in seen] == [("load_ok", "v1")]


@pytest.mark.anyio
async def test_eviction_lru_journalisee(monkeypatch, capacity_settings):  # noqa: F811
    seen: list[model_events.ModelEvent] = []
    model_events.set_sink(seen.append)
    old, new = FakeModelDef("old", 10.0), FakeModelDef("new", 10.0)
    manager = make_manager(monkeypatch, [old, new])
    add_loaded(manager, old)

    await manager.ensure_model_loaded("new")
    evictions = [e for e in seen if e.kind == "evicted"]
    assert len(evictions) == 1
    assert evictions[0].model_id == "old"
    assert evictions[0].data["evicted_for"] == "new"
    assert model_events.counter("evicted", "old") == 1


@pytest.mark.anyio
async def test_crash_journalise_avec_code_de_sortie(monkeypatch):
    monkeypatch.setattr(settings, "idle_check_interval_seconds", 3600)
    seen: list[model_events.ModelEvent] = []
    model_events.set_sink(seen.append)
    mgr = ServerManager(RealFakeModelDef("m1"), port=9001)
    mgr.on_event = lambda kind, data: model_manager_module._record_manager_event("m1", kind, data)
    patch_process_and_health(mgr, monkeypatch)
    await mgr.ensure_loaded()
    set_request_id("req-du-chargement")  # ne doit pas être rattaché au crash

    mgr._stderr_tail.append("0.00.1 E srv    load_model: failed to open /srv/models/secret.gguf")
    mgr._process.returncode = -9
    assert await mgr.reap_if_crashed() is True

    assert len(seen) == 1
    event = seen[0]
    assert (event.kind, event.source) == ("crashed", "watchdog")
    assert event.data["returncode"] == -9
    assert "SIGKILL" in event.data["exit"]
    assert "request_id" not in event.data
    assert "/srv/models" not in (event.detail or "") and "<chemin>" in event.detail
    assert model_events.counter("crashed", "m1") == 1


@pytest.mark.anyio
async def test_callback_d_evenement_en_panne_n_empeche_pas_le_nettoyage(monkeypatch):
    monkeypatch.setattr(settings, "idle_check_interval_seconds", 3600)
    unloaded: list[str] = []
    mgr = ServerManager(RealFakeModelDef("m1"), port=9001, on_unload=unloaded.append)

    def broken(kind, data):
        raise RuntimeError("bug")

    mgr.on_event = broken
    patch_process_and_health(mgr, monkeypatch)
    await mgr.ensure_loaded()
    mgr._process.returncode = 1
    assert await mgr.reap_if_crashed() is True
    assert unloaded == ["m1"]


# ── Données personnelles ──────────────────────────────────────────────────────

def test_aucune_donnee_personnelle_dans_un_evenement():
    set_request_id("req-42")
    event = model_events.record(
        "m1", "load_failed",
        detail="échec pour alice@example.org sur /home/alice/model.gguf via https://hf.co/x",
        data={"username": "alice", "email": "alice@example.org", "notes": "VIP",
              "prompt": "secret", "returncode": 1},
    )
    assert event is not None
    # Contrôle positif : les faits techniques autorisés passent.
    assert event.data["returncode"] == 1
    assert event.data["request_id"] == "req-42"
    for key in ("username", "email", "notes", "prompt"):
        assert key not in event.data
    assert "/home/alice" not in event.detail and "<chemin>" in event.detail
    assert "https://" not in event.detail and "<url>" in event.detail


def test_type_inconnu_ignore_sans_lever():
    assert model_events.record("m1", "inconnu") is None


def test_compteurs_bornes():
    for i in range(model_events.MAX_COUNTER_MODELS + 5):
        model_events.record(f"m{i}", "evicted")
    assert model_events.counter("evicted", "m0") == 1
    assert model_events.counter("evicted", "__overflow__") == 5


# ── Routes admin ──────────────────────────────────────────────────────────────

class _Registry:
    def __init__(self, ids):
        self._ids = set(ids)

    def get(self, model_id):
        return object() if model_id in self._ids else None


class _Manager:
    def __init__(self, ids):
        self.registry = _Registry(ids)


@pytest.fixture
def client(temp_db, monkeypatch):
    asyncio.run(db.init_db())
    monkeypatch.setattr(settings, "admin_secret", _SECRET)
    monkeypatch.setattr(events_api, "model_manager", _Manager({"m1"}))
    return TestClient(main.app)


def test_routes_reservees_a_l_admin(client):
    assert client.get("/admin/models/m1/events").status_code in (401, 403)
    assert client.post("/admin/models/m1/events/ack").status_code in (401, 403)
    # Contrôle positif : avec le secret, les routes répondent.
    assert client.get("/admin/models/m1/events", headers=_HEADERS).status_code == 200
    assert client.post("/admin/models/m1/events/ack", headers=_HEADERS).status_code == 200
    assert client.get("/admin/models/absent/events", headers=_HEADERS).status_code == 404


def test_liste_et_acquittement(client):
    asyncio.run(db.save_model_event(_event("m1", "crashed", data={"returncode": -9})))
    asyncio.run(db.save_model_event(_event("m1", "load_ok", source="v1")))
    model_events.restore_summary("m1", 1, "crashed", "2026-12-11T00:00:00+00:00")

    rows = client.get("/admin/models/m1/events?limit=10", headers=_HEADERS).json()
    assert [r["kind"] for r in rows] == ["load_ok", "crashed"]
    assert rows[1]["data"]["returncode"] == -9
    assert all(r["acknowledged_at"] is None for r in rows)
    serialized = json.dumps(rows)
    assert "username" not in serialized and "email" not in serialized

    ack = client.post("/admin/models/m1/events/ack", headers=_HEADERS).json()
    assert ack == {"model_id": "m1", "acknowledged": 2}
    rows = client.get("/admin/models/m1/events", headers=_HEADERS).json()
    assert all(r["acknowledged_at"] for r in rows)
    assert model_events.incident_summary("m1")["unacked_incidents"] == 0


@pytest.mark.anyio
async def test_resume_rehydrate_au_demarrage(temp_db, monkeypatch):
    await db.init_db()
    await db.save_model_event(_event("m1", "load_failed"))
    await db.save_model_event(_event("m1", "crashed"))
    await db.save_model_event(_event("m1", "evicted"))
    await db.save_model_event(_event("retire", "crashed"))
    monkeypatch.setattr(events_api, "model_manager", _Manager({"m1"}))

    await events_api.start_persistence()
    try:
        summary = model_events.incident_summary("m1")
        assert summary["unacked_incidents"] == 2
        assert summary["last_incident"]["kind"] == "crashed"
        assert model_events.incident_summary("retire")["unacked_incidents"] == 0
    finally:
        events_api.detach_persistence()


# ── Conseiller ────────────────────────────────────────────────────────────────

def _ctx(events: dict | None) -> rules.Context:
    return rules.Context(
        model_id="m1", llama_params={"ctx_size": 8192, "parallel": 1}, speculative=None,
        vram_gb=4.0, unified=False, header=None, plan=None, replan=lambda patch: None,
        events=events,
    )


def _summary(rows: list[dict]) -> dict:
    return events_api.summarize(rows, window_hours=24)


def test_regle_crashs_repetes_sigkill():
    rows = [
        {"kind": "crashed", "created_at": "2026-12-11T10:00:00+00:00", "source": "watchdog",
         "detail": "CUDA error", "data": {"returncode": -9, "exit": "code -9, signal SIGKILL"}},
        {"kind": "crashed", "created_at": "2026-12-11T08:00:00+00:00", "source": "watchdog",
         "detail": None, "data": {"returncode": 137}},
    ]
    findings = rules.evaluate(_ctx(_summary(rows)), rules.EVENT_RULES)
    crash = next(f for f in findings if f.id == "stability.crashes")
    assert crash.severity == "warning"
    assert "OOM killer" in crash.detail and "ctx_size" in crash.detail
    assert crash.evidence["signal"] == "SIGKILL"


def test_regle_un_seul_crash_reste_informatif():
    rows = [{"kind": "crashed", "created_at": "t", "data": {"returncode": 1}}]
    crash = rules.evaluate(_ctx(_summary(rows)), rules.EVENT_RULES)[0]
    assert crash.severity == "info"


def test_regle_echecs_de_chargement_repetes():
    rows = [
        {"kind": "load_failed", "created_at": "t2", "source": "v1", "detail": "option refusée"},
        {"kind": "load_failed", "created_at": "t1", "source": "admin", "detail": "autre"},
    ]
    finding = rules.evaluate(_ctx(_summary(rows)), rules.EVENT_RULES)[0]
    assert finding.id == "stability.load_failures"
    assert finding.severity == "warning"
    assert "option refusée" in finding.detail  # dernier diagnostic


def test_regle_evictions_frequentes():
    rows = [{"kind": "evicted", "created_at": "t"}] * 3 + [{"kind": "load_ok", "created_at": "t"}] * 3
    finding = rules.evaluate(_ctx(_summary(rows)), rules.EVENT_RULES)[0]
    assert (finding.id, finding.severity) == ("stability.lru_thrash", "info")
    assert rules.evaluate(_ctx(_summary(rows[1:3])), rules.EVENT_RULES) == []


def test_regles_muettes_sans_journal():
    assert rules.evaluate(_ctx(None), rules.EVENT_RULES) == []


# ── Changements de configuration lus par le conseiller (vérification avant/après) ─

@pytest.mark.anyio
async def test_resume_du_conseiller_donne_les_deux_derniers_changements_sur_7_jours(temp_db, monkeypatch):
    await db.init_db()
    now = datetime.now(timezone.utc)

    def at(**delta) -> str:
        return (now - timedelta(**delta)).isoformat(timespec="seconds")

    for age, keys in (({"days": 6}, ["vram_gb"]), ({"days": 3}, ["llama_params"]),
                      ({"days": 2}, ["speculative"]), ({"days": 20}, ["mmproj_path"])):
        await db.save_model_event(_event(
            "m1", kind="config_changed", created_at=at(**age), source="admin",
            data={"changed_keys": keys},
        ))
    await db.save_model_event(_event("m1", kind="crashed", created_at=at(hours=1)))
    await db.save_model_event(_event("m2", kind="config_changed", created_at=at(hours=1),
                                     data={"changed_keys": ["llama_params"]}))

    summary = await events_api.advisor_summary("m1")

    assert [c["changed_keys"] for c in summary["config_changes"]] == [["speculative"], ["llama_params"]]
    assert summary["config_changes"][0]["created_at"] > summary["config_changes"][1]["created_at"]
    # Les comptes d'incidents gardent leur fenêtre de 24 h (le changement d'il y a 2 jours n'y est pas).
    assert summary["counts"]["crashed"] == 1 and summary["counts"]["config_changed"] == 0
    # Positive control : le filtre `kind` ne perd ni les autres types ni les autres modèles.
    assert len(await db.list_model_events("m1", limit=50)) == 5
    assert len(await db.list_model_events("m1", kind="config_changed")) == 4
    assert len(await db.list_model_events("m1", kind="crashed")) == 1


# ── Chronologie lue par la règle `stability.idle_thrash` ──────────────────────

def test_resume_chronologie_du_plus_ancien_au_plus_recent_sans_donnees_hors_liste():
    rows = [  # le plus récent d'abord, comme `db.list_model_events`
        {"kind": "load_ok", "created_at": "t3", "source": "v1", "detail": "x",
         "data": {"load_seconds": 12.5, "request_id": "r-1", "node": "n1"}},
        {"kind": "crashed", "created_at": "t2", "data": {"returncode": 1}},
        {"kind": "idle_unloaded", "created_at": "t1", "data": {"idle_seconds": 301.0}},
        {"kind": "evicted", "created_at": "t0", "data": {"evicted_for": "autre", "idle_seconds": True}},
    ]
    timeline = _summary(rows)["timeline"]
    assert timeline == [
        {"kind": "evicted", "created_at": "t0"},          # booléen et texte écartés
        {"kind": "idle_unloaded", "created_at": "t1", "idle_seconds": 301.0},
        {"kind": "load_ok", "created_at": "t3", "load_seconds": 12.5},
    ]
    # Contrôle positif : la chronologie est bien alimentée, et les compteurs restent complets.
    assert _summary(rows)["counts"]["crashed"] == 1
    assert _summary([])["timeline"] == []


@pytest.mark.anyio
async def test_resume_du_conseiller_porte_la_chronologie_des_retours(temp_db):
    await db.init_db()
    now = datetime.now(timezone.utc)

    def at(minutes: int) -> str:
        return (now - timedelta(minutes=minutes)).isoformat(timespec="seconds")

    await db.save_model_event(_event("m1", "idle_unloaded", created_at=at(50), data={"idle_seconds": 300.4}))
    await db.save_model_event(_event("m1", "load_ok", created_at=at(40), source="v1",
                                     data={"load_seconds": 18.2}))
    await db.save_model_event(_event("m1", "idle_unloaded", created_at=at(30), data={"idle_seconds": 300.9}))
    await db.save_model_event(_event("m2", "idle_unloaded", created_at=at(20)))

    summary = await events_api.advisor_summary("m1")

    assert [(e["kind"], e.get("load_seconds"), e.get("idle_seconds")) for e in summary["timeline"]] == [
        ("idle_unloaded", None, 300.4), ("load_ok", 18.2, None), ("idle_unloaded", None, 300.9),
    ]
    assert all(set(e) <= {"kind", "created_at", "load_seconds", "idle_seconds"} for e in summary["timeline"])


def test_regle_retours_apres_inactivite_sur_un_resume_reel():
    base = datetime(2026, 12, 11, 8, 0, tzinfo=timezone.utc)
    rows: list[dict] = []
    for i in range(3):  # trois cycles, le plus récent d'abord
        unloaded = base + timedelta(minutes=20 * i)
        rows.insert(0, {"kind": "idle_unloaded", "created_at": unloaded.isoformat(),
                        "data": {"idle_seconds": 300.0}})
        rows.insert(0, {"kind": "load_ok", "created_at": (unloaded + timedelta(seconds=140)).isoformat(),
                        "data": {"load_seconds": 20.0}})
    ctx = _ctx(_summary(rows))
    ctx.idle_timeout_seconds = 300
    finding = next(f for f in rules.evaluate(ctx, rules.EVENT_RULES) if f.id == "stability.idle_thrash")
    assert finding.evidence["idle_returns"] == 3
    # 140 s moins 20 s de chargement = 120 s ; 300 + 120 = 420 s.
    assert finding.patch == {"idle_timeout_seconds": 420}
