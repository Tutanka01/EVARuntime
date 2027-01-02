"""Collecteur unique : isolement des pannes, cycle de vie, routes, confidentialité."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import live_stats
import main
import metrics
import node_telemetry
import telemetry_api
import telemetry_collector as module
import telemetry_schemas
import telemetry_store
from config import settings
from node_telemetry import NodeTelemetry, ProbeSlot
from telemetry import BoundedHistogram
from telemetry_collector import TelemetryCollector, collector

SECRET = "SECRET-DU-PROMPT"
HEADERS = {"Authorization": f"Bearer {settings.admin_secret}"}
GPU = {
    "index": 0, "uuid": "GPU-gb10", "name": "NVIDIA GB10", "visible": True,
    "utilization_pct": 96.0, "memory_utilization_pct": 0.0, "temperature_c": 46.0,
    "temperature_limit_c": 97.0, "power_w": 32.0, "power_limit_w": None,
    "clock_sm_mhz": 2561.0, "clock_sm_max_mhz": 3003.0, "clock_mem_mhz": None,
    "fan_pct": None, "pstate": "P0", "throttle_reasons": ["thermal"],
    "memory_used_mb": None, "memory_total_mb": None, "pcie_gen": 1, "pcie_width": 1,
    "ecc_uncorrected": None,
    "processes": [
        {"pid": 4242, "name": None, "memory_mb": 24859.0},
        {"pid": 7, "name": "python3", "memory_mb": 385.0},
    ],
}


class _Manager:
    """Un llama-server READY qui génère 100 tokens entre deux relevés."""

    state = SimpleNamespace(value="ready")
    process_exited = False
    is_pinned = True
    idle_seconds = 12.0
    uptime_seconds = 60.0

    def __init__(self) -> None:
        self._process = SimpleNamespace(pid=4242, returncode=None)
        self.model = SimpleNamespace(
            idle_timeout_seconds=0,
            llama_params=SimpleNamespace(ctx_size=131072, parallel=6),
        )
        self.decoded = 0

    def llama_url(self, path: str) -> str:
        return f"http://llama{path}"

    def auth_headers(self) -> dict[str, str]:
        return {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text="llamacpp:tokens_predicted_total 0\n")
        self.decoded += 100
        return httpx.Response(200, json=[{
            "id": 0, "is_processing": True, "id_task": 1, "n_ctx": 131072,
            "n_prompt_tokens": 50, "next_token": [{"n_decoded": self.decoded}],
            "prompt": SECRET, "generated": SECRET, "params": {"stop": [SECRET]},
        }])


class _GpuProbe:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result, self.error = result, error

    async def sample(self):
        if self.error:
            raise self.error
        return self.result


def _node(manager: _Manager, gpu_probe) -> NodeTelemetry:
    return NodeTelemetry(
        "local",
        managers=lambda: {"modele": manager},
        gpu_probe=gpu_probe,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(manager.handler)),
    )


@pytest.mark.anyio
async def test_releve_complet_attribue_les_processus_et_tait_le_contenu() -> None:
    manager = _Manager()
    node = _node(manager, _GpuProbe([GPU]))
    try:
        await node.sample(2.0, 30.0)
        await asyncio.sleep(0.05)
        sample = await node.sample(2.0, 30.0)
    finally:
        await node.stop()

    (model,) = sample["models"]
    assert model["decode_tps"] > 0
    assert model["gpu_memory_mb"] == 24859
    assert model["idle_seconds"] == 0  # une requête est en cours
    assert model["idle_timeout_seconds"] is None  # 0 = jamais déchargé
    owners = {p["pid"]: p["model_id"] for p in sample["gpus"][0]["processes"]}
    assert owners == {4242: "modele", 7: None}
    assert sample["host"]["unified_memory"] is True
    assert sample["process"]["rss_bytes"] > 0
    assert sample["unavailable"] == {}
    # Contrôle positif : la fixture `/slots` contient bien le secret.
    assert SECRET in manager.handler(httpx.Request("GET", "http://llama/slots")).text
    assert SECRET not in json.dumps(sample)
    # Le schéma de l'agent accepte exactement ce que produit la sonde.
    telemetry_schemas.NodeTelemetryPayload.model_validate(sample)


@pytest.mark.anyio
async def test_une_sonde_en_echec_ne_prive_pas_les_autres() -> None:
    node = _node(_Manager(), _GpuProbe(error=RuntimeError(f"/chemin/{SECRET}")))
    try:
        sample = await node.sample(2.0, 30.0)
    finally:
        await node.stop()
    assert sample["unavailable"] == {"gpu": "probe_error"}
    assert sample["gpus"] == []
    assert sample["host"]["memory_total_bytes"] > 0
    assert sample["models"][0]["slots_busy"] == 1


@pytest.mark.anyio
async def test_sonde_lente_ni_attendue_ni_relancee_puis_perimee() -> None:
    now = [0.0]
    release, blocked = asyncio.Event(), asyncio.Event()
    runs = 0

    async def slow():
        nonlocal runs
        runs += 1
        if runs > 1:
            blocked.set()
            await release.wait()
        return runs

    slot = ProbeSlot("lente", slow, clock=lambda: now[0])
    await slot.kick()
    assert slot.current(15) == 1
    first = slot.kick()
    # Avant Python 3.12, `wait_for` démarre la sonde un tour de boucle plus tard.
    await asyncio.wait_for(blocked.wait(), 1)
    assert slot.kick() is first and runs == 2  # une seule à la fois
    now[0] = 10
    assert slot.current(15) == 1  # le dernier relevé sert encore
    now[0] = 20
    assert slot.current(15) is None  # puis n'est plus présenté comme actuel
    release.set()
    await first
    assert slot.current(15) == 2


@pytest.mark.anyio
async def test_sonde_figee_abandonnee_avec_un_code() -> None:
    slot = ProbeSlot("figée", asyncio.Event().wait, timeout=0.01)
    await slot.kick()
    assert slot.error == "timeout"
    await slot.stop()


@pytest.mark.anyio
async def test_modele_recharge_repart_d_un_nouveau_suivi() -> None:
    managers = {"modele": _Manager()}
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: managers["modele"].handler(request)
    ))
    node = NodeTelemetry(
        "local", managers=lambda: managers, gpu=False, http_client=client,
    )
    try:
        await node.sample(2.0, 30.0)
        managers["modele"] = _Manager()
        sample = await node.sample(2.0, 30.0)
        assert sample["models"][0]["decode_tps"] is None
        managers.clear()
        assert (await node.sample(2.0, 30.0))["llama"] == {}
        assert node._llama == {}
    finally:
        await node.stop()


def test_totaux_distinguent_zero_et_inconnu() -> None:
    model = {name: None for name in telemetry_store.TOTAL_METRICS}
    assert module._totals([])["decode_tps"] == 0  # rien de chargé : vraiment nul
    assert module._totals([{**model, "state": "ready"}])["decode_tps"] is None
    totals = module._totals([
        {**model, "state": "ready", "decode_tps": 40.5, "slots_busy": 2},
        {**model, "state": "ready", "slots_busy": 1},
        {**model, "state": "loading"},
    ])
    assert (totals["decode_tps"], totals["slots_busy"]) == (40.5, 3)


# ── Cycle de vie et routes ────────────────────────────────────────────────────

@pytest.fixture
def fast(tmp_path, monkeypatch):
    """Lifespan réel sur une base jetable, premier relevé immédiat, faux GPU."""
    monkeypatch.setattr(settings, "db_path", tmp_path / "gateway.db")
    monkeypatch.setattr(settings, "telemetry_interval_seconds", 2.0)
    monkeypatch.setattr(module, "_FIRST_SAMPLE_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(
        node_telemetry, "GpuTelemetryProbe", lambda **_: _GpuProbe([GPU])
    )
    telemetry_api._cache.clear()
    yield tmp_path / "gateway.db"
    collector._latest = None


def _wait_for_sample(client: TestClient) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        body = client.get("/admin/telemetry/live", headers=HEADERS).json()
        if body["ts"] is not None:
            return body
        time.sleep(0.05)
    raise AssertionError("aucun relevé")


def test_lifespan_relance_sans_fuite_et_minute_ecrite_a_l_arret(fast, monkeypatch) -> None:
    manager = _Manager()
    monkeypatch.setattr(module, "_manager", lambda: SimpleNamespace(
        _managers={"modele": manager},
        registry=SimpleNamespace(list_all=list),
        status=lambda: {"capacity_queue": {"enabled": True, "waiters": 3, "max_waiters": 100}},
    ))
    for _ in range(3):
        with TestClient(main.app) as client:
            body = _wait_for_sample(client)
            assert body["enabled"] and not body["stale"]
            assert body["gateway"]["queue_waiters"] == 3
            assert [gpu["uuid"] for gpu in body["gpus"]] == ["GPU-gb10"]
            # Un modèle injoignable (faux port) garde son état, sans mesure.
            assert body["models"][0]["state"] == "ready"
            assert body["models"][0]["decode_tps"] is None
            assert "llama:modele" in body["unavailable"]
            history = client.get("/admin/telemetry/history?window=15m", headers=HEADERS).json()
            assert history["gpus"][0]["metrics"]["throttled"][-1] == 1
            text = client.get("/admin/metrics/prometheus", headers=HEADERS).text
            assert 'eva_gpu_utilization_ratio{node="local",gpu_uuid="GPU-gb10"} 0.96' in text
            assert 'eva_gpu_power_watts{node="local",gpu_uuid="GPU-gb10"} 32' in text
            assert "eva_capacity_queue_waiters 3" in text
        assert collector._tasks == [] and collector._node is None

    with sqlite3.connect(fast) as conn:
        rows = conn.execute("SELECT scope, key, payload FROM telemetry_samples").fetchall()
    assert {(scope, key) for scope, key, _ in rows} >= {
        ("gateway", ""), ("host", "local"), ("gpu", "local/GPU-gb10"),
    }


def test_collecte_desactivee_reste_inerte(fast, monkeypatch) -> None:
    monkeypatch.setattr(settings, "telemetry_enabled", False)
    collector._latest = None
    with TestClient(main.app) as client:
        assert collector._tasks == []
        body = client.get("/admin/telemetry/live", headers=HEADERS).json()
        history = client.get("/admin/telemetry/history?window=24h", headers=HEADERS)
    assert body["enabled"] is False and body["ts"] is None and body["stale"] is True
    assert body["hosts"] == [] and body["totals"]["decode_tps"] is None
    assert body["gateway"]["uptime_seconds"] >= 0
    assert history.status_code == 200 and len(history.json()["ts"]) == 360


@pytest.mark.anyio
async def test_base_en_panne_n_arrete_rien_et_garde_les_minutes(monkeypatch) -> None:
    failing = True
    written: list = []

    async def write(rows):
        if failing:
            raise sqlite3.OperationalError("database is locked")
        written.extend(rows)

    monkeypatch.setattr(telemetry_store, "write_rows", write)
    subject = TelemetryCollector()
    subject._pending = [(0, "host", "local", "{}")]
    await subject._write_pending()
    assert len(subject._pending) == 1
    subject._pending.append((60, "host", "local", "{}"))
    failing = False
    await subject._write_pending()
    assert [row[0] for row in written] == [0, 60] and subject._pending == []


def test_routes_reservees_a_l_admin() -> None:
    client = TestClient(main.app)
    for path in ("/admin/telemetry/live", "/admin/telemetry/history"):
        assert client.get(path).status_code in (401, 403)
        assert client.get(path, headers={"Authorization": "Bearer faux"}).status_code in (401, 403)
    assert client.get("/admin/telemetry/history?window=2h", headers=HEADERS).status_code == 422


@pytest.mark.anyio
async def test_metriques_llama_lues_dans_le_releve_frais_sinon_sondees(monkeypatch) -> None:
    direct = {"modele": {"tokens_per_second": 1}}

    async def scrape():
        return direct

    monkeypatch.setattr(metrics, "_collect_llama_metrics_local", scrape)
    collected = {"modele": {"decode_tokens_per_second": 144.0}}
    monkeypatch.setattr(collector, "_llama", collected)
    monkeypatch.setattr(collector, "_latest", {"ts": time.time() * 1000})
    assert await metrics._collect_llama_metrics() == collected
    monkeypatch.setattr(collector, "_latest", {"ts": (time.time() - 3600) * 1000})
    assert await metrics._collect_llama_metrics() == direct


def test_refus_exposes_en_compteur_monotone() -> None:
    before = live_stats.refusal_totals()["queue_full"]
    live_stats.record_refusal("queue_full", 503)
    text = TestClient(main.app).get("/admin/metrics/prometheus", headers=HEADERS).text
    assert f'eva_refusals_total{{reason="queue_full"}} {before + 1}' in text


@pytest.mark.anyio
async def test_probe_slot_blocking_ne_relance_pas_tant_que_le_thread_bloque() -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def slow_blocking() -> int:
        nonlocal calls
        calls += 1
        started.set()
        release.wait(timeout=5.0)
        return calls

    slot = ProbeSlot.blocking("nfs", slow_blocking, timeout=0.05)
    try:
        await slot.kick()
        assert started.is_set()
        assert slot.error == "timeout"
        assert calls == 1

        # Nouveau kick alors que le thread est toujours bloqué : aucune seconde exécution.
        await slot.kick()
        assert slot.error == "timeout"
        assert calls == 1

        # Kick puis déblocage pendant l'attente : récupère le travail d'origine sans relancer.
        pending = slot.kick()
        await asyncio.sleep(0.01)
        release.set()
        await pending
        assert slot.error is None
        assert slot.current(15.0) == 1
        assert calls == 1

        # Une fois terminé, le kick suivant lance un nouvel appel.
        await slot.kick()
        assert slot.current(15.0) == 2
        assert calls == 2
    finally:
        release.set()
        await slot.stop()
    assert slot._executor is None


@pytest.mark.anyio
async def test_node_telemetry_disk_roles_hors_boucle_et_gpu_masque(monkeypatch) -> None:
    loop_tid = threading.get_ident()
    role_tids: list[int] = []

    def disk_roles():
        role_tids.append(threading.get_ident())
        return ()

    hidden_gpu = {
        **GPU,
        "uuid": "GPU-h100-hidden",
        "visible": False,
        "memory_total_mb": 81559.0,
        "processes": [{"pid": 999, "name": None, "memory_mb": 1000.0}],
    }
    node = NodeTelemetry(
        "local",
        disk_roles=disk_roles,
        gpu_probe=_GpuProbe([GPU, hidden_gpu]),
    )
    try:
        sample = await node.sample(2.0, 30.0)
    finally:
        await node.stop()

    assert role_tids and all(tid != loop_tid for tid in role_tids)
    # Le GPU visible est GB10 (memory_total_mb=None) : le GPU masqué H100 ne fausse pas unified_memory.
    assert sample["host"]["unified_memory"] is True
    by_uuid = {gpu["uuid"]: gpu for gpu in sample["gpus"]}
    assert by_uuid["GPU-h100-hidden"]["processes"] == []
    assert by_uuid["GPU-gb10"]["processes"][0]["name"] == "inconnu"

    # Contrôle inverse : si le GPU visible a sa propre VRAM, unified_memory vaut False.
    assert NodeTelemetry._is_unified([
        {**GPU, "visible": False},
        {**hidden_gpu, "visible": True},
    ]) is False
    # Repli sur tous si aucun GPU n'est visible.
    assert NodeTelemetry._is_unified([{**GPU, "visible": False}]) is True


@pytest.mark.anyio
async def test_stop_attend_annulation_du_writer_bloque(monkeypatch) -> None:
    started = asyncio.Event()
    cancelled = False

    async def stuck_write(_rows):
        nonlocal cancelled
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr(telemetry_store, "write_rows", stuck_write)
    monkeypatch.setattr(module, "_STOP_WRITE_TIMEOUT_SECONDS", 0.05)

    subject = TelemetryCollector()
    subject._pending = [(0, "host", "local", "{}")]
    writer = asyncio.create_task(subject._write_pending())
    subject._writer = writer
    await asyncio.wait_for(started.wait(), 1.0)

    await subject.stop()
    assert writer.done()
    assert cancelled is True
    assert subject._writer is None


@pytest.mark.anyio
async def test_telemetry_api_evince_echec_et_coalesce_1h(monkeypatch) -> None:
    telemetry_api.clear_cache()
    calls = 0
    gate = asyncio.Event()
    fail_first = True

    async def fake_history(window: str):
        nonlocal calls, fail_first
        calls += 1
        if fail_first:
            fail_first = False
            await gate.wait()
            raise RuntimeError("sqlite busy")
        return {"window": window, "calls": calls}

    monkeypatch.setattr(telemetry_api.collector, "history", fake_history)

    # Le client 1 part avant l'échec : la tâche échoue en arrière-plan mais est évincée.
    caller1 = asyncio.create_task(telemetry_api._cached_history("6h"))
    await asyncio.sleep(0)
    caller1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller1
    gate.set()
    await asyncio.sleep(0.02)
    assert "6h" not in telemetry_api._cache

    # Le client suivant lance un calcul neuf au lieu de recevoir l'erreur précédente.
    fresh = await telemetry_api._cached_history("6h")
    assert fresh == {"window": "6h", "calls": 2}

    # `1h` passe par le cache court et fusionne les requêtes concurrentes.
    first, second = await asyncio.gather(
        telemetry_api.telemetry_history("1h"),
        telemetry_api.telemetry_history("1h"),
    )
    assert first == second == {"window": "1h", "calls": 3}

    telemetry_api.clear_cache()
    assert telemetry_api._cache == {}


# ── Histogramme borné (télémétrie) ───────────────────────────────────────────

def test_histogram_snapshot_uses_fixed_non_cumulative_buckets() -> None:
    histogram = BoundedHistogram("test_seconds", "test", (0.1, 1.0), max_series=4)

    histogram.observe(0.05, model="m1")
    histogram.observe(0.5, model="m1")
    histogram.observe(2.0, model="m1")
    histogram.observe(-1.0, model="m1")

    series = histogram.snapshot().series
    assert len(series) == 1
    assert series[0].buckets == (1, 1)
    assert series[0].count == 3
    assert series[0].total == 2.55


def test_histogram_cardinality_is_strictly_bounded() -> None:
    histogram = BoundedHistogram("test_seconds", "test", (1.0,), max_series=2)

    histogram.observe(0.1, model="m1", node="n1", outcome="success")
    histogram.observe(0.2, model="m2", node="n2", outcome="error")
    histogram.observe(0.3, model="m3", node="n3", outcome="timeout")

    series = histogram.snapshot().series
    assert len(series) == 2
    overflow = next(item for item in series if item.model == "__overflow__")
    assert overflow.node == "__overflow__"
    assert overflow.outcome == "other"
    assert overflow.count == 2


def test_histogram_normalizes_labels_and_can_reset() -> None:
    histogram = BoundedHistogram("test_seconds", "test", (1.0,))
    histogram.observe(0.1, model="", node="", outcome="unexpected")

    series = histogram.snapshot().series[0]
    assert (series.model, series.node, series.outcome) == ("unknown", "local", "other")

    histogram.reset()
    assert histogram.snapshot().series == ()
