"""Historique de télémétrie : agrégat par minute, grille complète, trous conservés."""
from __future__ import annotations

import json

import pytest

import database as db
import telemetry_store as store
from config import settings
from telemetry_collector import TelemetryCollector

NOW = 1_800_000_000  # multiple de 60
GPU = "local/GPU-1"


@pytest.fixture
async def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "db_path", tmp_path / "gateway.db")
    await db.init_db()


def _host(**values: float) -> dict:
    return {("host", "local"): values}


def test_agregat_moyenne_maximum_et_absences() -> None:
    minute = store.MinuteAggregator()
    assert minute.add(NOW, _host(cpu_pct=10, load_1m=2), {}) == []
    assert minute.add(NOW + 30, _host(cpu_pct=30), {}) == []
    rows = minute.add(NOW + 60, _host(cpu_pct=99), {})
    ((ts, scope, key, payload),) = rows
    assert (ts, scope, key) == (NOW, "host", "local")
    # load_1m, absent du second relevé, n'est pas moyenné avec un zéro.
    assert json.loads(payload) == {"cpu_pct": [20, 30], "load_1m": 2}
    ((ts, *_, payload),) = minute.drain()
    assert ts == NOW + 60 and json.loads(payload) == {"cpu_pct": 99}
    assert minute.drain() == []


@pytest.mark.parametrize("window", list(store.WINDOWS))
@pytest.mark.parametrize("interval", [2.0, 5.0, 7.5, 60.0])
def test_grille_bornee_a_360_points_et_plus_grossiere_que_l_intervalle(window, interval) -> None:
    grid = store.make_grid(window, NOW + 17.3, interval)
    assert 0 < grid.count <= store.MAX_POINTS
    assert len(grid.timestamps_ms) == grid.count
    if window in store.MEMORY_WINDOWS:
        assert grid.step >= interval  # sinon un seau sur deux serait vide
        assert grid.index(NOW + 17.3) == grid.count - 1
    assert grid.count * grid.step <= store.WINDOWS[window][0]


@pytest.mark.anyio
async def test_fenetre_longue_moyenne_maximum_et_trous(temp_db) -> None:
    def row(ts: int, payload: dict, scope: str = "host", key: str = "local"):
        return ts, scope, key, json.dumps(payload)

    start = NOW - 6 * 3600
    await store.write_rows([
        row(start + 3600, {"cpu_pct": [20, 80], "metrique_disparue": 1}),
        row(start + 3660, {"cpu_pct": 5}),
        # trou de plusieurs heures
        row(start + 18000, {"cpu_pct": 7, "load_1m": 1}),
        row(start + 18000, {"power_w": [30, 45], "_index": 0, "_name": "NVIDIA GB10"}, "gpu", GPU),
        row(start - 86400, {"cpu_pct": 100}),  # hors fenêtre
    ])
    grid = store.make_grid("6h", NOW, 5)
    await store.fill_from_database(grid)
    result = store.render(grid, "6h", [])

    (host,) = result["hosts"]
    cpu, peak = host["metrics"]["cpu_pct"], host["metrics"]["cpu_pct_max"]
    at = result["ts"].index((start + 3600) * 1000)
    assert cpu[at:at + 3] == [20, 5, None]
    assert peak[at:at + 2] == [80, 5]
    assert [value for value in cpu if value is not None] == [20, 5, 7]
    assert len(cpu) == len(result["ts"]) == 360
    # Colonnes stables, même sans aucune mesure.
    assert set(host["metrics"]["swap_used_bytes"]) == {None}
    assert "metrique_disparue" not in host["metrics"]
    (gpu,) = result["gpus"]
    assert (gpu["node"], gpu["uuid"], gpu["index"], gpu["name"]) == ("local", "GPU-1", 0, "NVIDIA GB10")
    assert max(v for v in gpu["metrics"]["power_w_max"] if v is not None) == 45
    assert set(result["gateway"]["in_flight"]) == {None}


@pytest.mark.anyio
async def test_reechantillonnage_de_30_jours(temp_db) -> None:
    """Un seau de 2 h moyenne ses minutes et garde le pire maximum."""
    grid = store.make_grid("30d", NOW, 5)
    base = grid.start + 10 * grid.step
    await store.write_rows([
        (base, "host", "local", '{"cpu_pct":[10,20]}'),
        (base + 60, "host", "local", '{"cpu_pct":[30,90]}'),
    ])
    await store.fill_from_database(grid)
    columns = grid.columns(("host", "local"))
    assert (columns["cpu_pct"][10], columns["cpu_pct_max"][10]) == (20, 90)
    assert columns["cpu_pct"].count(None) == grid.count - 1


@pytest.mark.anyio
async def test_apres_redemarrage_sqlite_complete_la_memoire(temp_db, monkeypatch) -> None:
    await store.write_rows([
        (NOW - 600, "host", "local", '{"cpu_pct":[40,60]}'),
        (NOW - 60, "host", "local", '{"cpu_pct":50}'),  # aussi couverte par la mémoire
    ])
    collector = TelemetryCollector()
    monkeypatch.setattr("telemetry_collector.time.time", lambda: NOW + 1.0)
    collector._latest = {"ts": NOW * 1000}
    for offset in range(-60, 1, 5):
        collector._ring.add(NOW + offset, _host(cpu_pct=1), {})

    result = await collector.history("15m")

    (host,) = result["hosts"]
    cpu = dict(zip(result["ts"], host["metrics"]["cpu_pct"], strict=True))
    # Une minute archivée vaut pour les douze points de 5 s qu'elle couvre.
    assert [cpu[(NOW - 600 + s) * 1000] for s in range(-5, 65, 5)] == [None, *[40] * 12, None]
    assert cpu[NOW * 1000] == cpu[(NOW - 60) * 1000] == 1
    assert "cpu_pct_max" not in host["metrics"]


@pytest.mark.anyio
async def test_marqueurs_depuis_model_events(temp_db) -> None:
    async with db.get_db() as conn:
        for created, kind in (
            ("2027-01-15T07:30:00+00:00", "crashed"), ("2027-01-01T00:00:00+00:00", "load_ok"),
        ):
            await conn.execute(
                "INSERT INTO model_events (created_at, model_id, kind, detail) VALUES (?, 'm', ?, 'x')",
                (created, kind),
            )
        await conn.commit()
    markers = await store.load_markers(store.make_grid("6h", NOW, 5))
    assert markers == [{"t": (NOW - 1800) * 1000, "kind": "crashed", "model_id": "m"}]


def test_flatten_et_gpu_labels_ignorent_les_gpu_masques() -> None:
    snapshot = {
        "gateway": {"in_flight": 1},
        "totals": {"decode_tps": 10.0},
        "models": [],
        "hosts": [{"node": "local", "cpu_pct": 12.0}],
        "gpus": [
            {
                "node": "local", "index": 0, "uuid": "GPU-visible", "name": "H100",
                "visible": True, "utilization_pct": 50.0, "throttle_reasons": [],
            },
            {
                "node": "local", "index": 1, "uuid": "GPU-cache", "name": "H100",
                "visible": False, "utilization_pct": 99.0, "throttle_reasons": ["thermal"],
            },
        ],
    }
    points = store.flatten(snapshot)
    labels = store.gpu_labels(snapshot)
    assert ("gpu", "local/GPU-visible") in points
    assert ("gpu", "local/GPU-cache") not in points
    assert list(labels) == ["local/GPU-visible"]


@pytest.mark.anyio
async def test_fill_from_database_ignore_valeurs_null_et_non_numeriques(temp_db) -> None:
    start = NOW - 6 * 3600
    await store.write_rows([
        (start + 3600, "host", "local", json.dumps({
            "cpu_pct": None,
            "load_1m": "corrompu",
            "memory_total_bytes": [None, 100],
            "memory_available_bytes": ["texte", 50],
            "swap_total_bytes": True,
            "network_rx_bps": [20, 40],
        })),
    ])
    grid = store.make_grid("6h", NOW, 5)
    await store.fill_from_database(grid)
    result = store.render(grid, "6h", [])
    (host,) = result["hosts"]
    at = result["ts"].index((start + 3600) * 1000)
    assert host["metrics"]["network_rx_bps"][at] == 20
    assert host["metrics"]["network_rx_bps_max"][at] == 40
    assert host["metrics"]["cpu_pct"][at] is None
    assert host["metrics"]["load_1m"][at] is None
    assert host["metrics"]["memory_total_bytes"][at] is None
    assert host["metrics"]["memory_available_bytes"][at] is None
    assert host["metrics"]["swap_total_bytes"][at] is None
