"""Télémétrie en cluster : agrégation par nœud, agent antérieur, payload hostile."""
from __future__ import annotations

import asyncio

import httpx
import pytest

import telemetry_collector as module
from cluster.node_client import NodeProtocolError, NodeUnreachableError, RemoteNodeClient
from config import settings
from node_telemetry import ProbeSlot
from tests.test_cluster_manager import FakeModelDef, FakeNodeBackend, make_manager

PAYLOAD = {
    "node": "usurpé",
    "gpus": [{
        "node": "usurpé", "uuid": "GPU-1", "name": "NVIDIA L40S", "visible": True,
        "utilization_pct": 88.0, "chemin": "/secret",
    }],
    "host": {"node": "usurpé", "cpu_pct": 12.5, "unified_memory": False, "disks": []},
    "models": [{"id": "m1", "node": "usurpé", "state": "ready", "decode_tps": 80.0, "prompt": "x"}],
    "llama": {"m1": {"requests_processing": 2, "decode_tokens_per_second": 80.0}},
    "unavailable": {"disks": "timeout"},
}


def _remote(payload, status: int = 200) -> RemoteNodeClient:
    client = RemoteNodeClient("node-a", "https://node-a:9443", "s" * 40)
    client._client = httpx.AsyncClient(
        base_url="https://node-a:9443",
        transport=httpx.MockTransport(lambda _request: httpx.Response(status, json=payload)),
    )
    return client


@pytest.mark.anyio
async def test_releve_d_agent_filtre_et_etiquete_par_la_gateway() -> None:
    sample = (await _remote(PAYLOAD).telemetry()).for_node("node-a")
    assert {sample["node"], sample["host"]["node"], sample["gpus"][0]["node"],
            sample["models"][0]["node"]} == {"node-a"}
    assert "chemin" not in sample["gpus"][0] and "prompt" not in sample["models"][0]
    assert sample["models"][0]["slots_busy"] is None  # absent = non mesuré


@pytest.mark.anyio
@pytest.mark.parametrize("payload", [
    [], {}, {**PAYLOAD, "models": [{"id": "m1", "state": "ready", "decode_tps": "vite"}]},
])
async def test_releve_d_agent_invalide_refuse(payload) -> None:
    with pytest.raises(NodeProtocolError):
        await _remote(payload).telemetry()


@pytest.fixture
async def cluster():
    backends = {name: FakeNodeBackend(name, total_vram=48.0) for name in ("node-a", "node-b")}
    manager = make_manager(list(backends.values()), models=[FakeModelDef("m1", 20.0)])
    await manager.start_health_monitor()
    try:
        yield manager, backends
    finally:
        await manager.shutdown()


@pytest.mark.anyio
async def test_agent_anterieur_tolere_et_plus_interroge(cluster) -> None:
    manager, backends = cluster
    calls = 0

    async def telemetry():
        return PAYLOAD

    async def outdated():
        nonlocal calls
        calls += 1
        raise NodeProtocolError("404", status_code=404)

    async def metrics():
        return {"m1": {
            "requests_processing": 2.0, "requests_deferred": 1.0,
            "tokens_per_second": 30.0, "bruit": "texte",
        }}

    backends["node-a"].telemetry = telemetry
    backends["node-b"].telemetry = outdated
    backends["node-b"].metrics = metrics

    for _ in range(2):
        result = await manager.collect_telemetry()
    assert calls == 1  # le 404 est retenu pour cette version d'agent
    nodes = {node["node"]: node for node in result["nodes"]}
    assert nodes["node-a"]["models"][0]["decode_tps"] == 80
    old = nodes["node-b"]["models"][0]
    assert (old["slots_busy"], old["requests_deferred"], old["decode_tps"]) == (2, 1, None)
    assert nodes["node-b"]["unavailable"] == {"telemetry": "agent_outdated"}
    # Même modèle sur deux nœuds : aucune des deux copies n'est perdue.
    assert {(m["model"], m["node"]) for m in result["llama"].values()} == {
        ("m1", "node-a"), ("m1", "node-b"),
    }
    assert result["unavailable"] == {}

    manager._nodes["node-b"].agent_version = "2.0.0"
    await manager.collect_telemetry()
    assert calls == 2  # agent mis à jour : on repose la question


@pytest.mark.anyio
async def test_noeud_injoignable_ou_hors_ligne_n_efface_pas_les_autres(cluster) -> None:
    manager, backends = cluster

    async def telemetry():
        return PAYLOAD

    async def down():
        raise NodeUnreachableError("coupé")

    backends["node-a"].telemetry = telemetry
    backends["node-b"].telemetry = down
    result = await manager.collect_telemetry()
    assert [node["node"] for node in result["nodes"]] == ["node-a"]
    assert result["unavailable"] == {"node-b": "node_unreachable"}

    manager._nodes["node-b"].online = False
    assert (await manager.collect_telemetry())["unavailable"] == {"node-b": "node_offline"}


@pytest.mark.anyio
async def test_collecteur_en_cluster_reunit_gateway_et_noeuds(cluster, monkeypatch) -> None:
    manager, backends = cluster

    async def telemetry():
        await asyncio.sleep(0)
        return PAYLOAD

    backends["node-a"].telemetry = telemetry
    await manager.ensure_model_loaded("m1")
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    monkeypatch.setattr(module, "_manager", lambda: manager)

    collector = module.TelemetryCollector()
    collector._build_probes()
    assert isinstance(collector._cluster, ProbeSlot)
    try:
        await collector._collect(1_800_000_000)
    finally:
        await collector._node.stop()
        await collector._cluster.stop()

    snapshot = collector.latest()
    # node-b (backend de test sans télémétrie) suit le chemin d'un agent antérieur.
    assert {host["node"] for host in snapshot["hosts"]} == {"gateway", "node-a", "node-b"}
    assert snapshot["totals"]["decode_tps"] == 80
    assert snapshot["unavailable"]["node-a:disks"] == "timeout"
    assert "gpu" not in snapshot["unavailable"]  # l'orchestrateur n'a pas de GPU à sonder
    assert collector.llama_metrics()["m1"]["decode_tokens_per_second"] == 80


@pytest.mark.anyio
async def test_cluster_llama_metrics_rend_none_sans_releve_distant(cluster, monkeypatch) -> None:
    """En cluster, si la sonde distante échoue, llama_metrics() rend None (pas {})."""
    import metrics as metrics_mod

    manager, _backends = cluster

    async def failing_cluster_telemetry():
        raise RuntimeError("cluster temporairement indisponible")

    monkeypatch.setattr(manager, "collect_telemetry", failing_cluster_telemetry)
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    monkeypatch.setattr(module, "_manager", lambda: manager)

    subject = module.TelemetryCollector()
    subject._build_probes()
    try:
        await subject._collect(1_800_000_000)
    finally:
        await subject._node.stop()
        await subject._cluster.stop()

    assert subject.latest() is not None
    assert subject.llama_metrics() is None

    # Vérifier le repli effectif dans metrics._collect_llama_metrics().
    fallback_called = False

    async def fake_collect_llama():
        nonlocal fallback_called
        fallback_called = True
        return {"m1": {"tokens_per_second": 42.0, "node": "node-a"}}

    monkeypatch.setattr(metrics_mod, "telemetry_collector", subject)
    monkeypatch.setattr(metrics_mod, "model_manager", manager)
    monkeypatch.setattr(manager, "collect_llama_metrics", fake_collect_llama)
    result = await metrics_mod._collect_llama_metrics()
    assert fallback_called is True
    assert result["m1"]["tokens_per_second"] == 42.0


@pytest.mark.anyio
async def test_agent_version_vide_et_retour_online_reinterrogent_telemetry(cluster) -> None:
    manager, backends = cluster
    calls_a = 0
    return_404 = False

    async def telemetry_a():
        nonlocal calls_a
        calls_a += 1
        if return_404:
            raise NodeProtocolError("404", status_code=404)
        return PAYLOAD

    async def telemetry_b():
        return PAYLOAD

    backends["node-a"].telemetry = telemetry_a
    backends["node-b"].telemetry = telemetry_b

    # Version vide : l'agent DOIT quand même être interrogé sur /agent/telemetry.
    manager._nodes["node-a"].agent_version = ""
    await manager.collect_telemetry()
    assert calls_a == 1

    # Après un 404, le cache évite de reposer la question pour la même version.
    return_404 = True
    manager._nodes["node-a"].agent_version = "1.0.0"
    await manager.collect_telemetry()
    assert calls_a == 2
    assert "node-a" in manager._agents_without_telemetry
    await manager.collect_telemetry()
    assert calls_a == 2

    # Aller-retour offline -> online (même version) : le cache 404 est effacé.
    manager._nodes["node-a"].online = False
    return_404 = False
    await manager._check_node(manager._nodes["node-a"])
    assert "node-a" not in manager._agents_without_telemetry
    await manager.collect_telemetry()
    assert calls_a == 3
