"""GET /agent/telemetry : mêmes sondes que la gateway, cadencées par l'orchestrateur."""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from telemetry_schemas import NodeTelemetryPayload

SECRET = "s3cret-fort-de-test-assez-long-123"


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.setattr(main.settings, "agent_secret", SECRET)
    main.app.dependency_overrides[main._get_state] = lambda: state
    state = main._AgentState()
    try:
        yield TestClient(main.app)
    finally:
        main.app.dependency_overrides.clear()


def test_secret_requis(client: TestClient) -> None:
    assert client.get("/agent/telemetry").status_code in (401, 403)
    refused = client.get("/agent/telemetry", headers={"Authorization": "Bearer faux"})
    assert refused.status_code == 401


def test_releve_conforme_au_schema_de_la_gateway(client: TestClient, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(main.settings, "allowed_model_dirs", str(tmp_path))
    response = client.get("/agent/telemetry", headers={"Authorization": f"Bearer {SECRET}"})
    assert response.status_code == 200
    payload = NodeTelemetryPayload.model_validate(response.json())
    assert payload.host.memory_total_bytes > 0
    assert payload.host.disks[0].role == "models"
    assert payload.models == []
    assert str(tmp_path) not in json.dumps(response.json())


def test_appels_rapproches_partagent_un_releve_et_l_arret_ferme_les_sondes() -> None:
    async def scenario() -> None:
        state = main._AgentState()
        first, second = await asyncio.gather(state.telemetry(), state.telemetry())
        assert first is second
        probes = state._telemetry
        await state.shutdown()
        assert state._telemetry is None and probes._client.is_closed
        with pytest.raises(HTTPException) as caught:
            await state.telemetry()
        assert caught.value.status_code == 503

    asyncio.run(scenario())


def test_coalescing_horodate_apres_le_releve(monkeypatch) -> None:
    """Un relevé aussi long que l'intervalle minimum est quand même partagé."""
    monkeypatch.setattr(main, "_TELEMETRY_MIN_INTERVAL_SECONDS", 0.1)

    async def scenario() -> None:
        state = main._AgentState()
        calls = 0

        class _SlowProbes:
            async def sample(self, grace: float, max_age: float) -> dict:
                nonlocal calls
                calls += 1
                await asyncio.sleep(0.12)
                return {"call": calls}

            async def stop(self) -> None:
                pass

        state._telemetry = _SlowProbes()
        try:
            first, second = await asyncio.gather(state.telemetry(), state.telemetry())
            assert first is second
            assert calls == 1
        finally:
            await state.shutdown()

    asyncio.run(scenario())


def test_shutdown_arrete_telemetry_avant_unload_all() -> None:
    async def scenario() -> None:
        state = main._AgentState()
        events: list[str] = []

        class _FakeProbes:
            async def stop(self) -> None:
                events.append("telemetry_stop")

        async def fake_unload_all() -> None:
            events.append("unload_all")

        state._telemetry = _FakeProbes()
        state.unload_all = fake_unload_all
        await state.shutdown()
        assert events == ["telemetry_stop", "unload_all"]
        assert state._telemetry is None

    asyncio.run(scenario())
