"""
Annonce de version de l'agent (négociation de protocole, ROADMAP « Compléments
cluster à ne pas perdre »).

Avant : l'agent annonçait un `agent_version="1.0.0"` codé en dur que personne
ne comparait, donc un décalage de version orchestrateur/agent était silencieux.
L'agent annonce désormais la version produit et la version de protocole
qu'il parle ; la vérification côté gateway viendra ensuite.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import main
from cluster.node_protocol import NODE_PROTOCOL_VERSION
from test_main import FakeServerManager
from version import VERSION

SECRET = "s3cret-fort-de-test-assez-long-123"


@pytest.fixture
def state(monkeypatch) -> "main._AgentState":
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    return main._AgentState()


def test_health_announces_product_and_protocol_versions(state):
    health = state.health()
    assert health.agent_version == VERSION
    assert health.protocol_version == NODE_PROTOCOL_VERSION


def test_status_carries_the_same_announcement(state):
    status = state.node_status()
    assert status.health.protocol_version == NODE_PROTOCOL_VERSION
    assert status.health.agent_version == VERSION


def test_announcement_is_on_the_wire(monkeypatch):
    """Le champ doit survivre à la sérialisation de la route, pas seulement au DTO."""
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    monkeypatch.setattr(main.settings, "agent_secret", SECRET)
    monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
    with TestClient(main.app) as client:
        body = client.get(
            "/agent/health", headers={"Authorization": f"Bearer {SECRET}"}
        ).json()
    assert body["protocol_version"] == NODE_PROTOCOL_VERSION
    assert body["agent_version"] == VERSION
    assert main.app.version == VERSION


def test_version_module_is_the_gateway_product_version():
    """`version` résout bien gateway/version.py, source unique de la version."""
    import version

    assert version.__file__.endswith("gateway/version.py")
