"""
SEC-020 — le 422 « Définition de modèle invalide » ne divulgue aucun chemin.

Le registre partagé cite, pour un chemin refusé, le chemin demandé et la liste
des répertoires autorisés du nœud. L'agent doit garder ce diagnostic dans son
journal et ne renvoyer en HTTP que la règle violée.

Chaque assertion d'absence est doublée d'un contrôle positif : la réponse porte
bien sur le champ fautif, et le journal contient bien le détail retiré. Sans
cela, un 422 vide ou un refus pour une autre raison passerait les tests.
"""
from __future__ import annotations

import logging
import tempfile

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from cluster.node_protocol import LoadRequest, deployment_digest
from test_main import FakeServerManager

SECRET = "s3cret-fort-de-test-sec020-0123456789"
# Hors de /models et du répertoire temporaire autorisés par conftest.py.
OUTSIDE_DIR = "/srv/eva-sec020-arbo-privee"
OUTSIDE_GGUF = f"{OUTSIDE_DIR}/modele-secret.gguf"


def _allowed_dir_strings() -> list[str]:
    """Répertoires autorisés de l'agent, bruts et tels que le registre les cite."""
    state = main._AgentState()
    values = {str(d) for d in state._validator._allowed_dirs}
    values.update(main.settings.allowed_model_dirs_list())
    return sorted(values)


def _assert_no_node_path(detail: str) -> None:
    assert OUTSIDE_DIR not in detail
    assert "eva-sec020-arbo-privee" not in detail
    assert "modele-secret" not in detail
    for allowed in _allowed_dir_strings():
        assert allowed not in detail, allowed
    assert "Répertoires autorisés" not in detail


def _post_load(monkeypatch, model_dict: dict, operation_id: str):
    monkeypatch.setattr(main, "ServerManager", FakeServerManager)
    # Liste de classe partagée avec les autres fichiers : repartir de zéro pour
    # que « aucun llama-server créé » ne dépende pas de l'ordre des tests.
    monkeypatch.setattr(FakeServerManager, "INSTANCES", [])
    monkeypatch.setattr(main.settings, "agent_secret", SECRET)
    monkeypatch.setattr(main.settings, "internal_api_key", "b" * 32)
    req = LoadRequest(
        model=model_dict,
        deployment_digest=deployment_digest(model_dict),
        generation_id=f"gen-{operation_id}",
        operation_id=operation_id,
        deadline_seconds=30.0,
    )
    with TestClient(main.app) as client:
        return client.post(
            "/agent/models/load",
            json=req.model_dump(),
            headers={"Authorization": f"Bearer {SECRET}"},
        )


# ── HTTP : chemin hors ALLOWED_MODEL_DIRS, pour chaque champ de chemin ─────────


@pytest.mark.parametrize(
    ("field", "model_dict"),
    [
        (
            "path",
            {"id": "sec020-path", "path": OUTSIDE_GGUF, "vram_gb": 1.0},
        ),
        (
            "mmproj_path",
            {
                "id": "sec020-mmproj",
                "path": "/models/principal.gguf",
                "mmproj_path": f"{OUTSIDE_DIR}/mmproj-secret.gguf",
                "capabilities": ["text_generation", "vision"],
                "vram_gb": 1.0,
            },
        ),
        (
            "speculative.draft_path",
            {
                "id": "sec020-draft",
                "path": "/models/principal.gguf",
                "vram_gb": 1.0,
                "speculative": {
                    "type": "draft",
                    "draft_path": f"{OUTSIDE_DIR}/draft-secret.gguf",
                },
            },
        ),
    ],
)
def test_path_outside_allowed_dirs_returns_422_without_any_path(
    monkeypatch, field, model_dict
):
    resp = _post_load(monkeypatch, model_dict, f"op-sec020-{model_dict['id']}")

    assert resp.status_code == 422, resp.text
    detail = resp.json()["detail"]
    # Contrôle positif : le refus nomme le modèle, le champ et la règle violée.
    assert detail.startswith("Définition de modèle invalide : ")
    assert f"[{model_dict['id']}] {field} refusé" in detail
    assert "ALLOWED_MODEL_DIRS" in detail
    _assert_no_node_path(detail)
    assert "-secret" not in detail
    assert FakeServerManager.INSTANCES == []


@pytest.mark.parametrize(
    ("raw_path", "rule"),
    [
        ("relatif/modele-secret.gguf", "doit être un chemin absolu"),
        (f"{OUTSIDE_DIR}/modele-secret.bin", "doit pointer vers un fichier .gguf"),
    ],
)
def test_malformed_path_returns_rule_without_echoing_it(monkeypatch, raw_path, rule):
    model_dict = {"id": "sec020-forme", "path": raw_path, "vram_gb": 1.0}
    resp = _post_load(monkeypatch, model_dict, "op-sec020-forme")

    assert resp.status_code == 422, resp.text
    detail = resp.json()["detail"]
    assert f"[sec020-forme] path {rule}" in detail  # contrôle positif
    assert raw_path not in detail
    assert "modele-secret" not in detail


def test_non_string_path_is_not_echoed(monkeypatch):
    """Une liste de chemins n'est pas recopiée par le message de type."""
    model_dict = {"id": "sec020-type", "path": [OUTSIDE_GGUF], "vram_gb": 1.0}
    state = main._AgentState()

    with pytest.raises(HTTPException) as caught:
        state._parse_model(model_dict)

    assert caught.value.status_code == 422
    detail = caught.value.detail
    assert "[sec020-type] path doit être une chaîne" in detail  # contrôle positif
    _assert_no_node_path(detail)


# ── Journal : le diagnostic complet n'est pas perdu ───────────────────────────


def test_full_diagnostic_stays_in_agent_log(caplog):
    state = main._AgentState()
    model_dict = {"id": "sec020-journal", "path": OUTSIDE_GGUF, "vram_gb": 1.0}

    with caplog.at_level(logging.WARNING, logger=main.log.name):
        with pytest.raises(HTTPException) as caught:
            state._parse_model(model_dict)

    _assert_no_node_path(caught.value.detail)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    # Ce que la réponse HTTP retire, l'opérateur du nœud le retrouve ici.
    assert OUTSIDE_GGUF in logged
    assert "Répertoires autorisés" in logged
    assert str(state._validator._allowed_dirs[0]) in logged


# ── Messages sans chemin : inchangés ──────────────────────────────────────────


def test_path_free_validation_message_is_kept_verbatim():
    """Le masquage ne doit pas appauvrir les refus utiles (ctx_size, etc.)."""
    state = main._AgentState()
    model_dict = {
        "id": "sec020-ctx",
        "path": "/models/principal.gguf",
        "vram_gb": 1.0,
        "llama_params": {"ctx_size": 64},
    }

    with pytest.raises(HTTPException) as caught:
        state._parse_model(model_dict)

    assert caught.value.status_code == 422
    assert "ctx_size doit être ≥ 512, reçu : 64" in caught.value.detail


def test_valid_definition_still_parses():
    """Contrôle positif global : un chemin autorisé reste accepté."""
    model = main._AgentState()._parse_model(
        {"id": "sec020-ok", "path": "/models/ok.gguf", "vram_gb": 1.0}
    )
    assert str(model.path) == "/models/ok.gguf"


# ── Défense en profondeur : masquage des chemins connus ───────────────────────


def test_detail_masks_known_paths_even_outside_model_path_error():
    """Un futur message du registre citant un chemin hors ModelPathError."""
    allowed = tempfile.gettempdir()
    exc = ValueError(
        f"refus inattendu : {OUTSIDE_GGUF} hors de {allowed}/sous-dossier "
        f"et de {OUTSIDE_DIR}"
    )
    model_dict = {"id": "x", "path": OUTSIDE_GGUF}

    detail = main._definition_error_detail(exc, model_dict, [OUTSIDE_DIR, allowed])

    assert detail.startswith("refus inattendu : ")  # contrôle positif
    assert OUTSIDE_DIR not in detail
    assert allowed not in detail
    # Le plus long d'abord : le fichier n'est pas réduit à « <chemin>/modele… ».
    assert "modele-secret" not in detail
    assert detail.count("<chemin>") == 3


def test_non_path_value_is_not_masked():
    """`path: "path"` est refusé, mais le nom du champ doit rester lisible."""
    exc = ValueError("[p] path doit être un chemin absolu")
    detail = main._definition_error_detail(exc, {"path": "path"}, [])
    assert detail == "[p] path doit être un chemin absolu"


def test_caller_text_cannot_forge_a_log_line(caplog):
    """Une clé inconnue portant un saut de ligne reste sur une seule ligne de journal."""
    state = main._AgentState()
    forged = "x\n2026-12-13 00:00:00 [INFO] main: FORGED"
    model_dict = {
        "id": "sec020-log",
        "path": "/models/ok.gguf",
        "vram_gb": 1.0,
        "llama_params": {forged: 1},
    }

    with caplog.at_level(logging.WARNING, logger=main.log.name):
        with pytest.raises(HTTPException):
            state._parse_model(model_dict)

    refused = [r.getMessage() for r in caplog.records if "refusée" in r.getMessage()]
    assert refused, "contrôle positif : le refus est bien journalisé"
    assert all("\n" not in line for line in refused)
    assert "FORGED" in refused[0]  # échappé, pas supprimé


def test_single_character_candidate_does_not_shred_message():
    exc = ValueError("ctx_size / parallel incohérents")
    detail = main._definition_error_detail(exc, {"path": "/"}, ["/"])
    assert detail == "ctx_size / parallel incohérents"
