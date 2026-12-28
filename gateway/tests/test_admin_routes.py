"""
Tests HTTP des routes /admin/* (admin.py) — CRUD modèles/utilisateurs/clés.

Ces routes sont protégées par `require_admin` (secret Bearer, cf. auth.py) et
persistent dans deux stores distincts :
  - le registre de modèles (YAML, via `model_manager.registry`) ;
  - la base SQLite (via `database.py`).

Le singleton `model_manager` (importé dans admin.py comme `admin.model_manager`)
est construit une seule fois au chargement du module, contre le VRAI
`models.yaml` du dépôt (cf. conftest.py : MODELS_CONFIG_PATH pointe dessus par
défaut). Pour ne JAMAIS écrire dans ce fichier réel, chaque test qui mute le
registre remplace `admin.model_manager._registry` par un `ModelRegistry`
temporaire (fichier sous tmp_path), au lieu de passer par le singleton global.

De même, `DB_PATH=":memory:"` par défaut (conftest.py) ouvre une connexion
SQLite en mémoire *par appel* — les données ne persistent pas d'un appel à
l'autre. On réutilise donc le pattern `file_db` de test_security_hardening.py :
`monkeypatch.setattr(settings, "db_path", tmp_path / "test.db")` + `db.init_db()`.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient

import admin
import database as db
import main
from config import settings
from model_registry import ModelRegistry


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def temp_registry(tmp_path, monkeypatch):
    """
    Remplace le registre du singleton `model_manager` par un registre
    temporaire (fichier YAML sous tmp_path), pour que les tests de mutation
    (register/update/delete) n'écrivent jamais dans le vrai gateway/models.yaml.
    """
    cfg = tmp_path / "models.yaml"
    cfg.write_text(yaml.safe_dump({"models": []}), encoding="utf-8")
    registry = ModelRegistry(config_path=cfg)
    monkeypatch.setattr(admin.model_manager, "_registry", registry)
    return registry


def _gguf_entry(tmp_path, **overrides) -> dict:
    """Modèle minimal valide : path absolu vers un .gguf existant."""
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"fake gguf content")
    entry = {
        "id": "test-model",
        "path": str(model_path),
        "vram_gb": 5.0,
    }
    entry.update(overrides)
    return entry


def test_register_model_cluster_accepts_remote_gguf_path(
    client, admin_headers, temp_registry, monkeypatch,
):
    """L'orchestrateur ne doit pas exiger une copie locale des GGUF distants."""
    monkeypatch.setattr(settings, "cluster_mode", "cluster")
    payload = {
        "id": "remote-model",
        "path": "/models/remote-only.gguf",
        "vram_gb": 5.0,
    }

    response = client.post("/admin/models", json=payload, headers=admin_headers)

    assert response.status_code == 201, response.text
    assert temp_registry.get("remote-model") is not None


# ── 1. Toutes les routes mutantes exigent le bon secret admin ────────────────

# (méthode, chemin, corps JSON) — un échantillon représentatif de TOUTES les
# routes POST/PATCH/DELETE sous /admin, avec des identifiants inexistants
# (peu importe puisque require_admin doit rejeter AVANT même d'atteindre le handler).
MUTATING_ROUTES = [
    ("POST", "/admin/models", {"id": "x", "path": "/nope.gguf", "vram_gb": 1.0}),
    ("PATCH", "/admin/models/does-not-exist", {"enabled": False}),
    ("DELETE", "/admin/models/does-not-exist", None),
    (
        "POST",
        "/admin/models/does-not-exist/bootstrap-sync",
        {
            "action": "activate",
            "digest": "0" * 64,
            "vram_gb": 1.0,
            "lease_seconds": 30,
        },
    ),
    ("POST", "/admin/models/does-not-exist/load", None),
    ("POST", "/admin/models/does-not-exist/unload", None),
    ("POST", "/admin/unload", None),
    ("POST", "/admin/users", {"username": "someone"}),
    ("PATCH", "/admin/users/does-not-exist", {"notes": "x"}),
    ("DELETE", "/admin/users/does-not-exist", None),
    ("POST", "/admin/users/does-not-exist/keys", {"name": "k"}),
    ("DELETE", "/admin/keys/llmgw-doesnotexist", None),
]


@pytest.mark.anyio
async def test_unload_all_keeps_model_manager_running(monkeypatch):
    """L'action admin décharge les modèles sans appeler le shutdown du runtime."""
    class FakeManager:
        def __init__(self) -> None:
            self.unload_calls = 0
            self.shutdown_calls = 0

        async def unload_all_models(self) -> None:
            self.unload_calls += 1

        async def shutdown(self) -> None:
            self.shutdown_calls += 1

    manager = FakeManager()
    monkeypatch.setattr(admin, "model_manager", manager)

    response = await admin.unload_all(None)

    assert manager.unload_calls == 1
    assert manager.shutdown_calls == 0
    assert "VRAM" in response["message"]


@pytest.mark.anyio
async def test_unload_all_reports_partial_cluster_failure(monkeypatch):
    class FailingManager:
        async def unload_all_models(self) -> None:
            raise RuntimeError("Unload-all incomplet — node-b: timeout")

    monkeypatch.setattr(admin, "model_manager", FailingManager())

    with pytest.raises(HTTPException) as caught:
        await admin.unload_all(None)

    assert caught.value.status_code == 503
    assert "incomplet" in caught.value.detail


@pytest.mark.parametrize("method,path,body", MUTATING_ROUTES)
def test_mutating_routes_reject_missing_secret(client, method, path, body):
    """Sans header Authorization du tout → 403 (require_admin, credentials=None)."""
    response = client.request(method, path, json=body)
    assert response.status_code == 403


@pytest.mark.parametrize("method,path,body", MUTATING_ROUTES)
def test_mutating_routes_reject_wrong_secret(client, method, path, body):
    response = client.request(
        method, path, json=body,
        headers={"Authorization": "Bearer mauvais-secret-totalement-different"},
    )
    assert response.status_code == 403


@pytest.mark.parametrize("method,path,body", MUTATING_ROUTES)
def test_mutating_routes_disabled_with_placeholder_secret(client, method, path, body, monkeypatch):
    """Fail-closed : ADMIN_SECRET laissé à sa valeur d'exemple → 503, même toutes routes mutantes."""
    monkeypatch.setattr(settings, "admin_secret", "CHANGE_ME_ADMIN_SECRET")
    response = client.request(
        method, path, json=body,
        headers={"Authorization": "Bearer CHANGE_ME_ADMIN_SECRET"},
    )
    assert response.status_code == 503


# ── 2. create_key : clé brute exposée une seule fois, jamais relue ───────────

def test_create_key_returns_raw_key_once_with_expected_format(
    client, admin_headers, temp_db,
):
    import asyncio
    asyncio.run(db.init_db())
    asyncio.run(db.create_user(username="alice"))

    response = client.post(
        "/admin/users/alice/keys", json={"name": "laptop"}, headers=admin_headers,
    )
    assert response.status_code == 201
    body = response.json()

    # Format attendu : "llmgw-" + token urlsafe (cf. database.generate_api_key)
    assert body["api_key"].startswith("llmgw-")
    assert len(body["api_key"]) > len("llmgw-")
    assert re.match(r"^llmgw-[A-Za-z0-9_-]+$", body["api_key"])
    # Le préfixe renvoyé doit être un préfixe littéral de la clé brute.
    assert body["api_key"].startswith(body["key_prefix"])
    assert body["key_prefix"].startswith("llmgw-")
    assert body["name"] == "laptop"


def test_create_key_raw_key_not_returned_by_list_keys(client, admin_headers, temp_db):
    import asyncio
    asyncio.run(db.init_db())
    asyncio.run(db.create_user(username="bob"))

    create_resp = client.post(
        "/admin/users/bob/keys", json={"name": "server"}, headers=admin_headers,
    )
    raw_key = create_resp.json()["api_key"]

    list_resp = client.get("/admin/users/bob/keys", headers=admin_headers)
    assert list_resp.status_code == 200
    keys = list_resp.json()
    assert len(keys) == 1

    # La clé brute ne doit apparaître nulle part dans la réponse de listing.
    assert raw_key not in str(keys)
    for key_entry in keys:
        assert "api_key" not in key_entry
        assert "key_hash" not in key_entry
        assert set(key_entry.keys()) == {
            "id", "key_prefix", "name", "created_at", "last_used",
            "is_active", "expires_at",
        }


def test_create_key_raw_key_not_persisted_in_db(client, admin_headers, temp_db):
    """Vérifie directement en base que seul le hash SHA-256 est stocké, jamais la clé brute."""
    import asyncio
    import sqlite3

    asyncio.run(db.init_db())
    asyncio.run(db.create_user(username="carol"))

    create_resp = client.post(
        "/admin/users/carol/keys", json={"name": "ci"}, headers=admin_headers,
    )
    raw_key = create_resp.json()["api_key"]

    conn = sqlite3.connect(temp_db)
    try:
        rows = conn.execute("SELECT key_hash, key_prefix FROM api_keys").fetchall()
    finally:
        conn.close()

    assert len(rows) == 1
    key_hash, key_prefix = rows[0]
    assert raw_key != key_hash
    assert raw_key not in key_hash
    # Le hash doit correspondre exactement à sha256(raw_key) — confirme qu'aucune
    # autre valeur (ex: la clé brute elle-même) n'est stockée à la place.
    assert key_hash == db.hash_key(raw_key)
    assert raw_key.startswith(key_prefix)


# ── 3. register_model : vram_gb invalide (<= 0) → erreur HTTP, registre inchangé ──

@pytest.mark.parametrize("bad_vram", [0, -1, -3.5])
def test_register_model_rejects_non_positive_vram_gb(
    client, admin_headers, temp_registry, tmp_path, bad_vram,
):
    entry = _gguf_entry(tmp_path, vram_gb=bad_vram)
    response = client.post("/admin/models", json=entry, headers=admin_headers)

    # vram_gb <= 0 est rejeté par la contrainte Pydantic `gt=0.0` du schéma
    # ModelEntryCreate, donc FastAPI répond 422 (erreur de validation du corps),
    # avant même d'atteindre le handler / le registre.
    assert response.status_code == 422
    assert temp_registry.get("test-model") is None
    assert temp_registry.list_all() == []


def test_register_model_missing_gguf_file_returns_422_and_registry_unchanged(
    client, admin_headers, temp_registry, tmp_path,
):
    """path pointant vers un fichier inexistant sur le serveur → 422, pas d'ajout."""
    entry = {
        "id": "ghost-model",
        "path": str(tmp_path / "does-not-exist.gguf"),
        "vram_gb": 5.0,
    }
    response = client.post("/admin/models", json=entry, headers=admin_headers)
    assert response.status_code == 422
    assert temp_registry.get("ghost-model") is None


def test_register_model_valid_entry_is_persisted(
    client, admin_headers, temp_registry, tmp_path,
):
    """Cas positif de contrôle : une entrée valide est bien ajoutée au registre."""
    entry = _gguf_entry(tmp_path)
    response = client.post("/admin/models", json=entry, headers=admin_headers)
    assert response.status_code == 201
    assert temp_registry.get("test-model") is not None
    assert temp_registry.get("test-model").vram_gb == 5.0


def test_register_model_persists_vision_and_integrity_fields(
    client, admin_headers, temp_registry, tmp_path,
):
    projector = tmp_path / "model-mmproj.gguf"
    projector.write_bytes(b"projecteur vision")
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"poids vision")
    entry = {
        "id": "vision-model",
        "path": str(model_path),
        "vram_gb": 5.0,
        "capabilities": ["text_generation", "vision"],
        "mmproj_path": str(projector),
        "mmproj_sha256": hashlib.sha256(projector.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "load_timeout_seconds": 60,
        "speculative": {"type": "mtp", "draft_max": 8},
    }

    response = client.post("/admin/models", json=entry, headers=admin_headers)

    assert response.status_code == 201, response.text
    model = temp_registry.get("vision-model")
    assert model is not None
    assert model.mmproj_path == projector
    assert model.mmproj_sha256 == entry["mmproj_sha256"]
    assert model.sha256 == entry["sha256"]
    assert model.load_timeout_seconds == 60
    assert model.speculative is not None
    assert model.speculative.draft_max == 8


# ── 4. update_model : llama_params invalides → 422, registre non corrompu ────

def test_update_model_rejects_ubatch_greater_than_batch_and_keeps_old_params(
    client, admin_headers, temp_registry, tmp_path,
):
    entry = _gguf_entry(tmp_path)
    temp_registry.add(entry)
    original_llama_params = temp_registry.get("test-model").llama_params

    bad_llama_params = {
        "batch_size": 512,
        "ubatch_size": 4096,  # > batch_size : rejeté par le validator du schéma
    }
    response = client.patch(
        "/admin/models/test-model",
        json={"llama_params": bad_llama_params},
        headers=admin_headers,
    )

    # Rejeté au niveau du schéma Pydantic (LlamaParamsSchema.ubatch_lte_batch)
    # avant d'atteindre le handler — FastAPI répond 422.
    assert response.status_code == 422

    # Le registre ne doit PAS avoir été corrompu : mêmes llama_params qu'avant.
    reloaded = temp_registry.get("test-model")
    assert reloaded.llama_params == original_llama_params
    assert reloaded.llama_params.batch_size == 4096  # valeur par défaut d'origine


def test_update_model_unknown_id_returns_404(client, admin_headers, temp_registry):
    response = client.patch(
        "/admin/models/does-not-exist", json={"enabled": False}, headers=admin_headers,
    )
    assert response.status_code == 404


def test_update_model_empty_body_returns_422(
    client, admin_headers, temp_registry, tmp_path,
):
    """Aucun champ à mettre à jour → 422 explicite (pas un no-op silencieux)."""
    temp_registry.add(_gguf_entry(tmp_path))
    response = client.patch(
        "/admin/models/test-model", json={}, headers=admin_headers,
    )
    assert response.status_code == 422


def test_update_model_valid_vram_gb_is_applied(
    client, admin_headers, temp_registry, tmp_path,
):
    """Cas positif de contrôle : une mise à jour valide modifie bien le registre."""
    temp_registry.add(_gguf_entry(tmp_path))
    response = client.patch(
        "/admin/models/test-model", json={"vram_gb": 12.5}, headers=admin_headers,
    )
    assert response.status_code == 200
    assert temp_registry.get("test-model").vram_gb == 12.5


# ── idle_timeout_seconds par modèle : création, PATCH, statut ────────────────

def test_register_model_persists_idle_timeout_and_shows_it_in_the_status(
    client, admin_headers, temp_registry, tmp_path,
):
    entry = _gguf_entry(tmp_path, idle_timeout_seconds=900)
    response = client.post("/admin/models", json=entry, headers=admin_headers)

    assert response.status_code == 201, response.text
    assert response.json()["idle_timeout_seconds"] == 900
    assert temp_registry.get("test-model").idle_timeout_seconds == 900
    listed = {m["id"]: m for m in client.get("/admin/models", headers=admin_headers).json()}
    assert listed["test-model"]["idle_timeout_seconds"] == 900
    # Positif : un modèle sans réglage dit « global » (null), il n'hérite de rien.
    other = _gguf_entry(tmp_path, id="other-model")
    assert client.post("/admin/models", json=other, headers=admin_headers).status_code == 201
    listed = {m["id"]: m for m in client.get("/admin/models", headers=admin_headers).json()}
    assert listed["other-model"]["idle_timeout_seconds"] is None


def test_update_model_idle_timeout_alone_does_not_unload_the_model(
    client, admin_headers, temp_registry, tmp_path, monkeypatch,
):
    temp_registry.add(_gguf_entry(tmp_path))
    unloads: list[str] = []

    async def fake_unload(model_id, force=False):
        unloads.append(model_id)

    monkeypatch.setattr(admin, "_unload_for_admin", fake_unload)

    response = client.patch(
        "/admin/models/test-model", json={"idle_timeout_seconds": 0}, headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["idle_timeout_seconds"] == 0
    assert temp_registry.get("test-model").idle_timeout_seconds == 0
    assert unloads == [], "pas de relance : le réglage est lu au prochain chargement"

    # Contrôle positif : un changement de paramètres de lancement, lui, décharge.
    response = client.patch(
        "/admin/models/test-model", json={"llama_params": {"ctx_size": 8192}}, headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    assert unloads == ["test-model"]

    # `null` remet le réglage au global.
    response = client.patch(
        "/admin/models/test-model", json={"idle_timeout_seconds": None}, headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    assert temp_registry.get("test-model").idle_timeout_seconds is None
    assert response.json()["idle_timeout_seconds"] is None


@pytest.mark.parametrize("value", [-1, 86_401, "300", 1.5, True])
def test_update_model_refuses_invalid_idle_timeout(
    client, admin_headers, temp_registry, tmp_path, value,
):
    temp_registry.add(_gguf_entry(tmp_path))
    response = client.patch(
        "/admin/models/test-model", json={"idle_timeout_seconds": value}, headers=admin_headers,
    )
    assert response.status_code == 422
    assert temp_registry.get("test-model").idle_timeout_seconds is None


# ── pin_to_node par modèle : création, PATCH, persistance ────────────────────

def test_register_model_persists_pin_to_node_and_shows_it_in_the_status(
    client, admin_headers, temp_registry, tmp_path,
):
    entry = _gguf_entry(tmp_path, pin_to_node="dgx-spark-b")
    response = client.post("/admin/models", json=entry, headers=admin_headers)

    assert response.status_code == 201, response.text
    assert response.json()["pin_to_node"] == "dgx-spark-b"
    assert temp_registry.get("test-model").pin_to_node == "dgx-spark-b"
    listed = {m["id"]: m for m in client.get("/admin/models", headers=admin_headers).json()}
    assert listed["test-model"]["pin_to_node"] == "dgx-spark-b"
    # Relu depuis le disque : la valeur est réellement persistée.
    reloaded = ModelRegistry(config_path=temp_registry._path)
    assert reloaded.get("test-model").pin_to_node == "dgx-spark-b"
    # Positif : un modèle sans pin dit null.
    other = _gguf_entry(tmp_path, id="other-model")
    assert client.post("/admin/models", json=other, headers=admin_headers).status_code == 201
    listed = {m["id"]: m for m in client.get("/admin/models", headers=admin_headers).json()}
    assert listed["other-model"]["pin_to_node"] is None


def test_update_model_pin_to_node_persists_without_unloading(
    client, admin_headers, temp_registry, tmp_path, monkeypatch,
):
    temp_registry.add(_gguf_entry(tmp_path))
    unloads: list[str] = []

    async def fake_unload(model_id, force=False):
        unloads.append(model_id)

    monkeypatch.setattr(admin, "_unload_for_admin", fake_unload)

    response = client.patch(
        "/admin/models/test-model", json={"pin_to_node": "node-a"}, headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["pin_to_node"] == "node-a"
    assert ModelRegistry(config_path=temp_registry._path).get("test-model").pin_to_node == "node-a"
    # Métadonnée de placement : aucune relance du processus.
    assert unloads == []

    # `null` retire le pin (écrit `pin_to_node: null` : même sens qu'absent,
    # comme les autres scalaires remis à null par PATCH).
    response = client.patch(
        "/admin/models/test-model", json={"pin_to_node": None}, headers=admin_headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["pin_to_node"] is None
    assert ModelRegistry(config_path=temp_registry._path).get("test-model").pin_to_node is None
    assert unloads == []

    # Contrôle : l'enable/disable préserve le pin (reconstruction complète).
    client.patch("/admin/models/test-model", json={"pin_to_node": "node-b"}, headers=admin_headers)
    temp_registry.set_enabled("test-model", False)
    assert temp_registry.get("test-model").pin_to_node == "node-b"


@pytest.mark.parametrize("value", ["Node-A", "", "a b", 42])
def test_update_model_refuses_invalid_pin_to_node(
    client, admin_headers, temp_registry, tmp_path, value,
):
    temp_registry.add(_gguf_entry(tmp_path))
    response = client.patch(
        "/admin/models/test-model", json={"pin_to_node": value}, headers=admin_headers,
    )
    assert response.status_code == 422
    assert temp_registry.get("test-model").pin_to_node is None


# ── 5. delete_model / delete_user / revoke_key sur ID inconnu ────────────────

def test_delete_model_unknown_id_returns_404(client, admin_headers, temp_registry):
    response = client.delete("/admin/models/does-not-exist", headers=admin_headers)
    assert response.status_code == 404
    assert "introuvable" in response.json()["detail"]


def test_delete_model_known_id_succeeds_and_is_removed(
    client, admin_headers, temp_registry, tmp_path,
):
    temp_registry.add(_gguf_entry(tmp_path))
    response = client.delete("/admin/models/test-model", headers=admin_headers)
    assert response.status_code == 200
    assert temp_registry.get("test-model") is None


# ── 5 bis. COR-029 — un refus d'écriture se lit pareil sur les trois verbes ──
#
# `RegistryWriteRefused` hérite délibérément de `ValueError` pour ressortir en
# 422 avec son message : c'est celui qui dit à l'opérateur POURQUOI on a refusé,
# et comment réparer son fichier. `DELETE` n'attrapait que `KeyError` ; le refus
# ressortait donc en 500 au corps générique, message perdu.

def _rendre_le_registre_non_retouchable(registry) -> bytes:
    """
    Réécrit `models.yaml` en style « flow », que le localisateur refuse.

    Cas réel et non artificiel : la gateway refuse d'identifier une entrée dans
    un `models: [{...}]`, et c'est le bon comportement (COR-020). Ce qui se
    teste ici, c'est la traduction HTTP de ce refus, pas le refus lui-même.
    """
    document = yaml.safe_load(registry._path.read_text(encoding="utf-8"))
    registry._path.write_text(
        yaml.safe_dump(document, default_flow_style=True), encoding="utf-8"
    )
    return registry._path.read_bytes()


@pytest.mark.parametrize("verbe", ["delete", "patch", "post"])
def test_un_refus_d_ecriture_du_registre_rend_422_sur_les_trois_verbes(
    client, admin_headers, temp_registry, tmp_path, verbe,
):
    temp_registry.add(_gguf_entry(tmp_path))
    avant = _rendre_le_registre_non_retouchable(temp_registry)

    if verbe == "delete":
        response = client.delete("/admin/models/test-model", headers=admin_headers)
    elif verbe == "patch":
        response = client.patch(
            "/admin/models/test-model", headers=admin_headers, json={"vram_gb": 2.0}
        )
    else:
        response = client.post(
            "/admin/models",
            headers=admin_headers,
            json=_gguf_entry(tmp_path, id="autre-modele"),
        )

    assert response.status_code == 422, response.text
    # Le message de refus est ce qui rend la 422 exploitable : sans lui,
    # l'opérateur ne sait pas quoi corriger dans son fichier.
    detail = response.json()["detail"]
    assert "identifi" in detail or "ne signifie pas" in detail or "flow" in detail
    assert "rien n'a été écrit" in detail.lower()
    assert temp_registry._path.read_bytes() == avant


def test_un_identifiant_inconnu_reste_un_404_sur_delete(
    client, admin_headers, temp_registry, tmp_path,
):
    """Contrôle positif : élargir le `except` n'a pas transformé les 404 en 422."""
    temp_registry.add(_gguf_entry(tmp_path))
    ok = client.delete("/admin/models/test-model", headers=admin_headers)
    absent = client.delete("/admin/models/test-model", headers=admin_headers)

    assert ok.status_code == 200
    assert absent.status_code == 404


def test_delete_user_unknown_username_returns_404(client, admin_headers, temp_db):
    import asyncio
    asyncio.run(db.init_db())

    response = client.delete("/admin/users/no-such-user", headers=admin_headers)
    assert response.status_code == 404
    assert "introuvable" in response.json()["detail"]


def test_delete_user_known_username_succeeds(client, admin_headers, temp_db):
    import asyncio
    asyncio.run(db.init_db())
    asyncio.run(db.create_user(username="dave"))

    response = client.delete("/admin/users/dave", headers=admin_headers)
    assert response.status_code == 200

    get_resp = client.get("/admin/users/dave", headers=admin_headers)
    assert get_resp.status_code == 404


def test_revoke_key_unknown_prefix_returns_404(client, admin_headers, temp_db):
    import asyncio
    asyncio.run(db.init_db())

    response = client.delete("/admin/keys/llmgw-nosuchkey", headers=admin_headers)
    assert response.status_code == 404
    assert "Aucune clé active" in response.json()["detail"]


def test_revoke_key_known_prefix_succeeds_and_key_becomes_inactive(
    client, admin_headers, temp_db,
):
    import asyncio
    asyncio.run(db.init_db())
    user = asyncio.run(db.create_user(username="erin"))
    _, key_row = asyncio.run(db.create_api_key(user["id"], name="k"))

    response = client.delete(
        f"/admin/keys/{key_row['key_prefix']}", headers=admin_headers,
    )
    assert response.status_code == 200

    keys = asyncio.run(db.list_keys_for_user(user["id"]))
    assert keys[0]["is_active"] == 0

    # Fraîcheur de l'état actif : une seconde révocation du même préfixe ne
    # révoque plus rien, donc la route répond 404. C'était l'inverse avant la
    # correction du `LIKE` (SEC-A-01) : `rowcount` restait > 0 parce que le
    # `UPDATE ... WHERE key_prefix LIKE ?` ne filtrait pas `is_active = 1`.
    second_response = client.delete(
        f"/admin/keys/{key_row['key_prefix']}", headers=admin_headers,
    )
    assert second_response.status_code == 404


# ── PATCH /admin/users : effacement de email et notes ─────────────────────────

def test_patch_user_clears_email_and_notes(client, admin_headers, temp_db):
    """null ou chaîne vide efface email/notes ; un champ omis reste inchangé."""
    import asyncio

    import database as db

    asyncio.run(db.init_db())
    asyncio.run(db.create_user(username="alice", email="alice@example.org", notes="note"))

    response = client.patch(
        "/admin/users/alice", json={"email": None, "notes": "  "}, headers=admin_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["email"] is None
    assert body["notes"] is None
    # Contrôle positif : les champs non envoyés sont conservés.
    assert body["rpm_limit"] > 0 and body["is_active"] is True

    # is_active=null n'efface rien (colonne non nullable) : requête vide → 422.
    response = client.patch("/admin/users/alice", json={"is_active": None}, headers=admin_headers)
    assert response.status_code == 422


# ── Console d'administration : autocontenance, CSP et anti-path-traversal ────

# La console d'administration doit fonctionner sans sortie Internet (SEC-001),
# avec une CSP stricte (sans 'unsafe-inline') et une protection anti-path-traversal.

REPO_ROOT = Path(__file__).resolve().parents[2]
ADMIN_DIST = Path(__file__).resolve().parents[1] / "static" / "admin"
FRONTEND_SRC = REPO_ROOT / "frontend" / "src"

# Constantes statiques non réseau présentes dans React/DOM (espaces de noms XML
# W3C pour createElementNS et chaîne d'aide d'erreur de production React — jamais
# chargées par le navigateur).
_ALLOWED_STATIC_URIS = (
    "http://www.w3.org/2000/svg",
    "http://www.w3.org/1998/Math/MathML",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/XML/1998/namespace",
    "https://react.dev/errors/",
)

_URL_RE = re.compile(r"(?:https?://|//cdn\.)[^\s\"'`<>\\)]+", re.IGNORECASE)


def _find_forbidden_urls(text: str) -> list[str]:
    found: list[str] = []
    for match in _URL_RE.findall(text):
        if any(match.startswith(allowed) for allowed in _ALLOWED_STATIC_URIS):
            continue
        found.append(match)
    return found


def test_dashboard_is_self_contained_and_has_a_strict_csp():
    client = TestClient(main.app)
    response = client.get("/admin/dashboard")

    assert response.status_code == 200
    assert "/admin/ui/assets/" in response.text
    assert "cdn.jsdelivr.net" not in response.text
    assert "fonts.googleapis.com" not in response.text
    assert "fonts.gstatic.com" not in response.text
    # Aucun script inline ni attribut style inline dans le HTML servi
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", response.text, re.IGNORECASE)
    assert 'style="' not in response.text

    csp = response.headers["content-security-policy"]
    assert "default-src 'none'" in csp
    assert "connect-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "script-src 'self'" in csp
    assert "style-src 'self'" in csp
    assert "'unsafe-inline'" not in csp
    assert "'unsafe-eval'" not in csp
    assert "https:" not in csp
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_dashboard_compiled_assets_are_served_and_traversal_blocked():
    client = TestClient(main.app)
    html = client.get("/admin/dashboard").text

    refs = re.findall(r'(?:src|href)="(/admin/ui/[^"]+)"', html)
    # Contrôle positif : le HTML référence bien des bundles JS et CSS
    assert any(r.endswith(".js") for r in refs), f"aucun JS référencé dans {refs!r}"
    assert any(r.endswith(".css") for r in refs), f"aucun CSS référencé dans {refs!r}"

    for ref in refs:
        resp = client.get(ref)
        assert resp.status_code == 200, f"asset introuvable : {ref}"
        assert resp.headers["x-content-type-options"] == "nosniff"
        if "/assets/" in ref:
            assert "immutable" in resp.headers["cache-control"]

    # Traversée de répertoire strictement refusée
    for bad in (
        "/admin/ui/../main.py",
        "/admin/ui/%2e%2e/main.py",
        "/admin/ui/assets/../../main.py",
        "/admin/ui/nonexistent.js",
    ):
        assert client.get(bad).status_code == 404


def test_dashboard_bundle_and_sources_contain_no_remote_resource_reference():
    # Contrôle positif prouvant que le scanner détecte réellement une URL externe
    assert _find_forbidden_urls('fetch("https://cdn.example.com/app.js")') == [
        "https://cdn.example.com/app.js"
    ]

    # 1. HTML + CSS + JS compilés dans gateway/static/admin/
    dist_files = [p for p in ADMIN_DIST.rglob("*") if p.is_file()]
    assert dist_files, "bundle gateway/static/admin/ introuvable"
    for fpath in dist_files:
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        bad = _find_forbidden_urls(text)
        assert not bad, f"URL distante trouvée dans {fpath.name} : {bad}"

    # 2. Code source frontend/src/ : zéro URL distante, zéro style inline JSX, zéro dangerouslySetInnerHTML
    src_files = [p for p in FRONTEND_SRC.rglob("*") if p.is_file() and p.suffix in {".ts", ".tsx", ".css"}]
    assert src_files, "sources frontend/src/ introuvables"
    for fpath in src_files:
        text = fpath.read_text(encoding="utf-8")
        bad = _find_forbidden_urls(text)
        assert not bad, f"URL distante trouvée dans {fpath} : {bad}"
        assert "dangerouslySetInnerHTML" not in text, f"dangerouslySetInnerHTML interdit dans {fpath}"
        assert "style={" not in text, f"style inline JSX interdit (CSP style-src 'self') dans {fpath}"


# ── POST /admin/models/{id}/load : oublier le cache négatif du cluster ───────

# Le cache négatif vit dans `ClusterManager` (`forget_load_failures`) ; le mode
# local n'en a pas. La route doit donc l'oublier quand le gestionnaire l'expose,
# AVANT de demander le chargement, et rester inchangée quand il ne l'expose pas.

class _ManagerWithFailureCache:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def forget_load_failures(self, model_id: str) -> None:
        self.calls.append(("forget", model_id))

    async def ensure_model_loaded(self, model_id: str) -> None:
        self.calls.append(("ensure", model_id))


class _ManagerWithoutFailureCache:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def ensure_model_loaded(self, model_id: str) -> None:
        self.calls.append(("ensure", model_id))


def test_admin_load_forgets_recent_failures_before_loading(monkeypatch):
    manager = _ManagerWithFailureCache()
    monkeypatch.setattr(admin, "model_manager", manager)

    result = asyncio.run(admin.load_model("m1", None))

    assert manager.calls == [("forget", "m1"), ("ensure", "m1")]
    assert "m1" in result["message"]


def test_admin_load_works_without_failure_cache(monkeypatch):
    """Mode local : le gestionnaire n'a pas de cache d'échec, rien ne change."""
    manager = _ManagerWithoutFailureCache()
    monkeypatch.setattr(admin, "model_manager", manager)

    result = asyncio.run(admin.load_model("m1", None))

    assert manager.calls == [("ensure", "m1")]
    assert "m1" in result["message"]

