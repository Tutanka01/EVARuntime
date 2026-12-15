"""
Réservation exclusive d'un modèle par le labo de performance.

Invariants vérifiés :
- un client n'entre jamais sur un modèle réservé (503 + Retry-After au proxy) ;
- seul le détenteur du jeton charge une variante, qui n'est jamais écrite au
  registre et dont le `vram_gb` compte dans le budget ;
- une génération en cours n'est jamais interrompue en silence (409 sans force) ;
- le modèle réservé n'est pas évincé par la LRU ;
- `release` rend toujours l'admission, même après une erreur.
"""
from __future__ import annotations

import asyncio
import copy

import pytest

import proxy
from config import settings
from model_manager import ModelBusyError, ModelReservedError
from server_manager import ModelState
from tests.test_local_capacity_queue import (
    FakeModelDef,
    FakeRegistry,
    FakeRequest,
    add_loaded,
    capacity_settings,  # noqa: F401 — fixture utilisée via pytestmark
    make_manager,
)

pytestmark = pytest.mark.usefixtures("capacity_settings")


def _variant(model: FakeModelDef, vram_gb: float) -> FakeModelDef:
    variant = copy.copy(model)
    variant.vram_gb = vram_gb
    variant.load_attempts = 0
    return variant


@pytest.mark.anyio
async def test_reservation_ferme_les_clients_et_sert_le_detenteur(monkeypatch):
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    add_loaded(manager, model)
    token = object()

    was_loaded = await manager.reserve("m", token)
    assert was_loaded is True
    assert "m" not in manager._managers, "la réservation décharge la config servie"
    assert manager.status()["models"][0]["reserved_by_lab"] is True

    with pytest.raises(ModelReservedError):
        await manager.ensure_model_loaded("m")

    trial = await manager.load_trial("m", token, _variant(model, 6.0))
    assert trial.model.vram_gb == 6.0
    assert manager._registry.get("m").vram_gb == 4.0, "le registre n'est jamais modifié"
    # Le budget compte la variante, pas l'entrée du registre.
    assert manager.status()["vram_budget"]["used_gb"] == 6.0

    # Un autre jeton ne peut ni charger ni libérer.
    intruder = object()
    with pytest.raises(RuntimeError):
        await manager.load_trial("m", intruder, _variant(model, 5.0))
    await manager.release("m", intruder)
    assert manager.is_reserved("m")

    await manager.release("m", token)
    assert not manager.is_reserved("m")
    assert "m" not in manager._managers, "la variante ne survit pas à la mesure"
    assert manager.status()["models"][0]["reserved_by_lab"] is False
    # Admission rouverte : la config du registre est rechargée.
    server = await manager.ensure_model_loaded("m")
    assert server.model is model


@pytest.mark.anyio
async def test_reservation_refusee_si_des_requetes_restent_actives(monkeypatch):
    monkeypatch.setattr(settings, "admin_unload_drain_timeout_seconds", 0.05)
    monkeypatch.setattr(settings, "shutdown_drain_poll_seconds", 0.01)
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    server = add_loaded(manager, model, active_requests=1)

    with pytest.raises(ModelBusyError):
        await manager.reserve("m", object())

    # Rien n'est interrompu : le modèle sert toujours, l'admission est rouverte.
    assert not manager.is_reserved("m")
    assert server.state == ModelState.READY and server.unload_calls == 0
    assert await manager.ensure_model_loaded("m") is server

    # Forcé : l'opérateur assume l'interruption.
    token = object()
    await manager.reserve("m", token, force=True)
    assert server.unload_calls == 1
    await manager.release("m", token)


@pytest.mark.anyio
async def test_modele_reserve_jamais_evince(monkeypatch):
    monkeypatch.setattr(settings, "max_loaded_models", 2)
    monkeypatch.setattr(settings, "capacity_queue_timeout_seconds", 0.2)
    lab = FakeModelDef("lab", 6.0)
    other = FakeModelDef("other", 6.0)
    manager = make_manager(monkeypatch, [lab, other])
    token = object()
    await manager.reserve("lab", token)
    trial = await manager.load_trial("lab", token, _variant(lab, 6.0))

    # 6 + 6 > 10 Go : la LRU devrait évincer « lab », mais il est réservé.
    with pytest.raises(Exception):
        await manager.ensure_model_loaded("other")
    assert manager._managers.get("lab") is trial
    assert trial.state == ModelState.READY

    await manager.release("lab", token)
    # Positif : sans réservation, la même demande évince et charge.
    await manager.ensure_model_loaded("lab")
    assert (await manager.ensure_model_loaded("other")).model is other


@pytest.mark.anyio
async def test_release_rend_l_admission_meme_si_l_essai_a_echoue(monkeypatch):
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    token = object()
    await manager.reserve("m", token)
    broken = _variant(model, 4.0)
    broken.fail_message = "load failed"
    with pytest.raises(RuntimeError, match="load failed"):
        await manager.load_trial("m", token, broken)
    await manager.release("m", token)
    assert not manager.is_reserved("m")
    assert manager._trial_definitions == {}
    assert (await manager.ensure_model_loaded("m")).model is model


@pytest.mark.anyio
async def test_double_reservation_refusee(monkeypatch):
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    token = object()
    await manager.reserve("m", token)
    with pytest.raises(RuntimeError, match="déjà réservé"):
        await manager.reserve("m", object())
    await manager.release("m", token)
    await manager.release("m", token)  # idempotent


@pytest.mark.anyio
async def test_proxy_modele_reserve_503_retry_after():
    class ReservedManager:
        registry = FakeRegistry([FakeModelDef("m", 4.0)])

        async def ensure_model_loaded(self, model_id: str):
            raise ModelReservedError("réservé par une mesure de performance")

    response = await proxy.proxy_request(
        FakeRequest(b'{"model":"m","messages":[]}'),
        "/v1/chat/completions",
        {"user_id": 1, "key_id": 1},
        ReservedManager(),
    )
    assert response.status_code == 503
    assert response.headers["retry-after"] == "10"


@pytest.mark.anyio
async def test_requete_en_attente_du_verrou_refusee_apres_reservation(monkeypatch):
    """Une requête admise juste avant la réservation est refusée sous le verrou."""
    model = FakeModelDef("m", 4.0)
    manager = make_manager(monkeypatch, [model])
    lock = manager._model_locks.setdefault("m", asyncio.Lock())
    await lock.acquire()
    pending = asyncio.create_task(manager.ensure_model_loaded("m"))
    await asyncio.sleep(0.01)
    token = object()
    manager._reservations["m"] = token  # réservation posée pendant l'attente
    lock.release()
    with pytest.raises(ModelReservedError):
        await pending
    manager._reservations.pop("m")
