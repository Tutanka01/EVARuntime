"""
Endpoints d'administration — protégés par :
  1. Secret admin (Bearer <ADMIN_SECRET> dans le header Authorization)
  2. Filtrage IP nginx (réseau campus uniquement — configuré dans nginx.conf)

Ces routes ne sont PAS dans le préfixe /v1/ pour éviter toute confusion
avec l'API OpenAI.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Mapping, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import ValidationError

import database as db
import hub_pull
import insights_cache
import load_report
import model_events
import rate_limiter
import user_usage
from auth import require_admin
from bootstrap import hub
from bootstrap import quickstart as qs
from bootstrap.gguf_meta import GgufError, inspect_gguf
from cluster.cluster_manager import ClusterUnloadUncertainError
from config import settings
from llama_version import probe_llama_version
from model_registry import ModelDefinition, ModelRegistry, RegistrySnapshot
from model_manager import (
    CapacityQueueFull,
    CapacityQueueTimeout,
    ModelBusyError,
    model_manager,
)
from server_manager import admin_load_error_message
from schemas import (
    BootstrapModelSync,
    GatewayStatus,
    HubPullJobResponse,
    HubPullRequest,
    HubResolveRequest,
    HubResolveResponse,
    KeyCreate,
    KeyCreateResponse,
    KeyResponse,
    LlamaParamsSchema,
    ModelEntryCreate,
    ModelEntryUpdate,
    ModelFilesResponse,
    ModelInspectRequest,
    ModelInspectResponse,
    ModelStatusResponse,
    SystemHardwareResponse,
    UsageEntry,
    UsageDailyEntry,
    UsageSummaryEntry,
    UserAnonymizeResponse,
    UserCreate,
    UserResponse,
    UserUpdate,
    UserUsageResponse,
)
from tuning import build_tuning_presets, detect_hardware_profile

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


@dataclass
class _BootstrapLiveState:
    """État volontairement local au worker d'une activation provisoire."""

    manager: object
    registry: ModelRegistry
    baseline: RegistrySnapshot
    live_model: ModelDefinition
    activate_digest: str
    vram_gb: float
    lease_seconds: int
    phase: str = "active"
    terminal_digest: str | None = None
    watchdog: asyncio.Task[None] | None = None
    # Tentatives de déchargement du rollback en cours (bail expiré ou rollback
    # explicite refusé) : visibles dans GET /admin/status.
    rollback_attempts: int = 0
    lease_expired: bool = False


_bootstrap_sync_locks: dict[tuple[int, str], asyncio.Lock] = {}
_bootstrap_sync_states: dict[tuple[int, str], _BootstrapLiveState] = {}
_bootstrap_lease_sleep = asyncio.sleep

# Reprise du rollback quand le déchargement est refusé (requête plus longue que
# le drain admin encore en vol). Backoff exponentiel PLAFONNÉ, sans limite de
# tentatives : s'arrêter laisserait le registre verrouillé (409) jusqu'au
# redémarrage. Chaque tentative draine déjà `admin_unload_drain_timeout_seconds`.
_BOOTSTRAP_ROLLBACK_RETRY_INITIAL_SECONDS = 1.0
_BOOTSTRAP_ROLLBACK_RETRY_MAX_SECONDS = 30.0

# ── Helpers ───────────────────────────────────────────────────────────────────

_BYTES_PER_KV_TOKEN: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0,
    "q5_0": 0.625,
    "q4_0": 0.5,
}


def _warn_kv_cache(model_id: str, vram_gb: float, lp: LlamaParamsSchema) -> None:
    """
    Avertit si le KV cache estimé représente plus de 50 % du vram_gb déclaré.
    Le calcul est un minorant : il suppose une architecture 7B (128 B/token de KV par couche).
    Pour les modèles plus grands le vrai cache sera encore plus gros.
    """
    bytes_k = _BYTES_PER_KV_TOKEN.get(lp.cache_type_k, 2.0)
    bytes_v = _BYTES_PER_KV_TOKEN.get(lp.cache_type_v, 2.0)
    kv_gb = lp.ctx_size * lp.parallel * (bytes_k + bytes_v) * 128 / 1e9
    if kv_gb > vram_gb * 0.5:
        log.warning(
            "[%s] KV cache estimé à %.2f GB (ctx_size=%d × parallel=%d × cache quant) "
            "dépasse 50%% du vram_gb déclaré (%.1f GB). "
            "Vérifiez que vram_gb inclut bien les poids ET le KV cache.",
            model_id, kv_gb, lp.ctx_size, lp.parallel, vram_gb,
        )


# ── Déchargement protégé (COR-004) ────────────────────────────────────────────
#
# INVARIANT (AGENTS.md) : un modèle qui traite une requête active ne doit pas
# être évincé. Toutes les opérations admin qui déchargent un modèle passent par
# `_unload_for_admin` : drain borné, puis 409 explicite si des requêtes sont
# encore actives. Le forçage est possible mais jamais implicite.

_FORCE_DESCRIPTION = (
    "Interrompre les requêtes actives au lieu de refuser en 409. "
    "À n'utiliser que sur décision explicite de l'opérateur."
)

# Marqueurs de conflit « requêtes actives » du mode cluster. ClusterManager
# signale ce refus par un RuntimeError (pas de ModelBusyError) ; on le mappe sur
# le même code HTTP pour que le contrat d'erreur soit identique dans les deux
# modes de déploiement.
_BUSY_CONFLICT_MARKERS = ("requêtes actives", "ne peut pas être déchargé")


def _unload_conflict_detail(exc: Exception) -> str | None:
    """Détail du conflit si `exc` signale des requêtes actives, sinon None."""
    if isinstance(exc, ModelBusyError):
        return str(exc)
    text = str(exc)
    if any(marker in text for marker in _BUSY_CONFLICT_MARKERS):
        return text
    return None


async def _unload_for_admin(
    model_id: str,
    *,
    force: bool = False,
    manager: object | None = None,
) -> None:
    """
    Décharge un modèle pour le compte d'une route admin.

    Lève HTTPException 409 si des requêtes sont encore actives après le drain
    (`ADMIN_UNLOAD_DRAIN_TIMEOUT_SECONDS`), 503 si le backend n'a pas confirmé le
    déchargement. Le corps d'erreur reste au format admin habituel
    (`{"detail": "<message actionnable>"}`), pas au format OpenAI des routes /v1.
    """
    target_manager = model_manager if manager is None else manager
    supports_force = getattr(target_manager, "supports_unload_force", False)

    try:
        if supports_force:
            await target_manager.unload_model(model_id, force=force)
        else:
            # Mode cluster : aucun chemin de forçage n'existe (les node-agents
            # refusent tout modèle avec des requêtes actives). On tente le
            # déchargement normal — force=true n'a de conséquence que sur un
            # modèle occupé, cas traité ci-dessous.
            await target_manager.unload_model(model_id)
    except ClusterUnloadUncertainError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        detail = _unload_conflict_detail(exc)
        if detail is None:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if force and not supports_force:
            # Ne jamais ignorer un force=true en silence : dire qu'il est
            # indisponible dans ce mode de déploiement.
            detail += (
                " Note : force=true n'est pas supporté par ce mode de déploiement — "
                "un modèle traitant des requêtes actives ne peut pas être déchargé "
                "de force en mode cluster."
            )
        raise HTTPException(status_code=409, detail=detail) from exc


def _max_model_capacity_gb() -> float | None:
    """Capacité effective maximale d'un seul hôte d'inférence connu."""
    if settings.cluster_mode != "cluster":
        return settings.effective_vram_budget_gb()

    cluster_status = getattr(model_manager, "cluster_status", None)
    if cluster_status is None:
        return None
    capacities = [
        float(node["used_vram_gb"]) + float(node["available_vram_gb"])
        for node in cluster_status()
        if node.get("online")
        and node.get("used_vram_gb") is not None
        and node.get("available_vram_gb") is not None
    ]
    return max(capacities, default=None)


def _bootstrap_key(model_id: str) -> tuple[int, str]:
    return id(model_manager), model_id


def _reject_detectable_multi_worker() -> None:
    """Refuse le protocole si un environnement multi-worker est détectable."""
    for name in ("WEB_CONCURRENCY", "UVICORN_WORKERS"):
        raw = os.getenv(name)
        if raw is None:
            continue
        try:
            workers = int(raw)
        except ValueError:
            continue
        if workers > 1:
            raise HTTPException(
                status_code=503,
                detail=(
                    "bootstrap-sync exige exactement un worker gateway : son état "
                    f"provisoire est en mémoire, mais {name}={workers}. Utilisez "
                    "l'unité systemd officielle (--workers 1)."
                ),
            )


def _read_bootstrap_snapshot(
    registry: ModelRegistry,
    expected_digest: str,
) -> RegistrySnapshot:
    try:
        snapshot = registry.read_snapshot()
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Registre models.yaml illisible ou invalide : {exc}",
        ) from exc
    if snapshot.sha256 != expected_digest:
        raise HTTPException(
            status_code=409,
            detail=(
                "Digest models.yaml divergent : "
                f"attendu {expected_digest}, publié {snapshot.sha256}."
            ),
        )
    return snapshot


def _require_current_snapshot(
    registry: ModelRegistry,
    snapshot: RegistrySnapshot,
) -> None:
    if not registry.snapshot_is_current(snapshot):
        raise HTTPException(
            status_code=409,
            detail="models.yaml a muté concurremment pendant bootstrap-sync.",
        )


def _require_same_non_target_models(
    left: Mapping[str, ModelDefinition],
    right: Mapping[str, ModelDefinition],
    model_id: str,
) -> None:
    left_other = {key: value for key, value in left.items() if key != model_id}
    right_other = {key: value for key, value in right.items() if key != model_id}
    if left_other != right_other:
        raise HTTPException(
            status_code=409,
            detail=(
                "Transition refusée : divergence concurrente sur une entrée "
                "models.yaml non ciblée."
            ),
        )


def _cancel_bootstrap_watchdog(state: _BootstrapLiveState) -> None:
    task = state.watchdog
    state.watchdog = None
    try:
        current = asyncio.current_task()
    except RuntimeError:
        current = None
    if task is not None and task is not current:
        task.cancel()


async def _bootstrap_lease_watchdog(
    key: tuple[int, str],
    model_id: str,
    state: _BootstrapLiveState,
) -> None:
    """Expire une activation orpheline en fermant l'admission avant le drain."""
    try:
        await _bootstrap_lease_sleep(state.lease_seconds)
    except asyncio.CancelledError:
        return

    lock = _bootstrap_sync_locks.setdefault(key, asyncio.Lock())
    async with lock:
        if _bootstrap_sync_states.get(key) is not state or state.phase != "active":
            return

        # Le gate et enabled=false sont publiés AVANT le premier await du
        # drain : même si le déchargement échoue, aucune requête n'entre plus.
        state.manager.block_bootstrap_admission(model_id)
        state.registry.publish_snapshot(state.baseline)
        state.phase = "rolling_back"
        state.lease_expired = True
        if await _attempt_bootstrap_rollback_unload(model_id, state):
            return

    await _retry_bootstrap_rollback(key, model_id, state)


async def _attempt_bootstrap_rollback_unload(
    model_id: str,
    state: _BootstrapLiveState,
) -> bool:
    """
    Une tentative de déchargement du rollback, sous le lock de la transition.

    Succès : phase `rolled_back`, admission rouverte. Échec : phase
    `rolling_back` inchangée, admission fermée (fail-closed), `False`.
    """
    state.rollback_attempts += 1
    try:
        await _unload_for_admin(model_id, manager=state.manager)
    except HTTPException as exc:
        log.error(
            "Rollback bootstrap de '%s' : admission fermée, déchargement refusé "
            "(tentative %d, %s) — nouvel essai automatique.",
            model_id,
            state.rollback_attempts,
            exc.detail,
        )
        return False

    state.phase = "rolled_back"
    state.terminal_digest = state.baseline.sha256
    state.watchdog = None
    state.manager.unblock_bootstrap_admission(model_id)
    log.warning(
        "Rollback bootstrap de '%s' terminé : activation mémoire annulée "
        "(tentative %d).",
        model_id,
        state.rollback_attempts,
    )
    return True


async def _retry_bootstrap_rollback(
    key: tuple[int, str],
    model_id: str,
    state: _BootstrapLiveState,
) -> None:
    """
    Reprend le déchargement d'un rollback refusé jusqu'à ce qu'il aboutisse.

    Sans cette reprise, un bail expiré pendant une requête plus longue que le
    drain admin laissait la transition en `rolling_back` pour toujours : toute
    mutation du registre et tout `POST /admin/unload` répondaient 409 jusqu'au
    redémarrage. La requête en vol finit par se terminer ; la tentative
    suivante décharge alors et rouvre l'admission. Le lock n'est pas tenu
    pendant l'attente, pour qu'un `rollback` explicite puisse passer — il
    annule alors cette tâche et reprend la main.
    """
    delay = _BOOTSTRAP_ROLLBACK_RETRY_INITIAL_SECONDS
    lock = _bootstrap_sync_locks.setdefault(key, asyncio.Lock())
    while True:
        try:
            await _bootstrap_lease_sleep(delay)
        except asyncio.CancelledError:
            return
        delay = min(delay * 2, _BOOTSTRAP_ROLLBACK_RETRY_MAX_SECONDS)
        async with lock:
            if _bootstrap_sync_states.get(key) is not state or state.phase != "rolling_back":
                return
            if await _attempt_bootstrap_rollback_unload(model_id, state):
                return


def _arm_bootstrap_rollback_retry(
    key: tuple[int, str],
    model_id: str,
    state: _BootstrapLiveState,
) -> None:
    """Confie à une tâche de fond la reprise d'un rollback explicite refusé."""
    _cancel_bootstrap_watchdog(state)
    state.watchdog = asyncio.create_task(
        _retry_bootstrap_rollback(key, model_id, state),
        name=f"bootstrap-rollback-retry-{model_id}",
    )


def bootstrap_transitions_status() -> list[dict]:
    """Transitions bootstrap non terminées de ce worker, pour GET /admin/status."""
    manager_id = id(model_manager)
    return [
        {
            "model_id": model_id,
            "phase": state.phase,
            "lease_expired": state.lease_expired,
            "rollback_attempts": state.rollback_attempts,
        }
        for (state_manager_id, model_id), state in sorted(_bootstrap_sync_states.items())
        if state_manager_id == manager_id and state.phase in {"active", "rolling_back"}
    ]


def _refuse_provisional_mutation(model_id: str) -> None:
    state = _bootstrap_sync_states.get(_bootstrap_key(model_id))
    if state is not None and state.phase in {"active", "rolling_back"}:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Le modèle '{model_id}' est dans une transition bootstrap "
                f"provisoire ({state.phase}); utilisez bootstrap-sync."
            ),
        )


def _refuse_while_lab_reserved(model_id: str) -> None:
    """
    409 si le labo de performance tient le modèle (`perf_lab.py`).

    Changer, décharger ou supprimer un modèle pendant une expérience fausserait
    la comparaison (la référence ne serait plus la configuration mesurée) ou
    tuerait un essai en cours. Annuler l'expérience rend le modèle aussitôt.
    """
    is_reserved = getattr(model_manager, "is_reserved", None)
    if is_reserved is not None and is_reserved(model_id):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Le modèle '{model_id}' est réservé par une expérience du labo de "
                "performance : attendez sa fin, ou annulez-la "
                "(POST /admin/experiments/{id}/cancel)."
            ),
        )


def _refuse_registry_mutation_during_bootstrap() -> None:
    manager_id = id(model_manager)
    active = [
        model_id
        for (state_manager_id, model_id), state in _bootstrap_sync_states.items()
        if state_manager_id == manager_id and state.phase in {"active", "rolling_back"}
    ]
    if active:
        raise HTTPException(
            status_code=409,
            detail=(
                "Mutation du registre refusée pendant une transition bootstrap "
                f"provisoire : {', '.join(sorted(active))}."
            ),
        )


# ── Statut système multi-modèles ──────────────────────────────────────────────

@router.get("/status", response_model=GatewayStatus)
async def get_status(_: None = Depends(require_admin)) -> dict:
    """
    État complet de la gateway : budget VRAM + état de chaque modèle, et
    transitions bootstrap-sync en cours (un `rolling_back` y explique un 409
    sur les mutations du registre).
    """
    status = model_manager.status()
    _overlay_idle_timeout(status["models"])
    return {
        "status": "ok",
        **status,
        "bootstrap_transitions": bootstrap_transitions_status(),
    }


# ── Registre des modèles ──────────────────────────────────────────────────────

def _overlay_idle_timeout(entries: list[dict]) -> list[dict]:
    """
    Aligne `idle_timeout_seconds` et `pin_to_node` du statut sur le registre
    (comme `vram_gb`) : le manager chargé garde la définition capturée au
    chargement, et une entrée déchargée n'en porte pas. Un PATCH y est donc
    visible aussitôt.
    """
    for entry in entries:
        model = model_manager.registry.get(entry["id"])
        entry["idle_timeout_seconds"] = (
            getattr(model, "idle_timeout_seconds", None) if model else None
        )
        entry["pin_to_node"] = getattr(model, "pin_to_node", None) if model else None
    return entries


@router.get("/models", response_model=list[ModelStatusResponse])
async def list_models(_: None = Depends(require_admin)) -> list[dict]:
    """
    Liste tous les modèles du registre avec leur état live (chargé / déchargé).
    """
    return _overlay_idle_timeout(model_manager.status()["models"])


@router.post("/models/{model_id}/bootstrap-sync")
async def bootstrap_sync_model(
    model_id: str,
    body: BootstrapModelSync,
    _: None = Depends(require_admin),
) -> dict:
    """
    Synchronise l'activation live provisoire du bootstrap, sans écrire le YAML.

    Cette machine d'état est strictement mono-worker : l'activation provisoire,
    son lock et sa lease vivent dans la mémoire du processus. Les unités systemd
    officielles lancent donc uvicorn avec ``--workers 1``. Un crash gateway reste
    fail-closed, car le disque conserve ``enabled: false`` jusqu'à ``confirm``.
    """
    _reject_detectable_multi_worker()
    registry = model_manager.registry
    key = _bootstrap_key(model_id)
    lock = _bootstrap_sync_locks.setdefault(key, asyncio.Lock())

    async with lock:
        snapshot = _read_bootstrap_snapshot(registry, body.digest)
        disk_models = snapshot.by_id()
        disk_model = disk_models.get(model_id)
        if disk_model is None:
            raise HTTPException(
                status_code=409,
                detail=f"Le snapshot publié ne contient pas le modèle cible '{model_id}'.",
            )

        state = _bootstrap_sync_states.get(key)

        if body.action == "activate":
            if body.vram_gb is None or body.lease_seconds is None:
                raise HTTPException(
                    status_code=422,
                    detail="activate exige vram_gb et lease_seconds.",
                )

            if state is not None and state.phase == "active":
                if (
                    state.activate_digest != body.digest
                    or state.vram_gb != body.vram_gb
                    or state.lease_seconds != body.lease_seconds
                    or disk_model != state.baseline.get(model_id)
                ):
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "Activation provisoire déjà ouverte avec un digest, "
                            "une VRAM ou une lease différents."
                        ),
                    )
                _require_same_non_target_models(
                    state.baseline.by_id(), disk_models, model_id,
                )
                memory = registry.memory_models()
                _require_same_non_target_models(
                    state.baseline.by_id(), memory, model_id,
                )
                if memory.get(model_id) != state.live_model:
                    raise HTTPException(
                        status_code=409,
                        detail="L'état mémoire provisoire du modèle cible a divergé.",
                    )
                _require_current_snapshot(registry, snapshot)
                return {
                    "model_id": model_id,
                    "phase": "active",
                    "digest": body.digest,
                    "lease_seconds": state.lease_seconds,
                    "idempotent": True,
                }

            if state is not None and state.phase not in {"rolled_back", "confirmed"}:
                raise HTTPException(
                    status_code=409,
                    detail=f"Transition activate interdite depuis l'état '{state.phase}'.",
                )
            if disk_model.enabled:
                raise HTTPException(
                    status_code=409,
                    detail="activate exige que l'entrée disque cible soit enabled: false.",
                )

            memory = registry.memory_models()
            _require_same_non_target_models(memory, disk_models, model_id)
            memory_target = memory.get(model_id)
            if memory_target is not None and memory_target != disk_model:
                raise HTTPException(
                    status_code=409,
                    detail="L'entrée mémoire cible a divergé du snapshot disque désactivé.",
                )
            if model_manager.is_model_loaded(model_id):
                raise HTTPException(
                    status_code=409,
                    detail="Le modèle cible est déjà chargé hors transition provisoire.",
                )

            budget = _max_model_capacity_gb()
            if budget is not None and body.vram_gb > budget:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"vram_gb ({body.vram_gb:.1f} GB) dépasse la capacité "
                        f"effective maximale ({budget:.1f} GB)."
                    ),
                )

            _require_current_snapshot(registry, snapshot)
            live_model = replace(
                disk_model,
                enabled=True,
                vram_gb=body.vram_gb,
            )
            registry.publish_snapshot(snapshot, overrides={model_id: live_model})
            if not registry.snapshot_is_current(snapshot):
                # Une publication concurrente a gagné dans l'étroite fenêtre
                # contrôle/publication : revenir immédiatement à disabled.
                registry.publish_snapshot(snapshot)
                raise HTTPException(
                    status_code=409,
                    detail="models.yaml a muté pendant la publication mémoire.",
                )

            model_manager.unblock_bootstrap_admission(model_id)
            state = _BootstrapLiveState(
                manager=model_manager,
                registry=registry,
                baseline=snapshot,
                live_model=live_model,
                activate_digest=body.digest,
                vram_gb=body.vram_gb,
                lease_seconds=body.lease_seconds,
            )
            _bootstrap_sync_states[key] = state
            state.watchdog = asyncio.create_task(
                _bootstrap_lease_watchdog(key, model_id, state),
                name=f"bootstrap-lease-{model_id}",
            )
            return {
                "model_id": model_id,
                "phase": "active",
                "digest": body.digest,
                "lease_seconds": body.lease_seconds,
                "idempotent": False,
            }

        if state is None:
            raise HTTPException(
                status_code=409,
                detail=f"Aucune activation provisoire connue pour '{model_id}'.",
            )

        if body.action == "rollback":
            if state.phase == "rolled_back":
                if state.terminal_digest != body.digest:
                    raise HTTPException(
                        status_code=409,
                        detail="Rollback déjà terminé avec un autre digest.",
                    )
                if disk_model != state.baseline.get(model_id):
                    raise HTTPException(
                        status_code=409,
                        detail="Le modèle disque ne correspond plus au rollback terminé.",
                    )
                _require_same_non_target_models(
                    state.baseline.by_id(), disk_models, model_id,
                )
                _require_current_snapshot(registry, snapshot)
                return {
                    "model_id": model_id,
                    "phase": "rolled_back",
                    "digest": body.digest,
                    "idempotent": True,
                }
            if state.phase not in {"active", "rolling_back", "confirmed"}:
                raise HTTPException(
                    status_code=409,
                    detail=f"Transition rollback interdite depuis l'état '{state.phase}'.",
                )
            if disk_model != state.baseline.get(model_id) or disk_model.enabled:
                raise HTTPException(
                    status_code=409,
                    detail="rollback exige exactement l'entrée disque initiale disabled.",
                )
            _require_same_non_target_models(
                state.baseline.by_id(), disk_models, model_id,
            )
            _require_same_non_target_models(
                state.baseline.by_id(), registry.memory_models(), model_id,
            )
            _require_current_snapshot(registry, snapshot)

            _cancel_bootstrap_watchdog(state)
            # Ordre critique : fermer le gate ET publier enabled=false avant le
            # premier await du drain. Une requête déjà pin reste intacte.
            model_manager.block_bootstrap_admission(model_id)
            registry.publish_snapshot(snapshot)
            state.phase = "rolling_back"
            state.rollback_attempts += 1
            try:
                await _unload_for_admin(model_id, manager=model_manager)
            except HTTPException:
                # Fail-closed : le gate reste fermé. Un retry explicite reste
                # possible, mais la convergence ne dépend plus de l'applicateur :
                # une reprise de fond décharge dès la fin de la requête en vol.
                _arm_bootstrap_rollback_retry(key, model_id, state)
                raise
            _require_current_snapshot(registry, snapshot)
            state.phase = "rolled_back"
            state.terminal_digest = body.digest
            model_manager.unblock_bootstrap_admission(model_id)
            return {
                "model_id": model_id,
                "phase": "rolled_back",
                "digest": body.digest,
                "idempotent": False,
            }

        if state.phase == "confirmed":
            if state.terminal_digest != body.digest:
                raise HTTPException(
                    status_code=409,
                    detail="Confirmation déjà terminée avec un autre digest.",
                )
            if disk_model != state.live_model:
                raise HTTPException(
                    status_code=409,
                    detail="L'entrée disque ne correspond plus à la confirmation terminée.",
                )
            _require_same_non_target_models(
                state.baseline.by_id(), disk_models, model_id,
            )
            _require_current_snapshot(registry, snapshot)
            return {
                "model_id": model_id,
                "phase": "confirmed",
                "digest": body.digest,
                "idempotent": True,
            }
        if state.phase != "active":
            raise HTTPException(
                status_code=409,
                detail=f"Transition confirm interdite depuis l'état '{state.phase}'.",
            )
        if not disk_model.enabled or disk_model != state.live_model:
            raise HTTPException(
                status_code=409,
                detail=(
                    "confirm exige une entrée disque enabled: true exactement "
                    "cohérente avec l'activation provisoire calibrée."
                ),
            )
        _require_same_non_target_models(state.baseline.by_id(), disk_models, model_id)
        memory = registry.memory_models()
        _require_same_non_target_models(state.baseline.by_id(), memory, model_id)
        if memory.get(model_id) != state.live_model:
            raise HTTPException(
                status_code=409,
                detail="L'état mémoire cible a divergé avant confirmation.",
            )
        _require_current_snapshot(registry, snapshot)
        _cancel_bootstrap_watchdog(state)
        registry.publish_snapshot(snapshot)
        state.phase = "confirmed"
        state.terminal_digest = body.digest
        model_manager.unblock_bootstrap_admission(model_id)
        return {
            "model_id": model_id,
            "phase": "confirmed",
            "digest": body.digest,
            "idempotent": False,
        }


_MAX_DISCOVERED_GGUF_FILES = 200
_MAX_SCAN_DEPTH = 3


def _scan_allowed_gguf_files(allowed_dirs: list[str]) -> list[dict]:
    """
    Liste les fichiers .gguf présents sous ``ALLOWED_MODEL_DIRS`` (profondeur et
    nombre bornés, sans suivre de lien symbolique sortant de l'allowlist).
    """
    resolved_roots: list[Path] = []
    for raw in allowed_dirs:
        try:
            root = Path(raw).resolve()
        except OSError:
            continue
        if root.is_dir() and root not in resolved_roots:
            resolved_roots.append(root)

    seen: set[Path] = set()
    entries: list[dict] = []

    def _walk(directory: Path, root: Path, depth: int) -> None:
        if depth > _MAX_SCAN_DEPTH or len(entries) >= _MAX_DISCOVERED_GGUF_FILES:
            return
        try:
            children = sorted(directory.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for child in children:
            if len(entries) >= _MAX_DISCOVERED_GGUF_FILES:
                return
            try:
                resolved = child.resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                continue
            if resolved.is_dir():
                _walk(resolved, root, depth + 1)
            elif resolved.is_file() and resolved.suffix.lower() == ".gguf":
                if resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    size_bytes = resolved.stat().st_size
                except OSError:
                    continue
                lower_name = resolved.name.lower()
                entries.append({
                    "path": str(resolved),
                    "name": resolved.name,
                    "size_gb": round(size_bytes / (1024 ** 3), 2),
                    "is_mmproj": "mmproj" in lower_name,
                })

    for root in resolved_roots:
        _walk(root, root, 0)

    entries.sort(key=lambda item: item["path"])
    return entries


@router.get("/models/files", response_model=ModelFilesResponse)
async def list_model_files(
    _: None = Depends(require_admin),
) -> dict:
    """
    Liste les fichiers .gguf découvrables dans ``ALLOWED_MODEL_DIRS``.
    En mode cluster ou sans allowlist configurée, renvoie une liste vide.
    """
    allowed = list(settings.allowed_model_dirs or [])
    if settings.cluster_mode != "local" or not allowed:
        return {"allowed_dirs": allowed, "files": []}
    files = await asyncio.to_thread(_scan_allowed_gguf_files, allowed)
    return {"allowed_dirs": allowed, "files": files}


@router.post("/models/inspect", response_model=ModelInspectResponse)
async def inspect_model_file(
    body: ModelInspectRequest,
    _: None = Depends(require_admin),
) -> dict:
    """
    Inspecte l'en-tête d'un fichier GGUF autorisé et génère 3 profils de tuning
    adaptés au matériel courant (Équilibré, Vitesse Max & Agents, Qualité).
    """
    if settings.cluster_mode != "local":
        raise HTTPException(
            status_code=501,
            detail="L'inspection GGUF locale n'est disponible qu'en mode local.",
        )
    try:
        validated_path = model_manager.registry._validate_model_path(body.path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not validated_path.is_file():
        raise HTTPException(
            status_code=422,
            detail=f"Fichier GGUF introuvable sur le serveur : {validated_path}",
        )

    try:
        header = await asyncio.to_thread(inspect_gguf, validated_path)
    except GgufError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    status_data = model_manager.status()
    vram_budget = status_data.get("vram_budget") or {}
    hw = detect_hardware_profile(
        total_vram_gb=float(vram_budget.get("total_gb") or settings.total_vram_gb),
        budget_net_gb=float(
            vram_budget.get("budget_net_gb") or settings.effective_vram_budget_gb()
        ),
        gpu_measurement=vram_budget.get("gpu_measurement"),
    )
    presets = build_tuning_presets(header, hw)
    quant_types = (
        sorted(header.tensors.bytes_by_type.keys())
        if header.tensors and header.tensors.bytes_by_type
        else []
    )
    return {
        "gguf": {
            "path": str(validated_path),
            "file_size_gb": round(header.file_size / (1024 ** 3), 2),
            "architecture": header.architecture,
            "model_name": header.model_name,
            "block_count": header.block_count,
            "context_length": header.context_length,
            "is_moe": header.is_moe,
            "expert_count": header.expert_count,
            "expert_used_count": header.expert_used_count,
            "has_mtp": header.has_mtp,
            "nextn_predict_layers": header.nextn_predict_layers,
            "quantization_types": quant_types,
        },
        "hardware": hw.to_dict(),
        "presets": presets,
    }


# ── Hugging Face depuis la console (/admin/hub/*) ─────────────────────────────

def _require_local_hub() -> None:
    if settings.cluster_mode != "local":
        raise HTTPException(
            status_code=501,
            detail=(
                "Le téléchargement depuis Hugging Face n'est disponible qu'en mode local : "
                "en cluster, les modèles vivent sur les nœuds."
            ),
        )


def _hub_transport(*, timeout: float | None = None):
    try:
        return hub_pull.outbound_transport(
            str(settings.download_proxy or ""), os.environ, timeout=timeout,
        )
    except hub_pull.HubPullError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


async def _resolve_hub_reference(text: str, transport) -> hub.Resolution | JSONResponse:
    """Résolution du Hub, ses refus traduits en HTTP. Sans conversion de confiance : 422 + candidates."""
    try:
        return await hub.resolve(hub.parse_reference(text), hub_pull.load_catalog(), transport=transport)
    except hub.NoConversion as exc:
        return JSONResponse(
            status_code=422, content={"detail": str(exc), "candidates": list(exc.candidates)},
        )
    except hub.InvalidReference as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except hub.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except hub.HubUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except hub.HubError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _register_hub_entry(raw: dict) -> None:
    """Enregistre l'entrée d'un téléchargement terminé, par la validation de POST /admin/models."""
    try:
        # Aller-retour JSON : exactement ce que la CLI envoie à POST /admin/models.
        body = ModelEntryCreate.model_validate_json(json.dumps(raw))
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        raise hub_pull.HubPullError(f"entrée de registre invalide : {first.get('msg', exc)}") from exc
    try:
        await _register_model_entry(body)
    except HTTPException as exc:
        raise hub_pull.HubPullError(str(exc.detail), exc.status_code) from exc


@router.post(
    "/hub/resolve",
    response_model=HubResolveResponse,
    responses={422: {"description": (
        "Référence refusée ; sans GGUF de confiance, `candidates` liste les conversions de tiers"
    )}},
)
async def resolve_hub_model(
    body: HubResolveRequest,
    _: None = Depends(require_admin),
):
    """
    Estime un dépôt Hugging Face AVANT tout téléchargement.

    Le dépôt GGUF est choisi comme par `evaruntime models pull` (éditeur, puis
    ggml-org ; jamais un tiers d'office) et sa révision épinglée. L'en-tête GGUF
    est lu à distance sur ses premiers mégaoctets : il donne le coût du cache KV
    par token, donc la mémoire de chaque quantisation au contexte demandé, le
    plus grand contexte qui tient, et la quantisation conseillée — la plus
    fidèle qui tient dans le budget. Rien n'est écrit sur disque.
    """
    _require_local_hub()
    transport = _hub_transport(timeout=hub.API_TIMEOUT_SECONDS)
    resolution = await _resolve_hub_reference(body.reference, transport)
    if isinstance(resolution, JSONResponse):
        return resolution
    sizing = await hub_pull.sizing_for(resolution, transport=transport)
    checks = await hub_pull.projector_checks(resolution, sizing, transport=transport)
    return hub_pull.describe(
        resolution,
        sizing,
        catalog=hub_pull.load_catalog(),
        budget_gb=_max_model_capacity_gb() or 0.0,
        ctx_size=body.ctx_size,
        registered=lambda model_id: model_manager.registry.get(model_id) is not None,
        directory=hub_pull.download_dir(settings.allowed_model_dirs or []),
        outbound_proxy=hub_pull.proxy_of(transport),
        projectors=checks,
    )


async def _with_requested_projector(
    resolution: hub.Resolution, body: HubPullRequest, sizing: hub.Sizing, catalog, transport,
) -> hub.Resolution:
    """La vision demandée par la console, vérifiée avant tout octet téléchargé."""
    if not body.vision:
        if body.projector is not None:
            raise HTTPException(status_code=422, detail="« projector » n'a de sens qu'avec « vision » activée.")
        return resolution
    if body.purpose != "model":
        raise HTTPException(status_code=422, detail="Un draft sert au texte seul : retirez « vision ».")
    if resolution.catalogued:
        if "vision" in resolution.entry.runtime.capabilities:
            return resolution
        raise HTTPException(
            status_code=422,
            detail=(
                f"« {resolution.entry.id} » est une entrée revue du catalogue, sans vision : "
                "son contenu est fixé par le catalogue."
            ),
        )
    source = resolution.source
    try:
        if body.projector is not None:
            projector = hub.pick_projector(source.projectors, body.projector, source.repo_id)
            candidates: tuple[hub.Projector, ...] = (projector,)
        else:
            # Sans choix explicite : celui que l'estimation recommande, jamais un incompatible.
            candidates = source.projectors
            hub.pick_projector(candidates, None, source.repo_id)       # dépôt sans projecteur : 422
    except hub.HubError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    checks = await hub_pull.projector_checks(
        resolution, sizing, transport=transport, only=candidates[0] if len(candidates) == 1 else None,
    )
    usable = tuple(p for p in candidates if checks[p.label].status != hub.PROJECTOR_INCOMPATIBLE)
    if not usable:
        refused = "; ".join(f"{p.label} : {checks[p.label].detail}" for p in candidates)
        raise HTTPException(status_code=422, detail=f"Projecteur refusé — {refused}.")
    return hub.with_projector(resolution, hub.pick_projector(usable, None, source.repo_id), catalog)


@router.post("/hub/pulls", response_model=HubPullJobResponse, status_code=202)
async def start_hub_pull(
    body: HubPullRequest,
    _: None = Depends(require_admin),
):
    """
    Télécharge une quantisation estimée par /admin/hub/resolve, puis l'enregistre désactivée.

    Tout est vérifié AVANT le départ du job : même révision qu'à l'estimation,
    contexte admis par le modèle, estimation dans le budget, identifiant libre,
    licence acceptée. Le job (un seul à la fois) impose ensuite révision et
    SHA-256, reprend un partiel, et enregistre le modèle `enabled: false` par la
    validation de POST /admin/models. Aucune recette du premier token : activez
    le modèle depuis la console, puis mesurez-le par le benchmark.
    """
    _require_local_hub()
    if hub_pull.hub_pull_runner.is_running:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Un téléchargement est déjà en cours (job {hub_pull.hub_pull_runner.active_job_id}). "
                "Attendez sa fin ou annulez-le."
            ),
        )
    directory = hub_pull.download_dir(settings.allowed_model_dirs or [])
    problem = hub_pull.download_problem(directory)
    if problem is not None or directory is None:
        raise HTTPException(status_code=409, detail=problem)
    try:
        selector = hub.parse_reference(body.reference).selector
    except hub.InvalidReference as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if selector is None:
        raise HTTPException(
            status_code=422,
            detail="Précisez la quantisation : org/nom:QUANTISATION, telle que rendue par l'estimation.",
        )

    api_transport = _hub_transport(timeout=hub.API_TIMEOUT_SECONDS)
    resolution = await _resolve_hub_reference(body.reference, api_transport)
    if isinstance(resolution, JSONResponse):
        return resolution
    if resolution.source.revision != body.revision:
        raise HTTPException(
            status_code=409,
            detail=(
                f"« {resolution.source.repo_id} » a changé depuis l'estimation (révision "
                f"{resolution.source.revision[:12]} au lieu de {body.revision[:12]}) : relancez l'estimation."
            ),
        )
    sizing = await hub_pull.sizing_for(resolution, transport=api_transport)
    if sizing.context_length and body.ctx_size > sizing.context_length:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Contexte {body.ctx_size} supérieur à celui du modèle ({sizing.context_length})."
            ),
        )
    catalog = hub_pull.load_catalog()
    resolution = await _with_requested_projector(resolution, body, sizing, catalog, api_transport)
    entry = hub_pull.with_ctx_size(resolution.entry, body.ctx_size)
    if body.purpose == "model" and model_manager.registry.get(entry.id) is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Le modèle « {entry.id} » est déjà enregistré : rien à télécharger.",
        )
    # Le projecteur est chargé en mémoire GPU avec les poids : il compte dans le budget.
    projector_bytes = resolution.projector.size_bytes if resolution.projector else 0
    estimate = sizing.estimate_gb(resolution.variant.total_bytes + projector_bytes, body.ctx_size)
    budget = _max_model_capacity_gb()
    if budget is not None and estimate > budget:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{resolution.variant.label}{' + vision' if projector_bytes else ''} à {body.ctx_size} "
                f"tokens : ~{estimate:g} Go estimés, au-delà du budget ({budget:.1f} Go). Choisissez une "
                "quantisation plus petite, un contexte plus court, ou retirez la vision."
            ),
        )
    try:
        needs_license = entry.license.operator_acceptance_required and not await asyncio.to_thread(
            qs.license_recorded, catalog, entry, directory,
        )
    except qs.QuickstartError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if needs_license and not body.accept_license:
        raise HTTPException(
            status_code=422,
            detail=(
                f"La licence de « {entry.id} » ({entry.license.base_model.id}) doit être acceptée "
                "explicitement avant le téléchargement."
            ),
        )

    plan = hub_pull.PullPlan(
        catalog=catalog,
        entry=entry,
        catalogued=resolution.catalogued,
        directory=directory,
        allowed_model_dirs=tuple(str(d) for d in settings.allowed_model_dirs or []),
        record_license=needs_license,
        transport=_hub_transport(),
        register=_register_hub_entry,
    )
    job = hub_pull.new_job(
        resolution, entry, ctx_size=body.ctx_size, estimated_gb=estimate,
        estimation_basis=sizing.basis, directory=directory, purpose=body.purpose,
    )
    try:
        hub_pull.hub_pull_runner.start(job, plan)
    except hub_pull.HubPullError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    log.info("Admin : téléchargement Hugging Face lancé pour '%s' (job %s)", entry.id, job.job_id)
    return job.to_dict()


@router.get("/hub/pulls", response_model=list[HubPullJobResponse])
async def list_hub_pulls(
    _: None = Depends(require_admin),
) -> list[dict]:
    """Téléchargements récents, du plus récent au plus ancien (historique borné, en mémoire)."""
    return hub_pull.hub_pull_runner.list_jobs()


@router.get("/hub/pulls/{job_id}", response_model=HubPullJobResponse)
async def get_hub_pull(
    job_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """État et avancement (octets sur disque) d'un téléchargement."""
    job = hub_pull.hub_pull_runner.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Téléchargement '{job_id}' introuvable.")
    return job.to_dict()


@router.delete("/hub/pulls/{job_id}", response_model=HubPullJobResponse)
async def cancel_hub_pull(
    job_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """
    Annule un téléchargement en cours : il s'arrête au bloc suivant. Le partiel
    est conservé ; relancé, le téléchargement le reprend.
    """
    job = hub_pull.hub_pull_runner.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Téléchargement '{job_id}' introuvable.")
    return job.to_dict()


@router.get("/system/hardware", response_model=SystemHardwareResponse)
async def get_system_hardware(
    _: None = Depends(require_admin),
) -> dict:
    """Profil matériel et build llama-server détectés sur l'hôte."""
    status_data = model_manager.status()
    vram_budget = status_data.get("vram_budget") or {}
    hw = detect_hardware_profile(
        total_vram_gb=float(vram_budget.get("total_gb") or settings.total_vram_gb),
        budget_net_gb=float(
            vram_budget.get("budget_net_gb") or settings.effective_vram_budget_gb()
        ),
        gpu_measurement=vram_budget.get("gpu_measurement"),
    )
    llama_build: int | None = None
    llama_raw: str | None = None
    if settings.cluster_mode == "local":
        try:
            probe = await probe_llama_version(settings.llama_server_bin)
            llama_build = probe.build
            llama_raw = probe.raw or None
        except Exception:
            pass
    return {
        "hardware": hw.to_dict(),
        "cluster_mode": settings.cluster_mode,
        "llama_build": llama_build,
        "llama_version_raw": llama_raw,
        "vram_budget": vram_budget,
    }


@router.post("/models", response_model=ModelStatusResponse, status_code=201)
async def register_model(
    body: ModelEntryCreate,
    _: None = Depends(require_admin),
) -> dict:
    """
    Enregistre un nouveau modèle dans le registre.

    Validations de sécurité :
    - path doit être absolu et pointer vers un fichier .gguf
    - path doit être sous un répertoire autorisé (si ALLOWED_MODEL_DIRS est configuré)
    - En local, le fichier .gguf doit exister sur la gateway
    - En cluster, son existence est validée par chaque node-agent au chargement
    - vram_gb doit tenir sur au moins un hôte d'inférence connu
    - Le modèle n'est PAS chargé automatiquement après enregistrement
    """
    return await _register_model_entry(body)


async def _register_model_entry(body: ModelEntryCreate) -> dict:
    """Validation et ajout au registre : le corps de POST /admin/models, partagé avec /admin/hub."""
    _refuse_registry_mutation_during_bootstrap()
    # En cluster les GGUF vivent sur les nœuds, pas nécessairement sur
    # l'orchestrateur. Le node-agent valide existence, lisibilité et intégrité
    # avant de réserver un port ou de lancer llama-server.
    model_path = Path(body.path)
    if settings.cluster_mode == "local" and not model_path.exists():
        raise HTTPException(
            status_code=422,
            detail=f"Fichier introuvable sur le serveur : {body.path}",
        )
    if (
        settings.cluster_mode == "local"
        and body.mmproj_path is not None
        and not Path(body.mmproj_path).exists()
    ):
        raise HTTPException(
            status_code=422,
            detail=f"Fichier projecteur multimodal introuvable sur le serveur : {body.mmproj_path}",
        )
    if (
        settings.cluster_mode == "local"
        and body.speculative is not None
        and body.speculative.draft_path is not None
        and not Path(body.speculative.draft_path).exists()
    ):
        raise HTTPException(
            status_code=422,
            detail=f"Fichier modèle draft introuvable sur le serveur : {body.speculative.draft_path}",
        )

    # En cluster, comparer au plus grand budget EFFECTIF d'un seul nœud (pas à
    # la somme du cluster : un modèle ne peut pas être fractionné). Si aucun
    # heartbeat n'est encore disponible, autoriser l'enregistrement de la
    # métadonnée; le scheduler refusera explicitement un chargement impossible.
    budget = _max_model_capacity_gb()
    if budget is not None and body.vram_gb > budget:
        raise HTTPException(
            status_code=422,
            detail=(
                f"vram_gb ({body.vram_gb:.1f} GB) dépasse le budget VRAM net disponible "
                f"({budget:.1f} GB). Ce modèle ne pourra jamais être chargé seul."
            ),
        )

    _warn_kv_cache(body.id, body.vram_gb, body.llama_params)

    try:
        entry_dict = {
            "id": body.id,
            "path": body.path,
            "description": body.description,
            "vram_gb": body.vram_gb,
            "enabled": body.enabled,
            "capabilities": body.capabilities,
            "llama_params": body.llama_params.model_dump(),
        }
        if body.mmproj_path is not None:
            entry_dict["mmproj_path"] = body.mmproj_path
        if body.mmproj_sha256 is not None:
            entry_dict["mmproj_sha256"] = body.mmproj_sha256
        if body.load_timeout_seconds is not None:
            entry_dict["load_timeout_seconds"] = body.load_timeout_seconds
        if body.idle_timeout_seconds is not None:
            entry_dict["idle_timeout_seconds"] = body.idle_timeout_seconds
        if body.pin_to_node is not None:
            entry_dict["pin_to_node"] = body.pin_to_node
        if body.speculative is not None:
            entry_dict["speculative"] = body.speculative.model_dump()
        if body.sha256 is not None:
            entry_dict["sha256"] = body.sha256
        model = model_manager.registry.add(entry_dict)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    insights_cache.invalidate()
    log.info("Admin : nouveau modèle enregistré '%s'", body.id)
    model_dict = model.to_dict()
    return {
        "id": model.id,
        "description": model.description,
        "enabled": model.enabled,
        "vram_gb": model.vram_gb,
        "capabilities": model.capabilities,
        "state": "unloaded",
        "path": str(model.path),
        "pid": None,
        "port": None,
        "uptime_seconds": None,
        "idle_seconds": None,
        "llama_params": model_dict.get("llama_params"),
        "speculative": model_dict.get("speculative"),
        "mmproj_path": str(model.mmproj_path) if model.mmproj_path else None,
        "load_timeout_seconds": model.load_timeout_seconds,
        "idle_timeout_seconds": model.idle_timeout_seconds,
        "pin_to_node": model.pin_to_node,
        "sha256_configured": bool(model.sha256),
    }


@router.patch("/models/{model_id}", response_model=ModelStatusResponse)
async def update_model(
    model_id: str,
    body: ModelEntryUpdate,
    force: bool = Query(False, description=_FORCE_DESCRIPTION),
    _: None = Depends(require_admin),
) -> dict:
    """
    Met à jour les métadonnées d'un modèle (enabled, vram_gb, description, llama_params).

    llama_params — remplacement complet. Si fourni, le modèle chargé est déchargé
    pour que la prochaine requête le relance avec les nouveaux paramètres.
    Cela permet de corriger cpu_moe, ctx_size, parallel, etc. sans redémarrer la gateway.

    enabled=false — décharge le modèle.

    Ces deux cas déchargent le modèle : ils sont donc refusés en 409 si des
    requêtes sont encore actives après le drain, et le registre n'est alors PAS
    modifié (jamais de `enabled: false` persisté sur un modèle qui sert encore).
    """
    _refuse_registry_mutation_during_bootstrap()
    if not model_manager.registry.get(model_id):
        raise HTTPException(status_code=404, detail=f"Modèle '{model_id}' introuvable dans le registre.")
    _refuse_while_lab_reserved(model_id)

    # Utilise `model_fields_set` pour distinguer un champ omis d'un champ
    # explicitement remis à null (ex. `speculative: null` pour désactiver).
    _nullable_patch_fields = {
        "speculative",
        "mmproj_path",
        "mmproj_sha256",
        "load_timeout_seconds",
        "idle_timeout_seconds",
        "pin_to_node",
        "sha256",
    }
    updates = body.model_dump(exclude_unset=True)
    updates = {
        key: val
        for key, val in updates.items()
        if val is not None or key in _nullable_patch_fields
    }
    if not updates:
        raise HTTPException(status_code=422, detail="Aucun champ à mettre à jour.")

    if settings.cluster_mode == "local":
        if updates.get("mmproj_path") is not None and not Path(updates["mmproj_path"]).exists():
            raise HTTPException(
                status_code=422,
                detail=f"Fichier projecteur multimodal introuvable sur le serveur : {updates['mmproj_path']}",
            )
        spec_upd = updates.get("speculative")
        if (
            isinstance(spec_upd, dict)
            and spec_upd.get("draft_path") is not None
            and not Path(spec_upd["draft_path"]).exists()
        ):
            raise HTTPException(
                status_code=422,
                detail=f"Fichier modèle draft introuvable sur le serveur : {spec_upd['draft_path']}",
            )

    if "vram_gb" in updates:
        budget = _max_model_capacity_gb()
        if budget is not None and float(updates["vram_gb"]) > budget:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"vram_gb ({float(updates['vram_gb']):.1f} GB) dépasse le "
                    f"budget maximal d'un hôte d'inférence ({budget:.1f} GB)."
                ),
            )

    # Hot-reload : si les paramètres de lancement changent (llama_params,
    # speculative, mmproj_path), le processus doit être relancé.
    # enabled=false : le modèle doit cesser de servir.
    #
    # Le déchargement a lieu AVANT la mise à jour du registre : un refus (409)
    # doit laisser le registre intact, sinon on persisterait un état incohérent
    # (« désactivé » alors que llama-server continue de répondre). Aucun `await`
    # ne sépare le retour de `_unload_for_admin` de `registry.update` : en
    # asyncio coopératif, aucune requête ne peut s'intercaler pour recharger le
    # modèle avec les anciens paramètres.
    unload_reason = None
    if any(k in updates for k in ("llama_params", "speculative", "mmproj_path")):
        unload_reason = "paramètres de lancement modifiés"
    elif updates.get("enabled") is False:
        unload_reason = "modèle désactivé"

    if unload_reason:
        await _unload_for_admin(model_id, force=force)

    # L'unload contient des await : une activation provisoire a pu démarrer
    # entre le premier contrôle et la mutation persistante.
    _refuse_registry_mutation_during_bootstrap()
    try:
        model = model_manager.registry.update(model_id, **updates)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if unload_reason:
        log.info(
            "Admin : %s pour '%s' — modèle déchargé, rechargement automatique "
            "à la prochaine requête.",
            unload_reason, model_id,
        )

    model_events.record(model_id, model_events.CONFIG_CHANGED, source="admin", data={"changed_keys": sorted(updates)})
    insights_cache.invalidate()

    # Avertissement KV cache si vram_gb ou llama_params ont changé
    if "vram_gb" in updates or "llama_params" in updates:
        lp_schema = LlamaParamsSchema(**model.llama_params.__dict__)
        _warn_kv_cache(model_id, model.vram_gb, lp_schema)

    # Récupérer l'état live
    status_list = _overlay_idle_timeout(model_manager.status()["models"])
    entry = next((m for m in status_list if m["id"] == model_id), None)
    return entry or {"id": model_id, "state": "unloaded", **model.__dict__}


@router.delete("/models/{model_id}", status_code=200)
async def delete_model(
    model_id: str,
    force: bool = Query(False, description=_FORCE_DESCRIPTION),
    _: None = Depends(require_admin),
) -> dict:
    """
    Supprime un modèle du registre.
    Le modèle doit être déchargé au préalable (ou sera déchargé automatiquement).

    Refusé en 409 si le modèle traite encore des requêtes après le drain : dans
    ce cas le modèle reste dans le registre et continue de servir.
    """
    _refuse_registry_mutation_during_bootstrap()
    if not model_manager.registry.get(model_id):
        raise HTTPException(status_code=404, detail=f"Modèle '{model_id}' introuvable dans le registre.")
    _refuse_while_lab_reserved(model_id)

    # Décharger d'abord si chargé (protégé contre les requêtes actives).
    # Un refus lève une 409 ici même : le registre n'est pas touché.
    await _unload_for_admin(model_id, force=force)

    # Même recheck qu'au PATCH : ne jamais supprimer le YAML sous une
    # activation qui aurait gagné pendant l'await du drain.
    _refuse_registry_mutation_during_bootstrap()
    try:
        model_manager.registry.remove(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        # COR-029 — un refus d'écriture (`RegistryWriteRefused`, qui hérite de
        # `ValueError` à dessein) se traite ici comme sur POST et PATCH : 422 et
        # le message. Sans cette branche, il ressortait en 500 au corps
        # générique, et la phrase qui dit à l'opérateur POURQUOI on a refusé —
        # donc quoi corriger dans son fichier — était perdue.
        raise HTTPException(status_code=422, detail=str(exc))

    # Un futur modèle du même nom ne doit pas hériter de ce relevé mémoire.
    load_report.forget(model_id)
    insights_cache.invalidate()
    log.info("Admin : modèle '%s' supprimé du registre", model_id)
    return {"message": f"Modèle '{model_id}' supprimé du registre."}


@router.post("/models/{model_id}/load")
async def load_model(
    model_id: str,
    _: None = Depends(require_admin),
) -> dict:
    """
    Pré-charge un modèle en mémoire (warm-up).
    Utile pour éviter la latence de cold-start sur la première requête.
    Évinçe un modèle LRU si le budget VRAM est dépassé.
    """
    # Chargement explicite par l'opérateur : il vient peut-être de corriger
    # l'artefact sur le nœud, donc l'échec récent mémorisé en mode cluster ne
    # doit pas lui être resservi. Le mode local n'a pas ce cache.
    _refuse_while_lab_reserved(model_id)
    forget_load_failures = getattr(model_manager, "forget_load_failures", None)
    if forget_load_failures is not None:
        forget_load_failures(model_id)
    model_events.set_load_source("admin")
    try:
        await model_manager.ensure_model_loaded(model_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except (CapacityQueueFull, CapacityQueueTimeout) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": str(settings.capacity_queue_retry_after_seconds)},
        )
    except (RuntimeError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail=admin_load_error_message(exc))

    log.info("Admin : modèle '%s' pré-chargé", model_id)
    return {"message": f"Modèle '{model_id}' chargé et prêt."}


@router.post("/models/{model_id}/unload")
async def unload_model(
    model_id: str,
    force: bool = Query(False, description=_FORCE_DESCRIPTION),
    _: None = Depends(require_admin),
) -> dict:
    """
    Décharge un modèle spécifique et libère sa VRAM.
    Sans effet si le modèle n'est pas chargé.

    Le modèle est mis en quarantaine (plus aucune nouvelle requête admise) puis
    drainé pendant `ADMIN_UNLOAD_DRAIN_TIMEOUT_SECONDS`. S'il traite encore des
    requêtes à l'expiration, la route répond 409 et le modèle reste chargé et
    utilisable — aucune génération n'est interrompue en silence.
    """
    _refuse_provisional_mutation(model_id)
    if not model_manager.registry.get(model_id):
        raise HTTPException(status_code=404, detail=f"Modèle '{model_id}' introuvable dans le registre.")
    _refuse_while_lab_reserved(model_id)

    await _unload_for_admin(model_id, force=force)
    log.info("Admin : modèle '%s' déchargé", model_id)
    return {"message": f"Modèle '{model_id}' déchargé. VRAM libérée."}


@router.post("/unload")
async def unload_all(_: None = Depends(require_admin)) -> dict:
    """
    Décharge tous les modèles sans arrêter le gestionnaire d'inférence.

    Refusé en 409 si une génération est encore active après le drain — aucun
    modèle n'est déchargé dans ce cas. Il n'y a pas de forçage global : utiliser
    POST /admin/models/{id}/unload?force=true modèle par modèle.
    """
    _refuse_registry_mutation_during_bootstrap()
    try:
        await model_manager.unload_all_models()
    except RuntimeError as exc:
        # 409 si l'opération entre en conflit avec un stream actif; 503 si un
        # agent n'a pas confirmé le déchargement. Dans les deux cas, la gateway
        # conserve son inventaire au lieu d'annoncer à tort de la VRAM libérée.
        detail = _unload_conflict_detail(exc)
        if detail is not None:
            raise HTTPException(status_code=409, detail=detail) from exc
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"message": "Tous les modèles déchargés. VRAM entièrement libérée."}


# ── Cluster multi-nœuds ───────────────────────────────────────────────────────

@router.get("/cluster")
async def cluster_status(_: None = Depends(require_admin)) -> dict:
    """
    État de chaque nœud du cluster (uniquement en CLUSTER_MODE=cluster).
    Retourne 200 avec cluster_mode=local et une liste vide en mode mono-nœud.
    """
    from config import settings as cfg
    if cfg.cluster_mode != "cluster" or not hasattr(model_manager, "cluster_status"):
        return {
            "cluster_mode": cfg.cluster_mode,
            "nodes": [],
            "info": "Mode local — aucun nœud distant à afficher.",
        }
    return {
        "cluster_mode": "cluster",
        "nodes": model_manager.cluster_status(),
    }


async def _set_node_draining(node_id: str, draining: bool) -> dict:
    """Bascule le drain d'un nœud ; 501 hors cluster, 404 si nœud inconnu."""
    setter = getattr(model_manager, "set_node_draining", None)
    if settings.cluster_mode != "cluster" or setter is None:
        raise HTTPException(
            status_code=501,
            detail="Le drain d'un nœud n'existe qu'en mode cluster (CLUSTER_MODE=cluster).",
        )
    try:
        return await setter(node_id, draining)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"Nœud '{node_id}' inconnu. Consultez GET /admin/cluster.",
        ) from None


@router.post("/cluster/nodes/{node_id}/drain")
async def drain_cluster_node(node_id: str, _: None = Depends(require_admin)) -> dict:
    """
    Met un nœud en drain (maintenance) : plus aucun placement ni nouvelle
    requête sur ses copies ; les requêtes en vol finissent normalement et
    chaque copie est déchargée dès sa dernière requête. Idempotent. Retourne
    l'entrée du nœud (`draining`, `active_requests`, `loaded_models`) : le nœud
    est vide quand `active_requests == 0` et `loaded_models` est vide.

    État runtime, perdu au redémarrage de la gateway : la clé `draining: true`
    de nodes.yaml en est la forme durable.
    """
    return await _set_node_draining(node_id, True)


@router.delete("/cluster/nodes/{node_id}/drain")
async def undrain_cluster_node(node_id: str, _: None = Depends(require_admin)) -> dict:
    """
    Sort un nœud du drain : il redevient candidat au placement et au routage.
    Rien n'est rechargé de façon proactive. Idempotent.
    """
    return await _set_node_draining(node_id, False)


# ── Gestion utilisateurs ──────────────────────────────────────────────────────

@router.post("/users", response_model=UserResponse, status_code=201)
async def create_user(
    body: UserCreate,
    _: None = Depends(require_admin),
) -> dict:
    """Crée un nouvel utilisateur."""
    try:
        user = await db.create_user(
            username=body.username,
            email=body.email,
            rpm_limit=body.rpm_limit,
            monthly_token_limit=body.monthly_token_limit,
            notes=body.notes,
        )
    except Exception as exc:
        if "UNIQUE constraint" in str(exc):
            raise HTTPException(
                status_code=409,
                detail="Un utilisateur avec ce nom ou cet email existe déjà."
            )
        raise
    insights_cache.invalidate()
    return user


@router.get("/users", response_model=list[UserResponse])
async def list_users(_: None = Depends(require_admin)) -> list[dict]:
    """Liste tous les utilisateurs."""
    return await db.list_users()


@router.get("/users/{username}", response_model=UserResponse)
async def get_user(
    username: str,
    _: None = Depends(require_admin),
) -> dict:
    user = await db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")
    return user


_CLEARABLE_USER_FIELDS = ("email", "notes")


@router.patch("/users/{username}", response_model=UserResponse)
async def update_user(
    username: str,
    body: UserUpdate,
    _: None = Depends(require_admin),
) -> dict:
    """Modifie un utilisateur (activation/désactivation, RPM, quota, etc.)."""
    user = await db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")

    # exclude_unset : un champ envoyé à null (ou vide) efface email et notes ;
    # avec exclude_none, la console ne pouvait jamais vider ces deux champs.
    updates = body.model_dump(exclude_unset=True)
    for key in _CLEARABLE_USER_FIELDS:
        if key in updates and not (updates[key] or "").strip():
            updates[key] = None
    updates = {
        k: v for k, v in updates.items() if v is not None or k in _CLEARABLE_USER_FIELDS
    }
    if not updates:
        raise HTTPException(status_code=422, detail="Aucun champ à mettre à jour.")

    updated = await db.update_user(user["id"], **updates)
    insights_cache.invalidate()
    return updated


# ── Gestion des clés API ──────────────────────────────────────────────────────

@router.post("/users/{username}/keys", response_model=KeyCreateResponse, status_code=201)
async def create_key(
    username: str,
    body: KeyCreate,
    _: None = Depends(require_admin),
) -> dict:
    """
    Génère une nouvelle clé API pour l'utilisateur.
    La clé brute est retournée UNE SEULE FOIS — impossible de la récupérer ensuite.
    """
    user = await db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")

    raw_key, key_row = await db.create_api_key(
        user_id=user["id"],
        name=body.name,
        expires_at=body.expires_at,
    )
    insights_cache.invalidate()

    # On journalise l'`id` technique, jamais le `username` : celui-ci est une
    # donnée personnelle, et l'anonymisation RGPD (COR-002) serait vaine si le
    # journal en gardait une copie. Le préfixe de clé n'est pas un secret.
    log.info(
        "Nouvelle clé API créée pour l'utilisateur id=%s (préfixe: %s)",
        user["id"], key_row["key_prefix"],
    )

    return {
        "api_key": raw_key,
        "key_prefix": key_row["key_prefix"],
        "name": key_row["name"],
        "created_at": key_row["created_at"],
        "expires_at": key_row["expires_at"],
    }


@router.get("/users/{username}/keys", response_model=list[KeyResponse])
async def list_keys(
    username: str,
    _: None = Depends(require_admin),
) -> list[dict]:
    """Liste les clés d'un utilisateur (sans la valeur brute)."""
    user = await db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")

    return await db.list_keys_for_user(user["id"])


@router.delete(
    "/users/{username}",
    status_code=200,
    response_model=UserAnonymizeResponse,
    summary="Anonymiser un utilisateur (droit à l'effacement RGPD)",
)
async def anonymize_user(
    username: str,
    _: None = Depends(require_admin),
) -> dict:
    """
    Anonymise un utilisateur — **irréversible**. Chemin du droit à l'effacement.

    La route conserve le verbe `DELETE` et son chemin pour ne pas casser les
    scripts opérateur existants, mais son effet est une ANONYMISATION, pas une
    suppression de ligne (politique DEC-001) :

    - effacé   : `username` (remplacé par un pseudonyme stable), `email`,
      `notes`, et le champ libre `name` de chaque clé API ;
    - conservé : la ligne `users` (`id`, `created_at`) et tout l'historique
      `usage_log`, pour que la facturation et l'audit restent exploitables ;
    - le compte est désactivé et **toutes** ses clés sont révoquées.

    Un `DELETE` réel était impossible : `usage_log.user_id` n'a pas de
    `ON DELETE CASCADE`, la route répondait donc 500 pour tout utilisateur ayant
    servi au moins une requête (COR-002).

    Idempotente : un second appel répond 200 sans réécrire l'horodatage initial.
    """
    user = await db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")

    result = await db.anonymize_user(user["id"])
    if result is None:  # pragma: no cover — la ligne vient d'être lue
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")

    # DEC-001 / RGPD : effacer aussitôt toute vue d'analyse qui porterait l'ancien nom.
    insights_cache.invalidate()

    # Journalisation volontairement sans donnée personnelle : ni le nom effacé,
    # ni l'e-mail, ni les notes ne doivent réapparaître dans les logs (§14).
    log.info(
        "Admin : utilisateur id=%s anonymisé (RGPD) — %d clé(s) révoquée(s), "
        "déjà anonymisé : %s",
        result["user_id"], result["keys_revoked"], result["already_anonymized"],
    )
    return {
        "status": "already_anonymized" if result["already_anonymized"] else "anonymized",
        "message": (
            "Utilisateur anonymisé : données personnelles effacées "
            "définitivement, clés révoquées, historique d'usage conservé."
        ),
        "user_id": result["user_id"],
        "anonymized_username": result["username"],
        "anonymized_at": result["anonymized_at"],
        "keys_revoked": result["keys_revoked"],
        "keys_total": result["keys_total"],
        "erased_fields": ["username", "email", "notes", "api_keys.name"],
        "retained": ["users.id", "users.created_at", "usage_log"],
    }


@router.delete("/keys/{key_prefix}", status_code=200)
async def revoke_key(
    key_prefix: str,
    _: None = Depends(require_admin),
) -> dict:
    """
    Révoque une clé API par son préfixe (ex: 'llmgw-abc12345').
    La révocation est immédiate — la prochaine requête avec cette clé recevra un 401.
    """
    revoked = await db.revoke_key(key_prefix)
    if not revoked:
        raise HTTPException(
            status_code=404,
            detail=f"Aucune clé active avec le préfixe '{key_prefix}'."
        )

    insights_cache.invalidate()
    log.info("Clé révoquée : préfixe '%s'", key_prefix)
    return {"message": f"Clé '{key_prefix}' révoquée avec succès."}


# ── Rapports d'usage ──────────────────────────────────────────────────────────

async def _usage_user_id(username: Optional[str]) -> int | None:
    """Filtre utilisateur des rapports : 404 explicite plutôt qu'un rapport vide."""
    if not username:
        return None
    user = await db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")
    return user["id"]


@router.get("/usage", response_model=list[UsageEntry])
async def get_usage(
    username: Optional[str] = Query(None, description="Filtrer par utilisateur"),
    from_date: Optional[str] = Query(None, description="Date de début ISO 8601 (ex: 2025-01-01)"),
    to_date: Optional[str] = Query(None, description="Date de fin ISO 8601 (ex: 2025-01-31)"),
    limit: int = Query(1000, ge=1, le=10000),
    _: None = Depends(require_admin),
) -> list[dict]:
    """Journal d'usage détaillé (une ligne par requête)."""
    return await db.get_usage_report(
        user_id=await _usage_user_id(username),
        from_date=from_date,
        to_date=to_date,
        limit=limit,
    )


@router.get("/usage/summary", response_model=list[UsageSummaryEntry])
async def get_usage_summary(
    from_date: Optional[str] = Query(None, description="Date de début ISO 8601"),
    to_date: Optional[str] = Query(None, description="Date de fin ISO 8601"),
    _: None = Depends(require_admin),
) -> list[dict]:
    """Résumé agrégé par utilisateur — idéal pour le reporting mensuel."""
    return await db.get_usage_summary(from_date=from_date, to_date=to_date)


@router.get("/usage/daily", response_model=list[UsageDailyEntry])
async def get_usage_daily(
    username: Optional[str] = Query(None, description="Filtrer par utilisateur"),
    from_date: Optional[str] = Query(None, description="Date de début ISO 8601"),
    to_date: Optional[str] = Query(None, description="Date de fin ISO 8601"),
    _: None = Depends(require_admin),
) -> list[dict]:
    """Agrégat par jour (UTC) et par modèle, pour les graphiques de la console."""
    return await db.get_usage_daily(
        user_id=await _usage_user_id(username),
        from_date=from_date,
        to_date=to_date,
    )


@router.get("/users/{username}/usage", response_model=UserUsageResponse)
async def get_user_usage(
    username: str,
    from_date: Optional[date] = Query(None, description="Premier jour UTC (défaut : tout l'historique)"),
    to_date: Optional[date] = Query(None, description="Dernier jour UTC inclus (défaut : aujourd'hui)"),
    _: None = Depends(require_admin),
) -> dict:
    """
    Statistiques complètes d'un utilisateur sur une période : totaux et période
    précédente, latence, débit, quota, courbe, modèles, clés, statuts HTTP et
    répartition par jour de semaine et heure.
    """
    if from_date and to_date and from_date > to_date:
        raise HTTPException(status_code=422, detail="from_date doit précéder to_date.")
    user = await db.get_user_by_username(username)
    if not user:
        raise HTTPException(status_code=404, detail=f"Utilisateur '{username}' introuvable.")

    stats = await user_usage.get_user_usage(
        user["id"], from_date, to_date, retention_days=settings.usage_retention_days
    )
    stats["rate"] = {
        "rpm_limit": user["rpm_limit"],
        "current_rpm": rate_limiter.current_rpm(user["id"]),
        "peak_rpm": stats.pop("peak_rpm"),
        "peak_rpm_at": stats.pop("peak_rpm_at"),
    }
    stats["quota"] |= {
        "monthly_token_limit": user["monthly_token_limit"],
        "in_flight_tokens": rate_limiter.in_flight_tokens(user["id"]),
    }
    return stats
