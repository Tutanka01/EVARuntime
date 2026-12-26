"""
Node Agent — FastAPI léger qui pilote llama-server sur un nœud GPU.

Exposé sur HTTPS :9443 (TLS classique), protégé par Bearer AGENT_SECRET.
L'orchestrateur (ClusterManager) est le seul client légitime de ces endpoints.

Import order / sys.path :
  1. node_agent/ en tête de sys.path → `from config import settings` charge
     node_agent/config.py (paramètres locaux du nœud, pas ceux de la gateway).
  2. gateway/ ensuite → `from model_registry import ...` et
     `from server_manager import ...` chargent les modules gateway réutilisés.
  3. gateway/cluster/ pour les DTOs node_protocol.

Cette séquence garantit qu'aucune variable de gateway n'entre en conflit
avec la config locale de l'agent.
"""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import sys
import tempfile
import time
from collections.abc import Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import httpx

# ── Initialisation sys.path ───────────────────────────────────────────────────
_AGENT_DIR = Path(__file__).resolve().parent
_GATEWAY_DIR = _AGENT_DIR.parent / "gateway"

# node_agent/ AVANT gateway/ → `from config import settings` → agent/config.py
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))
# gateway/ pour model_registry, server_manager
if str(_GATEWAY_DIR) not in sys.path:
    sys.path.insert(1, str(_GATEWAY_DIR))
# gateway/ parent pour `from cluster.node_protocol import ...`
if str(_GATEWAY_DIR.parent) not in sys.path:
    sys.path.insert(2, str(_GATEWAY_DIR.parent))

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.security.utils import get_authorization_scheme_param

# Chargé APRÈS avoir ajusté sys.path
from aio_compat import wait_for  # → gateway/aio_compat.py
from config import retired_settings_in, settings  # → node_agent/config.py
from gpu_inventory import GpuVramMeasurement, probe_gpu_memory
from integrity import attest_model_artifacts
import llama_metrics
from llama_version import enforce_llama_min_build
from model_registry import IntegrityError, ModelPathError, ModelRegistry
from node_telemetry import NodeTelemetry
from server_manager import ModelState, ServerManager, format_url_host
from version import VERSION as PRODUCT_VERSION  # → gateway/version.py
from cluster.node_protocol import (
    NODE_PROTOCOL_VERSION,
    LoadRequest,
    LoadResponse,
    ModelStateOnNode,
    NodeHealth,
    NodeStatus,
    OperationStatusResponse,
    UnloadResponse,
    deployment_digest as compute_deployment_digest,
)

log = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=True)


# ── Authentification ──────────────────────────────────────────────────────────

def _agent_secret_error(token: str | None) -> tuple[int, str] | None:
    """
    Contrôle du secret, partagé par la dépendance et le middleware ASGI.
    Retourne (statut, detail) en cas de refus, None si le jeton est valide.
    """
    # Fail-closed : l'agent écoute sur le réseau (0.0.0.0 par défaut) — un
    # secret laissé à sa valeur d'exemple équivaudrait à aucune authentification.
    if settings.agent_secret_is_placeholder():
        log.critical(
            "Requête refusée : AGENT_SECRET non configuré (vide ou CHANGE_ME_*). "
            "Définissez un secret fort identique sur l'orchestrateur et l'agent."
        )
        return 503, "Agent désactivé : AGENT_SECRET non configuré."
    # Comparaisons constant-time — évitent les attaques par timing sur le
    # secret. Rotation (SEC-023) : AGENT_SECRET_NEXT est aussi accepté. Les
    # DEUX comparaisons sont toujours évaluées et combinées sans court-circuit
    # (`|`, `&`) : la durée ne révèle ni lequel a été présenté, ni qu'un secret
    # suivant existe.
    presented = (token or "").encode()
    matches_current = secrets.compare_digest(presented, settings.agent_secret.encode())
    matches_next = secrets.compare_digest(
        presented, settings.agent_secret_next.encode()
    )
    if not (matches_current | (matches_next & settings.agent_secret_next_enabled())):
        return 401, "Agent secret invalide."
    return None


def require_agent_secret(
    creds: HTTPAuthorizationCredentials = Depends(_bearer),
) -> None:
    error = _agent_secret_error(creds.credentials)
    if error is not None:
        raise HTTPException(status_code=error[0], detail=error[1])


# Les requêtes de l'orchestrateur sont de petits documents JSON : au-delà, on
# refuse sans lire (Content-Length) ou dès que le flux dépasse la borne.
MAX_REQUEST_BODY_BYTES = 1024 * 1024


# Ré-émissions (nouveaux operation_id) acceptées pendant un même chargement.
_MAX_ALIASES_PER_OPERATION = 8


class _BodyTooLarge(Exception):
    pass


class AuthAndBodyLimitMiddleware:
    """
    Middleware ASGI pur (pas de BaseHTTPMiddleware, qui bufferise) : contrôle
    le secret puis la taille du corps AVANT toute lecture d'octet du corps.
    Sans lui, FastAPI lit et décode tout le corps avant d'évaluer
    `Depends(require_agent_secret)` : DoS mémoire non authentifié.
    """

    def __init__(self, app) -> None:
        self.app = app

    @staticmethod
    async def _reject(
        scope, receive, send, status: int, detail: str, headers: dict[str, str] | None = None
    ) -> None:
        response = JSONResponse(
            status_code=status, content={"detail": detail}, headers=headers
        )
        await response(scope, receive, send)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = scope.get("headers", [])
        raw = {k.lower(): v for k, v in headers}
        # Deux en-têtes Authorization sont ambigus (le dernier gagnerait) : refus.
        if sum(1 for k, _ in headers if k.lower() == b"authorization") > 1:
            await self._reject(
                scope, receive, send, 401, "Not authenticated",
                {"WWW-Authenticate": "Bearer"},
            )
            return

        authorization = raw.get(b"authorization", b"").decode("latin-1")
        scheme, token = get_authorization_scheme_param(authorization)
        if not authorization or scheme.lower() != "bearer":
            # Même corps que HTTPBearer(auto_error=True).
            await self._reject(
                scope, receive, send, 401, "Not authenticated", {"WWW-Authenticate": "Bearer"}
            )
            return
        error = _agent_secret_error(token)
        if error is not None:
            await self._reject(scope, receive, send, error[0], error[1])
            return

        declared = raw.get(b"content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                await self._reject(scope, receive, send, 400, "Content-Length invalide.")
                return
            if length > MAX_REQUEST_BODY_BYTES:
                await self._reject(scope, receive, send, 413, "Corps de requête trop volumineux.")
                return

        received = 0
        too_large = False

        async def limited_receive():
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_REQUEST_BODY_BYTES:
                    too_large = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message) -> None:
            # FastAPI convertit toute exception de lecture en 400 : la réponse
            # de l'application est écartée et remplacée par un 413.
            if not too_large:
                await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyTooLarge:
            pass
        if too_large:
            await self._reject(
                scope, receive, send, 413, "Corps de requête trop volumineux."
            )


# ── Registre de validation ────────────────────────────────────────────────────

def _make_validator_registry() -> ModelRegistry:
    """
    Crée un ModelRegistry vide (fichier YAML temporaire) pour valider les
    model_dicts reçus de l'orchestrateur. On n'a pas besoin d'un models.yaml
    permanent sur l'agent — la seule opération utilisée est `_parse_entry()`.
    """
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    tmp.write("models: []\n")
    tmp.flush()
    tmp.close()
    tmp_path = Path(tmp.name)
    try:
        return ModelRegistry(
            config_path=tmp_path,
            # Pas de `or None` : une liste vide doit être passée telle quelle.
            # C'est `validate_runtime_security()` qui refuse désormais un agent
            # démarré sans répertoire autorisé (SEC-CLU-101) ; convertir le vide
            # en None ici aurait seulement rendu la contrainte implicite.
            allowed_model_dirs=settings.allowed_model_dirs_list(),
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def _validate_model_files(model) -> None:
    """
    Fail-fast sur les artefacts présents sur CE nœud, avant toute réservation.

    Le corps HTTP ne nomme pas le chemin : `NodeProtocolError` de l'orchestrateur
    relaie le `detail` tel quel jusqu'aux routes admin, et un opérateur n'a pas
    à recevoir l'arborescence d'un nœud GPU par une erreur 422. Le chemin complet
    reste dans le journal de l'agent, où il sert réellement au diagnostic.
    """
    files = [("GGUF", model.path)]
    if model.mmproj_path is not None:
        files.append(("projecteur multimodal", model.mmproj_path))
    spec = getattr(model, "speculative", None)
    if spec is not None and getattr(spec, "draft_path", None) is not None:
        files.append(("modèle draft", spec.draft_path))
    for label, path in files:
        if not path.is_file():
            log.error(
                "Artefact %s introuvable sur le nœud pour '%s' : %s",
                label, model.id, path,
            )
            raise HTTPException(
                status_code=422,
                detail=f"Fichier {label} introuvable sur le nœud.",
            )
        if not os.access(path, os.R_OK):
            log.error(
                "Artefact %s non lisible par le node-agent pour '%s' : %s",
                label, model.id, path,
            )
            raise HTTPException(
                status_code=422,
                detail=f"Fichier {label} non lisible par le node-agent.",
            )


def _definition_error_detail(
    exc: Exception,
    model_dict: object,
    allowed_dirs: Iterable[object] = (),
) -> str:
    """Message HTTP d'une définition de modèle refusée, sans chemin (SEC-020).

    Le registre partagé cite, pour un chemin refusé, le chemin demandé et la
    liste des répertoires autorisés : utile à l'opérateur de la gateway, mais
    renvoyé tel quel par l'agent il exposait l'arborescence du nœud jusqu'aux
    routes admin de l'orchestrateur. Le diagnostic complet reste dans le
    journal de l'agent (voir `_parse_model`).

    Deux barrières : un `ModelPathError` fournit sa forme publique, sans chemin ;
    tout message passe ensuite par le masquage des chemins connus (répertoires
    autorisés du nœud, chemins reçus), au cas où un message futur du registre
    citerait un chemin hors de `ModelPathError`.
    """
    if isinstance(exc, ModelPathError):
        message = exc.public_message
    else:
        message = str(exc)

    # `allowed_dirs` : ceux du validateur, déjà résolus — exactement les chaînes
    # que cite le registre, sans nouvel appel au système de fichiers.
    candidates: set[str] = {str(d) for d in allowed_dirs}
    if isinstance(model_dict, dict):
        raw_values = [model_dict.get("path"), model_dict.get("mmproj_path")]
        spec = model_dict.get("speculative")
        if isinstance(spec, dict):
            raw_values.append(spec.get("draft_path"))
        candidates.update(v for v in raw_values if isinstance(v, str))
    # Plus long d'abord : `/models/a` doit partir avant `/models`. Seules les
    # valeurs qui ressemblent à un chemin sont masquées : `path: "path"` ne doit
    # pas effacer le nom du champ, et « / » seul hacherait tout le texte.
    for raw in sorted(candidates, key=len, reverse=True):
        if len(raw) > 1 and "/" in raw:
            message = message.replace(raw, "<chemin>")
    return message


def _sanitize_integrity_error(model, exc: IntegrityError) -> str:
    """Retire les chemins du système de fichiers du nœud avant retour HTTP.

    Le message complet (avec chemin résolu) reste journalisé côté agent ; le
    corps HTTP ne divulgue pas l'arborescence locale du nœud GPU.
    """
    message = str(exc)
    candidates = [getattr(model, "path", None), getattr(model, "mmproj_path", None)]
    spec = getattr(model, "speculative", None)
    if spec is not None:
        candidates.append(getattr(spec, "draft_path", None))
    raw_paths: set[str] = set()
    for candidate in candidates:
        if candidate is None:
            continue
        p = Path(candidate)
        raw_paths.add(str(p))
        try:
            raw_paths.add(str(p.resolve()))
        except OSError:
            pass
    for raw in sorted(raw_paths, key=len, reverse=True):
        if raw:
            message = message.replace(raw, "<artefact>")
    return message


# ── État de l'agent ───────────────────────────────────────────────────────────


_LOAD_DEADLINE_MAX_SECONDS = 86_400.0
_OPERATION_RETENTION_SECONDS = 600.0
_MAX_RETAINED_OPERATIONS = 256
_GPU_MEASUREMENT_CACHE_SECONDS = 5.0
_TERMINAL_OPERATION_STATES = frozenset(
    {"ready", "failed", "conflict", "deadline_exceeded"}
)
# Attente bornée d'un chargement annulé par un unload `cancel_loading`
# (CLU-009) : le chemin d'annulation arrête llama-server (SIGTERM, 10 s de
# grâce, puis SIGKILL et reap). Au-delà, l'unload répond 409 et l'annulation se
# poursuit ; la borne reste sous CLUSTER_UNLOAD_TIMEOUT (30 s par défaut).
_LOAD_CANCEL_SETTLE_SECONDS = 20.0
_UNLOAD_CANCEL_DETAIL = (
    "Chargement annulé : déchargement du modèle demandé par l'orchestrateur."
)


async def _run_to_completion(coro) -> None:
    """
    Exécute `coro` jusqu'au bout même si la tâche appelante est annulée, puis
    propage l'annulation. Réservé au nettoyage d'un chargement : interrompu
    entre SIGTERM et SIGKILL, il laisserait vivant un llama-server qui ignore
    SIGTERM, hors de toute comptabilité de ports et de VRAM.
    """
    task = asyncio.ensure_future(coro)
    cancelled = False
    while True:
        try:
            await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.done():
                raise  # le nettoyage lui-même a été annulé (boucle arrêtée)
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError()


@dataclass
class _LoadOperation:
    model_id: str
    model: object
    deployment_digest: str
    generation_id: str
    operation_id: str
    deadline_seconds: float
    created_at: float = field(default_factory=time.monotonic)
    state: str = "accepted"
    progress: float = 0.0
    task: asyncio.Task | None = None
    response: LoadResponse | None = None
    error_status: int = 500
    error_detail: str = ""
    completed_at: float | None = None
    # Manager qui sert le résultat READY. Le résultat n'est valable que tant
    # que CE manager reste le manager READY du modèle : après un unload, le
    # port est rendu au pool et réattribué au prochain modèle chargé.
    manager: object | None = None
    # Annulation demandée par un unload `cancel_loading` (CLU-009). Relue par
    # `_run_load` à chaque étape : Python 3.11 peut avaler une annulation
    # (`wait_for`), le drapeau la rend tout de même effective.
    cancel_requested: bool = False
    # Nettoyage commencé (échéance ou annulation) : plus jamais de
    # `task.cancel()`, il interromprait l'arrêt de llama-server à mi-chemin.
    cleanup_started: bool = False
    # Statut et message de l'état terminal `cancelled` ; par défaut, l'arrêt
    # de l'agent (503, comportement historique).
    cancel_status: int = 503
    cancel_detail: str = "Opération interrompue pendant l'arrêt de l'agent."


def _failure_response(operation: _LoadOperation, error_code: str) -> LoadResponse:
    """Réponse terminale d'une opération en échec (état et statut déjà posés)."""
    return LoadResponse(
        model_id=operation.model_id,
        deployment_digest=operation.deployment_digest,
        generation_id=operation.generation_id,
        operation_id=operation.operation_id,
        state=operation.state,
        progress=operation.progress,
        deadline_seconds=operation.deadline_seconds,
        error_code=error_code,
        error_status=operation.error_status,
        message=operation.error_detail,
    )


# La gateway attend cette réponse 3 s (timeout de santé de `node_client`) : les
# sondes plus lentes livrent leur relevé à l'appel suivant.
_TELEMETRY_GRACE_SECONDS = 1.5
_TELEMETRY_MIN_INTERVAL_SECONDS = 1.5
_TELEMETRY_MAX_AGE_SECONDS = 30.0


def _build_llama_metrics_client() -> httpx.AsyncClient:
    """
    Client de collecte des métriques llama-server du nœud.

    Les URL sont en HTTP loopback/privé et portent `INTERNAL_API_KEY` : un
    `HTTP_PROXY`/`ALL_PROXY` de l'environnement ne doit jamais les voir. Même
    règle que le collecteur de la gateway (`gateway/metrics.py`).
    """
    return httpx.AsyncClient(timeout=3.0, trust_env=False)


class _AgentState:
    """
    Singleton local : pool de ServerManager + pool de ports + budget VRAM.
    Même logique que LocalModelManager, mais sans couche de routage.
    """

    def __init__(self) -> None:
        self._validator = _make_validator_registry()
        self._managers: dict[str, ServerManager] = {}
        self._allocated_ports: dict[str, int] = {}
        # Sérialise load/unload pour un même modèle sans bloquer les chargements
        # indépendants sur les autres ports/nœuds.
        self._model_locks: dict[str, asyncio.Lock] = {}
        self._port_pool: list[int] = list(range(
            settings.base_llama_port,
            settings.base_llama_port + settings.max_loaded_models,
        ))
        self._lock = asyncio.Lock()
        # L'opération est la clé d'idempotence du plan de contrôle. Les tâches
        # continuent après une déconnexion HTTP et leur résultat terminal est
        # conservé pour les réponses tardives/polling.
        self._operations: dict[str, _LoadOperation] = {}
        self._active_operations: dict[str, str] = {}
        # operation_id d'une ré-émission pendant qu'un chargement du même modèle
        # est actif -> operation_id de l'opération primaire. Le polling de l'alias
        # répond sous l'identifiant demandé (l'orchestrateur valide l'identité).
        self._operation_aliases: dict[str, str] = {}
        self._manager_identity: dict[str, tuple[str, str, str]] = {}
        self._closing = False
        # Client de collecte des métriques, partagé entre les appels
        # /agent/metrics (pool de connexions réutilisé) et fermé à l'arrêt.
        self._metrics_client: httpx.AsyncClient | None = None
        # Sondes de /agent/telemetry, créées au premier appel : sans
        # orchestrateur qui interroge, l'agent ne mesure rien.
        self._telemetry: NodeTelemetry | None = None
        self._telemetry_lock = asyncio.Lock()
        self._telemetry_sample: tuple[float, dict] | None = None
        # La mesure matérielle est indépendante des estimations de modèles
        # utilisées pour l'admission. Elle reste disponible dans /health même
        # lorsque nvidia-smi est absent : l'état `unavailable` est publié au
        # lieu de convertir cette absence en zéro.
        self._gpu_measurement = GpuVramMeasurement.not_measured(
            settings.cuda_visible_devices
        )
        self._gpu_measurement_refreshed_at = 0.0
        self._gpu_measurement_lock = asyncio.Lock()
        self._gpu_measurement_task: asyncio.Task | None = None

    def start_gpu_measurement_monitor(self) -> None:
        """Lance le rafraîchissement hors du chemin synchrone de ``/health``."""
        if settings.gpu_probe_interval_seconds <= 0:
            return
        if self._gpu_measurement_task is None or self._gpu_measurement_task.done():
            self._gpu_measurement_task = asyncio.create_task(
                self._gpu_measurement_loop()
            )

    async def _gpu_measurement_loop(self) -> None:
        """Actualise périodiquement le snapshot consommé par les heartbeats."""
        try:
            while not self._closing:
                try:
                    await self.refresh_gpu_measurement(force=True)
                except Exception:
                    # Un backend de sonde remplacé ou défectueux ne doit pas
                    # tuer définitivement le monitor : réessayer au prochain
                    # intervalle en gardant un état explicitement indisponible.
                    log.exception("Mesure GPU périodique indisponible")
                await asyncio.sleep(settings.gpu_probe_interval_seconds)
        except asyncio.CancelledError:
            raise

    async def refresh_gpu_measurement(
        self, *, force: bool = False
    ) -> GpuVramMeasurement:
        """Actualise la mesure UUID avec un cache court et sans bloquer l'agent."""
        configured_scope = settings.cuda_visible_devices
        now = time.monotonic()
        if (
            not force
            and self._gpu_measurement.cuda_visible_devices == configured_scope
            and now - self._gpu_measurement_refreshed_at
            < _GPU_MEASUREMENT_CACHE_SECONDS
        ):
            return self._gpu_measurement

        async with self._gpu_measurement_lock:
            now = time.monotonic()
            if (
                not force
                and self._gpu_measurement.cuda_visible_devices == configured_scope
                and now - self._gpu_measurement_refreshed_at
                < _GPU_MEASUREMENT_CACHE_SECONDS
            ):
                return self._gpu_measurement
            try:
                measurement = await probe_gpu_memory(
                    settings.gpu_probe_timeout_seconds,
                    cuda_visible_devices=configured_scope,
                )
            except Exception as exc:  # pragma: no cover - sonde OS spécifique
                # Le node-agent doit continuer à servir le contrôle même si un
                # backend de sonde inattendu lève une exception.
                log.warning("Mesure GPU indisponible : %s", type(exc).__name__)
                measurement = GpuVramMeasurement.unavailable(
                    "nvidia_smi_probe_error",
                    configured_scope,
                    detail=type(exc).__name__,
                )
            if not isinstance(measurement, GpuVramMeasurement):
                measurement = GpuVramMeasurement.unavailable(
                    "gpu_probe_invalid", configured_scope
                )
            self._gpu_measurement = measurement
            self._gpu_measurement_refreshed_at = time.monotonic()
            return measurement

    def gpu_measurement(self) -> GpuVramMeasurement:
        """Retourne le dernier snapshot sans I/O (utile pour /status)."""
        return self._gpu_measurement

    @staticmethod
    def _is_dead(mgr) -> bool:
        """llama-server sorti alors que l'état est encore READY (lecture mémoire)."""
        return bool(getattr(mgr, "process_exited", False))

    async def reap_crashed(self, model_id: str | None = None) -> None:
        """
        Constate sans attendre le watchdog (30 s) les llama-server morts :
        état UNLOADED, port et VRAM rendus via `on_unload`, comme le mode local.
        Aucun verrou tenu : `reap_if_crashed` dort brièvement pour vider stderr.
        """
        dead = [
            mgr
            for mid, mgr in list(self._managers.items())
            if (model_id is None or mid == model_id) and self._is_dead(mgr)
        ]
        for mgr in dead:
            try:
                await mgr.reap_if_crashed()
            except Exception as exc:
                log.warning("Constat de crash '%s' échoué : %s", mgr.model.id, exc)

    def _used_vram(self) -> float:
        return sum(
            mgr.model.vram_gb
            for mgr in self._managers.values()
            if mgr.state in (ModelState.READY, ModelState.LOADING)
            and not self._is_dead(mgr)
        )

    def _available_vram(self) -> float:
        configured = settings.effective_vram_budget_gb() - self._used_vram()
        measured_used_mb = self._gpu_measurement.visible_used_mb
        measured_total_mb = self._gpu_measurement.visible_total_mb
        if measured_used_mb is None or measured_total_mb is None:
            return configured
        measured_free_gb = max(0.0, measured_total_mb - measured_used_mb) / 1024.0
        return min(configured, measured_free_gb)

    @staticmethod
    def _reported_llama_url(port: int) -> str:
        return f"http://{format_url_host(settings.llama_server_host)}:{port}"

    @staticmethod
    def _effective_load_deadline(model) -> float:
        timeout = getattr(model, "load_timeout_seconds", None)
        if timeout is None:
            timeout = settings.model_load_timeout_seconds
        return min(_LOAD_DEADLINE_MAX_SECONDS, max(1.0, float(timeout) + 10.0))

    def _parse_model(self, model_dict: dict):
        """Parse sans I/O la définition avant d'enregistrer l'opération.

        Le refus détaillé (chemin demandé, répertoires autorisés) est journalisé
        ici ; la réponse HTTP n'en garde que la règle violée (SEC-020).
        """
        try:
            model = self._validator._parse_entry(model_dict)
        except (ValueError, KeyError) as exc:
            # %r : le message peut reprendre du texte de l'appelant (clé
            # inconnue…) ; échappé, un saut de ligne ne forge pas une fausse
            # ligne de journal.
            log.warning("Définition de modèle refusée : %r", str(exc))
            raise HTTPException(
                status_code=422,
                detail=(
                    "Définition de modèle invalide : "
                    + _definition_error_detail(
                        exc,
                        model_dict,
                        getattr(self._validator, "_allowed_dirs", ()),
                    )
                ),
            ) from exc

        return model

    async def _validate_model_runtime(self, model) -> None:
        """Contrôles coûteux exécutés après l'acceptation HTTP."""
        _validate_model_files(model)
        spec = getattr(model, "speculative", None)
        has_draft_sha = spec is not None and getattr(spec, "draft_sha256", None) is not None
        if (
            model.sha256 is not None
            or "vision" in getattr(model, "capabilities", ())
            or has_draft_sha
        ):
            try:
                await attest_model_artifacts(model)
            except IntegrityError as exc:
                log.error(
                    "Vérification d'intégrité échouée pour '%s' : %s",
                    model.id, exc,
                )
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Vérification d'intégrité échouée : "
                        f"{_sanitize_integrity_error(model, exc)}"
                    ),
                ) from exc

    def _operation_still_serving(self, operation: _LoadOperation) -> bool:
        manager = self._managers.get(operation.model_id)
        return (
            manager is not None
            and manager is operation.manager
            and manager.state == ModelState.READY
            and not self._is_dead(manager)
        )

    def _snapshot_operation(self, operation: _LoadOperation) -> LoadResponse:
        if operation.state == "ready" and not self._operation_still_serving(operation):
            # Résultat périmé : le modèle a été déchargé (ou remplacé) depuis.
            # Répondre `ready` avec l'ancien port enverrait l'orchestrateur
            # vers le llama-server d'un AUTRE modèle qui l'a réutilisé.
            return LoadResponse(
                model_id=operation.model_id,
                deployment_digest=operation.deployment_digest,
                generation_id=operation.generation_id,
                operation_id=operation.operation_id,
                state="failed",
                progress=1.0,
                deadline_seconds=operation.deadline_seconds,
                error_code="unloaded",
                error_status=409,
                message=(
                    f"Le modèle '{operation.model_id}' n'est plus servi par "
                    "cette opération (déchargé ou remplacé)."
                ),
            )
        if operation.response is not None:
            return operation.response.model_copy(
                update={
                    "state": operation.state,
                    "progress": operation.progress,
                    "deadline_seconds": operation.deadline_seconds,
                }
            )
        return LoadResponse(
            model_id=operation.model_id,
            deployment_digest=operation.deployment_digest,
            generation_id=operation.generation_id,
            operation_id=operation.operation_id,
            state=operation.state,
            progress=operation.progress,
            deadline_seconds=operation.deadline_seconds,
        )

    def _resolve_operation_locked(
        self, operation_id: str
    ) -> _LoadOperation | None:
        primary_id = self._operation_aliases.get(operation_id, operation_id)
        return self._operations.get(primary_id)

    def _snapshot_for(
        self, operation: _LoadOperation, requested_id: str | None
    ) -> LoadResponse:
        snapshot = self._snapshot_operation(operation)
        if requested_id and requested_id != operation.operation_id:
            snapshot = snapshot.model_copy(update={"operation_id": requested_id})
        return snapshot

    def _attach_to_active_locked(
        self, active: _LoadOperation, operation_id: str | None
    ) -> LoadResponse:
        """Répond à une ré-émission en s'accrochant au chargement actif."""
        if (
            operation_id
            and operation_id != active.operation_id
            and operation_id not in self._operation_aliases
        ):
            attached = sum(
                1 for p in self._operation_aliases.values() if p == active.operation_id
            )
            if attached >= _MAX_ALIASES_PER_OPERATION:
                # Même conflit typé que pour une autre opération déjà active.
                raise self._identity_conflict(active.model_id)
            self._operation_aliases[operation_id] = active.operation_id
        return self._snapshot_for(active, operation_id)

    def _prune_operations_locked(self) -> None:
        for alias, primary in list(self._operation_aliases.items()):
            if primary not in self._operations:
                self._operation_aliases.pop(alias, None)
        now = time.monotonic()
        terminal = _TERMINAL_OPERATION_STATES
        for operation_id, operation in list(self._operations.items()):
            finished_at = operation.completed_at
            if (
                operation.state in terminal
                and operation_id not in self._active_operations.values()
                and finished_at is not None
                and now - finished_at > _OPERATION_RETENTION_SECONDS
            ):
                self._operations.pop(operation_id, None)
        if len(self._operations) <= _MAX_RETAINED_OPERATIONS:
            return
        candidates = sorted(
            (
                operation
                for operation in self._operations.values()
                if operation.state in terminal
                and operation.operation_id not in self._active_operations.values()
            ),
            key=lambda operation: operation.created_at,
        )
        for operation in candidates:
            if len(self._operations) <= _MAX_RETAINED_OPERATIONS:
                break
            self._operations.pop(operation.operation_id, None)

    @staticmethod
    def _identity_conflict(model_id: str) -> HTTPException:
        return HTTPException(
            status_code=409,
            detail=(
                f"Le modèle '{model_id}' est déjà associé à une autre "
                "génération ou définition de déploiement."
            ),
        )

    async def start_load(
        self,
        model_dict: dict,
        *,
        deployment_digest: str | None = None,
        generation_id: str | None = None,
        operation_id: str | None = None,
        deadline_seconds: float | None = None,
    ) -> LoadResponse:
        """Accepte un chargement et retourne sans attendre llama-server READY."""
        if self._closing:
            raise HTTPException(status_code=503, detail="Agent en cours d'arrêt.")
        # Rejouer la même opération doit être un simple observe, même si la
        # première requête était encore en train d'attester un GGUF volumineux.
        if operation_id is not None:
            async with self._lock:
                existing = self._resolve_operation_locked(operation_id)
                if existing is not None:
                    if (
                        model_dict.get("id") != existing.model_id
                        or (
                            deployment_digest is not None
                            and deployment_digest != existing.deployment_digest
                        )
                        or (
                            generation_id is not None
                            and generation_id != existing.generation_id
                        )
                    ):
                        raise self._identity_conflict(existing.model_id)
                    return self._snapshot_for(existing, operation_id)

        model = self._parse_model(model_dict)
        computed_digest = compute_deployment_digest(model_dict)
        if (
            deployment_digest is not None
            and deployment_digest != computed_digest
        ):
            raise HTTPException(
                status_code=409,
                detail=f"Digest de déploiement incohérent pour '{model.id}'.",
            )
        digest = deployment_digest or computed_digest
        # Chemin rapide : un chargement de ce modèle est en cours. `_run_load`
        # tient `model_lock` pendant tout le démarrage de llama-server (des
        # minutes) : l'attendre ferait dépasser le timeout RPC de l'orchestrateur.
        # L'état d'une opération active ne dépend que de `self._lock`.
        async with self._lock:
            active_id = self._active_operations.get(model.id)
            active = self._operations.get(active_id) if active_id else None
            if active is not None:
                if generation_id is None and active.deployment_digest == digest:
                    generation_id = active.generation_id
                if (
                    active.deployment_digest != digest
                    or active.generation_id != generation_id
                ):
                    raise self._identity_conflict(model.id)
                return self._attach_to_active_locked(active, operation_id)
        # Un llama-server mort reste READY jusqu'au watchdog : le constater ici,
        # sinon l'idempotence répondrait `already_loaded` avec un port mort.
        await self.reap_crashed(model.id)
        model_lock = self._model_locks.setdefault(model.id, asyncio.Lock())
        async with model_lock:
            async with self._lock:
                self._prune_operations_locked()
                identity = self._manager_identity.get(model.id)
                active_id = self._active_operations.get(model.id)
                active = self._operations.get(active_id) if active_id else None
                if generation_id is None:
                    if active is not None and active.deployment_digest == digest:
                        generation_id = active.generation_id
                    elif identity is not None and identity[0] == digest:
                        generation_id = identity[1]
                    else:
                        generation_id = uuid4().hex
                if operation_id is None:
                    operation_id = uuid4().hex
                deadline = (
                    self._effective_load_deadline(model)
                    if deadline_seconds is None
                    else float(deadline_seconds)
                )
                if not 0 < deadline <= _LOAD_DEADLINE_MAX_SECONDS:
                    raise HTTPException(
                        status_code=422,
                        detail="deadline_seconds doit être strictement positive et bornée.",
                    )

                existing_operation = self._operations.get(operation_id)
                if existing_operation is not None:
                    if (
                        existing_operation.model_id != model.id
                        or existing_operation.deployment_digest != digest
                        or existing_operation.generation_id != generation_id
                    ):
                        raise self._identity_conflict(model.id)
                    return self._snapshot_operation(existing_operation)

                if active is not None:
                    if (
                        active.deployment_digest != digest
                        or active.generation_id != generation_id
                    ):
                        raise self._identity_conflict(model.id)
                    return self._attach_to_active_locked(active, operation_id)

                manager = self._managers.get(model.id)
                if (
                    manager is not None
                    and manager.state == ModelState.READY
                    and not self._is_dead(manager)
                ):
                    if identity is not None and identity[0] != digest:
                        raise self._identity_conflict(model.id)
                    port = self._allocated_ports[model.id]
                    response = LoadResponse(
                        model_id=model.id,
                        deployment_digest=digest,
                        generation_id=generation_id,
                        operation_id=operation_id,
                        state="ready",
                        progress=1.0,
                        llama_url=self._reported_llama_url(port),
                        internal_api_key=settings.internal_api_key,
                        port=port,
                        pid=manager._process.pid if manager._process else None,
                        already_loaded=True,
                        deadline_seconds=deadline,
                    )
                    self._operations[operation_id] = _LoadOperation(
                        model_id=model.id,
                        model=model,
                        deployment_digest=digest,
                        generation_id=generation_id,
                        operation_id=operation_id,
                        deadline_seconds=deadline,
                        state="ready",
                        progress=1.0,
                        response=response,
                        completed_at=time.monotonic(),
                        manager=manager,
                    )
                    return response
                if manager is not None and manager.state == ModelState.UNLOADING:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Le modèle '{model.id}' est en cours de déchargement; réessayez.",
                    )

                operation = _LoadOperation(
                    model_id=model.id,
                    model=model,
                    deployment_digest=digest,
                    generation_id=generation_id,
                    operation_id=operation_id,
                    deadline_seconds=deadline,
                )
                self._operations[operation_id] = operation
                self._active_operations[model.id] = operation_id
                operation.task = asyncio.create_task(self._run_load(operation))
                operation.task.add_done_callback(self._consume_operation_task)
                return self._snapshot_operation(operation)

    @staticmethod
    def _consume_operation_task(task: asyncio.Task) -> None:
        if task.cancelled():
            return
        # Lire exception() empêche « Task exception was never retrieved » même
        # lorsqu'aucun client ne repolle l'opération.
        task.exception()

    async def _cancel_model_load(
        self, model_id: str, *, reason: str = "deadline d'opération"
    ) -> None:
        async with self._lock:
            manager = self._managers.get(model_id)
        if manager is None:
            return
        try:
            await manager.unload(reason=reason)
        except Exception as exc:
            log.warning("Nettoyage du chargement '%s' échoué : %s", model_id, exc)
        async with self._lock:
            self._release_manager(model_id, manager)

    async def _abort_load(
        self, operation: _LoadOperation, load_task: asyncio.Task, reason: str
    ) -> None:
        """Arrête le chargement en vol puis llama-server ; à lancer via _run_to_completion."""
        load_task.cancel()
        await asyncio.wait({load_task})
        if not load_task.cancelled():
            load_task.exception()  # consommée : l'échec est déjà remplacé
        await self._cancel_model_load(operation.model_id, reason=reason)

    @staticmethod
    def _raise_if_cancel_requested(operation: _LoadOperation) -> None:
        if operation.cancel_requested:
            raise asyncio.CancelledError()

    def _mark_cancelled_locked(self, operation: _LoadOperation) -> None:
        """État terminal `cancelled` (arrêt de l'agent ou unload qui annule)."""
        if self._active_operations.get(operation.model_id) == operation.operation_id:
            self._active_operations.pop(operation.model_id, None)
        operation.state = "failed"
        operation.completed_at = time.monotonic()
        operation.error_status = operation.cancel_status
        operation.error_detail = operation.cancel_detail
        operation.response = _failure_response(operation, "cancelled")

    async def _cancel_active_load(
        self, model_id: str
    ) -> tuple[_LoadOperation, float] | None:
        """
        Annule le chargement actif du modèle et attend qu'il soit retombé (CLU-009).

        L'annulation passe par le chemin existant de `_run_load` : llama-server
        arrêté, port et VRAM rendus (`_cancel_model_load`). Retourne l'opération
        annulée et la VRAM qu'elle réservait, ou None sans chargement actif.
        """
        async with self._lock:
            operation_id = self._active_operations.get(model_id)
            operation = self._operations.get(operation_id) if operation_id else None
            if operation is None or operation.task is None:
                return None
            manager = self._managers.get(model_id)
            reserved = manager.model.vram_gb if manager is not None else 0.0
            if not operation.cancel_requested:
                operation.cancel_requested = True
                operation.cancel_status = 409
                operation.cancel_detail = _UNLOAD_CANCEL_DETAIL
            if not operation.cleanup_started:
                # Redemandée à chaque appel tant que rien n'est nettoyé : une
                # annulation avalée (Python 3.11) ne doit pas bloquer les
                # unloads suivants. Une fois le nettoyage lancé (échéance ou
                # annulation), on se contente de l'attendre.
                operation.task.cancel()
            task = operation.task
        done, _ = await asyncio.wait({task}, timeout=_LOAD_CANCEL_SETTLE_SECONDS)
        if not done:
            # Nettoyage encore en cours (arrêt lent de llama-server) : rien n'est
            # annoncé déchargé, l'orchestrateur réessaiera.
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Annulation du chargement de '{model_id}' en cours; réessayez."
                ),
            )
        async with self._lock:
            if operation.state not in _TERMINAL_OPERATION_STATES:
                # Tâche annulée avant sa première étape : son gestionnaire
                # d'annulation n'a jamais tourné, l'opération resterait active.
                self._mark_cancelled_locked(operation)
        log.info(
            "Chargement de '%s' annulé par un déchargement (opération %s).",
            model_id, operation.operation_id,
        )
        return operation, reserved

    async def _run_load(self, operation: _LoadOperation) -> None:
        load_task: asyncio.Task | None = None
        deadline_at = operation.created_at + operation.deadline_seconds
        try:
            async with self._lock:
                operation.state = "loading"
                operation.progress = 0.05
            remaining = deadline_at - time.monotonic()
            if remaining <= 0:
                raise HTTPException(
                    status_code=504,
                    detail=(
                        f"Le chargement du modèle '{operation.model_id}' "
                        "a dépassé l'échéance négociée."
                    ),
                )
            try:
                await wait_for(
                    self._validate_model_runtime(operation.model), timeout=remaining
                )
            except asyncio.TimeoutError as exc:
                raise HTTPException(
                    status_code=504,
                    detail=(
                        f"Le chargement du modèle '{operation.model_id}' "
                        "a dépassé l'échéance négociée."
                    ),
                ) from exc
            self._raise_if_cancel_requested(operation)
            async with self._lock:
                operation.progress = 0.25
            model_lock = self._model_locks.setdefault(operation.model_id, asyncio.Lock())
            async with model_lock:
                # Dernier point avant de lancer llama-server.
                self._raise_if_cancel_requested(operation)
                remaining = deadline_at - time.monotonic()
                if remaining <= 0:
                    raise HTTPException(
                        status_code=504,
                        detail=(
                            f"Le chargement du modèle '{operation.model_id}' "
                            "a dépassé l'échéance négociée."
                        ),
                    )
                load_task = asyncio.create_task(self._load_serialized(operation.model))
                try:
                    response = await wait_for(
                        asyncio.shield(load_task),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError as exc:
                    operation.cleanup_started = True
                    await _run_to_completion(
                        self._abort_load(operation, load_task, "deadline d'opération")
                    )
                    raise HTTPException(
                        status_code=504,
                        detail=(
                            f"Le chargement du modèle '{operation.model_id}' "
                            "a dépassé l'échéance négociée."
                        ),
                    ) from exc
                except asyncio.CancelledError:
                    operation.cleanup_started = True
                    await _run_to_completion(
                        self._abort_load(operation, load_task, "chargement annulé")
                    )
                    raise

            response = response.model_copy(
                update={
                    "deployment_digest": operation.deployment_digest,
                    "generation_id": operation.generation_id,
                    "operation_id": operation.operation_id,
                    "state": "ready",
                    "progress": 1.0,
                    "deadline_seconds": operation.deadline_seconds,
                }
            )
            async with self._lock:
                operation.response = response
                operation.state = "ready"
                operation.progress = 1.0
                operation.completed_at = time.monotonic()
                operation.manager = self._managers.get(operation.model_id)
                self._manager_identity[operation.model_id] = (
                    operation.deployment_digest,
                    operation.generation_id,
                    operation.operation_id,
                )
                if self._active_operations.get(operation.model_id) == operation.operation_id:
                    self._active_operations.pop(operation.model_id, None)
        except asyncio.CancelledError:
            async with self._lock:
                self._mark_cancelled_locked(operation)
            raise
        except HTTPException as exc:
            async with self._lock:
                operation.state = (
                    "deadline_exceeded" if exc.status_code == 504 else "failed"
                )
                operation.completed_at = time.monotonic()
                operation.progress = 1.0 if operation.state == "deadline_exceeded" else operation.progress
                operation.error_status = exc.status_code
                operation.error_detail = str(exc.detail)
                # error_status : 422 artefact/définition, 503 capacité du nœud,
                # 504 échéance… : l'orchestrateur distingue ainsi un échec du
                # modèle d'une capacité transitoire.
                operation.response = _failure_response(operation, operation.state)
                if self._active_operations.get(operation.model_id) == operation.operation_id:
                    self._active_operations.pop(operation.model_id, None)
        except Exception as exc:
            log.error("Échec du chargement de '%s' : %s", operation.model_id, exc)
            async with self._lock:
                operation.state = "failed"
                operation.completed_at = time.monotonic()
                operation.error_status = 500
                operation.error_detail = (
                    f"Échec du chargement du modèle '{operation.model_id}' sur le nœud."
                )
                operation.response = _failure_response(operation, "load_failed")
                if self._active_operations.get(operation.model_id) == operation.operation_id:
                    self._active_operations.pop(operation.model_id, None)

    async def operation_status(self, operation_id: str) -> OperationStatusResponse:
        async with self._lock:
            self._prune_operations_locked()
            operation = self._resolve_operation_locked(operation_id)
            if operation is None:
                raise HTTPException(status_code=404, detail="Opération inconnue.")
            return OperationStatusResponse.model_validate(
                self._snapshot_for(operation, operation_id).model_dump()
            )

    async def _load_serialized(self, model) -> LoadResponse:
        """Charge sous verrou par modèle; n'expose jamais une URL encore LOADING."""
        already_loaded = False
        async with self._lock:
            existing = self._managers.get(model.id)
            if (
                existing
                and existing.state == ModelState.READY
                and not self._is_dead(existing)
            ):
                port = self._allocated_ports[model.id]
                return LoadResponse(
                    model_id=model.id,
                    llama_url=self._reported_llama_url(port),
                    internal_api_key=settings.internal_api_key,
                    port=port,
                    pid=existing._process.pid if existing._process else None,
                    already_loaded=True,
                )

            if existing and existing.state == ModelState.LOADING:
                # Cas défensif (p.ex. état restauré par un backend custom) : le
                # verrou empêche les nouveaux chemins normaux d'arriver ici, mais
                # on attend tout de même READY au lieu de router prématurément.
                mgr = existing
                port = self._allocated_ports[model.id]
                already_loaded = True
            else:
                if existing and existing.state == ModelState.UNLOADING:
                    raise HTTPException(
                        status_code=409,
                        detail=f"Le modèle '{model.id}' est en cours de déchargement; réessayez.",
                    )
                if existing:
                    self._release_manager(model.id, existing)

                if not self._port_pool:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            f"Pool de ports épuisé ({settings.max_loaded_models} max). "
                            "Déchargez un modèle avant d'en charger un autre."
                        ),
                    )
                if self._available_vram() < model.vram_gb:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            f"VRAM insuffisante : besoin {model.vram_gb:.1f} GB, "
                            f"disponible {self._available_vram():.1f} GB."
                        ),
                    )

                port = self._port_pool.pop(0)
                self._allocated_ports[model.id] = port
                manager_ref: ServerManager | None = None

                def on_unload(mid: str) -> None:
                    self._on_unloaded(mid, manager_ref)

                mgr = ServerManager(
                    model=model,
                    port=port,
                    on_unload=on_unload,
                    # Le data-plane contourne l'agent : ses compteurs pin/unpin ne
                    # voient pas les requêtes distantes. Garder le watchdog de crash,
                    # mais interdire toute éviction idle aveugle.
                    idle_unload_enabled=False,
                )
                manager_ref = mgr
                self._managers[model.id] = mgr

        try:
            await mgr.ensure_loaded()
        except Exception as exc:
            # Le détail (tail stderr llama-server, chemins de modèles) reste au
            # journal de l'agent : le corps HTTP remonte tel quel dans les
            # exceptions du node_client côté orchestrateur, qui étaient
            # retransmises au client final (SEC — fuite d'infra, audit 2026-08-28).
            log.error("Échec du chargement de '%s' sur le nœud : %s", model.id, exc)
            async with self._lock:
                self._release_manager(model.id, mgr)
            raise HTTPException(
                status_code=500,
                detail=f"Échec du chargement du modèle '{model.id}' sur le nœud.",
            ) from exc

        return LoadResponse(
            model_id=model.id,
            llama_url=self._reported_llama_url(port),
            internal_api_key=settings.internal_api_key,
            port=port,
            pid=mgr._process.pid if mgr._process else None,
            already_loaded=already_loaded,
        )

    async def unload(
        self,
        model_id: str,
        *,
        reject_if_loading: bool = False,
        cancel_loading: bool = False,
    ) -> UnloadResponse:
        cancelled: tuple[_LoadOperation, float] | None = None
        if cancel_loading:
            # CLU-009 : annuler le chargement en cours au lieu de le refuser.
            # Le chemin d'annulation rend port et VRAM avant la suite.
            cancelled = await self._cancel_active_load(model_id)
        elif reject_if_loading:
            # Un unload ne doit ni attendre la fin d'un chargement (verrou tenu
            # pendant tout le démarrage) ni répondre « déchargé » alors qu'il
            # continue : conflit typé, l'orchestrateur réessaiera.
            async with self._lock:
                loading = model_id in self._active_operations
            if loading:
                raise HTTPException(
                    status_code=409,
                    detail=f"Le modèle '{model_id}' est en cours de chargement; réessayez.",
                )
        model_lock = self._model_locks.setdefault(model_id, asyncio.Lock())
        async with model_lock:
            async with self._lock:
                if reject_if_loading and model_id in self._active_operations:
                    # Un load s'est enregistré entre le contrôle et le verrou
                    # (avec cancel_loading : plus récent que celui annulé).
                    raise HTTPException(
                        status_code=409,
                        detail=f"Le modèle '{model_id}' est en cours de chargement; réessayez.",
                    )
                mgr = self._managers.get(model_id)
            cancel_message = (
                f"Chargement en cours annulé (opération {cancelled[0].operation_id})."
                if cancelled is not None
                else ""
            )
            if mgr is None:
                if cancelled is not None:
                    # Le chargement annulé a déjà rendu sa réservation : rien
                    # de ce modèle ne tourne plus sur le nœud.
                    return UnloadResponse(
                        model_id=model_id,
                        unloaded=True,
                        freed_vram_gb=cancelled[1],
                        message=cancel_message,
                        load_cancelled=True,
                    )
                return UnloadResponse(model_id=model_id, unloaded=False, message="Modèle non chargé.")
            # Course : le chargement annulé avait déjà atteint READY ; il est
            # arrêté ici comme un modèle chargé.
            vram = mgr.model.vram_gb
            await mgr.unload(reason="orchestrateur request")
            async with self._lock:
                # Le vrai ServerManager appelle déjà le callback; ce fallback
                # couvre un backend custom/idempotent sans callback.
                self._release_manager(model_id, mgr)
                still_stopping = self._managers.get(model_id) is mgr
            if still_stopping:
                # `ServerManager.unload` rend la main sans attendre quand un
                # autre arrêt est en cours : rien n'est confirmé arrêté.
                raise HTTPException(
                    status_code=409,
                    detail=f"Le modèle '{model_id}' est en cours de déchargement; réessayez.",
                )
            return UnloadResponse(
                model_id=model_id,
                unloaded=True,
                freed_vram_gb=vram,
                message=cancel_message,
                load_cancelled=cancelled is not None,
            )

    async def shutdown(self) -> None:
        """Arrête les opérations acceptées avant de libérer les processus."""
        self._closing = True
        if self._gpu_measurement_task is not None:
            self._gpu_measurement_task.cancel()
            await asyncio.gather(
                self._gpu_measurement_task, return_exceptions=True
            )
        async with self._lock:
            tasks = [
                operation.task
                for operation in self._operations.values()
                if operation.task is not None
                and not operation.task.done()
            ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Avant `unload_all` : les sondes ne lisent plus un llama-server en cours d'arrêt.
        async with self._telemetry_lock:
            if self._telemetry is not None:
                probes, self._telemetry = self._telemetry, None
                await probes.stop()
        try:
            await self.unload_all()
        finally:
            if self._metrics_client is not None:
                client, self._metrics_client = self._metrics_client, None
                await client.aclose()

    async def unload_all(self) -> None:
        """
        Décharge tous les modèles EN PARALLÈLE : chaque arrêt peut attendre
        SIGTERM + reap (jusqu'à ~25 s) ; en série, le temps total croissait avec
        le nombre de modèles et dépassait le budget unique de l'orchestrateur.
        Les modèles sont indépendants (verrou par modèle).
        """
        results = await asyncio.gather(
            *(self.unload(mid) for mid in list(self._managers)),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    @staticmethod
    def _may_still_run(mgr) -> bool:
        """Arrêt en cours, ou processus llama-server pas encore récolté."""
        if getattr(mgr, "state", None) == ModelState.UNLOADING:
            return True
        process = getattr(mgr, "_process", None)
        return process is not None and getattr(process, "returncode", 0) is None

    def _on_unloaded(self, model_id: str, expected: ServerManager | None) -> None:
        self._release_manager(model_id, expected)

    def _release_manager(self, model_id: str, expected: ServerManager | None) -> None:
        """Libère uniquement le manager attendu; callback ancien = no-op sûr."""
        current = self._managers.get(model_id)
        if expected is None or current is not expected:
            return
        if self._may_still_run(expected):
            # Port et VRAM ne sont rendus qu'une fois l'arrêt confirmé : sinon
            # un nouveau llama-server pourrait recevoir ce port ou cette VRAM
            # alors que l'ancien tourne encore.
            log.warning(
                "Arrêt de '%s' non confirmé : port et VRAM conservés.", model_id
            )
            return
        port = self._allocated_ports.pop(model_id, None)
        if port is not None and port not in self._port_pool:
            # FIFO : le port libéré passe EN DERNIER. Un llama-server crashé
            # ne doit pas voir son port réattribué au modèle suivant avant que
            # l'orchestrateur n'ait oublié sa route périmée.
            self._port_pool.append(port)
        self._managers.pop(model_id, None)
        self._manager_identity.pop(model_id, None)

    def health(self) -> NodeHealth:
        used = self._used_vram()
        return NodeHealth(
            status="ok",
            # Version produit réelle (plus de "1.0.0" codé en dur) et version
            # du protocole parlé : la gateway pourra refuser un agent décalé.
            agent_version=PRODUCT_VERSION,
            protocol_version=NODE_PROTOCOL_VERSION,
            total_vram_gb=settings.total_vram_gb,
            used_vram_gb=round(used, 2),
            available_vram_gb=round(max(0.0, self._available_vram()), 2),
            loaded_model_ids=[
                mid for mid, mgr in self._managers.items() if not self._is_dead(mgr)
            ],
            free_ports=len(self._port_pool),
            # Additif : les versions du protocole qui ne connaissent pas
            # encore `gpu_measurement` ignorent ce champ, tandis que les
            # versions mises à jour reçoivent l'inventaire UUID complet.
            gpu_measurement=self._gpu_measurement.to_dict(),
        )

    async def agent_metrics(self) -> dict:
        """
        Agrège les métriques Prometheus des llama-server READY de CE nœud en un
        JSON compact {model_id: {clé: valeur|None}}. Ne renvoie AUCUN contenu de
        prompt. Robuste : un llama-server injoignable est simplement omis, jamais
        d'exception propagée.
        """
        async with self._lock:
            ready = [
                (mid, mgr)
                for mid, mgr in self._managers.items()
                if mgr.state == ModelState.READY
            ]
        result: dict = {}
        if not ready or self._closing:
            # Après shutdown(), ne jamais recréer un client que plus personne
            # ne fermerait.
            return result
        if self._metrics_client is None:
            self._metrics_client = _build_llama_metrics_client()
        client = self._metrics_client
        samples = await asyncio.gather(
            *(self._scrape_llama_metrics(client, model_id, mgr) for model_id, mgr in ready)
        )
        for model_id, sample in zip((model_id for model_id, _ in ready), samples):
            if sample is not None:
                result[model_id] = sample
        return result

    async def telemetry(self) -> dict:
        """
        Relevé GPU, hôte et modèles du nœud, cadencé par l'orchestrateur : les
        débits se calculent entre deux appels. Des appels rapprochés partagent
        le même relevé, faute de quoi l'intervalle deviendrait trop court.
        """
        async with self._telemetry_lock:
            if self._closing:
                raise HTTPException(status_code=503, detail="Agent en cours d'arrêt.")
            now = time.monotonic()
            if (
                self._telemetry_sample is not None
                and now - self._telemetry_sample[0] < _TELEMETRY_MIN_INTERVAL_SECONDS
            ):
                return self._telemetry_sample[1]
            if self._telemetry is None:
                self._telemetry = NodeTelemetry(
                    settings.node_id,
                    managers=lambda: self._managers,
                    disk_roles=lambda: [
                        *(("models", Path(p)) for p in settings.allowed_model_dirs_list()),
                        ("logs", settings.log_dir),
                    ],
                    cuda_visible_devices=settings.cuda_visible_devices,
                )
            sample = await self._telemetry.sample(
                _TELEMETRY_GRACE_SECONDS, _TELEMETRY_MAX_AGE_SECONDS
            )
            self._telemetry_sample = time.monotonic(), sample
            return sample

    async def _scrape_llama_metrics(
        self, client: httpx.AsyncClient, model_id: str, mgr
    ) -> dict | None:
        """Lit /metrics d'un llama-server ; None s'il est injoignable."""
        try:
            resp = await client.get(
                mgr.llama_url("/metrics"),
                headers=mgr.auth_headers(),
            )
            if resp.status_code != 200:
                return None
            return llama_metrics.shape(llama_metrics.parse_prometheus(resp.text))
        except (httpx.ConnectError, httpx.TimeoutException, httpx.RequestError):
            return None
        except Exception:
            log.exception("Métriques llama indisponibles pour '%s'", model_id)
            return None

    def node_status(self) -> NodeStatus:
        models = []
        for mid, mgr in self._managers.items():
            if self._is_dead(mgr):
                continue
            identity = self._manager_identity.get(mid)
            active_operation_id = self._active_operations.get(mid)
            operation = (
                self._operations.get(
                    identity[2] if identity is not None else active_operation_id
                )
                if identity is not None or active_operation_id is not None
                else None
            )
            models.append(
                ModelStateOnNode(
                    id=mid,
                    state=mgr.state.value,
                    port=mgr.port,
                    pid=mgr._process.pid if mgr._process else None,
                    uptime_seconds=mgr.uptime_seconds,
                    idle_seconds=round(mgr.idle_seconds, 1) if mgr._last_request_time else None,
                    active_requests=mgr.active_requests,
                    vram_gb=mgr.model.vram_gb,
                    deployment_digest=(
                        identity[0]
                        if identity
                        else operation.deployment_digest if operation else ""
                    ),
                    generation_id=(
                        identity[1]
                        if identity
                        else operation.generation_id if operation else ""
                    ),
                    operation_id=(
                        identity[2]
                        if identity
                        else operation.operation_id if operation else None
                    ),
                    progress=operation.progress if operation else (1.0 if mgr.state == ModelState.READY else 0.0),
                    deadline_seconds=operation.deadline_seconds if operation else None,
                )
            )
        represented = {model.id for model in models}
        for operation in self._operations.values():
            if (
                operation.model_id in represented
                or operation.state not in {"accepted", "loading"}
            ):
                continue
            models.append(
                ModelStateOnNode(
                    id=operation.model_id,
                    state="loading",
                    vram_gb=getattr(operation.model, "vram_gb", 0.0),
                    deployment_digest=operation.deployment_digest,
                    generation_id=operation.generation_id,
                    operation_id=operation.operation_id,
                    progress=operation.progress,
                    deadline_seconds=operation.deadline_seconds,
                )
            )
        return NodeStatus(node_id=settings.node_id, health=self.health(), models=models)


# ── Singleton ─────────────────────────────────────────────────────────────────

_state: _AgentState | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _state
    log.info(
        "=== Node Agent démarrage — node_id=%s, port=%d ===",
        settings.node_id, settings.agent_port,
    )
    # L'agent et ses llama-server écoutent le réseau : contrairement au mode
    # local, démarrer avec une clé d'exemple créerait une exposition immédiate.
    settings.validate_runtime_security()
    retired = retired_settings_in(os.environ)
    if retired:
        log.warning(
            "Réglage(s) ignoré(s) : %s (CLU-008, pas d'idle unload sur l'agent) ; "
            "retirez-les de l'EnvironmentFile.",
            ", ".join(retired),
        )
    log.info(
        "Budget VRAM : %.1f GB total → %.1f GB net",
        settings.total_vram_gb, settings.effective_vram_budget_gb(),
    )

    # Garde-fou supply-chain : version du binaire llama-server. Inerte tant que
    # LLAMA_SERVER_MIN_BUILD=0 (défaut, aucun binaire réel en test). Dès qu'un
    # plancher est exigé, la politique est FAIL-CLOSED (SEC-009) : build lu sous
    # le plancher OU version illisible → refus (cf. GHSA-8947-pfff-2f3c).
    ok = await enforce_llama_min_build(
        settings.llama_server_bin, settings.llama_server_min_build
    )
    if not ok:
        raise RuntimeError(
            "llama-server ne satisfait pas LLAMA_SERVER_MIN_BUILD — "
            "démarrage de l'agent refusé (binaire potentiellement vulnérable)."
        )

    _state = _AgentState()
    # Initialiser le snapshot avant d'accepter un placement. L'absence de
    # nvidia-smi est immédiate et non fatale ; un pilote bloqué reste borné par
    # GPU_PROBE_TIMEOUT_SECONDS.
    await _state.refresh_gpu_measurement(force=True)
    _state.start_gpu_measurement_monitor()
    yield
    log.info("Arrêt de l'agent — déchargement de tous les modèles…")
    if _state:
        await _state.shutdown()
    log.info("=== Node Agent arrêt propre ===")


# ── Application ───────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

app = FastAPI(
    title="LLM Gateway — Node Agent",
    description="Agent de contrôle d'un nœud GPU. Accès réservé à l'orchestrateur.",
    version=PRODUCT_VERSION,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(AuthAndBodyLimitMiddleware)


def _get_state() -> _AgentState:
    if _state is None:
        raise HTTPException(status_code=503, detail="Agent non initialisé.")
    return _state


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/agent/health", response_model=NodeHealth)
async def health(
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> NodeHealth:
    await state.reap_crashed()
    return state.health()


@app.get("/agent/status", response_model=NodeStatus)
async def status(
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> NodeStatus:
    await state.reap_crashed()
    return state.node_status()


@app.get("/agent/gpus")
async def gpu_inventory(
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> dict:
    """Expose l'inventaire GPU UUID et le périmètre de la dernière mesure.

    Cette route reste séparée du heartbeat compact : elle permet à un
    orchestrateur de récupérer les détails par GPU sans rendre le protocole
    historique obligatoire pour les agents CPU-only ou les mises à jour
    progressives.
    """
    measurement = await state.refresh_gpu_measurement()
    return measurement.to_dict()


@app.get("/agent/metrics")
async def agent_metrics(
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> dict:
    """
    Métriques llama-server agrégées du nœud (Prometheus → JSON compact par
    model_id). Protégé par AGENT_SECRET, consommé par l'orchestrateur pour
    peupler /admin/metrics/llama et /admin/metrics/prometheus en mode cluster.
    Ne renvoie jamais de contenu de prompt.
    """
    return await state.agent_metrics()


@app.get("/agent/telemetry")
async def agent_telemetry(
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> dict:
    """
    Relevé GPU, hôte et modèles du nœud (forme : `telemetry_schemas`,
    `NodeTelemetryPayload`). Additif au protocole : une gateway antérieure
    l'ignore. Des nombres et des codes ; ni chemin, ni contenu de prompt.
    """
    return await state.telemetry()


@app.post("/agent/models/load", response_model=LoadResponse)
async def load_model(
    body: LoadRequest,
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> LoadResponse:
    response = await state.start_load(
        body.model,
        deployment_digest=body.deployment_digest,
        generation_id=body.generation_id,
        operation_id=body.operation_id,
        deadline_seconds=body.deadline_seconds,
    )
    if response.state in {"accepted", "loading"}:
        return JSONResponse(
            status_code=202,
            content=response.model_dump(mode="json"),
        )
    return response


@app.get("/agent/operations/{operation_id}", response_model=OperationStatusResponse)
async def operation_status(
    operation_id: str,
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> OperationStatusResponse:
    return await state.operation_status(operation_id)


@app.post("/agent/models/{model_id}/unload", response_model=UnloadResponse)
async def unload_model(
    model_id: str,
    cancel_loading: bool = False,
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> UnloadResponse:
    """
    Sans `cancel_loading`, un chargement en cours du modèle répond 409 (contrat
    historique, conservé pour les appelants qui ignorent le drapeau). Avec
    `?cancel_loading=true` (protocole 2, CLU-009), ce chargement est annulé
    puis l'unload terminé ; `load_cancelled` le signale dans la réponse.
    """
    return await state.unload(
        model_id, reject_if_loading=True, cancel_loading=cancel_loading
    )


@app.post("/agent/unload-all")
async def unload_all(
    _: None = Depends(require_agent_secret),
    state: _AgentState = Depends(_get_state),
) -> dict:
    await state.unload_all()
    return {"unloaded": True}
