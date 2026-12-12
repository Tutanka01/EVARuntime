"""
Gestionnaire du pool de modèles — façade locale/cluster.

Ce module expose UN SEUL singleton `model_manager` qui est soit :
  - Un `LocalModelManager`  (CLUSTER_MODE=local, défaut) : comportement historique
    exact — la gateway lance des sous-processus llama-server en local.
  - Un `ClusterManager`     (CLUSTER_MODE=cluster) : délègue aux agents distants.

Tous les imports existants (`from model_manager import model_manager`) fonctionnent
sans modification — la sélection est transparente.

Interface commune exposée par les deux implémentations :
    await model_manager.ensure_model_loaded(model_id) → ServerManager | ClusterModelHandle
    await model_manager.unload_model(model_id)   # refuse si requêtes actives
    await model_manager.shutdown()
    await model_manager.start_health_monitor()   # no-op en mode local
          model_manager.status()
          model_manager.registry                 → ModelRegistry
"""
from __future__ import annotations

import asyncio
import logging
import socket
import time
from collections import deque
from collections.abc import Callable, Sequence

import model_events
from aio_compat import wait_for
from capacity_errors import (  # noqa: F401 — réexport (imports historiques)
    CapacityQueueError,
    CapacityQueueFull,
    CapacityQueueTimeout,
)
from config import settings
from gpu_inventory import GpuVramMeasurement, probe_gpu_memory
from model_registry import ModelDefinition, ModelRegistry
from server_manager import (
    LOAD_CAPACITY_MARKERS,
    ModelState,
    ServerManager,
    admin_load_error_message,
    describe_exit,
)
from telemetry import CAPACITY_QUEUE_SECONDS

log = logging.getLogger(__name__)


# ── Sondes best-effort (non-fatales, sans GPU requis) ─────────────────────────

async def probe_gpu_used_mb() -> float | None:
    """
    Compatibilité : renvoie la VRAM utilisée des devices visibles (Mo).

    Le chemin de mesure réel conserve les UUID dans ``probe_gpu_memory`` et ne
    somme que les devices gouvernés par ``CUDA_VISIBLE_DEVICES``. Ce wrapper
    garde l'ancienne API scalaire pour les intégrations/tests internes ; aucune
    nouvelle décision de capacité ne doit l'utiliser pour perdre l'identité des
    devices.
    """
    timeout = settings.vram_reconcile_probe_timeout_seconds
    try:
        measurement = await probe_gpu_memory(
            timeout,
            cuda_visible_devices=settings.cuda_visible_devices,
        )
    except Exception:
        # L'API historique promettait un best-effort silencieux. Le nouveau
        # chemin expose l'état détaillé au réconciliateur, mais ce wrapper doit
        # continuer à renvoyer ``None`` si un intégrateur remplace la sonde.
        return None
    if not isinstance(measurement, GpuVramMeasurement):
        return None
    return measurement.visible_used_mb


# Les tests et quelques intégrations historiques remplacent le wrapper scalaire
# ci-dessus. Le réconciliateur détecte ce cas pour ne pas casser leur contrat,
# tout en empruntant systématiquement la sonde UUID dans le chemin par défaut.
_DEFAULT_PROBE_GPU_USED_MB = probe_gpu_used_mb


async def _probe_gpu_measurement() -> GpuVramMeasurement:
    """Obtient un résultat UUID, avec un repli de compatibilité injectable."""
    if probe_gpu_used_mb is not _DEFAULT_PROBE_GPU_USED_MB:
        try:
            used_mb = await probe_gpu_used_mb()
        except Exception as exc:
            return GpuVramMeasurement.unavailable(
                "legacy_probe_error", settings.cuda_visible_devices,
                detail=type(exc).__name__,
            )
        if used_mb is None:
            return GpuVramMeasurement.unavailable(
                "legacy_probe_unavailable", settings.cuda_visible_devices
            )
        return GpuVramMeasurement.measured_aggregate(
            used_mb, settings.cuda_visible_devices
        )
    try:
        measurement = await probe_gpu_memory(
            settings.vram_reconcile_probe_timeout_seconds,
            cuda_visible_devices=settings.cuda_visible_devices,
        )
    except Exception as exc:
        return GpuVramMeasurement.unavailable(
            "gpu_probe_error", settings.cuda_visible_devices,
            detail=type(exc).__name__,
        )
    if not isinstance(measurement, GpuVramMeasurement):
        return GpuVramMeasurement.unavailable(
            "gpu_probe_invalid", settings.cuda_visible_devices
        )
    return measurement


# Intervalle de re-sonde nvidia-smi tant que la VRAM MESURÉE est le seul
# obstacle à une admission (voir `_ensure_capacity`). Le pilote peut mettre un
# instant à rendre la mémoire d'un processus tué : on re-mesure au lieu
# d'attendre le timeout de la queue.
GPU_REPROBE_INTERVAL_SECONDS = 1.0


def _port_is_occupied(port: int, host: str = "127.0.0.1", connect_timeout: float = 0.2) -> bool:
    """
    Détection best-effort d'un port TCP déjà occupé (stdlib, pas de psutil).
    True si une connexion s'établit (quelqu'un écoute). Attrape TOUT → False
    en cas d'erreur (jamais fatal, jamais bloquant longtemps).
    """
    try:
        with socket.create_connection((host, port), timeout=connect_timeout):
            return True
    except Exception:
        return False


def _record_manager_event(model_id: str, kind: str, data: dict) -> None:
    """
    Événements que seul le ServerManager voit (crash, inactivité).

    Constatés par le watchdog, hors de toute requête : l'origine est
    « watchdog » et aucun identifiant de requête n'est rattaché (la tâche du
    watchdog hérite du contexte de la requête qui avait chargé le modèle).
    """
    if kind == model_events.CRASHED:
        model_events.record(
            model_id, kind, source="watchdog", with_request_id=False,
            detail=data.get("diagnostic"),
            data=model_events.exit_data(data.get("returncode")),
        )
    elif kind == model_events.IDLE_UNLOADED:
        model_events.record(
            model_id, kind, source="watchdog", with_request_id=False,
            data={"idle_seconds": data.get("idle_seconds")},
        )


# ── Erreurs d'admission VRAM ──────────────────────────────────────────────────
# `CapacityQueueError`, `CapacityQueueFull` et `CapacityQueueTimeout` vivent dans
# `capacity_errors` (partagées avec le ClusterManager, qui ne peut pas importer
# ce module) et sont réexportées par l'import en tête de fichier.


# ── Erreurs de cycle de vie (opérations admin) ────────────────────────────────

class ModelBusyError(RuntimeError):
    """
    Une opération admin de déchargement a été refusée : le modèle traite encore
    des requêtes actives après le drain. Mappée en HTTP 409 par admin.py.

    Équivalent local du refus explicite de `ClusterManager.unload_model()`.
    """


class ModelDrainingError(RuntimeError):
    """
    Admission refusée : le modèle est en cours de déchargement administratif
    (quarantaine). Temporaire — la requête peut être réessayée. Mappée en 503
    comme les autres RuntimeError d'admission.
    """


# ── LocalModelManager (mode local — comportement historique) ──────────────────

class ModelReservedError(ModelDrainingError):
    """
    Modèle réservé par le labo de performance (`perf_lab.py`).

    L'admission est refusée aux clients le temps de la mesure ; le proxy
    répond 503 avec Retry-After, comme pour une capacité momentanément pleine.
    """


class LocalModelManager:
    """
    Gestionnaire du pool de ServerManager actifs.

    Responsabilités :
      - Maintenir un pool de ServerManager (un par modèle chargé)
      - Enforcer le budget VRAM avant chaque chargement
      - Évincer le modèle le moins récemment utilisé (LRU) si le budget est dépassé
      - Gérer un pool de ports pour les sous-processus llama-server

    Concurrence :
        asyncio.Condition sur les transitions de pool et la queue d'admission VRAM.
        L'attente de capacité relâche le verrou ; le chargement llama-server se
        fait hors condition après réservation du port.
    """

    # Le forçage d'un déchargement malgré des requêtes actives n'existe qu'en
    # mode local (la gateway possède ses propres sous-processus). admin.py teste
    # cet attribut plutôt que le mode de déploiement.
    supports_unload_force = True

    def __init__(self, registry: ModelRegistry) -> None:
        self._registry = registry

        self._managers: dict[str, ServerManager] = {}
        self._allocated_ports: dict[str, int] = {}
        self._port_pool: list[int] = list(range(
            settings.base_llama_port,
            settings.base_llama_port + settings.max_loaded_models,
        ))

        self._capacity_cond = asyncio.Condition()
        self._capacity_waiters: deque[object] = deque()
        self._model_locks: dict[str, asyncio.Lock] = {}
        # Réveil planifié par `_notify_capacity_changed` (référence forte).
        self._notify_task: asyncio.Task | None = None
        self._notify_pending = False

        # Modèles en quarantaine : un déchargement admin est en cours de drain.
        # Aucune NOUVELLE requête n'est admise sur ces modèles, sinon le drain
        # pourrait ne jamais converger. Toujours vidé dans un bloc finally.
        self._draining: set[str] = set()
        # Gate fail-closed du bootstrap. Il survit à un unload en échec ; seul
        # le protocole bootstrap explicite peut rouvrir l'admission.
        self._bootstrap_blocked: set[str] = set()
        # Labo de performance : un modèle réservé n'admet que le détenteur du
        # jeton (`reserve`). La définition d'essai, variante NON persistée de
        # celle du registre, ne sert qu'à lui ; elle est comptée dans le budget
        # VRAM à la place de celle du registre. Toujours vidé par `release`.
        self._reservations: dict[str, object] = {}
        self._trial_definitions: dict[str, ModelDefinition] = {}
        # Rappel posé par une mesure PLANIFIÉE (`reserve(on_contention=…)`) :
        # appelé quand un client se heurte à la réservation, pour qu'elle cède.
        # Une mesure manuelle n'en pose pas : elle garde le modèle jusqu'au bout.
        self._contention_callbacks: dict[str, Callable[[], None]] = {}
        # Dernière demande de modèle (horloge monotone), lue par l'ordonnanceur
        # du labo pour juger la gateway inactive. Initialisée au démarrage : un
        # redémarrage n'est jamais pris pour une longue période calme.
        self.last_request_at: float = time.monotonic()

        # Réconciliation VRAM (nvidia-smi) — additif dans status(). Le résultat
        # conserve l'identité UUID de chaque device et l'état explicite d'une
        # mesure indisponible ; aucun agrégat stale ne doit survivre à un échec
        # de sonde ultérieur.
        self._vram_reconcile_task: asyncio.Task | None = None
        self._last_gpu_used_mb: float | None = None
        self._last_vram_drift_mb: float | None = None
        self._last_gpu_measurement = GpuVramMeasurement.not_measured(
            settings.cuda_visible_devices
        )

    # ── Point d'entrée principal ──────────────────────────────────────────────

    async def ensure_model_loaded(self, model_id: str) -> ServerManager:
        """Sérialise admission/chargement avec le rollback du même modèle."""
        self.last_request_at = time.monotonic()
        try:
            # Rejet immédiat pendant un drain, sans attendre le lock détenu par
            # l'unload. Le même contrôle est refait sous lock ci-dessous.
            self._admitted_model(model_id)
            model_lock = self._model_locks.setdefault(model_id, asyncio.Lock())
            async with model_lock:
                return await self._ensure_model_loaded_locked(model_id)
        except ModelReservedError:
            # Ce client reçoit son 503 ; une mesure planifiée cède le modèle
            # pour que le suivant soit servi.
            callback = self._contention_callbacks.get(model_id)
            if callback is not None:
                try:
                    callback()
                except Exception:  # noqa: BLE001 — le client garde son 503
                    log.exception("Réservation de '%s' : rappel de contention en échec", model_id)
            raise

    async def preload_models(self, model_ids: Sequence[str]) -> list[str]:
        """
        Charge en séquence les modèles de `PRELOAD_MODELS`, sans jamais évincer.

        Lancé en tâche de fond au démarrage : la première requête après un
        redémarrage ou une mise à jour trouve son modèle déjà chargé. Un modèle
        inconnu, désactivé, sans place dans le budget VRAM ou en échec de
        chargement est journalisé puis sauté : le préchargement n'empêche
        jamais la gateway de servir. Retourne les identifiants chargés.
        """
        loaded: list[str] = []
        for model_id in dict.fromkeys(model_ids):
            model = self._registry.get(model_id)
            if model is None or not model.enabled:
                log.warning(
                    "Préchargement de '%s' ignoré : modèle inconnu ou désactivé.",
                    model_id,
                )
                continue
            if self.is_model_loaded(model_id):
                loaded.append(model_id)
                continue
            # Un préchargement n'évince personne : un modèle déjà chargé (par
            # le préchargement ou par une requête) garde sa place. Contrôle
            # refait sous verrou par `_ensure_capacity(evict=False)`.
            if not self._has_capacity_for(model):
                log.warning(
                    "Préchargement de '%s' ignoré : %.1f GB de VRAM requis, "
                    "budget ou ports insuffisants sans éviction.",
                    model_id, model.vram_gb,
                )
                continue
            try:
                # Même sérialisation par modèle qu'une requête, sans éviction et
                # sans compter comme activité client (`last_request_at`).
                async with self._model_locks.setdefault(model_id, asyncio.Lock()):
                    await self._ensure_model_loaded_locked(model_id, evict=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — jamais fatal au démarrage
                log.warning("Préchargement de '%s' en échec : %s", model_id, exc)
                continue
            log.info("Modèle '%s' préchargé.", model_id)
            loaded.append(model_id)
        return loaded

    def has_active_requests(self) -> bool:
        """Au moins un modèle chargé traite une requête (pinné)."""
        return any(manager.is_pinned for manager in self._managers.values())

    def block_bootstrap_admission(self, model_id: str) -> None:
        """Ferme l'admission synchroniquement, avant tout await de rollback."""
        self._bootstrap_blocked.add(model_id)
        self._notify_capacity_changed()

    def unblock_bootstrap_admission(self, model_id: str) -> None:
        self._bootstrap_blocked.discard(model_id)
        self._notify_capacity_changed()

    def is_model_loaded(self, model_id: str) -> bool:
        manager = self._managers.get(model_id)
        return (
            manager is not None
            and not manager.process_exited
            and manager.state in {
                ModelState.LOADING, ModelState.READY, ModelState.UNLOADING,
            }
        )

    def _admitted_model(self, model_id: str, owner: object | None = None) -> ModelDefinition:
        if model_id in self._bootstrap_blocked or model_id in self._draining:
            raise ModelDrainingError(
                f"Le modèle '{model_id}' est fermé par une transition administrative."
            )
        reservation = self._reservations.get(model_id)
        if reservation is not None and owner is not reservation:
            raise ModelReservedError(
                f"Le modèle '{model_id}' est réservé par une mesure de performance "
                "en cours : réessayez dans quelques minutes."
            )
        model = self._registry.get(model_id)
        if model is None:
            raise LookupError(f"Modèle inconnu : '{model_id}'. Consultez GET /admin/models.")
        if not model.enabled:
            raise PermissionError(
                f"Le modèle '{model_id}' est désactivé dans le registre. "
                f"Activez-le via PATCH /admin/models/{model_id}."
            )
        if reservation is not None:
            return self._trial_definitions.get(model_id, model)
        return model

    async def _ensure_model_loaded_locked(
        self, model_id: str, owner: object | None = None, *, evict: bool = True,
    ) -> ServerManager:
        """
        Garantit qu'un modèle est chargé et retourne son ServerManager.

        1. Valide que le modèle est dans le registre et activé.
        2. Fast path si déjà READY.
        3. Sous lock : vérifie le budget VRAM, évinçe LRU si nécessaire,
           alloue un port et crée le ServerManager.
        4. Attend le chargement hors du lock.
        """
        model = self._admitted_model(model_id, owner)

        force_extra_eviction = False
        last_error: Exception | None = None
        for attempt in range(2):
            model = self._admitted_model(model_id, owner)
            # Seul l'appelant qui crée le manager journalise le chargement :
            # les requêtes qui attendent le même chargement ne le dupliquent pas.
            created = False

            manager = self._managers.get(model_id)
            if manager and manager.state == ModelState.READY:
                # llama-server mort depuis le dernier passage du watchdog :
                # constater le crash (port rendu) et recharger un manager neuf
                # au lieu de renvoyer vers un port mort.
                if await manager.reap_if_crashed():
                    log.warning(
                        "llama-server '%s' arrêté de façon inattendue (%s) — "
                        "rechargement.",
                        model_id, describe_exit(manager.last_crash_returncode),
                    )
                else:
                    await manager.ensure_loaded()
                    self._admitted_model(model_id, owner)
                    return manager

            async with self._capacity_cond:
                # Un déchargement hors model_lock (inactivité, crash) peut être
                # en cours : attendre qu'il ait rendu port et entrée de pool,
                # sinon un second manager coexisterait avec le premier (P0-1).
                manager = await self._wait_for_unload_locked(model_id, owner)
                if manager and manager.state in (ModelState.READY, ModelState.LOADING, ModelState.UNLOADED):
                    pass
                else:
                    await self._ensure_capacity(
                        model, force_extra_eviction=force_extra_eviction, owner=owner,
                        evict=evict,
                    )
                    model = self._admitted_model(model_id, owner)

                    port = self._port_pool.pop(0)
                    self._allocated_ports[model_id] = port

                    manager = self._new_server_manager(model, port)
                    self._managers[model_id] = manager
                    created = True
                    log.info(
                        "Nouveau ServerManager créé pour '%s' sur port %d "
                        "(%.1f GB VRAM estimée, budget restant après : %.1f GB)",
                        model_id, port, model.vram_gb,
                        self._available_vram_gb() - model.vram_gb,
                    )

            try:
                await manager.ensure_loaded()
                self._admitted_model(model_id, owner)
                if created:
                    model_events.record(
                        model_id, model_events.LOAD_OK,
                        data={"load_seconds": getattr(manager, "last_load_seconds", None)},
                    )
                return manager
            except Exception as exc:
                last_error = exc
                if created:
                    # Le diagnostic (stderr assaini) disparaît avec le manager :
                    # le journal le garde pour la console.
                    model_events.record(
                        model_id, model_events.LOAD_FAILED,
                        detail=admin_load_error_message(exc),
                    )
                await self._forget_failed_manager(model_id, manager)
                # Sans droit d'éviction (préchargement), un refus CUDA reste
                # un échec : la retry libérerait la place en évinçant.
                if evict and attempt == 0 and self._is_load_capacity_error(exc):
                    force_extra_eviction = True
                    log.warning(
                        "Chargement de '%s' refusé par CUDA malgré le budget estimé. "
                        "Nettoyage puis nouvelle tentative après libération VRAM réelle.",
                        model_id,
                    )
                    continue
                raise

        if last_error:
            raise last_error
        raise RuntimeError(f"Impossible de charger '{model_id}'.")

    def _new_server_manager(self, model: ModelDefinition, port: int) -> ServerManager:
        """
        Crée un ServerManager dont le callback de déchargement est lié à CETTE
        instance : un callback tardif d'une instance remplacée est un no-op
        (même motif que `node_agent._release_manager`).
        """
        manager_ref: ServerManager | None = None

        def on_unload(model_id: str) -> None:
            self._on_model_unloaded(model_id, manager_ref)

        manager = ServerManager(
            model=model,
            port=port,
            on_unload=on_unload,
            on_capacity_change=self._notify_capacity_changed,
        )
        manager.on_event = lambda kind, data: _record_manager_event(model.id, kind, data)
        manager_ref = manager
        return manager

    async def _wait_for_unload_locked(
        self, model_id: str, owner: object | None = None,
    ) -> ServerManager | None:
        """
        Attend, sous `_capacity_cond`, la fin d'un déchargement en cours du
        modèle et retourne le manager courant (None une fois libéré).

        `ServerManager.unload()` passe en UNLOADING puis tue le processus
        (SIGTERM, jusqu'à 10 s, puis SIGKILL) sans tenir ni model_lock ni
        `_capacity_cond` quand il vient du moniteur d'inactivité. Créer un
        nouveau manager pendant cette fenêtre écrasait `_managers` et
        `_allocated_ports` ; le callback de l'ancien libérait ensuite le port
        ET l'entrée du nouveau (port réalloué en service, VRAM non comptée)
        et l'ancien port fuyait pour toujours.

        Le réveil vient de `_on_model_unloaded` → `_notify_capacity_changed`.
        L'attente est bornée par la queue d'admission : on attend une capacité
        en cours de libération, avec le même contrat 503 + Retry-After.
        """
        deadline = time.monotonic() + settings.capacity_queue_timeout_seconds
        while True:
            manager = self._managers.get(model_id)
            if manager is None or manager.state != ModelState.UNLOADING:
                return manager
            if not settings.capacity_queue_enabled:
                raise RuntimeError(
                    f"Le modèle '{model_id}' est en cours de déchargement, "
                    "réessayez dans quelques secondes."
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._unload_wait_timeout(model_id)
            try:
                await wait_for(self._capacity_cond.wait(), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise self._unload_wait_timeout(model_id) from exc
            self._admitted_model(model_id, owner)

    @staticmethod
    def _unload_wait_timeout(model_id: str) -> CapacityQueueTimeout:
        # Un unload qui ne converge pas (processus impossible à tuer) laisse le
        # manager en UNLOADING : refuser plutôt que lancer un second
        # llama-server à côté d'un processus qui tient encore sa VRAM.
        log.error(
            "Déchargement de '%s' non terminé après %ds — admission refusée.",
            model_id, settings.capacity_queue_timeout_seconds,
        )
        return CapacityQueueTimeout(
            f"Impossible de charger '{model_id}' : son déchargement précédent "
            f"n'est pas terminé après {settings.capacity_queue_timeout_seconds}s. "
            f"Réessayez dans quelques secondes."
        )

    # ── Budget VRAM ───────────────────────────────────────────────────────────

    def _used_vram_gb(self) -> float:
        total = 0.0
        for model_id, manager in self._managers.items():
            if manager.state in (ModelState.READY, ModelState.LOADING):
                model = self._trial_definitions.get(model_id) or self._registry.get(model_id)
                if model:
                    total += model.vram_gb
        return total

    def _available_vram_gb(self) -> float:
        configured = settings.effective_vram_budget_gb() - self._used_vram_gb()
        measurement = self._last_gpu_measurement
        measured_used_mb = measurement.visible_used_mb
        measured_total_mb = measurement.visible_total_mb
        if measured_used_mb is None or measured_total_mb is None:
            return configured
        measured_free_gb = max(0.0, measured_total_mb - measured_used_mb) / 1024.0
        return min(configured, measured_free_gb)

    async def _ensure_capacity(
        self,
        model: ModelDefinition,
        *,
        force_extra_eviction: bool = False,
        owner: object | None = None,
        evict: bool = True,
    ) -> None:
        """
        Vérifie que VRAM et port sont disponibles. Évinçe LRU si nécessaire.
        Doit être appelé sous _capacity_cond.

        `evict=False` (préchargement) : la place doit être libre tout de suite,
        sans éviction ni file d'attente, et sans passer devant une requête déjà
        en file ; sinon refus immédiat.
        """
        budget = settings.effective_vram_budget_gb()
        if model.vram_gb > budget:
            raise RuntimeError(
                f"Impossible de charger '{model.id}' : besoin {model.vram_gb:.1f} GB, "
                f"budget VRAM net {budget:.1f} GB. Ce modèle ne peut pas tenir seul."
            )
        if not evict:
            if self._capacity_waiters or not await self._has_fresh_capacity_for(model):
                raise self._capacity_unavailable_error(model)
            return

        ticket: object | None = None
        queue_started_at: float | None = None
        queue_outcome = "success"
        extra_eviction_done = not force_extra_eviction
        logged_reasons: list[str] | None = None
        deadline = time.monotonic() + settings.capacity_queue_timeout_seconds
        try:
            while True:
                self._admitted_model(model.id, owner)
                is_turn = ticket is None and not self._capacity_waiters
                is_turn = is_turn or (
                    ticket is not None
                    and self._capacity_waiters
                    and self._capacity_waiters[0] is ticket
                )

                if is_turn:
                    if not extra_eviction_done:
                        evicted = await self._evict_lru_idle(exclude=model.id)
                        if evicted:
                            extra_eviction_done = True
                        elif not self._has_temporary_capacity_blocker(model):
                            extra_eviction_done = True

                    while not await self._has_fresh_capacity_for(model):
                        reasons = self._capacity_reasons(model)
                        # Une seule ligne par motif : la re-sonde périodique
                        # repasse ici chaque seconde tant que le GPU est occupé.
                        if reasons != logged_reasons:
                            logged_reasons = reasons
                            log.warning(
                                "Capacité insuffisante pour '%s' — %s — tentative d'éviction LRU…",
                                model.id, " | ".join(reasons),
                            )
                        evicted = await self._evict_lru_idle(exclude=model.id)
                        if not evicted:
                            break

                    if extra_eviction_done and self._has_capacity_for(model):
                        return

                if not settings.capacity_queue_enabled:
                    raise self._capacity_unavailable_error(model)

                if ticket is None:
                    if len(self._capacity_waiters) >= settings.capacity_queue_max_waiters:
                        CAPACITY_QUEUE_SECONDS.observe(
                            0.0,
                            model=model.id,
                            node="local",
                            outcome="full",
                        )
                        raise CapacityQueueFull(
                            f"Impossible de charger '{model.id}' : queue VRAM pleine "
                            f"({settings.capacity_queue_max_waiters} requêtes en attente). "
                            f"Réessayez dans quelques secondes."
                        )
                    ticket = object()
                    queue_started_at = time.monotonic()
                    self._capacity_waiters.append(ticket)
                    log.info(
                        "Requête pour '%s' mise en attente de capacité VRAM "
                        "(position=%d/%d, timeout=%ds)",
                        model.id,
                        len(self._capacity_waiters),
                        settings.capacity_queue_max_waiters,
                        settings.capacity_queue_timeout_seconds,
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    queue_outcome = "timeout"
                    raise CapacityQueueTimeout(
                        f"Impossible de charger '{model.id}' : capacité VRAM indisponible "
                        f"après {settings.capacity_queue_timeout_seconds}s d'attente. "
                        f"Réessayez dans quelques secondes."
                    )

                # Tête de queue bloquée par la seule mesure GPU : rien ne la
                # réveillera quand le pilote aura rendu la mémoire, donc on
                # re-sonde à intervalle court au lieu d'attendre le timeout.
                wait_seconds = remaining
                if is_turn and self._measured_cap_blocks(model):
                    wait_seconds = min(remaining, GPU_REPROBE_INTERVAL_SECONDS)
                try:
                    await wait_for(self._capacity_cond.wait(), timeout=wait_seconds)
                except asyncio.TimeoutError as exc:
                    if wait_seconds < remaining:
                        continue
                    queue_outcome = "timeout"
                    raise CapacityQueueTimeout(
                        f"Impossible de charger '{model.id}' : capacité VRAM indisponible "
                        f"après {settings.capacity_queue_timeout_seconds}s d'attente. "
                        f"Réessayez dans quelques secondes."
                    ) from exc
        except asyncio.CancelledError:
            queue_outcome = "cancelled"
            raise
        except Exception:
            if queue_started_at is not None and queue_outcome == "success":
                queue_outcome = "error"
            raise
        finally:
            if queue_started_at is not None:
                CAPACITY_QUEUE_SECONDS.observe(
                    max(0.0, time.monotonic() - queue_started_at),
                    model=model.id,
                    node="local",
                    outcome=queue_outcome,
                )
            if ticket is not None:
                try:
                    self._capacity_waiters.remove(ticket)
                except ValueError:
                    pass
                self._capacity_cond.notify_all()

    def _has_capacity_for(self, model: ModelDefinition) -> bool:
        return self._available_vram_gb() >= model.vram_gb and bool(self._port_pool)

    def _measured_cap_blocks(self, model: ModelDefinition) -> bool:
        """
        Vrai si la VRAM mesurée est le SEUL obstacle : le budget déclaré et le
        pool de ports admettraient le modèle, mais pas la dernière mesure GPU.

        Cette mesure date de la dernière sonde périodique (60 s par défaut) :
        elle compte encore la mémoire d'un modèle évincé ou déchargé depuis.
        Agir dessus sans la rafraîchir faisait évincer des modèles en trop puis
        attendre tout le timeout de la queue devant un GPU pourtant libre.
        """
        if not self._port_pool:
            return False
        measurement = self._last_gpu_measurement
        if measurement.visible_used_mb is None or measurement.visible_total_mb is None:
            return False
        configured = settings.effective_vram_budget_gb() - self._used_vram_gb()
        return configured >= model.vram_gb > self._available_vram_gb()

    async def _has_fresh_capacity_for(self, model: ModelDefinition) -> bool:
        """
        `_has_capacity_for`, en re-sondant le GPU quand seule la mesure bloque.

        Aucune sonde sur le chemin nominal : elle n'a lieu que si la mesure en
        mémoire contredit le budget déclaré. Doit être appelé sous
        `_capacity_cond`, comme l'éviction qu'il précède.
        """
        if self._has_capacity_for(model):
            return True
        if not self._measured_cap_blocks(model):
            return False
        await self._refresh_gpu_measurement()
        return self._has_capacity_for(model)

    def _capacity_reasons(self, model: ModelDefinition) -> list[str]:
        reasons: list[str] = []
        available = self._available_vram_gb()
        if available < model.vram_gb:
            reasons.append(
                f"VRAM insuffisante (besoin {model.vram_gb:.1f} GB, "
                f"disponible {available:.1f} GB)"
            )
        if not self._port_pool:
            reasons.append(
                f"pool de ports épuisé ({settings.max_loaded_models} modèles simultanés max)"
            )
        return reasons or ["capacité temporairement indisponible"]

    def _capacity_unavailable_error(self, model: ModelDefinition) -> RuntimeError:
        reasons = self._capacity_reasons(model)
        busy_models = [
            mid for mid, mgr in self._managers.items()
            if mid != model.id
            and mgr.state == ModelState.READY
            and mgr.is_pinned
        ]
        if busy_models:
            busy_list = ", ".join(f"'{m}'" for m in busy_models)
            return RuntimeError(
                f"Impossible de charger '{model.id}' : {' | '.join(reasons)}. "
                f"Les modèles {busy_list} ont des requêtes en cours et ne peuvent pas être évincés. "
                f"Réessayez dans quelques secondes."
            )
        loading_models = [
            mid for mid, mgr in self._managers.items()
            if mid != model.id and mgr.state == ModelState.LOADING
        ]
        if loading_models:
            loading_list = ", ".join(f"'{m}'" for m in loading_models)
            return RuntimeError(
                f"Impossible de charger '{model.id}' : {' | '.join(reasons)}. "
                f"Les modèles {loading_list} sont en cours de chargement et ne peuvent pas être évincés. "
                f"Réessayez dans quelques secondes une fois leur chargement terminé."
            )
        return RuntimeError(
            f"Impossible de charger '{model.id}' : {' | '.join(reasons)}. "
            f"Aucun modèle idle à évincer. Attendez la fin des requêtes en cours "
            f"ou déchargez un modèle manuellement via POST /admin/models/{model.id}/unload."
        )

    def _has_temporary_capacity_blocker(self, model: ModelDefinition) -> bool:
        for mid, mgr in self._managers.items():
            if mid == model.id:
                continue
            if mgr.state == ModelState.LOADING:
                return True
            if mgr.state == ModelState.READY and mgr.is_pinned:
                return True
        return False

    @staticmethod
    def _is_load_capacity_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(marker in text for marker in LOAD_CAPACITY_MARKERS)

    async def _forget_failed_manager(self, model_id: str, manager: ServerManager) -> None:
        async with self._capacity_cond:
            port = self._allocated_ports.get(model_id)
            if self._release_manager(model_id, manager):
                log.debug("Port %s libéré après échec de chargement (modèle '%s')", port, model_id)
            self._capacity_cond.notify_all()

    def _release_manager(self, model_id: str, expected: ServerManager | None) -> bool:
        """
        Retire `expected` du pool et rend son port, UNIQUEMENT s'il est encore
        le manager courant du modèle. `_allocated_ports` est indexé par modèle :
        sans cette garde, une instance remplacée rendrait le port de sa
        remplaçante, encore en service. Retourne True si quelque chose a été
        libéré.
        """
        current = self._managers.get(model_id)
        if expected is None or current is not expected:
            if current is not None:
                log.warning(
                    "Libération ignorée pour '%s' : le manager appelant n'est "
                    "plus le manager courant (callback périmé).",
                    model_id,
                )
            return False
        self._managers.pop(model_id, None)
        port = self._allocated_ports.pop(model_id, None)
        if port is not None and port not in self._port_pool:
            self._port_pool.append(port)
        return True

    async def _evict_lru_idle(self, exclude: str) -> bool:
        candidates = [
            (mid, mgr) for mid, mgr in self._managers.items()
            if mid != exclude
            and mid not in self._reservations
            and mgr.state == ModelState.READY
            and not mgr.is_pinned
        ]
        if not candidates:
            return False

        lru_id, lru_mgr = min(candidates, key=lambda x: x[1]._last_request_time)

        log.info(
            "Éviction LRU : '%s' (idle depuis %.0fs) pour libérer %.1f GB VRAM",
            lru_id, lru_mgr.idle_seconds,
            self._registry.get(lru_id).vram_gb if self._registry.get(lru_id) else 0.0,
        )

        model_events.record(
            lru_id, model_events.EVICTED,
            data={"evicted_for": exclude, "idle_seconds": round(lru_mgr.idle_seconds, 1)},
        )
        await lru_mgr.unload(reason=f"LRU eviction pour '{exclude}'")
        return True

    # ── Callback de déchargement ──────────────────────────────────────────────

    def _on_model_unloaded(self, model_id: str, expected: ServerManager | None) -> None:
        port = self._allocated_ports.get(model_id)
        if self._release_manager(model_id, expected):
            log.debug("Port %s libéré et retourné au pool (modèle '%s')", port, model_id)
        # Toujours réveiller : un waiter de `_wait_for_unload_locked` ou de la
        # queue de capacité doit réévaluer l'état, même après un no-op.
        self._notify_capacity_changed()

    def _notify_capacity_changed(self) -> None:
        """
        Planifie un réveil des waiters de `_capacity_cond`.

        Appelé depuis des callbacks synchrones (déchargement, fin de
        chargement) : le réveil exige le lock de la condition, donc une tâche.
        La tâche est gardée par une référence forte (asyncio ne garde qu'une
        référence faible : une tâche ramassée par le GC avant d'avoir tourné
        laissait les waiters dormir jusqu'à leur timeout).

        Coalescence : si un réveil de la même boucle est déjà planifié et n'a
        pas encore appelé `notify_all`, il s'exécutera APRÈS ce changement
        d'état et réveillera donc aussi les waiters concernés — une seconde
        tâche serait redondante. `_notify_pending` repasse à False sous le lock,
        juste avant `notify_all`.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = self._notify_task
        if (
            self._notify_pending
            and task is not None
            and not task.done()
            and task.get_loop() is loop
        ):
            return
        self._notify_pending = True
        self._notify_task = loop.create_task(self._notify_capacity_waiters())

    async def _notify_capacity_waiters(self) -> None:
        async with self._capacity_cond:
            self._notify_pending = False
            self._capacity_cond.notify_all()

    # ── Actions admin ─────────────────────────────────────────────────────────

    async def unload_model(
        self,
        model_id: str,
        *,
        force: bool = False,
        drain_timeout: float | None = None,
    ) -> None:
        model_lock = self._model_locks.setdefault(model_id, asyncio.Lock())
        async with model_lock:
            await self._unload_model_locked(
                model_id,
                force=force,
                drain_timeout=drain_timeout,
            )

    async def _unload_model_locked(
        self,
        model_id: str,
        *,
        force: bool = False,
        drain_timeout: float | None = None,
    ) -> None:
        """
        Décharge un modèle à la demande d'un opérateur (routes /admin/*).

        INVARIANT : un modèle qui traite une requête active n'est jamais tué
        silencieusement (mêmes garanties que pour l'éviction LRU et le shutdown).

        Déroulé : quarantaine du modèle (plus aucune nouvelle requête admise),
        drain borné par `drain_timeout` (défaut :
        `settings.admin_unload_drain_timeout_seconds`), puis :
          - drain réussi → déchargement normal ;
          - requêtes encore actives et force=False (défaut) → `ModelBusyError`,
            le modèle reste chargé et immédiatement réutilisable (409 côté HTTP) ;
          - requêtes encore actives et force=True → déchargement quand même, avec
            un log critique (l'opérateur assume l'interruption des générations).

        Sans effet si le modèle n'est pas chargé.
        """
        async with self._capacity_cond:
            manager = self._managers.get(model_id)
        if manager is None:
            return  # rien de chargé : ni quarantaine ni drain nécessaires

        timeout = (
            settings.admin_unload_drain_timeout_seconds
            if drain_timeout is None
            else drain_timeout
        )

        self._draining.add(model_id)
        try:
            drained = await self._drain_pinned(
                timeout, [model_id], context=f"Déchargement admin de '{model_id}'",
            )

            # Le modèle a pu disparaître pendant le drain (moniteur d'inactivité,
            # crash de llama-server, éviction LRU) — rien à décharger alors.
            manager = self._managers.get(model_id)
            if manager is None:
                return

            reason = "admin request"
            if not drained and manager.is_pinned:
                active = getattr(manager, "active_requests", 1)
                if not force:
                    raise ModelBusyError(
                        f"Le modèle '{model_id}' traite encore {active} requête(s) "
                        f"active(s) après {timeout:.0f}s de drain — déchargement "
                        f"refusé pour ne pas interrompre les générations en cours. "
                        f"Réessayez plus tard, ou passez force=true pour "
                        f"interrompre explicitement les requêtes actives."
                    )
                log.critical(
                    "Déchargement FORCÉ de '%s' : %s requête(s) active(s) "
                    "interrompue(s) sur demande explicite de l'opérateur "
                    "(force=true) après %.0fs de drain.",
                    model_id, active, timeout,
                )
                reason = "admin request (forcé, requêtes actives interrompues)"

            await manager.unload(reason=reason)
        finally:
            # La quarantaine ne doit jamais fuir : un modèle laissé « draining »
            # après une erreur serait définitivement inutilisable.
            self._draining.discard(model_id)

    # ── Labo de performance : réservation exclusive ──────────────────────────

    def is_reserved(self, model_id: str) -> bool:
        return model_id in self._reservations

    def _check_owner(self, model_id: str, token: object) -> None:
        if self._reservations.get(model_id) is not token:
            raise RuntimeError(f"Réservation de '{model_id}' absente ou détenue par un autre.")

    async def reserve(
        self,
        model_id: str,
        token: object,
        *,
        force: bool = False,
        on_contention: Callable[[], None] | None = None,
    ) -> bool:
        """
        Prend le modèle en exclusivité pour une mesure ; True s'il était chargé.

        `on_contention` (mesure planifiée seulement) est appelé chaque fois
        qu'un client se heurte à la réservation ; il doit rester synchrone et
        idempotent (le labo y annule son expérience).

        L'admission est fermée aux clients dès l'appel, avant tout `await`. Les
        requêtes en cours sont drainées (même délai qu'un déchargement admin),
        puis le modèle est déchargé : chaque essai le recharge avec sa propre
        configuration. Des requêtes encore actives après le drain font refuser
        la réservation (`ModelBusyError`, 409), sauf `force=True` ; le modèle
        continue alors de servir, rien n'est interrompu en silence.
        """
        if model_id in self._reservations:
            raise RuntimeError(
                f"Le modèle '{model_id}' est déjà réservé par une mesure en cours."
            )
        self._admitted_model(model_id)
        self._reservations[model_id] = token
        if on_contention is not None:
            self._contention_callbacks[model_id] = on_contention
        was_loaded = self.is_model_loaded(model_id)
        try:
            model_lock = self._model_locks.setdefault(model_id, asyncio.Lock())
            async with model_lock:
                manager = self._managers.get(model_id)
                if manager is not None:
                    timeout = settings.admin_unload_drain_timeout_seconds
                    drained = await self._drain_pinned(
                        timeout, [model_id], context=f"Mesure de performance de '{model_id}'",
                    )
                    manager = self._managers.get(model_id)
                    if manager is not None and not drained and manager.is_pinned:
                        if not force:
                            raise ModelBusyError(
                                f"Le modèle '{model_id}' traite encore "
                                f"{manager.active_requests} requête(s) après {timeout:.0f}s "
                                "de drain : mesure refusée pour ne pas interrompre les "
                                "générations en cours. Réessayez plus tard, ou forcez."
                            )
                        log.critical(
                            "Mesure FORCÉE de '%s' : requêtes actives interrompues sur "
                            "demande explicite de l'opérateur.", model_id,
                        )
                    if manager is not None:
                        await manager.unload(reason="mesure de performance")
        except BaseException:
            self._reservations.pop(model_id, None)
            self._contention_callbacks.pop(model_id, None)
            self._notify_capacity_changed()
            raise
        return was_loaded

    async def load_trial(
        self, model_id: str, token: object, definition: ModelDefinition,
    ) -> ServerManager:
        """
        Charge une variante d'essai du modèle réservé (jamais écrite au registre).

        Le chargement passe par le chemin normal : budget VRAM (avec le
        `vram_gb` de la variante), éviction LRU des autres modèles inactifs,
        port du pool, vérification d'intégrité, relevé mémoire du journal.
        """
        self._check_owner(model_id, token)
        if definition.id != model_id:
            raise ValueError("La variante doit garder l'identifiant du modèle réservé.")
        model_lock = self._model_locks.setdefault(model_id, asyncio.Lock())
        async with model_lock:
            current = self._managers.get(model_id)
            if current is not None:
                await current.unload(reason="mesure de performance : essai suivant")
            self._trial_definitions[model_id] = definition
            return await self._ensure_model_loaded_locked(model_id, owner=token)

    async def end_trial(self, model_id: str, token: object) -> None:
        """Décharge l'essai en cours ; la réservation reste acquise."""
        self._check_owner(model_id, token)
        model_lock = self._model_locks.setdefault(model_id, asyncio.Lock())
        async with model_lock:
            manager = self._managers.get(model_id)
            if manager is not None:
                await manager.unload(reason="mesure de performance : fin d'essai")

    async def release(self, model_id: str, token: object) -> None:
        """
        Rend le modèle à ses clients. Idempotent, et sûr dans un `finally`.

        Le dernier essai est déchargé : la prochaine requête rechargera la
        configuration du registre, jamais une variante.
        """
        if self._reservations.get(model_id) is not token:
            return
        try:
            model_lock = self._model_locks.setdefault(model_id, asyncio.Lock())
            async with model_lock:
                manager = self._managers.get(model_id)
                if manager is not None:
                    await manager.unload(reason="fin de la mesure de performance")
        finally:
            self._trial_definitions.pop(model_id, None)
            self._reservations.pop(model_id, None)
            self._contention_callbacks.pop(model_id, None)
            self._notify_capacity_changed()

    async def unload_all_models(self, *, force: bool = False) -> None:
        """
        Décharge tous les modèles sans arrêter les tâches de la gateway
        (action admin `POST /admin/unload`).

        Comme `unload_model`, refuse par défaut d'interrompre des requêtes
        actives : `ModelBusyError` si le drain n'a pas convergé (409 côté HTTP),
        aucun modèle déchargé dans ce cas. Le chemin de shutdown appelle cette
        méthode avec force=True : au SIGTERM, il faut finir par libérer la VRAM
        et les ports, sous peine de laisser des llama-server orphelins.
        """
        drain_timeout = (
            settings.shutdown_drain_timeout_seconds
            if force
            else settings.admin_unload_drain_timeout_seconds
        )
        context = "Shutdown" if force else "Déchargement admin global"

        quarantined = list(self._managers.keys())
        self._draining.update(quarantined)
        try:
            # Drain borné : attendre que les requêtes actives (modèles pinnés) se
            # terminent avant de tuer leurs llama-server. RETOUR IMMÉDIAT si aucun
            # modèle n'est pinné.
            drained = await self._drain_pinned(drain_timeout, quarantined, context=context)

            if not drained:
                busy = [
                    mid for mid in quarantined
                    if (mgr := self._managers.get(mid)) is not None and mgr.is_pinned
                ]
                if busy and not force:
                    raise ModelBusyError(
                        "Impossible de tout décharger : requêtes actives sur "
                        + ", ".join(f"'{mid}'" for mid in busy)
                        + f" après {drain_timeout:.0f}s de drain. Aucun modèle n'a "
                        "été déchargé. Réessayez plus tard, ou déchargez modèle par "
                        "modèle avec POST /admin/models/{id}/unload?force=true."
                    )
                if busy:
                    log.critical(
                        "%s : déchargement forcé de %d modèle(s) avec requêtes "
                        "encore actives : %s",
                        context, len(busy), ", ".join(busy),
                    )

            model_ids = list(self._managers.keys())
            log.info("Déchargement global : %d modèle(s)…", len(model_ids))
            for model_id in model_ids:
                manager = self._managers.get(model_id)
                if manager:
                    await manager.unload(reason="admin unload all")
        finally:
            self._draining.difference_update(quarantined)

    async def shutdown(self) -> None:
        # Arrêter la tâche de réconciliation VRAM en premier (best-effort).
        await self._stop_vram_reconcile()
        # Le shutdown force : après le drain borné, la VRAM et les ports DOIVENT
        # être libérés avant que systemd ne tue le processus.
        await self.unload_all_models(force=True)

    async def _drain_pinned(
        self,
        timeout: float,
        model_ids: list[str] | None = None,
        *,
        context: str = "Shutdown",
    ) -> bool:
        """
        Attend (borné par `timeout`) que les modèles visés libèrent leurs requêtes
        actives. Poll court. Retourne immédiatement si rien n'est pinné.

        `model_ids=None` → tous les modèles chargés. Retourne True si plus aucune
        requête active n'est en cours au retour, False si le timeout a expiré
        alors que des modèles restaient pinnés.

        Aucun effet de bord : ne décharge rien, ne modifie aucun état. C'est
        l'appelant qui décide quoi faire du résultat (forcer au shutdown,
        refuser en 409 sur une route admin).
        """
        def pinned_ids() -> list[str]:
            targets = list(self._managers.keys()) if model_ids is None else model_ids
            return [
                mid for mid in targets
                if (mgr := self._managers.get(mid)) is not None and mgr.is_pinned
            ]

        pinned = pinned_ids()
        if not pinned:
            return True  # aucune requête active — pas d'attente (cas des tests)

        log.info(
            "%s : %d modèle(s) avec requêtes actives — drain (max %.0fs) : %s",
            context, len(pinned), timeout, ", ".join(pinned),
        )

        poll = max(0.01, settings.shutdown_drain_poll_seconds)
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            pinned = pinned_ids()
            if not pinned:
                log.info("%s : toutes les requêtes actives drainées.", context)
                return True
            await asyncio.sleep(poll)

        still_pinned = pinned_ids()
        if still_pinned:
            log.warning(
                "%s : timeout de drain (%.0fs) — %d modèle(s) avec requêtes "
                "encore actives : %s",
                context, timeout, len(still_pinned), ", ".join(still_pinned),
            )
            return False
        return True

    # ── Réconciliation VRAM (nvidia-smi) — best-effort, non fatal ─────────────

    async def start_vram_reconcile(self) -> None:
        """
        Démarre la tâche périodique de réconciliation VRAM. No-op si désactivée
        (interval=0) ou si déjà démarrée. Appelée au lifespan.
        """
        if settings.vram_reconcile_interval_seconds <= 0:
            return
        if self._vram_reconcile_task and not self._vram_reconcile_task.done():
            return
        # La première admission doit profiter de la capacité physique si elle
        # est disponible. Une sonde absente/échouée reste non fatale et le
        # calcul retombe alors sur le budget configuré historique.
        await self._reconcile_vram_once()
        self._vram_reconcile_task = asyncio.create_task(self._vram_reconcile_loop())

    async def _stop_vram_reconcile(self) -> None:
        task = self._vram_reconcile_task
        self._vram_reconcile_task = None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def _vram_reconcile_loop(self) -> None:
        interval = settings.vram_reconcile_interval_seconds
        try:
            while True:
                await asyncio.sleep(interval)
                try:
                    await self._reconcile_vram_once()
                except Exception as exc:  # non fatal — la boucle continue
                    log.debug("Réconciliation VRAM ignorée (erreur non fatale) : %s", exc)
        except asyncio.CancelledError:
            raise

    async def _refresh_gpu_measurement(self) -> GpuVramMeasurement:
        """Sonde le GPU et remplace la mesure dont dépend l'admission."""
        measurement = await _probe_gpu_measurement()
        self._last_gpu_measurement = measurement
        return measurement

    async def _reconcile_vram_once(self) -> None:
        """
        Compare la VRAM réelle visible (nvidia-smi, par UUID) à la somme des
        vram_gb déclarés des modèles READY. Log un warning si dérive
        significative. Une sonde indisponible reste visible dans le statut et
        n'est jamais transformée en zéro ou en ancienne mesure.
        """
        measurement = await self._refresh_gpu_measurement()
        used_mb = measurement.visible_used_mb
        if measurement.status != "measured" or used_mb is None:
            self._last_gpu_used_mb = None
            self._last_vram_drift_mb = None
            return

        declared_gb = self._used_vram_gb()
        declared_mb = declared_gb * 1024.0
        drift_mb = used_mb - declared_mb

        self._last_gpu_used_mb = round(used_mb, 1)
        self._last_vram_drift_mb = round(drift_mb, 1)

        threshold = settings.vram_reconcile_drift_threshold
        # Dérive significative : VRAM réelle dépasse le déclaré de plus de seuil %.
        # On ignore le bruit sous 512 Mo (contexte CUDA résiduel, mesures).
        if declared_mb > 0 and used_mb > declared_mb * (1.0 + threshold) and drift_mb > 512:
            log.warning(
                "Dérive VRAM détectée sur les devices CUDA visibles (%s) : "
                "nvidia-smi rapporte %.0f Mo utilisés, "
                "mais le budget déclaré des modèles READY est %.0f Mo (+%.0f Mo, seuil +%.0f%%). "
                "Vérifiez d'éventuels processus GPU orphelins : pgrep -af llama-server",
                ",".join(measurement.visible_uuids) or "aucun",
                used_mb, declared_mb, drift_mb, threshold * 100,
            )

    # ── Détection des llama-server orphelins au démarrage ─────────────────────

    async def detect_orphan_ports(self) -> list[int]:
        """
        Détection best-effort des ports du pool déjà occupés au démarrage
        (llama-server survivants d'un crash gateway). LOG seulement par défaut.
        Ne tue RIEN sauf si kill_orphan_llama_on_startup=True ET psutil dispo.
        En test, les ports sont libres → retourne [] et n'agit pas.
        """
        occupied = [p for p in self._port_pool if _port_is_occupied(p)]
        if not occupied:
            return []

        port_list = ", ".join(str(p) for p in occupied)
        log.warning(
            "Port(s) du pool déjà occupé(s) au démarrage : %s — llama-server "
            "orphelin(s) probable(s) (crash gateway précédent tenant VRAM/ports). "
            "Diagnostic : pgrep -af llama-server | Nettoyage manuel : "
            "kill <pid> (ou pkill -f llama-server).",
            port_list,
        )

        if settings.kill_orphan_llama_on_startup:
            for port in occupied:
                await self._try_kill_orphan_on_port(port)

        return occupied

    async def _try_kill_orphan_on_port(self, port: int) -> None:
        """
        Kill best-effort du process écoutant `port` SI c'est bien un llama-server.
        Strictement borné : port du pool + ligne de commande contenant
        'llama-server'. Nécessite psutil (import protégé) ; sinon skip + log.
        Attrape TOUT — jamais fatal.
        """
        try:
            import psutil  # optionnel — pas une dépendance dure
        except Exception:
            log.warning(
                "kill_orphan_llama_on_startup=True mais psutil indisponible — "
                "port %d NON nettoyé automatiquement. Installez psutil ou "
                "nettoyez manuellement (pgrep -af llama-server).",
                port,
            )
            return

        try:
            for conn in psutil.net_connections(kind="inet"):
                if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN:
                    pid = conn.pid
                    if pid is None:
                        continue
                    try:
                        proc = psutil.Process(pid)
                        cmdline = " ".join(proc.cmdline())
                    except Exception:
                        continue
                    if "llama-server" not in cmdline:
                        log.warning(
                            "Port %d occupé par un process NON-llama-server (PID %d) — "
                            "kill refusé par sécurité.", port, pid,
                        )
                        continue
                    log.critical(
                        "Kill de l'orphelin llama-server PID %d sur port %d (opt-in activé).",
                        pid, port,
                    )
                    try:
                        proc.terminate()
                    except Exception as exc:
                        log.warning("Échec du kill de l'orphelin PID %d : %s", pid, exc)
                    return
        except Exception as exc:
            log.warning("Détection/kill orphelin sur port %d échouée (non fatal) : %s", port, exc)

    async def start_health_monitor(self) -> None:
        """No-op en mode local — pas de heartbeat réseau nécessaire."""
        pass

    # ── Statut ────────────────────────────────────────────────────────────────

    def status(self) -> dict:
        models_status = []
        for model in self._registry.list_all():
            manager = self._managers.get(model.id)
            if manager:
                entry = manager.status()
                # Métadonnées modifiables sans relance (PATCH vram_gb, ex. VRAM
                # calibrée par le benchmark) : la valeur du registre fait foi,
                # comme dans _used_vram_gb. Le manager garde la définition
                # capturée au chargement et afficherait l'ancienne valeur.
                entry["vram_gb"] = model.vram_gb
                entry["description"] = model.description
                # Variante d'essai du labo : la console affiche la config du
                # registre, pas celle, temporaire, du processus en cours.
                if model.id in self._trial_definitions:
                    registry_dict = model.to_dict() if hasattr(model, "to_dict") else {}
                    entry["llama_params"] = registry_dict.get("llama_params")
                    entry["speculative"] = registry_dict.get("speculative")
            else:
                model_dict = (
                    model.to_dict()
                    if hasattr(model, "to_dict") and getattr(model, "llama_params", None) is not None
                    else {}
                )
                entry = {
                    "id": model.id,
                    "description": model.description,
                    "enabled": model.enabled,
                    "vram_gb": model.vram_gb,
                    "capabilities": model.capabilities,
                    "state": ModelState.UNLOADED.value,
                    "path": str(model.path),
                    "pid": None,
                    "port": None,
                    "uptime_seconds": None,
                    "idle_seconds": None,
                    "last_load_seconds": None,
                    "llama_params": model_dict.get("llama_params"),
                    "speculative": model_dict.get("speculative"),
                    "mmproj_path": str(model.mmproj_path) if getattr(model, "mmproj_path", None) else None,
                    "load_timeout_seconds": getattr(model, "load_timeout_seconds", None),
                    "sha256_configured": bool(getattr(model, "sha256", None)),
                }
            entry["reserved_by_lab"] = model.id in self._reservations
            entry.update(model_events.incident_summary(model.id))
            models_status.append(entry)

        vram_budget = {
            "total_gb": settings.total_vram_gb,
            "overhead_gb": settings.vram_overhead_gb,
            "safety_margin": settings.vram_safety_margin,
            "used_gb": round(self._used_vram_gb(), 2),
            "available_gb": round(self._available_vram_gb(), 2),
            "budget_net_gb": round(settings.effective_vram_budget_gb(), 2),
        }
        # Le détail par UUID et le statut sont toujours présents : une mesure
        # absente doit être explicite. Les anciens champs scalaires restent
        # additifs et ne sont présents que pour une mesure réussie.
        vram_budget["gpu_measurement"] = self._last_gpu_measurement.to_dict()
        if self._last_gpu_used_mb is not None:
            vram_budget["gpu_used_mb_measured"] = self._last_gpu_used_mb
            vram_budget["vram_drift_mb"] = self._last_vram_drift_mb

        return {
            "vram_budget": vram_budget,
            "models": models_status,
            "capacity_queue": {
                "enabled": settings.capacity_queue_enabled,
                "waiters": len(self._capacity_waiters),
                "max_waiters": settings.capacity_queue_max_waiters,
                "timeout_seconds": settings.capacity_queue_timeout_seconds,
            },
        }

    @property
    def registry(self) -> ModelRegistry:
        return self._registry


# Alias de rétro-compat : le code ancien importe `from model_manager import ModelManager`
ModelManager = LocalModelManager


# ── Sélection du backend selon CLUSTER_MODE ───────────────────────────────────

def _build_manager():
    """
    Construit le manager approprié au mode de déploiement.
    Appelé une seule fois au chargement du module.
    """
    registry = ModelRegistry(
        config_path=settings.models_config_path,
        allowed_model_dirs=settings.allowed_model_dirs if settings.allowed_model_dirs else None,
    )

    if settings.cluster_mode == "local":
        log.info("Mode CLUSTER_MODE=local — gateway mono-nœud (comportement historique).")
        return LocalModelManager(registry=registry)

    # ── Mode cluster ──────────────────────────────────────────────────────────
    log.info("Mode CLUSTER_MODE=cluster — gateway multi-nœuds.")

    if settings.agent_secret_is_placeholder() or len(settings.agent_secret) < 32:
        raise RuntimeError(
            "CLUSTER_MODE=cluster mais AGENT_SECRET est vide, trop court ou "
            "laissé à sa valeur d'exemple. Définissez un secret d'au moins "
            "32 caractères partagé avec tous les "
            "agents : python3 -c \"import secrets; print(secrets.token_urlsafe(32))\""
        )

    from cluster.nodes_config import load_nodes_config
    from cluster.node_client import RemoteNodeClient
    from cluster.cluster_manager import ClusterManager

    cluster_cfg = load_nodes_config(settings.cluster_nodes_path)
    if not cluster_cfg.nodes:
        raise RuntimeError(
            "CLUSTER_MODE=cluster mais aucun nœud défini dans "
            f"{settings.cluster_nodes_path}"
        )

    clients = [
        RemoteNodeClient(
            node_id=node.id,
            base_url=node.base_url,
            agent_secret=settings.agent_secret,
            timeout_seconds=settings.cluster_request_timeout,
            load_timeout_seconds=settings.cluster_load_timeout,
            unload_timeout_seconds=settings.cluster_unload_timeout,
            verify=cluster_cfg.tls_verify,
        )
        for node in cluster_cfg.nodes
    ]

    log.info(
        "Nœuds cluster configurés : %s",
        ", ".join(f"{n.id}({n.base_url})" for n in cluster_cfg.nodes),
    )

    return ClusterManager(
        registry=registry,
        nodes=clients,
        health_interval=settings.cluster_health_interval,
        health_failures_to_offline=settings.cluster_health_failures_to_offline,
        draining_nodes=[node.id for node in cluster_cfg.nodes if node.draining],
    )


# ── Singleton global ──────────────────────────────────────────────────────────
# Importé partout dans l'application : proxy.py, admin.py, main.py.

model_manager = _build_manager()
