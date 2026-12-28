"""
Gestionnaire du cycle de vie d'un llama-server.

Principe fondamental : la SEULE façon de libérer 100% la VRAM GPU est de
tuer le processus. L'option --sleep-idle-seconds de llama-server laisse un
contexte CUDA actif (~600MB). On gère donc llama-server comme un sous-processus
asyncio et on le tue (SIGTERM → SIGKILL) après la fenêtre d'inactivité.

Machine à états :
    UNLOADED → LOADING → READY → UNLOADING → UNLOADED

Gestion de la concurrence :
    - asyncio.Lock sur les transitions d'état
    - asyncio.Event pour les waiters pendant le chargement
      (N requêtes simultanées pendant le boot → toutes attendent, toutes
       reprennent dès que le serveur est prêt, aucune n'est perdue)

Cette classe est maintenant paramétrique : une instance par modèle chargé.
Le ModelManager crée et détruit les instances dynamiquement.
"""
from __future__ import annotations

import asyncio
import errno
import logging
import os
import re
import signal
import time
from collections import deque
from datetime import datetime, timezone
from collections.abc import Callable, Iterable
from enum import Enum

import httpx

from aio_compat import wait_for
from child_env import inherited_child_env
from config import settings
from integrity import attest_model_artifacts
from load_report import LoadReportParser
import load_report
from model_registry import IntegrityError, ModelDefinition
from telemetry import MODEL_LOAD_SECONDS

log = logging.getLogger(__name__)


def format_url_host(host: str) -> str:
    """Encadre un littéral IPv6 pour produire une URL HTTP valide."""
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


# ── Environnement du sous-processus llama-server ──────────────────────────────
#
# llama-server est un binaire C++ qui parse des GGUF non fiables : le dépôt
# cite lui-même les overflows de parsing menant au RCE (cf. model_registry.py).
# Le processus ne doit donc hériter d'AUCUN secret de la gateway. `os.environ`
# porte ADMIN_SECRET, AGENT_SECRET et INTERNAL_API_KEY (EnvironmentFile de
# l'unité systemd) : les recopier donnait à une compromission du backend la
# lecture de /proc/self/environ, donc le contrôle total de /admin et de tous
# les node-agents. On construit donc un environnement minimal, explicitement
# autorisé (`child_env.py`), et on n'y ajoute que ce que llama.cpp a réellement
# besoin de lire.
#
# Limite : le processus garde le même UID que la gateway. Cette allowlist retire
# les secrets de SON environnement, elle ne l'empêche pas de lire ceux de son
# parent ou l'EnvironmentFile (voir docs/architecture.md, « Isolation de llama-server »).


def build_child_env() -> dict[str, str]:
    """
    Environnement transmis à llama-server : allowlist + réglages explicites.

    Aucune variable héritée hors `child_env.CHILD_ENV_ALLOWLIST` n'est propagée. Toute
    variable ajoutée ici est un choix, jamais un héritage accidentel — c'est la
    différence entre une fuite qui se voit en revue et une fuite qui arrive par
    une unité systemd modifiée six mois plus tard.
    """
    env = inherited_child_env()
    env["CUDA_VISIBLE_DEVICES"] = settings.cuda_visible_devices
    # Clé interne passée par variable d'environnement (équivalent --api-key)
    # plutôt qu'en argument : les arguments sont visibles de tous les
    # utilisateurs locaux via ps/procfs et finiraient aussi dans les logs.
    env["LLAMA_API_KEY"] = settings.internal_api_key
    return env


# Taille de lecture par itération du drainage des pipes. `readline()` n'est
# volontairement pas utilisé : il lève ValueError au-delà de la limite interne
# du StreamReader (64 Kio par défaut), et cette limite est atteignable par une
# simple ligne de journal de llama-server (prompt refusé, très long).
DRAIN_CHUNK_BYTES = 65_536
# Longueur maximale conservée pour une ligne de diagnostic. Au-delà, la ligne
# est tronquée : le but est de garder le contexte d'un crash, pas de recopier
# un prompt entier dans `_stderr_tail`.
DRAIN_MAX_LINE_BYTES = 8_192
# Attente du reap après SIGKILL, avant de fermer les pipes de force.
REAP_WAIT_SECONDS = 10.0
# Sonde /health pendant un chargement : intervalle progressif. Un intervalle
# fixe de 2 s ajoutait jusqu'à 2 s à CHAQUE démarrage à froid (le serveur prêt
# attendait la sonde suivante). On commence court — un petit modèle déjà en
# cache de pages est prêt en quelques centaines de ms — puis on espace jusqu'au
# plafond pour ne pas marteler un chargement de plusieurs dizaines de secondes.
# Le plafond ne sert plus que de filet : la sonde est d'abord réveillée par
# la ligne « model loaded » du journal de llama-server (`_loaded_signal`).
HEALTH_POLL_INITIAL_SECONDS = 0.1
HEALTH_POLL_MAX_SECONDS = 0.5
HEALTH_POLL_BACKOFF = 1.5
# Attente entre deux sondes. Indirection pour les tests, qui vérifient les
# intervalles DEMANDÉS plutôt que du temps écoulé (instable sur une CI chargée).
_health_poll_sleep = asyncio.sleep
# Budget propre à l'attestation d'intégrité (hachage SHA-256 à froid d'un gros
# GGUF sur disque lent), indépendant du budget de démarrage de llama-server :
# sur cache froid, le hachage peut dépasser le timeout de démarrage alors que
# le processus lui-même n'a pas encore été lancé. Appliqué dans la tâche de
# chargement elle-même (_load_and_signal) pour qu'un hachage bloqué soit borné
# même sans aucune requête en attente.
ATTESTATION_WAIT_TIMEOUT_SECONDS = 3600.0


async def _wait_signal(signal: asyncio.Event, timeout: float) -> None:
    """Attend `signal` au plus `timeout` secondes, sans lever à l'échéance."""
    try:
        await wait_for(signal.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        pass


# Marqueurs de saturation GPU/CUDA recherchés dans le stderr de llama-server.
# Source unique : LocalModelManager._is_load_capacity_error s'appuie sur la
# même liste pour déclencher sa retry après éviction réelle.
# Pas de marqueur « cuda » nu : tout hôte NVIDIA l'écrit dès l'initialisation,
# si bien que n'importe quel échec (option refusée, MTP non pris en charge…)
# passait pour une saturation mémoire et évinçait d'autres modèles pour rien.
LOAD_CAPACITY_MARKERS: tuple[str, ...] = (
    "out of memory",
    "unable to allocate",
    "failed to allocate",
    "failed to fit params to free device memory",
    "cudamalloc failed",
)


# Autres causes d'échec au démarrage reconnues dans le stderr de llama-server,
# traduites en une phrase sûre pour le client : ni chemin, ni stderr brut
# (cf. build_load_failure). Aucune ne doit contenir de LOAD_CAPACITY_MARKERS.
LOAD_FAILURE_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("invalid argument", "error while handling argument", "the argument has been removed"),
        "option de lancement refusée par llama-server (réglage du modèle "
        "incompatible avec la version installée)",
    ),
    (
        ("failed to create mtp context",),
        "speculative MTP non pris en charge par ce modèle",
    ),
)

# Diagnostic admin : lignes d'erreur de llama-server, chemins et URL masqués.
_DIAGNOSTIC_LINE_RE = re.compile(
    r"^\s*\d+(?:\.\d+){3}\s+E\s|\berror\b|\bfailed\b|\binvalid\b|\bremoved\b",
    re.IGNORECASE,
)
_LLAMA_LOG_PREFIX_RE = re.compile(r"^\s*\d+(?:\.\d+){3}\s+[A-Z]\s+")
_URL_RE = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)
_PATH_RE = re.compile(r"(?<![\w.:-])/[^\s'\"]+")
DIAGNOSTIC_MAX_LINES = 3
DIAGNOSTIC_MAX_CHARS = 300


class ModelLoadError(RuntimeError):
    """
    llama-server n'a pas démarré.

    ``str(exc)`` est relayé tel quel aux clients /v1 par proxy.py : il reste
    générique. ``diagnostic`` (lignes d'erreur de llama-server, chemins et URL
    masqués) est réservé aux réponses admin, via ``admin_load_error_message``.
    """

    def __init__(self, message: str, diagnostic: str | None = None) -> None:
        super().__init__(message)
        self.diagnostic = diagnostic


# Échecs d'exec qui désignent le binaire lui-même (absent, non exécutable…).
_BINARY_ERRNOS = frozenset({errno.ENOENT, errno.EACCES, errno.ENOEXEC, errno.ENOTDIR})


def build_spawn_failure(model_id: str, exc: OSError) -> ModelLoadError:
    """
    llama-server n'a même pas pu être lancé (OPS-031).

    Le message (client) reste générique. Le diagnostic (admin) donne la cause
    système sans chemin, et le réglage à vérifier quand c'est le binaire qui
    est en cause : sans cette traduction, l'`OSError` brute sortait en 500.
    """
    reason = exc.strerror or type(exc).__name__
    diagnostic = f"lancement de llama-server impossible : {reason}"
    if exc.errno in _BINARY_ERRNOS:
        diagnostic += " ; vérifiez LLAMA_SERVER_BIN (`evaruntime doctor`)"
    return ModelLoadError(
        f"Le modèle '{model_id}' n'a pas démarré : le processus llama-server "
        "n'a pas pu être lancé.",
        diagnostic=diagnostic,
    )


def load_failure_diagnostic(tail: Iterable[str]) -> str | None:
    """Résume les dernières lignes d'erreur de llama-server (admin uniquement)."""
    picked = [line for line in tail if _DIAGNOSTIC_LINE_RE.search(line)]
    cleaned: list[str] = []
    for line in picked[-DIAGNOSTIC_MAX_LINES:]:
        line = _LLAMA_LOG_PREFIX_RE.sub("", line)
        line = _URL_RE.sub("<url>", line)
        line = _PATH_RE.sub("<chemin>", line)
        line = line.strip()[:DIAGNOSTIC_MAX_CHARS]
        if line and line not in cleaned:
            cleaned.append(line)
    return " | ".join(cleaned) or None


# Cause probable d'un arrêt PAR SIGNAL. Réservée au journal et aux réponses
# admin : elle nomme l'infrastructure (systemd) et n'est jamais relayée en /v1.
EXIT_SIGNAL_HINTS: dict[signal.Signals, str] = {
    # Le filtre seccomp de l'unité (SystemCallFilter) tue le processus au
    # premier appel système refusé, au lieu de lui renvoyer une erreur.
    signal.SIGSYS: (
        "appel système refusé par le filtre seccomp de l'unité systemd "
        "(SystemCallFilter) ; `journalctl -k | grep type=1326` en donne le "
        "numéro, cf. docs/deployment.md §15"
    ),
}


def _exit_signal(returncode: int | None) -> signal.Signals | None:
    """Signal qui a tué le processus : asyncio rend -N pour le signal N."""
    if returncode is None or returncode >= 0:
        return None
    try:
        return signal.Signals(-returncode)
    except ValueError:
        return None


def describe_exit(returncode: int | None) -> str:
    """
    « code -31, signal SIGSYS » plutôt que « code -31 » : le numéro d'un
    signal dépend de l'OS et n'apprend rien à l'opérateur. Sûr pour un client
    /v1 : aucun détail d'infrastructure.
    """
    sig = _exit_signal(returncode)
    if sig is None:
        return f"code {returncode}"
    return f"code {returncode}, signal {sig.name}"


def exit_signal_hint(returncode: int | None) -> str | None:
    """Cause probable d'un arrêt par signal (journal et admin uniquement)."""
    sig = _exit_signal(returncode)
    return EXIT_SIGNAL_HINTS.get(sig) if sig is not None else None


def build_load_failure(model_id: str, returncode: int | None, tail: list[str]) -> ModelLoadError:
    """
    Erreur d'un llama-server mort avant d'être prêt.

    Le message (client) ne porte que des causes classées ; seul « out of
    memory » y déclenche la retry après éviction de LocalModelManager.
    """
    message = (
        f"Le modèle '{model_id}' n'a pas démarré : le processus llama-server "
        f"s'est terminé prématurément ({describe_exit(returncode)})."
    )
    lowered = "\n".join(tail).lower()
    if any(m in lowered for m in LOAD_CAPACITY_MARKERS):
        message += " Cause probable : mémoire GPU insuffisante (out of memory)."
    else:
        for markers, hint in LOAD_FAILURE_HINTS:
            if any(m in lowered for m in markers):
                message += f" Cause probable : {hint}."
                break
    return ModelLoadError(message, diagnostic=load_failure_diagnostic(tail))


def admin_load_error_message(exc: BaseException) -> str:
    """Message d'erreur pour une réponse ADMIN : ajoute le diagnostic llama-server."""
    message = str(exc)
    diagnostic = getattr(exc, "diagnostic", None)
    if diagnostic:
        message += f" Détail llama-server : {diagnostic}"
    return message


class ModelState(str, Enum):
    UNLOADED  = "unloaded"
    LOADING   = "loading"
    READY     = "ready"
    UNLOADING = "unloading"


class ServerManager:
    """
    Gère le sous-processus llama-server pour un modèle donné sur un port donné.
    Instancié dynamiquement par ModelManager.

    Args:
        model      : définition du modèle à charger
        port       : port sur lequel llama-server écoutera
        on_unload  : callback appelé après déchargement complet —
                     permet à ModelManager de libérer le port et nettoyer son état
        idle_unload_enabled : active l'auto-déchargement après inactivité. Le
                     watchdog de crash reste actif même si cette option est False.

    Attribut `on_event`, posé par le gestionnaire après construction : callback
    `(kind, data)` des événements que seul ce manager voit, « crashed » (code de
    sortie, diagnostic assaini) et « idle_unloaded ». Sans I/O ; une exception
    y est journalisée et ignorée.
    """

    def __init__(
        self,
        model: ModelDefinition,
        port: int,
        on_unload: Callable[[str], None] | None = None,
        on_capacity_change: Callable[[], None] | None = None,
        idle_unload_enabled: bool = True,
    ) -> None:
        self._model = model
        self._port = port
        self._on_unload = on_unload
        # Branché par le gestionnaire après construction (voir docstring).
        self.on_event: Callable[[str, dict], None] | None = None
        self._on_capacity_change = on_capacity_change
        self._idle_unload_enabled = idle_unload_enabled

        self._process: asyncio.subprocess.Process | None = None
        self._state: ModelState = ModelState.UNLOADED
        self._last_request_time: float = 0.0
        self._load_start_time: float = 0.0
        # Durée du dernier chargement réussi (transition READY), en secondes.
        # None tant qu'aucun chargement n'a abouti sur cette instance ; l'instance
        # étant détruite à chaque déchargement, la valeur est bien « dernier
        # chargement du modèle actuellement en mémoire ».
        self._last_load_seconds: float | None = None

        self._state_lock = asyncio.Lock()
        self._ready_event: asyncio.Event | None = None
        # Event de phase posé dès que l'attestation d'intégrité est terminée
        # (succès, échec ou annulation), AVANT le démarrage du sous-processus.
        # Permet à ensure_loaded d'attendre le hachage avec un budget propre,
        # puis de ne compter le budget de démarrage que pour llama-server.
        self._attestation_done: asyncio.Event | None = None
        self._load_error: Exception | None = None
        self._idle_task: asyncio.Task | None = None
        # Task de chargement conservée pour pouvoir l'annuler si un unload()
        # concurrent survient pendant LOADING (évite une coroutine fantôme qui
        # continuerait de poller /health sur un port mort jusqu'au timeout).
        self._load_task: asyncio.Task | None = None

        # Compteur de requêtes actuellement en cours sur ce modèle.
        # Incrémenté par pin() avant de proxifier, décrémenté par unpin() après.
        # En asyncio single-thread, les opérations entières sont atomiques — pas de lock.
        self._active_requests: int = 0

        # Buffer des dernières lignes stderr — alimenté par _drain_logs, lu au crash.
        self._stderr_tail: deque[str] = deque(maxlen=30)
        # Relevé mémoire du chargement en cours (journal de llama-server) ;
        # None hors chargement : une fois prêt, plus aucune ligne n'est analysée.
        self._load_parser: LoadReportParser | None = None
        # Posé quand le journal du chargement en cours annonce « model loaded » :
        # réveille la sonde /health au lieu d'attendre la fin de sa pause (jusqu'à
        # HEALTH_POLL_MAX_SECONDS perdues à chaque démarrage à froid). Neuf à
        # chaque lancement ; None tant qu'aucun processus n'a été lancé.
        self._loaded_signal: asyncio.Event | None = None
        # Tâches de drainage des pipes : asyncio ne garde qu'une référence
        # faible vers une tâche ; sans celle-ci, une tâche de drainage pouvait
        # être ramassée par le GC en cours de route, et plus personne ne vidait
        # le pipe (llama-server gèle dès qu'il est plein). Retirées à la fin.
        self._drain_tasks: set[asyncio.Task] = set()
        # Dernier crash détecté en état READY : code de sortie et diagnostic
        # (lignes d'erreur, chemins masqués) pour les réponses admin.
        self.last_crash_returncode: int | None = None
        self.last_crash_diagnostic: str | None = None

    # ── Propriétés publiques ──────────────────────────────────────────────────

    @property
    def process_exited(self) -> bool:
        """
        llama-server s'est arrêté alors que le modèle est encore annoncé READY.

        Le watchdog (_idle_monitor) ne le voit qu'à son prochain passage
        (IDLE_CHECK_INTERVAL_SECONDS, 30 s par défaut) ; d'ici là, toute requête
        partait vers un port mort (« All connection attempts failed »).
        """
        return (
            self._state == ModelState.READY
            and self._process is not None
            and self._process.returncode is not None
        )

    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def port(self) -> int:
        return self._port

    @property
    def model(self) -> ModelDefinition:
        return self._model

    @property
    def uptime_seconds(self) -> float | None:
        if self._state == ModelState.READY and self._load_start_time:
            return time.monotonic() - self._load_start_time
        return None

    @property
    def last_load_seconds(self) -> float | None:
        """Durée du dernier chargement réussi, ou None si jamais prêt."""
        return self._last_load_seconds

    @property
    def idle_seconds(self) -> float:
        if self._last_request_time == 0:
            return 0.0
        return time.monotonic() - self._last_request_time

    @property
    def is_pinned(self) -> bool:
        """True si au moins une requête est en cours sur ce modèle — interdit l'éviction."""
        return self._active_requests > 0

    @property
    def active_requests(self) -> int:
        return self._active_requests

    @property
    def telemetry_node(self) -> str:
        return "local"

    def pin(self) -> None:
        """
        Signale le début d'une requête active.
        Appelé juste avant de proxifier vers llama-server.
        Atomique en asyncio single-thread (pas de lock nécessaire).
        """
        self._active_requests += 1

    def unpin(self) -> None:
        """
        Signale la fin d'une requête active (terminée, exception ou client déconnecté).
        Toujours appelé depuis un bloc finally — ne peut pas être oublié.
        """
        was_pinned = self._active_requests > 0
        self._active_requests = max(0, self._active_requests - 1)
        # Une requête vient de se terminer : repartir d'une fenêtre idle fraîche.
        # Sans ça, un stream plus long qu'idle_timeout serait déchargé
        # immédiatement après son dernier chunk.
        self._last_request_time = time.monotonic()
        if was_pinned and self._active_requests == 0 and self._on_capacity_change:
            self._on_capacity_change()

    def llama_url(self, path: str) -> str:
        """URL complète vers llama-server pour ce modèle."""
        # Le node-agent peut binder llama-server sur une interface réseau tout
        # en utilisant loopback pour ses sondes locales. Le mode mono-nœud ne
        # définit pas ce réglage spécialisé et conserve llama_server_host.
        host = getattr(settings, "llama_server_health_host", settings.llama_server_host)
        return f"http://{format_url_host(host)}:{self._port}{path}"

    def auth_headers(self) -> dict[str, str]:
        """Headers d'authentification interne gateway ↔ llama-server."""
        return {"Authorization": f"Bearer {settings.internal_api_key}"}

    # ── Point d'entrée principal ──────────────────────────────────────────────

    async def ensure_loaded(self) -> None:
        """
        Appelé avant chaque requête proxy.
        - Si READY → met à jour le timestamp et retourne immédiatement.
        - Si LOADING → attend la fin du chargement (Event).
        - Si UNLOADED → lance le chargement (un seul coroutine le fait, les autres attendent).
        Lance une exception si le chargement échoue ou dépasse le timeout.
        """
        # Fast path — aucun lock nécessaire si déjà prêt. Un processus mort
        # n'est jamais « prêt » : le crash est constaté tout de suite, et le
        # port rendu (on_unload) ; LocalModelManager recharge alors un manager
        # neuf. Ce manager-ci ne se relance pas sur un port déjà rendu.
        if self.process_exited:
            await self.reap_if_crashed()
            raise RuntimeError(
                f"Le modèle '{self._model.id}' s'est arrêté de façon inattendue ; "
                "il sera rechargé à la prochaine requête."
            )
        if self._state == ModelState.READY:
            self._last_request_time = time.monotonic()
            return

        async with self._state_lock:
            if self._state == ModelState.READY:
                self._last_request_time = time.monotonic()
                return

            if self._state == ModelState.LOADING:
                event = self._ready_event
                attestation_done = self._attestation_done
            elif self._state == ModelState.UNLOADED:
                event = asyncio.Event()
                attestation_done = asyncio.Event()
                self._ready_event = event
                self._attestation_done = attestation_done
                self._load_error = None
                self._state = ModelState.LOADING
                self._load_task = asyncio.create_task(
                    self._load_and_signal(event, attestation_done)
                )
            else:
                raise RuntimeError(
                    f"Le modèle '{self._model.id}' est en cours de déchargement, "
                    f"réessayez dans quelques secondes."
                )

        # Budget séparé en deux phases : l'attestation d'intégrité (hachage à
        # froid, hors event loop) a son propre budget — un gros GGUF sur disque
        # lent ne doit pas consommer celui du démarrage de llama-server. Le
        # timeout est porté par _load_and_signal ; la marge de 10 s n'est qu'un
        # filet si la tâche de chargement ne signalait jamais sa phase.
        try:
            await wait_for(
                attestation_done.wait(),
                timeout=ATTESTATION_WAIT_TIMEOUT_SECONDS + 10.0,
            )
        except asyncio.TimeoutError as exc:
            await self.unload(reason="timeout d'attestation d'intégrité")
            raise TimeoutError(
                f"L'attestation d'intégrité du modèle '{self._model.id}' n'a pas "
                f"abouti dans les {ATTESTATION_WAIT_TIMEOUT_SECONDS:g}s imparties."
            ) from exc

        effective_timeout = (self._model.load_timeout_seconds or settings.model_load_timeout_seconds) + 10
        try:
            await wait_for(event.wait(), timeout=effective_timeout)
        except asyncio.TimeoutError as exc:
            # Le délai porte sur le chargement partagé : abandonner l'appelant
            # sans arrêter _load_task libérerait ensuite le manager et son port
            # alors que la task pourrait encore démarrer llama-server. Passer
            # par unload() annule, attend et tue un éventuel processus avant de
            # rendre le contrôle au gestionnaire de pool.
            await self.unload(reason="timeout de chargement")
            raise TimeoutError(
                f"Le modèle '{self._model.id}' n'a pas démarré dans les "
                f"{effective_timeout}s imparties."
            ) from exc

        if self._load_error:
            raise self._load_error

        # Le waiter ne doit retourner « prêt » que si le modèle a RÉELLEMENT
        # atteint READY. Un unload() concurrent pendant LOADING annule la task de
        # chargement (CancelledError — non capturée par `except Exception`, donc
        # pas de _load_error) tout en réveillant l'event ; le chemin d'abandon de
        # _load_and_signal réveille aussi sans erreur. Sans cette vérification, le
        # waiter retournerait un faux succès sur un modèle UNLOADED → 502 côté proxy.
        if self._state != ModelState.READY:
            raise RuntimeError(
                f"Le modèle '{self._model.id}' n'a pas pu être chargé "
                f"(déchargement concurrent) — réessayez."
            )

        self._last_request_time = time.monotonic()

    # ── Chargement ────────────────────────────────────────────────────────────

    async def _verify_artifact_integrity(self) -> None:
        """
        Attestation d'intégrité du GGUF (SEC-ART-001), fail-closed : appelée
        JUSTE AVANT _start_process, aucun sous-processus llama-server n'est
        lancé si le fichier ne correspond plus à l'empreinte déclarée — un
        GGUF substitué après le démarrage de la gateway est donc refusé à
        chaque transition vers LOADING.

        Coût O(stat) quand le fichier est inchangé : le cache attesté
        d'integrity.py est clé sur (chemin résolu, empreinte déclarée)
        confrontée à l'identité fichier (dev/ino/size/mtime_ns/ctime_ns). Le
        single-flight des hachages est de toute façon garanti par _load_task :
        _load_and_signal ne tourne que dans une task unique par ServerManager.

        Sanitisation (même contrat que _wait_for_health) : le détail complet
        de l'IntegrityError — chemin, empreintes — part au journal seul via
        log.critical ; le message client ne contient ni chemin, ni empreinte,
        ni stderr, ET aucun marqueur de LOAD_CAPACITY_MARKERS : une atteinte
        à l'intégrité ne doit jamais être classée « saturation GPU » par
        LocalModelManager._is_load_capacity_error (sinon la retry après
        éviction déchargerait d'autres modèles en pure perte).
        """
        # No-op pour un modèle texte sans empreinte déclarée (ni draft_sha256).
        # Une définition vision, elle, porte toujours l'empreinte de son projecteur (REG-002).
        spec = getattr(self._model, "speculative", None)
        has_draft_sha = spec is not None and getattr(spec, "draft_sha256", None) is not None
        if (
            getattr(self._model, "sha256", None) is None
            and "vision" not in (getattr(self._model, "capabilities", ()) or ())
            and not has_draft_sha
        ):
            return
        try:
            await attest_model_artifacts(self._model)
        except IntegrityError as exc:
            log.critical("Intégrité GGUF compromise (SEC-ART-001) : %s", exc)
            raise RuntimeError(
                f"Artefact du modèle '{self._model.id}' refusé par la vérification "
                "d'intégrité — chargement annulé."
            ) from exc

    async def _load_and_signal(
        self, event: asyncio.Event, attestation_done: asyncio.Event
    ) -> None:
        """Lance llama-server et signale les events de phase (attestation puis prêt/erreur)."""
        started_at = time.monotonic()
        outcome = "success"
        try:
            # SEC-ART-001 : fail-closed avant tout lancement de sous-processus.
            # `attestation_done` est posé même en cas d'échec, de timeout ou
            # d'annulation : les waiters d'ensure_loaded ne restent pas bloqués
            # sur cette phase. Le timeout est appliqué ici (et pas seulement
            # chez les waiters) pour borner un hachage bloqué même si toutes
            # les requêtes en attente ont été annulées.
            try:
                try:
                    await wait_for(
                        self._verify_artifact_integrity(),
                        timeout=ATTESTATION_WAIT_TIMEOUT_SECONDS,
                    )
                except asyncio.TimeoutError as exc:
                    raise TimeoutError(
                        f"L'attestation d'intégrité du modèle '{self._model.id}' "
                        f"n'a pas abouti dans les "
                        f"{ATTESTATION_WAIT_TIMEOUT_SECONDS:g}s imparties."
                    ) from exc
            finally:
                attestation_done.set()
            # Un unload() concurrent pendant l'attestation a pu changer l'état
            # (UNLOADING/UNLOADED) sans que l'annulation atteigne cette task à
            # temps : ne jamais lancer llama-server hors de LOADING.
            if self._state != ModelState.LOADING:
                outcome = "cancelled"
                log.info(
                    "Chargement de '%s' abandonné après attestation (état=%s) — "
                    "unload concurrent.",
                    self._model.id, self._state.value,
                )
                return
            await self._start_process()
            await self._wait_for_health()

            async with self._state_lock:
                # Un unload() concurrent a pu survenir pendant _wait_for_health
                # (rien n'interdit d'unload un modèle LOADING) : il a posé
                # UNLOADING→UNLOADED et tué le process. Ne PAS écraser cet état
                # avec un READY fantôme (process mort, self._process=None), sinon
                # ensure_loaded prendrait le fast-path et toutes les requêtes
                # échoueraient en 502 sans jamais revenir à UNLOADED.
                if self._state != ModelState.LOADING:
                    outcome = "cancelled"
                    log.info(
                        "Chargement de '%s' abandonné (état=%s) — unload concurrent.",
                        self._model.id, self._state.value,
                    )
                    await self._kill_process()  # idempotent, sécurité
                    return  # le finally s'exécute quand même (event.set + capacity)
                self._state = ModelState.READY
                now = time.monotonic()
                self._last_load_seconds = max(0.0, now - started_at)
                # Relevé provisoire : le drainage n'a peut-être pas encore lu la
                # fin du chargement ; il le complètera à la ligne « model loaded ».
                if self._load_parser is not None:
                    self._store_load_report(self._load_parser)
                self._load_start_time = now
                self._last_request_time = now

            log.info(
                "llama-server prêt — modèle '%s' chargé sur port %d (PID %d) "
                "en %.1f s",
                self._model.id,
                self._port,
                self._process.pid if self._process else -1,
                self._last_load_seconds,
            )

            self._idle_task = asyncio.create_task(self._idle_monitor())

        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as exc:
            outcome = "error"
            log.error("Échec du chargement du modèle '%s' : %s", self._model.id, exc)
            self._load_error = exc
            self._load_parser = None
            await self._kill_process()
            async with self._state_lock:
                self._state = ModelState.UNLOADED
        finally:
            MODEL_LOAD_SECONDS.observe(
                max(0.0, time.monotonic() - started_at),
                model=self._model.id,
                node="local",
                outcome=outcome,
            )
            attestation_done.set()
            event.set()
            if self._on_capacity_change:
                self._on_capacity_change()

    async def _start_process(self) -> None:
        cmd = self._model.build_llama_cmd(
            binary=settings.llama_server_bin,
            host=settings.llama_server_host,
            port=self._port,
            log_path=settings.log_dir / f"llama-server-{self._model.id}.log",
        )
        log.info("Lancement llama-server '%s' : %s", self._model.id, " ".join(cmd))

        env = build_child_env()

        self._load_parser = LoadReportParser()
        self._loaded_signal = asyncio.Event()
        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            # Journal serveur : le chemin y figure déjà (ligne « Lancement »).
            log.error(
                "llama-server '%s' non lancé (%s) : %s", self._model.id, cmd[0], exc,
            )
            self._load_parser = None
            raise build_spawn_failure(self._model.id, exc) from exc

        # Drainer les DEUX pipes : un pipe plein (64 KB) bloque llama-server.
        for pipe in (self._process.stderr, self._process.stdout):
            task = asyncio.create_task(self._drain_stream(pipe))
            self._drain_tasks.add(task)
            task.add_done_callback(self._drain_tasks.discard)

    def _append_tail(self, raw: bytes, llama_log: logging.Logger) -> None:
        """
        Conserve une ligne de diagnostic bornée et la journalise.

        `_stderr_tail` sert à expliquer un crash de llama-server : on y garde
        la ligne entière si elle est raisonnable, et seulement son début plus
        une marque de troncature sinon. Recopier une ligne de 300 Kio dans un
        deque de 30 éléments reviendrait à retenir 9 Mo de sortie pour un
        diagnostic qui tient en une phrase.
        """
        if len(raw) > DRAIN_MAX_LINE_BYTES:
            decoded = raw[:DRAIN_MAX_LINE_BYTES].decode(errors="replace").rstrip()
            decoded += f" [… tronqué, {len(raw)} octets au total]"
        else:
            decoded = raw.decode(errors="replace").rstrip()
        self._stderr_tail.append(decoded)
        parser = self._load_parser
        if parser is not None:
            parser.feed(decoded)
            if parser.exhausted:
                self._load_parser = None
                self._store_load_report(parser)
                signal = self._loaded_signal
                if parser.complete and signal is not None:
                    signal.set()
        llama_log.debug(decoded)

    async def _drain_stream(self, stream: asyncio.StreamReader | None) -> None:
        """
        Lit un pipe (stdout ou stderr) de llama-server en continu pour éviter
        son blocage. Alimente _stderr_tail (30 lignes max) pour diagnostic
        en cas de crash.

        Lecture par blocs plutôt que `readline()` : ce dernier lève ValueError
        dès qu'une ligne dépasse la limite interne du StreamReader (64 Kio), et
        l'ancien `except Exception: pass` laissait alors la tâche de drainage
        mourir en silence. Personne ne vidait plus le pipe et llama-server gelait
        dès que ses journaux le remplissaient : observé sous uvloop après 51
        requêtes, sans aucune erreur. Sur la boucle asyncio de Python < 3.13,
        `process.wait()` ne rendait en plus jamais après SIGKILL.

        Ici, aucun octet ne peut faire échouer la boucle : les lignes sont
        recollées à la main, une ligne démesurée est tronquée puis le tampon
        est vidé, et toute erreur inattendue est journalisée au lieu d'être
        avalée.
        """
        if stream is None:
            return
        llama_log = logging.getLogger(f"llama-server.{self._model.id}")
        pending = b""
        try:
            while True:
                chunk = await stream.read(DRAIN_CHUNK_BYTES)
                if not chunk:
                    break
                pending += chunk
                while True:
                    line, sep, rest = pending.partition(b"\n")
                    if not sep:
                        break
                    self._append_tail(line, llama_log)
                    pending = rest
                # Ligne toujours ouverte après un bloc complet : elle dépasse la
                # borne. On l'émet tronquée et on repart à zéro, sans jamais
                # cesser de lire le pipe.
                if len(pending) > DRAIN_MAX_LINE_BYTES:
                    self._append_tail(pending, llama_log)
                    pending = b""
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Un drainage interrompu doit être visible : c'est exactement le
            # silence qui rendait le défaut impossible à diagnostiquer.
            log.error(
                "Drainage d'un pipe de llama-server '%s' interrompu : %s",
                self._model.id, exc,
            )
        finally:
            if pending:
                self._append_tail(pending, llama_log)

    async def _wait_for_health(self) -> None:
        """
        Poll /health jusqu'à {"status": "ok"}, à intervalle progressif
        (HEALTH_POLL_INITIAL_SECONDS × HEALTH_POLL_BACKOFF, plafonné à
        HEALTH_POLL_MAX_SECONDS).
        Lève TimeoutError si le serveur ne répond pas dans le délai configuré.
        Lève RuntimeError si le processus meurt avant d'être prêt.

        Le message d'exception est relayé tel quel au client par proxy.py :
        il ne doit donc contenir NI stderr brut, NI chemin de fichier, NI URL
        interne (SEC — fuite d'infra au client, audit 2026-08-28). Le tail
        stderr complet part au journal serveur via log.error. Seul marqueur
        conservé dans le message : « out of memory » quand le stderr l'indique,
        pour que LocalModelManager._is_load_capacity_error déclenche sa retry
        après éviction réelle.
        """
        url = self.llama_url("/health")
        timeout = self._model.load_timeout_seconds or settings.model_load_timeout_seconds
        deadline = time.monotonic() + timeout

        # trust_env=False : la sonde vise 127.0.0.1 et ne doit jamais passer par
        # un proxy d'environnement (HTTP_PROXY/ALL_PROXY lus par httpx). Derrière
        # un proxy campus, la sonde partait vers le proxy, qui ne peut pas
        # joindre le loopback de la gateway : tout chargement finissait en
        # timeout alors que le serveur était prêt.
        interval = HEALTH_POLL_INITIAL_SECONDS
        async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
            while time.monotonic() < deadline:
                if self._process and self._process.returncode is not None:
                    # Laisser _drain_stream vider les pipes avant de lire le tail
                    await asyncio.sleep(0.15)
                    tail = list(self._stderr_tail)
                    tail_text = "\n  ".join(tail) if tail else "(aucune sortie capturée)"
                    hint = exit_signal_hint(self._process.returncode)
                    log.error(
                        "llama-server '%s' mort (%s)%s — tail stderr complet :\n  %s",
                        self._model.id,
                        describe_exit(self._process.returncode),
                        f". Cause probable : {hint}" if hint else "",
                        tail_text,
                    )
                    raise build_load_failure(
                        self._model.id, self._process.returncode, tail
                    )

                try:
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        data = resp.json()
                        if data.get("status") in ("ok", "no slot available"):
                            return
                except (httpx.ConnectError, httpx.TimeoutException, httpx.ReadError):
                    pass

                # Jamais au-delà de l'échéance : le timeout de santé reste exact.
                remaining = max(0.0, deadline - time.monotonic())
                signal = self._loaded_signal
                if signal is not None and signal.is_set():
                    # « model loaded » déjà lu : /health passe à « ok » dans
                    # l'instant. Sonde courte, sans croissance.
                    await _health_poll_sleep(min(HEALTH_POLL_INITIAL_SECONDS, remaining))
                    continue
                pause = min(interval, remaining)
                if signal is None:
                    await _health_poll_sleep(pause)
                else:
                    await _wait_signal(signal, pause)
                interval = min(interval * HEALTH_POLL_BACKOFF, HEALTH_POLL_MAX_SECONDS)

        log.error(
            "llama-server '%s' injoignable sur %s après %ds (timeout de santé).",
            self._model.id,
            url,
            timeout,
        )
        raise TimeoutError(
            f"Le modèle '{self._model.id}' n'a pas répondu dans les {timeout}s "
            f"imparties."
        )

    # ── Déchargement ──────────────────────────────────────────────────────────

    async def unload(self, reason: str = "manuel") -> None:
        """
        Termine llama-server et libère 100% de la VRAM GPU.
        Idempotent : sans effet si déjà UNLOADED.
        Appelle le callback on_unload après déchargement complet.
        """
        async with self._state_lock:
            if self._state in (ModelState.UNLOADED, ModelState.UNLOADING):
                return
            self._state = ModelState.UNLOADING

        log.info("Déchargement du modèle '%s' (%s)…", self._model.id, reason)

        # Annuler la task de chargement si un unload() survient pendant LOADING :
        # sans ça elle continuerait de poller /health sur un port mort jusqu'au
        # timeout complet. Jamais la tâche courante (symétrique à _idle_task).
        if (
            self._load_task
            and not self._load_task.done()
            and self._load_task is not asyncio.current_task()
        ):
            self._load_task.cancel()
            try:
                await self._load_task
            except asyncio.CancelledError:
                pass
            self._load_task = None
            # Débloquer tout waiter d'ensure_loaded : si la task de chargement est
            # annulée avant d'avoir commencé à s'exécuter, son bloc finally
            # (event.set) peut ne jamais tourner et les waiters resteraient bloqués
            # jusqu'au timeout. On garantit ici le réveil (l'état UNLOADED fera que
            # la requête repassera par ensure_loaded → rechargement).
            if self._ready_event is not None:
                self._ready_event.set()
            # Même garantie pour la phase d'attestation : un waiter bloqué sur
            # attestation_done ne doit pas attendre le budget complet si la task
            # a été annulée avant même de s'exécuter (finally jamais atteint).
            if self._attestation_done is not None:
                self._attestation_done.set()

        # Annuler le moniteur d'inactivité, SAUF si on EST dans cette tâche
        # (unload déclenché par _idle_monitor lui-même) : s'auto-cancel+await
        # lèverait une erreur asyncio. Dans ce cas, on laisse la tâche courante
        # se terminer naturellement après le return de unload().
        if (
            self._idle_task
            and not self._idle_task.done()
            and self._idle_task is not asyncio.current_task()
        ):
            self._idle_task.cancel()
            try:
                await self._idle_task
            except asyncio.CancelledError:
                pass
            self._idle_task = None

        await self._kill_process()

        async with self._state_lock:
            self._state = ModelState.UNLOADED

        log.info(
            "Modèle '%s' déchargé — port %d libéré. "
            "Vérifier avec : nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
            self._model.id,
            self._port,
        )

        # Notifier ModelManager pour qu'il retourne le port au pool et nettoie son état
        if self._on_unload:
            self._on_unload(self._model.id)

    async def _kill_process(self) -> None:
        """SIGTERM → attente 10s → SIGKILL. Opère sur le process group entier."""
        if not self._process or self._process.returncode is not None:
            self._process = None
            return

        pid = self._process.pid
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            self._process = None
            return

        try:
            log.debug("SIGTERM → process group %d (modèle '%s')", pgid, self._model.id)
            os.killpg(pgid, signal.SIGTERM)

            try:
                await wait_for(self._process.wait(), timeout=10.0)
                log.debug("llama-server '%s' terminé proprement (PID %d)", self._model.id, pid)
            except asyncio.TimeoutError:
                log.warning("SIGTERM ignoré, SIGKILL → '%s' PID %d", self._model.id, pid)
                os.killpg(pgid, signal.SIGKILL)
                await self._reap_after_kill(self._process, pid)

        except ProcessLookupError:
            pass

        self._process = None

    async def _reap_after_kill(
        self, process: asyncio.subprocess.Process, pid: int
    ) -> None:
        """
        Attend le reap après SIGKILL, sans dépendre du drainage des pipes.

        Sur Python < 3.13, `Process.wait()` d'asyncio ne rend qu'une fois les pipes
        refermés, pas seulement le processus mort. Si le drainage a été interrompu (tâche
        annulée, erreur de transport), le pipe garde son tampon et `wait()`
        bloque pour toujours : le modèle reste en UNLOADING et son éviction LRU
        bloque les autres chargements sous le verrou de capacité. L'attente est donc
        bornée : un second `wait()` rend dès que le code de retour est connu. Les
        transports sont fermés pour rendre leurs descripteurs — le processus est
        déjà mort, perdre la fin de son journal est sans conséquence.
        """
        try:
            await wait_for(process.wait(), timeout=REAP_WAIT_SECONDS)
            log.debug("llama-server tué (PID %d)", pid)
            return
        except asyncio.TimeoutError:
            log.error(
                "SIGKILL envoyé mais le reap de llama-server (PID %d) ne rend "
                "pas : fermeture forcée des pipes pour libérer l'éviction.",
                pid,
            )
        for stream in (process.stdout, process.stderr):
            transport = getattr(stream, "_transport", None) if stream is not None else None
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass
        try:
            await wait_for(process.wait(), timeout=5.0)
        except Exception:
            log.critical(
                "Reap de llama-server (PID %d) toujours bloqué après fermeture "
                "des pipes : état du sous-processus abandonné.",
                pid,
            )

    # ── Moniteur d'inactivité ─────────────────────────────────────────────────

    async def _idle_monitor(self) -> None:
        """
        Watchdog background : détecte toujours les crashs du sous-processus.
        Si idle_unload_enabled=True, décharge aussi le modèle après inactivité.

        Le node-agent met idle_unload_enabled=False : le trafic d'inférence va
        directement de l'orchestrateur vers llama-server, donc l'agent ne peut
        pas déduire l'inactivité depuis ses propres compteurs pin/unpin.
        """
        interval = settings.idle_check_interval_seconds
        # Réglage du modèle s'il existe (0 = jamais déchargé pour inactivité),
        # sinon le réglage global. `is not None` : 0 est une valeur valide.
        model_timeout = getattr(self._model, "idle_timeout_seconds", None)
        never_idle_unload = model_timeout == 0
        timeout = (
            settings.idle_timeout_seconds if model_timeout is None else model_timeout
        )

        log.debug(
            "Moniteur d'inactivité '%s' démarré (timeout=%ds, check=%ds)",
            self._model.id, timeout, interval,
        )

        while True:
            await asyncio.sleep(interval)

            if self._state != ModelState.READY:
                break

            # Détection de crash : si llama-server meurt en état READY (CUDA OOM,
            # segfault…), sa VRAM reste comptée (state READY) et bloque le budget,
            # forçant des évictions LRU inutiles ailleurs. On transitionne alors
            # vers UNLOADED pour libérer le port et le budget. On NE fait PAS
            # unload() ici : elle cancel+await self._idle_task, or on EST dans
            # cette tâche → auto-annulation. On utilise un nettoyage dédié.
            # Un process qui a tourné puis est mort a un returncode non nul ;
            # on ne considère PAS _process is None comme un crash (cet état
            # n'existe pas pour un vrai modèle READY et casserait des invariants).
            if self._process is not None and self._process.returncode is not None:
                await self._mark_crashed()
                break

            # En cluster, conserver uniquement le watchdog de crash. Une
            # éviction idle décidée ici serait aveugle au trafic direct et
            # pourrait tuer un stream en cours.
            if not self._idle_unload_enabled:
                continue

            # Réglage du modèle à 0 : jamais déchargé pour inactivité (l'éviction
            # LRU s'applique toujours). Le crash reste surveillé, d'où le `continue`.
            if never_idle_unload:
                continue

            # INVARIANT : un modèle avec des requêtes actives ne doit jamais être
            # déchargé. Un stream plus long qu'idle_timeout ne rafraîchit
            # _last_request_time qu'à son admission — sans ce garde-fou, le
            # moniteur tuerait llama-server en plein milieu de la génération.
            if self.is_pinned:
                continue

            idle_for = time.monotonic() - self._last_request_time
            log.debug("'%s' idle depuis %.0fs / %ds", self._model.id, idle_for, timeout)

            if idle_for >= timeout:
                log.info(
                    "Inactivité détectée sur '%s' (%.0fs sans requête) — déchargement.",
                    self._model.id, idle_for,
                )
                self._emit_event("idle_unloaded", {"idle_seconds": round(idle_for, 1)})
                await self.unload(reason=f"inactivité ({idle_for:.0f}s)")
                break

    async def reap_if_crashed(self) -> bool:
        """
        Constate un crash de llama-server sans attendre le watchdog.

        Retourne True si ce manager vient d'être marqué UNLOADED (port rendu
        via on_unload) : l'appelant doit alors recharger un manager neuf.
        """
        if not self.process_exited:
            return False
        # Laisser _drain_stream vider les pipes : le tail explique le crash.
        await asyncio.sleep(0.15)
        return await self._mark_crashed()

    async def _mark_crashed(self) -> bool:
        """
        Nettoyage dédié au crash de llama-server détecté en état READY.
        N'annule PAS la tâche courante (contrairement à unload()) : il est
        appelé DEPUIS _idle_monitor (donc self._idle_task). Libère le port
        (on_unload) et signale le changement de capacité (on_capacity_change).

        Idempotent : le watchdog et une requête (reap_if_crashed) peuvent
        constater le même crash ; seul le premier nettoie et journalise.
        """
        async with self._state_lock:
            if not self.process_exited:
                return False
            returncode = self._process.returncode
            self._state = ModelState.UNLOADED
            self._process = None

        tail = list(self._stderr_tail)
        tail_text = "\n  ".join(tail) if tail else "(aucune sortie capturée)"
        self.last_crash_returncode = returncode
        self.last_crash_diagnostic = load_failure_diagnostic(tail)
        hint = exit_signal_hint(returncode)
        log.error(
            "llama-server '%s' a crashé en état READY (%s) — VRAM libérée, "
            "modèle marqué UNLOADED.%s\nStderr (dernières %d lignes) :\n  %s",
            self._model.id, describe_exit(returncode),
            f" Cause probable : {hint}." if hint else "",
            len(tail), tail_text,
        )

        self._emit_event("crashed", {
            "returncode": returncode, "diagnostic": self.last_crash_diagnostic,
        })
        if self._on_unload:
            self._on_unload(self._model.id)
        if self._on_capacity_change:
            self._on_capacity_change()
        return True

    def _emit_event(self, kind: str, data: dict) -> None:
        """Transmet un événement au gestionnaire ; jamais bloquant ni fatal."""
        if self.on_event is None:
            return
        try:
            self.on_event(kind, data)
        except Exception:  # noqa: BLE001 — un journal ne casse jamais le cycle de vie
            log.exception("Événement '%s' de '%s' non transmis", kind, self._model.id)

    def _store_load_report(self, parser: LoadReportParser) -> None:
        """Conserve le relevé mémoire du chargement (voir `load_report`)."""
        report = parser.report()
        if report is None:
            return
        model_dict = self._model.to_dict() if hasattr(self._model, "to_dict") else {}
        load_report.remember(
            self._model.id,
            report,
            llama_params=model_dict.get("llama_params"),
            speculative=model_dict.get("speculative"),
            measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    # ── Statut ────────────────────────────────────────────────────────────────

    def status(self) -> dict:
        """Retourne un dict de statut pour l'endpoint /admin/status."""
        model_dict = self._model.to_dict() if hasattr(self._model, "to_dict") else {}
        return {
            "id": self._model.id,
            "description": self._model.description,
            "enabled": self._model.enabled,
            "vram_gb": self._model.vram_gb,
            "capabilities": self._model.capabilities,
            "state": self._state.value,
            "path": str(self._model.path),
            "pid": self._process.pid if self._process else None,
            "port": self._port,
            "uptime_seconds": self.uptime_seconds,
            "idle_seconds": round(self.idle_seconds, 1) if self._last_request_time else None,
            "last_load_seconds": (
                round(self._last_load_seconds, 2)
                if self._last_load_seconds is not None
                else None
            ),
            "active_requests": self._active_requests,
            "llama_params": model_dict.get("llama_params"),
            "speculative": model_dict.get("speculative"),
            "mmproj_path": str(self._model.mmproj_path) if getattr(self._model, "mmproj_path", None) else None,
            "load_timeout_seconds": getattr(self._model, "load_timeout_seconds", None),
            "sha256_configured": bool(getattr(self._model, "sha256", None)),
        }
