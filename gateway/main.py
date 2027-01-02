"""
Point d'entrée FastAPI — Inference Gateway UPPA L40S.

Lancement (développement) :
    uvicorn main:app --host 127.0.0.1 --port 8000 --reload

Lancement (production via systemd) :
    uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --loop uvloop
"""
from __future__ import annotations

import logging
import logging.config
import secrets
import time
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.datastructures import URL, Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

import database as db
from admin import router as admin_router
from advisor_api import router as advisor_router
from auth import get_current_user
from background import drain_pending
from config import SECRET_MIN_LENGTH, settings
import config_cards_api
import events_api
import insights_api
import live_stats
from hub_pull import hub_pull_runner
from integrity import attest_model_artifacts
from llama_version import enforce_llama_min_build
from metrics import router as metrics_router
import perf_api
import runtime_api
import telemetry_api
from perf_scheduler import scheduler as autotune_scheduler
from model_manager import model_manager
from model_registry import IntegrityError
from proxy import (
    aclose_http_client,
    init_http_client,
    model_response,
    models_response,
    proxy_request,
)
from rate_limiter import check_rate_limit, in_flight_tokens
from readiness import caller_is_privileged, evaluate_readiness
from request_context import REQUEST_ID_HEADER, resolve_request_id, set_request_id
from schemas import AccountResponse
from telemetry_collector import collector as telemetry_collector
from version import VERSION

# Alias conservé pour les intégrations et tests qui instrumentaient l'ancien
# point d'entrée de l'attestation du GGUF principal. Le comportement inclut
# désormais le projecteur requis par les modèles vision.
attest_gguf = attest_model_artifacts

# ── Logging ───────────────────────────────────────────────────────────────────

logging.config.dictConfig({
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
        },
    },
    "root": {
        "level": "INFO",
        "handlers": ["console"],
    },
    "loggers": {
        "llama-server": {"level": "WARNING"},
        "httpx": {"level": "WARNING"},
        "uvicorn.access": {"level": "INFO"},
    },
})

log = logging.getLogger(__name__)


# ── Validation du runtime d'inférence ─────────────────────────────────────────

async def _validate_inference_runtime(enabled_models) -> None:
    """
    Valide les artefacts qui exécutent réellement l'inférence sur CET hôte.

    En mode local, la gateway possède le binaire llama-server et les GGUF : elle
    applique donc les garde-fous de version et d'intégrité avant d'accepter du
    trafic. En mode cluster, l'orchestrateur ne doit pas exiger que ces fichiers
    existent localement : chaque node-agent applique les mêmes contrôles au
    chargement, sur le nœud qui possède effectivement le binaire et les modèles.

    Le hachage SHA-256 est hors event loop (asyncio.to_thread via attest_gguf)
    et alimente le cache attesté partagé avec la vérification pré-chargement
    (ServerManager._verify_artifact_integrity) : un GGUF inchangé n'est
    normalement haché qu'une fois par processus, tant que son entrée reste
    dans le cache borné ; toute mutation ultérieure est re-vérifiée au
    chargement (SEC-ART-001).
    """
    if settings.cluster_mode == "cluster":
        log.info(
            "Mode cluster : validation llama-server/GGUF déléguée aux node-agents."
        )
        return

    ok = await enforce_llama_min_build(
        settings.llama_server_bin, settings.llama_server_min_build
    )
    if not ok:
        raise RuntimeError(
            "llama-server ne satisfait pas LLAMA_SERVER_MIN_BUILD — "
            "démarrage refusé (binaire potentiellement vulnérable)."
        )


async def _attest_startup_artifacts(enabled_models) -> None:
    """
    Pré-hache en tâche de fond les GGUF à empreinte déclarée (mode local).

    Hors du chemin de démarrage : hacher des centaines de Go à froid prend
    plusieurs minutes, et uvicorn n'ouvre son port qu'après le lifespan — la
    sonde /ready de `update.sh` expirait donc au premier redémarrage. Aucun
    artefact n'est servi sans attestation : chaque chargement reste fail-closed
    (`ServerManager._verify_artifact_integrity`). Cette passe détecte tôt un
    fichier altéré et alimente le cache partagé, le chargement ne re-hache pas.
    """
    if settings.cluster_mode == "cluster":
        return
    for model in enabled_models:
        spec = getattr(model, "speculative", None)
        has_draft_sha = spec is not None and getattr(spec, "draft_sha256", None) is not None
        if (
            getattr(model, "sha256", None) is None
            and "vision" not in (getattr(model, "capabilities", ()) or ())
            and not has_draft_sha
        ):
            continue
        try:
            await attest_gguf(model)
            log.info("Intégrité des artefacts vérifiée : %s", model.id)
        except IntegrityError as exc:
            # Ce modèle seul sera refusé à chaque chargement ; les autres servent.
            log.critical("Intégrité GGUF compromise : %s", exc)


# ── Lifespan ──────────────────────────────────────────────────────────────────

_RETENTION_INTERVAL_SECONDS = 24 * 3600
_retention_task: asyncio.Task | None = None
# Préchargement des modèles de PRELOAD_MODELS (mode local), annulé à l'arrêt.
_preload_task: asyncio.Task | None = None
# Pré-hachage des GGUF au démarrage (mode local), annulé à l'arrêt.
_attest_task: asyncio.Task | None = None


def _start_preload() -> asyncio.Task | None:
    """
    Lance le préchargement en tâche de fond : la gateway sert déjà pendant
    qu'il tourne, et une requête sur un modèle en cours de chargement attend
    ce chargement au lieu d'en lancer un second.
    """
    wanted = list(settings.preload_models)
    if not wanted:
        return None
    preload = getattr(model_manager, "preload_models", None)
    if preload is None:
        log.warning(
            "PRELOAD_MODELS ignoré en mode %s : les modèles distants sont "
            "conservés par les nœuds à travers un redémarrage.",
            settings.cluster_mode,
        )
        return None
    log.info("Préchargement en arrière-plan : %s", ", ".join(wanted))
    return asyncio.create_task(preload(wanted), name="preload-models")


async def _retention_loop() -> None:
    """
    Boucle de rétention RGPD : une passe immédiate, puis toutes les 24 h.

    Supprime les entrées `usage_log` au-delà de USAGE_RETENTION_DAYS (0 =
    désactivé) et borne les sauvegardes `*.pre-migration.*.bak` à
    MIGRATION_BACKUPS_TO_KEEP — sans quoi une copie des données personnelles
    survivait indéfiniment à `anonymize_user` (DEC-001). Un échec n'est jamais
    fatal : la passe suivante retentera.
    """
    while True:
        try:
            counts = await db.run_retention_pass(
                settings.usage_retention_days,
                settings.migration_backups_to_keep,
                settings.telemetry_retention_days,
            )
            if any(counts.values()):
                log.info(
                    "Rétention : %d entrée(s) usage_log, %d refus agrégé(s) et "
                    "%d relevé(s) de télémétrie supprimé(s), %d sauvegarde(s) "
                    "pre-migration purgée(s).",
                    counts["usage_deleted"],
                    counts["refusals_deleted"],
                    counts["telemetry_deleted"],
                    counts["backups_purged"],
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Passe de rétention RGPD échouée (reprise dans 24 h).")
        await asyncio.sleep(_RETENTION_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialisation au démarrage, nettoyage à l'arrêt."""
    log.info("=== LLM Gateway UPPA démarrage ===")

    # Vérification des secrets — fail-closed côté routes, alerte côté logs.
    if settings.admin_secret_is_placeholder():
        log.critical(
            "ADMIN_SECRET non configuré (vide ou CHANGE_ME_*) — les routes /admin "
            "sont DÉSACTIVÉES tant qu'un secret fort n'est pas défini."
        )
    elif settings.admin_secret_is_weak():
        # Secret non-placeholder mais trivial (« password ») : même fail-closed
        # que le placeholder. La longueur est loguée, jamais la valeur.
        log.critical(
            "ADMIN_SECRET trop faible (%d caractères ; %d minimum) — les routes "
            "/admin sont DÉSACTIVÉES tant qu'un secret fort n'est pas défini.",
            len(settings.admin_secret),
            SECRET_MIN_LENGTH,
        )
    if settings.cluster_mode == "local" and settings.internal_api_key_is_weak():
        # Clé absente, laissée à l'exemple ou trop courte (< SECRET_MIN_LENGTH,
        # SEC-019) : plutôt que de démarrer avec une constante publiée dans le
        # code source ou une clé devinable, on en tire une aléatoire pour ce
        # processus. Les llama-server du pool reçoivent la valeur tirée
        # (`build_child_env`) et la gateway la présente (`auth_headers`), donc
        # le canal gateway ↔ backend reste fermé.
        #
        # Fail-closed serait plus strict, mais casserait les déploiements
        # manuels documentés (`uvicorn main:app`) pour un risque qui n'existe
        # qu'en loopback : la clé aléatoire supprime le risque sans bloquer. Le
        # mode local n'adopte jamais un llama-server d'une instance précédente,
        # remplacer la clé ne coupe donc rien de ce que ce processus sert.
        # En mode cluster, la clé doit rester partagée avec les node-agents :
        # elle n'est jamais générée ici, et `_build_manager` refuse un
        # AGENT_SECRET faible côté nœuds.
        if settings.internal_api_key_is_placeholder():
            raison = "non configurée (vide ou CHANGE_ME_*)"
        else:
            # La longueur est loguée, jamais la valeur.
            raison = (
                f"trop courte ({len(settings.internal_api_key)} caractères ; "
                f"{SECRET_MIN_LENGTH} minimum)"
            )
        settings.internal_api_key = secrets.token_urlsafe(32)
        settings.mark_internal_api_key_generated()
        log.warning(
            "INTERNAL_API_KEY %s — une clé aléatoire a été générée pour ce "
            "processus ; elle change à chaque démarrage. Définissez dans "
            "l'environnement une INTERNAL_API_KEY d'au moins %d caractères "
            "pour une configuration durable.",
            raison,
            SECRET_MIN_LENGTH,
        )

    # Afficher le registre des modèles et le budget VRAM
    registry = model_manager.registry
    all_models = registry.list_all()
    enabled_models = registry.list_enabled()
    log.info(
        "Registre : %d modèle(s) total, %d activé(s) — config : %s",
        len(all_models), len(enabled_models), settings.models_config_path,
    )
    for model in all_models:
        status = "ACTIVÉ " if model.enabled else "désactivé"
        log.info(
            "  [%s] %s — %.1f GB VRAM — %s",
            status, model.id, model.vram_gb, model.path,
        )

    if settings.cluster_mode == "local":
        budget = settings.effective_vram_budget_gb()
        log.info(
            "Budget VRAM : %.1f GB total — %.1f GB overhead — %.0f%% marge "
            "→ %.1f GB net disponible",
            settings.total_vram_gb,
            settings.vram_overhead_gb,
            settings.vram_safety_margin * 100,
            budget,
        )
        log.info(
            "Pool de ports : %d-%d (%d modèles max simultanés)",
            settings.base_llama_port,
            settings.base_llama_port + settings.max_loaded_models - 1,
            settings.max_loaded_models,
        )
        log.info("Idle timeout  : %ds", settings.idle_timeout_seconds)
    else:
        log.info(
            "Capacité cluster : budgets VRAM et ports lus dynamiquement depuis "
            "les node-agents; les paramètres GPU locaux sont ignorés."
        )

    # ── Garde-fou supply-chain : version du binaire llama-server ──────────────
    # Inerte tant que LLAMA_SERVER_MIN_BUILD=0 (défaut) : en test/CI il n'y a
    # aucun binaire llama-server réel, la sonde se contente d'un avertissement et
    # le démarrage continue. Dès qu'un plancher est exigé, la politique est
    # FAIL-CLOSED (SEC-009) : build lu inférieur au plancher OU version illisible
    # → refus. Même sémantique que `doctor`, quel que soit le chemin de démarrage.
    # En local, ces artefacts vivent sur la gateway. En cluster, ils vivent sur
    # les nœuds et sont validés par le node-agent au moment du chargement.
    await _validate_inference_runtime(enabled_models)

    await db.init_db()
    # Connexions SQLite partagées du chemin chaud (auth, quota, usage) : une
    # ouverture ici plutôt qu'à la première requête, fermées au shutdown.
    await db.open_shared_db()
    log.info("Base de données initialisée : %s", settings.db_path)
    # Mesures de performance et relevés mémoire : réhydratés depuis SQLite,
    # puis persistés à chaque nouvelle mesure (ADV-002).
    await perf_api.start_persistence()
    # Journal des événements de modèle : résumé des incidents non acquittés
    # réhydraté, puis chaque événement persisté en tâche de fond.
    await events_api.start_persistence()

    # ── Rétention RGPD (usage_log + sauvegardes pre-migration) ────────────────
    # Une passe au démarrage (borne aussi les fichiers hérités d'avant ce
    # correctif), puis toutes les 24 h. Suppression seule : jamais de VACUUM
    # sous trafic. 0 désactive la rétention usage_log.
    global _retention_task
    _retention_task = asyncio.create_task(_retention_loop(), name="rgpd-retention")
    # Auto-tune planifié (opt-in, mode local) : lance le labo en heure calme.
    autotune_scheduler.start()

    log.info("Mode déploiement : CLUSTER_MODE=%s", settings.cluster_mode)
    await model_manager.start_health_monitor()

    # ── Robustesse cycle de vie (mode local uniquement) ───────────────────────
    # Détection best-effort des llama-server orphelins tenant un port du pool
    # (survivants d'un crash gateway). LOG seulement par défaut — ne tue rien.
    # En test (ports libres) : aucune détection, retour immédiat.
    if hasattr(model_manager, "detect_orphan_ports"):
        try:
            await model_manager.detect_orphan_ports()
        except Exception as exc:  # best-effort — jamais fatal au démarrage
            log.warning("Détection des orphelins au démarrage ignorée : %s", exc)

    # Réconciliation VRAM périodique (nvidia-smi) — inerte sans GPU/nvidia-smi.
    if hasattr(model_manager, "start_vram_reconcile"):
        try:
            await model_manager.start_vram_reconcile()
        except Exception as exc:
            log.warning("Réconciliation VRAM non démarrée (non fatal) : %s", exc)

    # Client HTTP partagé vers les llama-server (chemin chaud d'inférence).
    # Créé une fois ici, réutilisé par toutes les requêtes proxy (keep-alive),
    # fermé au shutdown. Jamais recréé par requête.
    init_http_client()
    # Refus agrégés (écriture périodique) et collecteur de télémétrie : après
    # la base et le gestionnaire de modèles, dont ils dépendent.
    live_stats.start()
    telemetry_collector.start()

    global _preload_task, _attest_task
    _attest_task = asyncio.create_task(
        _attest_startup_artifacts(enabled_models), name="startup-attestation"
    )
    _preload_task = _start_preload()

    yield

    # Le hachage en vol est shieldé (integrity.attest_file) : l'annulation rend
    # la main sans attendre la fin du fichier en cours.
    _attest_task.cancel()
    try:
        await _attest_task
    except asyncio.CancelledError:
        pass
    _attest_task = None
    if _preload_task is not None:
        # Avant le déchargement : on n'attend pas la fin d'un préchargement. Le
        # chargement en cours vit dans la tâche de son ServerManager ;
        # `model_manager.shutdown()` ci-dessous le décharge comme les autres.
        _preload_task.cancel()
        try:
            await _preload_task
        except asyncio.CancelledError:
            pass
        _preload_task = None

    # Avant le déchargement : le collecteur ne sonde plus un llama-server en
    # cours d'arrêt.
    await telemetry_collector.stop()
    telemetry_api.clear_cache()

    # Un téléchargement Hugging Face en cours tourne dans un thread : il
    # s'arrête au bloc suivant et garde son partiel pour une reprise.
    hub_pull_runner.shutdown()
    # L'ordonnanceur s'arrête avant le labo : il ne relance rien pendant l'arrêt.
    await autotune_scheduler.stop()
    # Une mesure en cours est interrompue avant le déchargement des modèles :
    # le labo rend sa réservation, sans recharger le modèle.
    await perf_api.stop_measurements()
    if _retention_task is not None:
        _retention_task.cancel()
        try:
            await _retention_task
        except asyncio.CancelledError:
            pass
        _retention_task = None

    if settings.cluster_mode == "cluster":
        log.info(
            "Arrêt de l'orchestrateur — modèles distants préservés pour le "
            "redémarrage et la réconciliation."
        )
    else:
        log.info("Arrêt de la gateway — déchargement de tous les modèles locaux…")
    await model_manager.shutdown()
    # Flush borné des tâches fire-and-forget (lignes d'usage planifiées juste
    # avant le SIGTERM) : après le déchargement des modèles, avant la fermeture
    # du client HTTP et de la DB, sinon les dernières lignes d'usage sont
    # perdues au redémarrage. Les tâches restantes ne sont pas annulées.
    remaining = await drain_pending(settings.shutdown_background_flush_seconds)
    if remaining:
        log.info("Flush des tâches d'arrière-plan : %d encore en cours.", remaining)
    await live_stats.stop()
    perf_api.detach_persistence()
    events_api.detach_persistence()
    # Après le flush : les dernières lignes d'usage passent par la connexion
    # partagée d'écriture.
    await db.close_shared_db()
    await aclose_http_client()
    log.info("=== LLM Gateway UPPA arrêt propre ===")


# ── Application ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="LLM Inference Gateway UPPA",
    description=(
        "Inference gateway souverain du cluster EVA (hébergé à l'UPPA). "
        "Compatible API OpenAI. Multi-modèles avec gestion VRAM automatique. "
        "Accès réservé aux membres authentifiés."
    ),
    version=VERSION,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

app.add_middleware(
    CORSMiddleware,
    # Configurable via CORS_ALLOW_ORIGINS (liste séparée par des virgules).
    # En production, restreindre aux domaines clients connus.
    allow_origins=settings.cors_allow_origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
    max_age=600,
)

app.include_router(admin_router)
app.include_router(advisor_router)
app.include_router(events_api.router)
app.include_router(perf_api.router)
app.include_router(config_cards_api.router)
app.include_router(runtime_api.router)
app.include_router(metrics_router)
app.include_router(telemetry_api.router)
app.include_router(insights_api.router)


# ── Middleware de logging des requêtes ────────────────────────────────────────

# Routes dont le chemin porte un nom d'utilisateur : `/admin/users/<username>`
# et `/admin/users/<username>/keys`. Le nom est une donnée personnelle, et
# l'anonymisation RGPD (COR-002) serait vaine si le journal d'accès en gardait
# une copie — c'est aussi une exigence explicite de la Definition of Done
# (« aucune donnée sensible n'est journalisée »). Le segment est donc remplacé
# avant écriture, sans masquer la route elle-même, qui reste exploitable.
_USER_PATH_PREFIX = "/admin/users/"


# Paramètres de requête dont la VALEUR peut rester lisible : structurels,
# jamais personnels. Tout le reste est rédigé (SEC-010). La liste est une
# autorisation explicite, pas une interdiction : un paramètre ajouté demain est
# rédigé par défaut, et c'est le bon sens de la faute. `GET /admin/usage`
# accepte `username`, employé par `deploy/smoke_test.sh` — le nom y est celui
# d'un compte technique, mais un opérateur qui interroge la route avec un vrai nom écrirait
# ce nom au journal, ce que SEC-008 interdit.
_LOGGABLE_QUERY_PARAMS = frozenset({
    "from_date", "to_date", "limit", "force", "period",
})

_REDACTED = "<redacted>"


def _redact_path(path: str) -> str:
    """
    Remplace un nom d'utilisateur présent dans le chemin par `<redacted>`.

    Conserve la forme de la route (méthode, ressource, sous-ressource) pour que
    le journal reste utile au diagnostic, sans conserver l'identifiant.
    """
    if not path.startswith(_USER_PATH_PREFIX):
        return path
    remainder = path[len(_USER_PATH_PREFIX):]
    if not remainder:
        return path
    # Seul le premier segment est un nom ; le reste (`/keys`) est structurel.
    _, sep, tail = remainder.partition("/")
    return f"{_USER_PATH_PREFIX}<redacted>{sep}{tail}"


def _redact_query(query: str) -> str:
    """
    Rédige la valeur de tout paramètre qui n'est pas explicitement structurel.

    Les NOMS de paramètres sont conservés : ils décrivent la forme de l'appel et
    n'identifient personne. Seules les valeurs disparaissent, sauf autorisation
    explicite dans `_LOGGABLE_QUERY_PARAMS`.
    """
    if not query:
        return query
    morceaux: list[str] = []
    for paire in query.split("&"):
        if not paire:
            continue
        nom, sep, _valeur = paire.partition("=")
        if not sep:
            # Paramètre sans valeur : le nom seul ne porte pas de donnée.
            morceaux.append(nom)
        elif nom.lower() in _LOGGABLE_QUERY_PARAMS:
            morceaux.append(paire)
        else:
            morceaux.append(f"{nom}={_REDACTED}")
    return "&".join(morceaux)


def _redact_target(target: str) -> str:
    """
    Rédige une cible complète « chemin[?requête] », telle qu'un journal d'accès l'écrit.

    `_redact_path` seul ne suffisait pas : le journal d'accès d'uvicorn écrit
    `get_path_with_query_string(scope)`, donc chemin ET requête (SEC-010).
    """
    chemin, sep, requete = target.partition("?")
    if not sep:
        return _redact_path(chemin)
    return f"{_redact_path(chemin)}?{_redact_query(requete)}"


class _UvicornAccessRedactor(logging.Filter):
    """
    Rédige la cible dans le journal d'accès d'uvicorn (SEC-010).

    Le middleware ci-dessous ne journalise que `request.url.path` : la requête
    n'y a jamais transité. Mais uvicorn tient SON propre journal d'accès —
    `--access-log` est actif dans les deux unités systemd — et il écrit
    `'%s - "%s %s HTTP/%s" %d'` où le troisième argument est
    `get_path_with_query_string(scope)` : chemin **et** query string, sans
    rédaction. `GET /admin/users/<username>` comme `GET /admin/usage?username=…`
    atterrissaient donc en clair dans journald, ce qui vidait `_redact_path` de
    son sens en production.

    Un filtre est le bon point d'accroche : il s'applique à tout handler du
    logger, ne dépend pas du format, et ne peut pas être contourné par un
    changement de configuration côté uvicorn. Il ne lève jamais — un journal ne
    doit pas casser une requête.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5 and isinstance(args[2], str):
            record.args = (args[0], args[1], _redact_target(args[2]), args[3], args[4])
        return True


def install_access_log_redaction() -> None:
    """Pose le filtre de rédaction sur `uvicorn.access`, une seule fois."""
    logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _UvicornAccessRedactor) for f in logger.filters):
        logger.addFilter(_UvicornAccessRedactor())


install_access_log_redaction()


_DASHBOARD_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; base-uri 'none'; connect-src 'self'; "
        "font-src 'self'; form-action 'self'; frame-ancestors 'none'; "
        "img-src 'self' data:; object-src 'none'; "
        "script-src 'self'; style-src 'self'"
    ),
    "Permissions-Policy": "camera=(), geolocation=(), microphone=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}

_ADMIN_UI_ROOT = (Path(__file__).parent / "static" / "admin").resolve()


class RequestLogMiddleware:
    """
    Journal d'accès de la gateway et propagation de l'identifiant de requête.

    L'identifiant est posé ICI, avant toute route : il couvre aussi les routes
    admin et les réponses d'erreur, qui ne passent pas par `proxy_request`. Il
    repart systématiquement dans l'en-tête de réponse, y compris sur une
    erreur — c'est précisément le cas où l'utilisateur a besoin de pouvoir
    citer un identifiant.

    Middleware ASGI pur, et non `@app.middleware("http")` : ce dernier
    (`BaseHTTPMiddleware`) exécute la route dans une tâche séparée et fait
    transiter CHAQUE chunk d'une réponse par un canal mémoire anyio, soit un
    changement de tâche par token streamé. Ici, la réponse passe directement ;
    seul le message `http.response.start` est retouché (en-tête, journal).
    `receive` est celui d'uvicorn : `proxy._wait_for_disconnect` y lit
    `http.disconnect` sans intermédiaire.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = resolve_request_id(Headers(scope=scope).get(REQUEST_ID_HEADER))
        set_request_id(request_id)
        start = time.monotonic()

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                # Posé avant le départ des en-têtes, y compris pour une
                # StreamingResponse dont le générateur n'a pas encore démarré.
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
                _log_access(scope, message["status"], start, request_id)
            await send(message)

        await self.app(scope, receive, send_with_request_id)


_SILENT_PATHS = ("/health", "/v1/models")
# Interrogées en boucle par la console ouverte.
_SILENT_PREFIXES = ("/admin/metrics", "/admin/telemetry")


def _log_access(scope: Scope, status_code: int, start: float, request_id: str) -> None:
    duration_ms = int((time.monotonic() - start) * 1000)
    path = URL(scope=scope).path
    if not path.startswith(_SILENT_PREFIXES) and path not in _SILENT_PATHS:
        log.info(
            "%s %s %d %dms rid=%s",
            scope["method"],
            _redact_target(path),
            status_code,
            duration_ms,
            request_id,
        )


# Ajouté après CORSMiddleware, donc enveloppe extérieure : même position que
# l'ancien `@app.middleware("http")`.
app.add_middleware(RequestLogMiddleware)


# ── Routes publiques ──────────────────────────────────────────────────────────

@app.get("/admin/dashboard", include_in_schema=False)
async def dashboard_ui():
    """Sert la console d'administration compilée (SPA React/TS, CSP stricte)."""
    index_path = _ADMIN_UI_ROOT / "index.html"
    if not index_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Bundle console admin introuvable (gateway/static/admin/index.html).",
        )
    return HTMLResponse(
        content=index_path.read_text(encoding="utf-8"),
        headers={**_DASHBOARD_SECURITY_HEADERS, "Cache-Control": "no-cache"},
    )


@app.get("/admin/ui/{asset_path:path}", include_in_schema=False)
async def dashboard_ui_asset(asset_path: str):
    """
    Sert les assets statiques compilés de la console admin (JS/CSS/polices)
    sans aucune dépendance réseau tierce (SEC-001).

    Fail-closed contre toute traversée de répertoire ou symlink sortant de
    ``gateway/static/admin/``.
    """
    if not asset_path or "\x00" in asset_path:
        raise HTTPException(status_code=404, detail="Asset introuvable.")
    try:
        candidate = (_ADMIN_UI_ROOT / asset_path).resolve()
        candidate.relative_to(_ADMIN_UI_ROOT)
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="Asset introuvable.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Asset introuvable.")

    is_hashed = asset_path.startswith("assets/")
    cache_control = "public, max-age=31536000, immutable" if is_hashed else "no-cache"
    return FileResponse(
        candidate,
        headers={
            "Cache-Control": cache_control,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


class _ChatFiles(StaticFiles):
    """
    Page de discussion `/chat/` : fichiers statiques, sans donnée ni secret.

    Servie sans authentification comme la console : c'est la clé API saisie dans
    la page qui ouvre `/v1/*`. `no-cache` impose une revalidation (ETag) : les
    noms de fichiers ne sont pas hachés.
    """

    async def get_response(self, path: str, scope: Scope):
        response = await super().get_response(path, scope)
        response.headers.update({**_DASHBOARD_SECURITY_HEADERS, "Cache-Control": "no-cache"})
        return response


# `check_dir=False` : un bundle absent rend la page indisponible, pas l'API.
app.mount(
    "/chat",
    _ChatFiles(directory=Path(__file__).parent / "static" / "chat", html=True, check_dir=False),
)


@app.get("/health", include_in_schema=False)
async def health(request: Request):
    """
    Health check utilisé par nginx et le monitoring.

    Liveness pure : `status` suffit à décider si le processus répond, et nginx
    comme le smoke test n'interrogent que le code HTTP. Le détail (identifiants
    des modèles chargés, VRAM utilisée) n'est donc renvoyé qu'à un appelant
    privilégié.

    Pourquoi restreindre : `/health` est publique et traversait le `deny all`
    qui protège `/admin/`. Elle publiait à tout venant l'inventaire des modèles
    réellement chargés et l'occupation VRAM, alors que le reste du code prend
    soin de ne pas révéler l'existence d'un modèle (`/v1/models/{id}` renvoie le
    même 404 pour un identifiant inconnu et pour un modèle désactivé, cf.
    `model_response`). Un scanner réseau n'a pas besoin de la liste des modèles
    pour savoir que la gateway est vivante.
    """
    body: dict = {"status": "ok"}
    if not caller_is_privileged(request.headers.get("authorization"), settings):
        return body

    status = model_manager.status()
    loaded =[m["id"] for m in status["models"] if m["state"] == "ready"]
    body["models_loaded"] = loaded
    body["vram_used_gb"] = status["vram_budget"]["used_gb"]
    body["vram_available_gb"] = status["vram_budget"]["available_gb"]
    return body


@app.get("/ready", include_in_schema=False)
async def ready(request: Request):
    """
    Readiness STRUCTURELLE stricte (distincte de la liveness de /health).

    Renvoie 200 seulement si tous les contrôles structurels critiques passent :
    registre lisible, au moins un modèle activé, binaire llama-server exécutable,
    GGUF des modèles activés présents et lisibles, base inscriptible, au moins un
    modèle qui tient dans le budget VRAM, et capacité de service disponible. En
    mode cluster, binaire et GGUF sont délégués aux node-agents : l'équivalent
    structurel est « inventaire de nœuds lisible ET au moins un nœud en ligne ».
    Sinon 503, avec le code du premier contrôle critique en échec dans `reason`.

    Ce que /ready NE garantit PAS : qu'un modèle génère effectivement des tokens.
    C'est la serving readiness, exposée en information (`levels.serving`) mais
    prouvée seulement par le smoke test de mise à jour (COR-006).

    Le corps public ne divulgue aucun chemin de fichier, URL de nœud ni secret :
    seulement des identifiants de contrôle et des codes stables. Un appelant
    présentant `ADMIN_SECRET` reçoit en plus les messages actionnables détaillés
    (qui, eux, contiennent des chemins) — même niveau de confiance que /admin/*,
    y compris le même refus d'un secret faible (`caller_is_privileged`).
    """
    report = await evaluate_readiness(model_manager, config=settings)

    if caller_is_privileged(request.headers.get("authorization"), settings):
        body = report.detailed_body()
    else:
        body = report.public_body()

    if report.structural_ok:
        return body
    return JSONResponse(status_code=503, content=body)


@app.get("/v1/models")
async def list_models(user: dict = Depends(get_current_user)):
    """Liste les modèles disponibles — compatible openai.models.list()."""
    return models_response(model_manager)


@app.get("/v1/models/{model_id}")
async def retrieve_model(model_id: str, user: dict = Depends(get_current_user)):
    """
    Détail d'un modèle — compatible openai.models.retrieve().

    Même visibilité que `/v1/models` : un modèle désactivé ou inconnu renvoie
    404 `model_not_found`. Le chemin n'accepte pas de `/` (les identifiants du
    registre n'en contiennent jamais, cf. `_MODEL_ID_RE`), donc aucun risque
    de capture d'un sous-chemin.
    """
    return model_response(model_manager, model_id)


@app.get("/v1/me", response_model=AccountResponse)
async def current_account(user: dict = Depends(get_current_user)) -> dict:
    """
    Compte du porteur de la clé : ses limites et sa consommation, rien d'autre.

    `used_30d` suit la même règle que le contrôle de quota (`check_rate_limit`) :
    tokens écrits sur 30 jours glissants, plus ceux des requêtes en vol. L'appel
    ne consomme pas la limite de débit.
    """
    user_id = user["user_id"]
    return {
        "object": "account",
        "username": user["username"],
        "rpm_limit": user["rpm_limit"],
        "monthly_token_limit": user["monthly_token_limit"] or 0,
        "used_30d": await db.tokens_used_for_quota(user_id) + in_flight_tokens(user_id),
    }


@app.get("/v1/capacity")
async def capacity_status(user: dict = Depends(get_current_user)):
    """
    État minimal de la queue d'admission VRAM.

    Route authentifiée par clé API utilisateur. Ne révèle ni VRAM détaillée,
    ni modèles chargés, ni chemins fichiers : seulement l'état exploitable par
    une application cliente pour afficher attente/saturation et gérer Retry-After.
    """
    status = model_manager.status()
    queue = status.get("capacity_queue")
    if not queue:
        return {
            "object": "capacity_queue",
            "mode": settings.cluster_mode,
            "available": False,
            "enabled": False,
            "status": "unavailable",
            "waiters": 0,
            "max_waiters": None,
            "timeout_seconds": None,
            "retry_after_seconds": settings.capacity_queue_retry_after_seconds,
        }

    waiters = int(queue.get("waiters", 0))
    max_waiters = int(queue.get("max_waiters", 0))
    enabled = bool(queue.get("enabled", False))

    queue_status = "disabled"
    if enabled:
        if max_waiters > 0 and waiters >= max_waiters:
            queue_status = "full"
        elif waiters > 0:
            queue_status = "waiting"
        else:
            queue_status = "idle"

    return {
        "object": "capacity_queue",
        "mode": settings.cluster_mode,
        "available": True,
        "enabled": enabled,
        "status": queue_status,
        "waiters": waiters,
        "max_waiters": max_waiters,
        "timeout_seconds": queue.get("timeout_seconds"),
        "retry_after_seconds": settings.capacity_queue_retry_after_seconds,
    }


# ── Routes d'inférence (protégées + rate limitées) ────────────────────────────

@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    user: dict = Depends(check_rate_limit),
):
    """
    Chat completions — compatible OpenAI.
    Supporte le streaming SSE (stream: true) et le mode classique.
    Le modèle est sélectionné via le champ "model" du body JSON.
    Chargé automatiquement si nécessaire, avec éviction LRU si besoin de VRAM.
    """
    return await proxy_request(request, "/v1/chat/completions", user, model_manager)


@app.post("/v1/completions")
async def completions(
    request: Request,
    user: dict = Depends(check_rate_limit),
):
    """Legacy text completions — compatible OpenAI."""
    return await proxy_request(request, "/v1/completions", user, model_manager)


@app.post("/v1/completion")
@app.post("/completion")
async def raw_completion(
    request: Request,
    user: dict = Depends(check_rate_limit),
):
    """
    Endpoint natif llama.cpp. Prend un champ 'prompt' (string) au lieu de 'messages'.
    Tous les paramètres de sampling avancés sont supportés sans configuration particulière :
    mirostat, dry_multiplier, dry_base, xtc_*, repeat_last_n, repeat_penalty, ignore_eos, etc.
    Utile pour les scripts llama.cpp existants ou les cas sans chat template.
    """
    return await proxy_request(request, "/completion", user, model_manager)


@app.post("/v1/tokenize")
async def tokenize(
    request: Request,
    user: dict = Depends(check_rate_limit),
):
    """Tokenise un texte — retourne les token IDs. Body: {"model": "...", "content": "..."}"""
    return await proxy_request(request, "/tokenize", user, model_manager)


@app.post("/v1/detokenize")
async def detokenize(
    request: Request,
    user: dict = Depends(check_rate_limit),
):
    """Reconstruit du texte depuis des token IDs. Body: {"model": "...", "tokens": [...]}"""
    return await proxy_request(request, "/detokenize", user, model_manager)


@app.post("/v1/embeddings")
async def embeddings(
    request: Request,
    user: dict = Depends(check_rate_limit),
):
    """
    Embeddings — compatible OpenAI (openai.embeddings.create()).

    Body : {"model": "...", "input": "texte" | ["texte", ...]}.

    Le modèle cible doit déclarer la capability `embeddings` dans le registre :
    sans elle, llama-server a été lancé en mode génération et répondrait une
    erreur opaque. Le refus est donc prononcé par la gateway, avant tout
    chargement de VRAM. La route n'est jamais streamante : un `stream` dans le
    corps est ignoré et retiré avant le forward.
    """
    return await proxy_request(
        request,
        "/v1/embeddings",
        user,
        model_manager,
        required_capability="embeddings",
        allow_streaming=False,
    )


# ── Gestionnaire d'erreurs global ────────────────────────────────────────────

@app.exception_handler(StarletteHTTPException)
async def http_exception_envelope_handler(request: Request, exc: StarletteHTTPException):
    """
    Enveloppe OpenAI `{"error": ...}` pour les HTTPException qui portent déjà
    ce détail (auth, rate limit) et pour les 404/405 de route sous `/v1`. Les
    autres (`/admin`, 404 de route hors `/v1`) gardent le contrat FastAPI par
    défaut `{"detail": ...}`.
    """
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.detail,
            headers=exc.headers,
        )
    if exc.status_code in (404, 405) and (
        request.url.path == "/v1" or request.url.path.startswith("/v1/")
    ):
        message = (
            "Route inconnue."
            if exc.status_code == 404
            else "Méthode HTTP non autorisée pour cette route."
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "code": str(exc.status_code),
                }
            },
            headers=exc.headers,
        )
    return await http_exception_handler(request, exc)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.exception(
        "Erreur non gérée sur %s %s", request.method, _redact_path(request.url.path)
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "Erreur interne du serveur.",
                "type": "server_error",
                "code": "500",
            }
        },
    )
