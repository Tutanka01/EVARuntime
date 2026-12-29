"""
Proxy OpenAI-compatible vers llama-server.

Endpoints gérés :
  POST /v1/chat/completions   — streaming SSE + non-streaming
  POST /v1/completions        — legacy completions
  POST /v1/completion         — endpoint natif llama.cpp (prompt string, sans chat template)
  POST /completion            — alias direct pour les scripts llama.cpp existants
  POST /v1/tokenize           — tokenisation d'un texte
  POST /v1/detokenize         — reconstruction texte depuis token IDs
  POST /v1/embeddings         — vecteurs d'embedding (non streamant)
  GET  /v1/models             — liste dynamique depuis le registre
  GET  /v1/models/{model_id}  — entrée unique (« retrieve model »)

Design :
- On extrait le champ "model" du body JSON pour router vers le bon llama-server
- Si "model" est absent, on utilise le modèle par défaut configuré
- On injecte l'Authorization interne (clé gateway ↔ llama-server)
- On log l'usage en fire-and-forget après chaque requête terminée
- Pour le streaming : on désactive tout buffering nginx/uvicorn via les headers

Proxy transparent — paramètres llama.cpp natifs :
  Le body JSON est forwardé tel quel vers llama-server. Tous les paramètres de sampling
  avancés sont supportés sans configuration particulière, que ce soit via /v1/chat/completions
  (superset OpenAI) ou /completion (endpoint natif) :
  mirostat, mirostat_tau, mirostat_eta, dry_multiplier, dry_base, dry_allowed_length,
  repeat_last_n, repeat_penalty, top_k, min_p, tfs_z, typical_p,
  xtc_probability, xtc_threshold, ignore_eos, n_predict, seed, etc.

Point critique SSE :
  Pour que les chunks arrivent en temps réel, la gateway émet
  `X-Accel-Buffering: no` sur les réponses streaming et nginx doit avoir
  `proxy_buffering off`.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import json.decoder
import json.scanner
import logging
import re
import socket
import time
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import AsyncGenerator, Callable

import anyio  # backend asyncio de starlette/httpcore — dépendance déjà verrouillée, pas un ajout
import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

import database as db
import live_stats
import model_events
from background import fire_and_forget
from cluster.scheduler import NoPlacementError
from config import settings
from model_manager import (
    CapacityQueueFull,
    CapacityQueueTimeout,
    ModelDrainingError,
    ModelManager,
    ModelReservedError,
)
from rate_limiter import QuotaLease, acquire_quota_lease
from request_context import REQUEST_ID_HEADER, current_or_new_request_id
from server_manager import ServerManager
from telemetry import TTFT_SECONDS

log = logging.getLogger(__name__)

# Timeout total pour une génération (10 minutes)
_INFERENCE_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=5.0)


# ── Client HTTP partagé (chemin chaud) ────────────────────────────────────────
#
# Un unique httpx.AsyncClient par processus proxifie toutes les requêtes vers
# les sous-processus llama-server locaux. Le pool de connexions keep-alive évite
# un handshake TCP par requête vers 127.0.0.1:<port_llama>. Le client est créé
# au démarrage (lifespan) via init_http_client() et fermé au shutdown via
# aclose_http_client() — JAMAIS par requête (ce serait rouvrir le pool à chaque
# appel, exactement le gaspillage qu'on élimine).
#
# En test (pas de lifespan monté), get_http_client() initialise paresseusement
# un client par défaut ; les tests peuvent aussi injecter un client mocké via
# set_http_client() (MockTransport).
_http_client: httpx.AsyncClient | None = None

# Keepalive TCP du data-plane (CLU-007). Un nœud qui disparaît sans RST
# (coupure réseau, hôte gelé, VM suspendue) n'envoie plus rien : sans sondes,
# une requête en attente de réponse pendait jusqu'au timeout de lecture
# (600 s), modèle pinné donc non évinçable. Avec ces valeurs, le noyau ferme la
# socket après ~30 s de silence du PAIR (15 + 3 × 5) et httpx lève une
# ReadError, déjà traitée comme « backend injoignable ». Une génération longue
# n'est pas un faux positif : le noyau d'un nœud vivant répond aux sondes même
# quand llama-server n'émet rien.
_TCP_KEEPALIVE_IDLE_SECONDS = 15
_TCP_KEEPALIVE_INTERVAL_SECONDS = 5
_TCP_KEEPALIVE_PROBES = 3


def _keepalive_socket_options() -> list[tuple[int, int, int]]:
    """
    Options socket du keepalive, limitées à ce que la plateforme expose.

    Le délai d'inactivité s'appelle TCP_KEEPIDLE sous Linux et TCP_KEEPALIVE
    sous macOS ; une option absente du module `socket` n'est pas posée (le
    keepalive reste alors actif avec la valeur du système).
    """
    idle = getattr(socket, "TCP_KEEPIDLE", None)
    if idle is None:
        idle = getattr(socket, "TCP_KEEPALIVE", None)
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for option, value in (
        (idle, _TCP_KEEPALIVE_IDLE_SECONDS),
        (getattr(socket, "TCP_KEEPINTVL", None), _TCP_KEEPALIVE_INTERVAL_SECONDS),
        (getattr(socket, "TCP_KEEPCNT", None), _TCP_KEEPALIVE_PROBES),
    ):
        if option is not None:
            options.append((socket.IPPROTO_TCP, option, value))
    return options


def _build_http_client() -> httpx.AsyncClient:
    """Construit le client partagé avec un pool dimensionné sur la config."""
    limits = httpx.Limits(
        # 0 dans la config = illimité → None côté httpx.Limits.
        max_connections=settings.httpx_max_connections or None,
        max_keepalive_connections=settings.httpx_max_keepalive or None,
        keepalive_expiry=settings.httpx_keepalive_expiry,
    )
    # Transport explicite pour porter les options socket. httpx n'applique
    # PAS les `limits` du client à un transport fourni : ils sont posés ici,
    # sinon le pool redeviendrait illimité sans bruit.
    #
    # trust_env=False : sans lui, httpx lit HTTP_PROXY/HTTPS_PROXY/ALL_PROXY et
    # y route AUSSI les URL loopback. Sur un hôte configuré avec un proxy
    # d'environnement (proxy campus, Environment= dans l'unité), chaque prompt
    # et chaque complétion partait en clair vers ce proxy, avec l'en-tête
    # Authorization qui ouvre tous les llama-server. Le « loopback seulement »
    # n'était alors qu'une convention. Le téléchargement des modèles applique
    # déjà cette règle (SEC-014) ; le data-plane d'inférence doit la suivre.
    # Posé aussi sur le transport, comme le faisait le transport par défaut.
    transport = httpx.AsyncHTTPTransport(
        limits=limits,
        trust_env=False,
        socket_options=_keepalive_socket_options(),
    )
    return httpx.AsyncClient(
        transport=transport, timeout=_INFERENCE_TIMEOUT, trust_env=False
    )


def init_http_client() -> httpx.AsyncClient:
    """
    Initialise le client HTTP partagé. Appelé par le lifespan de main.py au
    démarrage. Idempotent : ne recrée pas un client déjà initialisé.
    """
    global _http_client
    if _http_client is None:
        _http_client = _build_http_client()
    return _http_client


async def aclose_http_client() -> None:
    """Ferme proprement le client partagé. Appelé par le lifespan au shutdown."""
    global _http_client
    if _http_client is not None:
        await _http_client.aclose()
        _http_client = None


def set_http_client(client: httpx.AsyncClient | None) -> None:
    """Injecte un client (tests : MockTransport). None réinitialise l'état."""
    global _http_client
    _http_client = client


def get_http_client() -> httpx.AsyncClient:
    """
    Retourne le client partagé, en l'initialisant paresseusement si le lifespan
    n'a pas été monté (chemin des tests). Ne ferme jamais ce client par requête.
    """
    global _http_client
    if _http_client is None:
        _http_client = _build_http_client()
    return _http_client


async def _report_backend_failure(manager: ServerManager) -> None:
    """
    Informe le gestionnaire d'un échec du data-plane, s'il sait le traiter.

    ``ServerManager`` (mode local) n'expose volontairement pas ce hook. Le
    handle cluster l'utilise pour invalider immédiatement un placement devenu
    injoignable, sans attendre le prochain heartbeat. Le reporting reste
    best-effort : une erreur de bookkeeping ne doit jamais masquer l'erreur
    d'inférence d'origine renvoyée au client.
    """
    callback = getattr(manager, "report_backend_failure", None)
    if callback is None:
        return
    try:
        result = callback()
        if inspect.isawaitable(result):
            await result
    except Exception:
        log.exception(
            "Impossible de signaler l'échec du backend '%s'.",
            manager.model.id,
        )


# Erreurs qui prouvent que le backend est injoignable : connexion refusée ou
# trop lente à s'établir, socket coupée en lecture/écriture, protocole HTTP
# rompu. Volontairement ABSENTS : `ReadTimeout` (génération plus longue que le
# timeout de lecture : le backend travaille) et `PoolTimeout` (pool de
# connexions de la GATEWAY épuisé : le backend n'y est pour rien). En mode
# cluster, un signalement invalide le placement — évictions et rechargement à
# froid : un faux positif coûte plus cher qu'un heartbeat d'attente.
_BACKEND_UNREACHABLE_ERRORS: tuple[type[httpx.HTTPError], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


async def _report_if_unreachable(manager: ServerManager, exc: BaseException) -> None:
    """Signale l'échec au gestionnaire seulement s'il prouve un backend injoignable."""
    if isinstance(exc, _BACKEND_UNREACHABLE_ERRORS):
        await _report_backend_failure(manager)


# Erreurs qui prouvent que la requête n'est pas partie : la connexion n'a
# jamais été établie, ou aucune connexion du pool n'a été obtenue. Une fois la
# connexion ouverte, le backend a pu traiter le prompt (prefill GPU) même si la
# réponse est un timeout ou une coupure.
_PRE_DISPATCH_ERRORS: tuple[type[httpx.HTTPError], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
)


def _failure_accounting(exc: BaseException, prompt_estimate: int) -> tuple[int, bool]:
    """(tokens du prompt à conserver, estimés ?) après un échec de transport."""
    if isinstance(exc, httpx.RequestError) and not isinstance(exc, _PRE_DISPATCH_ERRORS):
        return max(0, int(prompt_estimate)), True
    return 0, False


def _retained_completion_tokens(
    quota_lease: QuotaLease | None, prompt_estimate: int
) -> int:
    """
    Part de la réservation non-streaming imputée à la sortie après un échec.

    En non-streaming le bail réserve le plafond de sortie avant génération : si
    la requête a atteint le backend, on conserve cette réservation comme
    estimation haute plutôt que de la rembourser sans savoir ce qui a été généré.
    En streaming la réservation initiale ne couvre que le prompt (0 ici).
    """
    if quota_lease is None:
        return 0
    return max(0, quota_lease.reserved_tokens - prompt_estimate)


# ── Trace d'une requête ──────────────────────────────────────────────────────

@dataclass(slots=True)
class _RequestTrace:
    """
    Ce que le proxy apprend d'UNE requête au fil de son traitement.

    Une requête laisse exactement une trace durable : une ligne `usage_log` si
    le modèle a été atteint, sinon un refus agrégé (`live_stats`). `accounted`
    passe à True avec la première des deux et interdit l'autre ; c'est ce qui
    évite de compter en refus une requête déjà journalisée (échec de la
    nouvelle tentative en mode cluster, par exemple).

    Des étiquettes à vocabulaire fermé et des nombres : ni prompt, ni réponse.
    """

    in_flight: live_stats.InFlight
    user_id: int
    endpoint: str
    # Identifiant du registre, ou '' : jamais un nom inventé par le client.
    model: str = ""
    stream: bool | None = None
    has_tools: bool | None = None
    has_images: bool | None = None
    admission_ms: int | None = None
    node: str | None = None
    accounted: bool = False
    # Le générateur SSE (ou son garde) clôt la requête, plus `proxy_request`.
    handed_off: bool = False

    def refuse(self, reason: str, response: JSONResponse) -> JSONResponse:
        """Compte le refus et rend `response` inchangée."""
        self.refuse_status(reason, response.status_code)
        return response

    def refuse_status(self, reason: str, status: int) -> None:
        if self.accounted:
            return
        self.accounted = True
        live_stats.record_refusal(
            reason, status,
            model=self.model, endpoint=self.endpoint, user_id=self.user_id,
        )

    def served_by(self, manager: ServerManager) -> None:
        node = getattr(manager, "telemetry_node", "local")
        self.node = node if isinstance(node, str) else None

    def usage_columns(self) -> dict[str, object]:
        """Colonnes de contexte de `usage_log`."""
        return {
            "endpoint": self.endpoint or None,
            "stream": self.stream,
            "admission_ms": self.admission_ms,
            "has_tools": self.has_tools,
            "has_images": self.has_images,
            "node": self.node,
        }


# ── Stream upstream ouvert en pré-flight ─────────────────────────────────────

@dataclass
class _OpenedStream:
    """
    Connexion upstream ouverte (contexte httpx entré) mais pas encore lue.

    Le pré-flight de `proxy_request` ouvre le stream ici pour connaître le
    statut AVANT d'envoyer le premier octet SSE au client : un 4xx/5xx du
    backend est alors relayé comme une vraie réponse HTTP d'erreur, pas comme
    un flux 200 contenant un JSON d'erreur brut. Le générateur `_stream_proxy`
    devient propriétaire du contexte et le rend au pool dans son finally.
    """

    ctx: AbstractAsyncContextManager[httpx.Response]
    response: httpx.Response


def _upstream_headers(manager: ServerManager, request_id: str) -> dict[str, str]:
    """
    En-têtes de la requête gateway → llama-server.

    L'identifiant de requête est transmis au backend pour que ses propres
    journaux soient corrélables à ceux de la gateway pendant un incident. Il
    est déjà validé par `request_context.sanitize_request_id` (jeu de
    caractères borné), donc il ne peut pas forger d'en-tête supplémentaire.
    """
    headers = dict(manager.auth_headers())
    if request_id:
        headers[REQUEST_ID_HEADER] = request_id
    return headers


async def _open_upstream_stream(
    manager: ServerManager,
    path: str,
    json_body: dict,
    request_id: str = "",
) -> _OpenedStream:
    """
    Ouvre le stream upstream sans consommer le corps : on entre dans le
    contexte httpx (requête émise, statut et headers reçus) et la lecture des
    chunks est laissée au générateur. Client partagé uniquement — on ne ferme
    JAMAIS ce client ici, seule la connexion empruntée est rendue au pool.
    """
    client = get_http_client()
    ctx = client.stream(
        "POST",
        manager.llama_url(path),
        json=json_body,
        headers=_upstream_headers(manager, request_id),
    )
    response = await ctx.__aenter__()
    return _OpenedStream(ctx=ctx, response=response)


async def _discard_opened(opened: _OpenedStream) -> None:
    """Ferme silencieusement un stream upstream ouvert mais jamais consommé."""
    try:
        await opened.ctx.__aexit__(None, None, None)
    except Exception as exc:
        log.debug("Fermeture du stream upstream ignorée : %s", exc)


# Délai au-delà duquel un stream pré-ouvert que le générateur n'a jamais
# réclamé (déconnexion immédiate) est rendu au pool et son pin de garde relâché.
_STREAM_GUARD_SECONDS = 30.0


class _StreamGuard:
    """
    Pin de garde d'UN handle, du pré-flight au démarrage du générateur.

    Le pin couvre d'abord tout le pré-flight, sans limite de durée :
    llama-server n'envoie les en-têtes d'un stream qu'avec son premier
    résultat (attente d'un slot, prefill), et la requête est servie pendant
    ce temps. Il couvre ensuite l'intervalle entre le return de
    `proxy_request` et le démarrage effectif du générateur par Starlette, où
    le modèle n'est pas encore pinné par le stream et pourrait être évincé.
    Le pin est relâché dès que le générateur démarre (`release`, passé en
    `on_start`), à l'échec du pré-flight (annulation comprise), ou par le
    timer que `arm` pose après un pré-flight réussi si le générateur ne
    démarre jamais, pour ne pas bloquer l'éviction indéfiniment.

    Un garde par tentative : une nouvelle tentative sur un autre handle
    (mode cluster) pose le sien après avoir relâché le précédent, si bien que
    chaque handle est pinné et relâché exactement une fois.
    """

    def __init__(self, manager: ServerManager) -> None:
        self._manager = manager
        self._released = False
        self._timer: asyncio.TimerHandle | None = None
        self.opened: _OpenedStream | None = None
        self._quota_lease: QuotaLease | None = None
        self._on_unclaimed: Callable[[], None] | None = None
        manager.pin()

    def arm(
        self,
        opened: _OpenedStream,
        *,
        quota_lease: QuotaLease | None = None,
        on_unclaimed: Callable[[], None] | None = None,
    ) -> None:
        """
        Pré-flight réussi : le générateur a `_STREAM_GUARD_SECONDS` pour démarrer.

        `on_unclaimed` est appelé s'il ne démarre pas, et devient alors
        responsable de `quota_lease`.
        """
        self.opened = opened
        self._quota_lease = quota_lease
        self._on_unclaimed = on_unclaimed
        self._timer = asyncio.get_running_loop().call_later(
            _STREAM_GUARD_SECONDS, self._close_unclaimed
        )

    def release(self) -> None:
        """Relâche le pin de garde. Idempotent."""
        if self._released:
            return
        self._released = True
        self._quota_lease = None
        self._on_unclaimed = None
        if self._timer is not None:
            self._timer.cancel()
        self._manager.unpin()

    def _close_unclaimed(self) -> None:
        """Timer : le générateur n'a jamais démarré (jamais itéré).

        Le stream ouvert en pré-flight est alors orphelin — le générateur
        ne le réclamera jamais et son finally ne le fermera pas. On le
        rend au pool ici, sinon la connexion resterait ouverte jusqu'au
        GC. Quand le générateur a démarré, `release` a déjà annulé ce
        timer : le stream réclamé n'est jamais fermé ici (pas de double
        fermeture possible).
        """
        if self._released:
            return
        if self.opened is not None:
            orphan, self.opened = self.opened, None
            fire_and_forget(_discard_opened(orphan), name="discard_stream")
        lease, self._quota_lease = self._quota_lease, None
        on_unclaimed, self._on_unclaimed = self._on_unclaimed, None
        # Le pin d'abord : rien de ce qui suit ne doit pouvoir le retenir.
        self.release()
        if on_unclaimed is not None:
            try:
                on_unclaimed()
            except Exception:
                log.exception("Nettoyage d'un stream non réclamé impossible.")
                if lease is not None:
                    lease.release()
        elif lease is not None:
            lease.release()


# Borne des nombres de « forme de requête » (tokens, millisecondes) : au-delà,
# la valeur est jugée aberrante et ignorée plutôt que stockée.
_SHAPE_MAX = 2**31 - 1


def _bounded_int(value: object) -> int | None:
    """Entier positif ou nul borné, ou None : une valeur mal formée n'est jamais une erreur."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not 0 <= value <= _SHAPE_MAX:  # NaN et infinis échouent aussi ce test
        return None
    return int(round(value))


def _request_shape(timings: object) -> dict[str, int | None]:
    """
    Nombres rapportés par llama-server pour UNE requête (objet `timings` de la
    réponse déjà décodée) : tokens du prompt servis par le cache (`cache_n`),
    durée de traitement du prompt et durée de génération en millisecondes,
    tokens proposés et acceptés en décodage spéculatif (absents quand aucun
    token n'a été proposé). Rien d'autre n'est conservé : ni texte, ni contenu.
    """
    data = timings if isinstance(timings, dict) else {}
    return {
        "cached_tokens": _bounded_int(data.get("cache_n")),
        "prompt_ms": _bounded_int(data.get("prompt_ms")),
        "predicted_ms": _bounded_int(data.get("predicted_ms")),
        "draft_tokens": _bounded_int(data.get("draft_n")),
        "draft_accepted": _bounded_int(data.get("draft_n_accepted")),
    }


# Raisons de fin conservées, par valeur reçue. `function_call` est l'ancien nom
# OpenAI de `tool_calls` ; eos/word/limit sont les `stop_type` de la route
# native llama.cpp (`none` : génération non terminée, donc pas de raison).
_FINISH_REASONS = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
}
_NATIVE_STOP_TYPES = {"eos": "stop", "word": "stop", "limit": "length", "none": None}


def _finish_reason(data: dict) -> str | None:
    """
    Raison de fin d'une réponse ou d'un chunk décodé, en vocabulaire fermé.

    None si la génération n'est pas finie ou si la route n'en a pas. Avec
    plusieurs choix (`n` > 1), la première raison rencontrée est retenue.
    """
    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                raw = choice["finish_reason"]
                return _FINISH_REASONS.get(raw, "other") if isinstance(raw, str) else "other"
        return None
    native = data.get("stop_type")
    if native is None:
        return None
    return _NATIVE_STOP_TYPES.get(native, "other") if isinstance(native, str) else "other"


async def _log_usage_with_lease(
    lease: QuotaLease,
    **kwargs,
) -> None:
    """Écrit la ligne d'usage puis libère la réservation en vol sans fenêtre vide."""
    try:
        await db.log_usage(**kwargs)
    finally:
        lease.release()


def _schedule_usage_log(
    *,
    user: dict,
    model_id: str,
    request_id: str,
    status_code: int,
    start_time: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    shape: dict[str, int | None] | None = None,
    quota_lease: QuotaLease | None = None,
    task_name: str = "log_usage_stream",
    trace: _RequestTrace | None = None,
    finish_reason: str | None = None,
    usage_estimated: bool = False,
) -> asyncio.Task:
    """
    Planifie la ligne d'usage terminale d'une requête, en fire-and-forget.

    Quand `quota_lease` est fourni, ajuste immédiatement la réservation au
    total effectif (libérant l'excédent réservé) puis ne relâche le bail
    qu'après `db.log_usage` (qui a déjà incrémenté le cache quota mémoire),
    évitant toute fenêtre de sous-comptage entre deux requêtes.
    """
    prompt_n = int(prompt_tokens or 0)
    completion_n = int(completion_tokens or 0)
    kwargs = dict(
        user_id=user["user_id"],
        key_id=user["key_id"],
        model=model_id,
        prompt_tokens=prompt_n,
        completion_tokens=completion_n,
        duration_ms=int((time.monotonic() - start_time) * 1000),
        status_code=status_code,
        request_id=request_id,
        finish_reason=finish_reason,
        usage_estimated=usage_estimated,
        **(shape or {}),
    )
    if trace is not None:
        trace.accounted = True
        kwargs.update(trace.usage_columns())
    if quota_lease is not None:
        quota_lease.set_tokens(prompt_n + completion_n)
        return fire_and_forget(_log_usage_with_lease(quota_lease, **kwargs), name=task_name)
    return fire_and_forget(db.log_usage(**kwargs), name=task_name)


# Champs qui bornent une génération. Les trois formes coexistent dans
# l'écosystème (OpenAI `max_tokens` / `max_completion_tokens`, llama.cpp natif
# `n_predict`) et sont toutes forwardées telles quelles au backend : `proxy.py`
# ne revalide pas le corps OpenAI, donc c'est ici — et seulement ici — qu'on
# peut refuser une demande déraisonnable AVANT d'immobiliser de la VRAM.
_GENERATION_BOUND_FIELDS = ("max_tokens", "max_completion_tokens", "n_predict")
# Routes qui génèrent des tokens : embeddings et (dé)tokenisation n'en font pas.
_GENERATION_ROUTES = frozenset({"/v1/chat/completions", "/v1/completions", "/completion"})
# Routes qui consomment le quota mensuel de tokens (génération + embeddings).
_QUOTA_CONSUMING_ROUTES = _GENERATION_ROUTES | frozenset({"/v1/embeddings"})
# Estimation forfaitaire d'une image multimodale (éviter de compter la chaîne base64).
_IMAGE_ESTIMATED_TOKENS = 256
_IMAGE_PART_TYPES = ("image_url", "input_image", "image")


def _is_int_list(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    )


def _estimate_prompt_tokens(body: dict, path: str) -> int:
    """
    Estime le nombre de tokens d'entrée avant chargement du modèle.

    Ne lève jamais sur un corps mal formé : laisse llama-server renvoyer son
    400 habituel. Pour un prompt déjà pré-tokenisé (`list[int]`), retourne le
    compte exact.

    # shortcut: heuristique 4 car./token sans tokenizer local, affiner via
    # /tokenize si précision exacte exigée sur les prompts.
    """
    chars = 0
    exact_tokens = 0

    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    text = part.get("text")
                    if isinstance(text, str):
                        chars += len(text)
                    elif part.get("type") in _IMAGE_PART_TYPES:
                        exact_tokens += _IMAGE_ESTIMATED_TOKENS
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                try:
                    chars += len(json.dumps(tool_calls, ensure_ascii=False))
                except (TypeError, ValueError):
                    pass

    tools = body.get("tools")
    if tools:
        try:
            chars += len(json.dumps(tools, ensure_ascii=False))
        except (TypeError, ValueError):
            pass

    for field in ("prompt", "input"):
        raw = body.get(field)
        if isinstance(raw, str):
            chars += len(raw)
        elif _is_int_list(raw):
            exact_tokens += len(raw)
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    chars += len(item)
                elif _is_int_list(item):
                    exact_tokens += len(item)

    return exact_tokens + ((chars + 3) // 4)


# Parties de message examinées au plus : au-delà, la présence d'une image est
# déclarée inconnue plutôt que d'allonger le chemin de requête.
_IMAGE_SCAN_MAX_ITEMS = 5_000


def _has_images(body: dict) -> bool | None:
    """
    Vrai si un message porte un contenu image. Seuls les types des parties sont
    lus, jamais leur contenu. None si la conversation est trop longue à examiner.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    budget = _IMAGE_SCAN_MAX_ITEMS
    # Du plus récent au plus ancien : l'image est le plus souvent dans le
    # dernier message.
    for message in reversed(messages):
        budget -= 1
        if budget < 0:
            return None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            budget -= 1
            if budget < 0:
                return None
            if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES:
                return True
    return False


def _requested_output_bound(body: dict) -> int | None:
    """Plus grande borne de sortie explicite du corps, ou None si non bornée."""
    bounds = [
        body[field]
        for field in _GENERATION_BOUND_FIELDS
        if isinstance(body.get(field), int) and not isinstance(body.get(field), bool)
    ]
    return max(bounds) if bounds else None


def _cap_body_to_budget(
    body: dict,
    path: str,
    output_budget: int,
    ctx_size: int | None = None,
) -> dict:
    """
    Plafonne les bornes de génération au budget restant de l'utilisateur et au
    contexte du modèle (`ctx_size` quand il est connu), pour que llama-server
    s'arrête proprement au bon token (streaming et non-streaming) et que le
    corps transmis ne demande pas plus que la réservation.
    """
    if path not in _GENERATION_ROUTES:
        return body
    cap = output_budget
    if isinstance(ctx_size, int) and not isinstance(ctx_size, bool) and ctx_size > 0:
        cap = min(cap, ctx_size)
    updated = dict(body)
    for field in _GENERATION_BOUND_FIELDS:
        val = updated.get(field)
        if isinstance(val, int) and not isinstance(val, bool) and val > cap:
            updated[field] = cap
    if updated.get("max_tokens") is None and updated.get("n_predict") is None:
        requested = updated.get("max_completion_tokens")
        updated["max_tokens"] = cap if requested is None else min(requested, cap)
    return updated


def _count_stream_chunk_tokens(chunk: dict) -> int:
    """
    Compte les tokens générés portés par un chunk SSE (0 pour rôle, finish ou usage).

    # shortcut: 1 chunk SSE non vide = 1 token en streaming, compter via
    # tokenizer si un backend regroupe plusieurs tokens par chunk.
    """
    choices = chunk.get("choices")
    if isinstance(choices, list):
        tokens = 0
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                has_text = bool(delta.get("content")) or bool(
                    delta.get("reasoning_content")
                )
                if not has_text:
                    tool_calls = delta.get("tool_calls")
                    if isinstance(tool_calls, list):
                        has_text = any(
                            isinstance(tc, dict)
                            and isinstance(tc.get("function"), dict)
                            and (
                                bool(tc["function"].get("name"))
                                or bool(tc["function"].get("arguments"))
                            )
                            for tc in tool_calls
                        )
                if has_text:
                    tokens += 1
            elif choice.get("text"):
                tokens += 1
        return tokens
    return 1 if chunk.get("content") else 0


def _validate_generation_bounds(body: dict) -> JSONResponse | None:
    """
    Refuse une borne de génération absurde ou qui n'est pas un entier positif.

    `n_predict: -1` (ou `max_tokens: 10**8`) est le cas qui compte : llama.cpp
    interprète un négatif comme « jusqu'à remplir le contexte » et une valeur
    gigantesque comme un plafond inatteignable. Dans les deux cas, un porteur de
    clé unique immobilise un slot GPU pendant tout le timeout d'inférence
    (600 s), en série, sans que le quota mensuel — compté après coup — ne
    freine quoi que ce soit.

    Un booléen est refusé explicitement : `bool` étant une sous-classe de `int`,
    `"max_tokens": true` deviendrait silencieusement 1 token. Omettre le champ
    reste possible : `_apply_generation_cap` y applique la borne du déploiement.
    """
    for field in _GENERATION_BOUND_FIELDS:
        if field not in body or body[field] is None:
            continue
        value = body[field]
        if isinstance(value, bool) or not isinstance(value, int):
            return _openai_error(
                400,
                f"Le champ '{field}' doit être un entier, "
                f"reçu : {type(value).__name__}.",
                "invalid_request_error",
            )
        if value < 0:
            return _openai_error(
                400,
                f"Le champ '{field}' ne peut pas être négatif (reçu : {value}). "
                "Une génération non bornée n'est pas acceptée : omettez le champ "
                "pour le comportement par défaut du modèle.",
                "invalid_request_error",
            )
        cap = settings.max_new_tokens_per_request
        if cap > 0 and value > cap:
            return _openai_error(
                400,
                f"Le champ '{field}' dépasse la borne de ce déploiement "
                f"({cap} tokens, MAX_NEW_TOKENS_PER_REQUEST).",
                "invalid_request_error",
            )
    return None


def _apply_generation_cap(body: dict, path: str) -> dict:
    """
    Pose `max_tokens` quand le client ne borne pas lui-même sa génération.

    Refuser les valeurs au-delà de `MAX_NEW_TOKENS_PER_REQUEST` ne suffit pas :
    sans champ, llama.cpp applique `n_predict = -1` (jusqu'à remplir le contexte)
    et la borne était contournée en omettant simplement le champ. Le client voit
    la limite atteinte : `finish_reason` vaut `length`.

    `max_completion_tokens` seul est recopié dans `max_tokens`, le seul alias que
    llama.cpp lit à côté de `n_predict` sur toutes ses routes.
    """
    cap = settings.max_new_tokens_per_request
    if cap <= 0 or path not in _GENERATION_ROUTES:
        return body
    if body.get("max_tokens") is not None or body.get("n_predict") is not None:
        return body
    requested = body.get("max_completion_tokens")
    return {**body, "max_tokens": cap if requested is None else requested}


def _resolve_model_id(body: dict, model_manager: ModelManager) -> str:
    """
    Résout l'ID du modèle à utiliser pour une requête.
    Priorité : champ "model" du body → default_model_id → premier modèle enabled.
    """
    requested = (body.get("model") or "").strip()
    if requested:
        return requested

    if settings.default_model_id:
        return settings.default_model_id

    first = model_manager.registry.first_enabled_id()
    if first:
        return first

    return ""


def _registered_model(model_manager: ModelManager, requested: object) -> str:
    """`requested` s'il désigne un modèle du registre, sinon '' (étiquette de refus)."""
    if not isinstance(requested, str):
        return ""
    registry = getattr(model_manager, "registry", None)
    model_id = requested.strip()
    return model_id if registry is not None and registry.get(model_id) is not None else ""


# ── Chargement du modèle et mapping de ses erreurs ───────────────────────────

# Message client d'un 503 de chargement en mode cluster (SEC-022).
_CLUSTER_UNAVAILABLE_MESSAGE = "Le modèle est momentanément indisponible ; réessayez plus tard."


def _client_load_message(exc: Exception) -> str:
    """
    Message client d'un 503 de chargement.

    Mode cluster (SEC-022) : les erreurs du ClusterManager portent l'identifiant
    du nœud et de l'opération, voire un message relayé d'un agent (URL, port,
    chemin GGUF) — la topologie interne n'a rien à faire chez un utilisateur
    ordinaire. Le client reçoit un message générique ; l'appelant a journalisé
    le détail avec l'identifiant du modèle. Mode local : message inchangé, sûr
    par construction (server_manager._wait_for_health).
    """
    if settings.cluster_mode == "local":
        return str(exc)
    return _CLUSTER_UNAVAILABLE_MESSAGE


def _is_no_placement(exc: BaseException) -> bool:
    """
    Aucun nœud n'a la capacité : `NoPlacementError` directe, ou relayée par le
    ClusterManager (`raise RuntimeError(...) from NoPlacementError`).
    """
    return isinstance(exc, NoPlacementError) or isinstance(exc.__cause__, NoPlacementError)


def _capacity_unavailable(model_id: str, exc: Exception) -> JSONResponse:
    """503 de capacité temporairement épuisée : le client sait quand réessayer."""
    log.warning("Capacité indisponible pour '%s' : %s", model_id, exc)
    return _openai_error(
        503,
        _client_load_message(exc),
        "server_error",
        headers={"Retry-After": str(settings.capacity_queue_retry_after_seconds)},
    )


@dataclass(frozen=True, slots=True)
class _LoadRefusal:
    """
    Chargement refusé : réponse client et raison (`live_stats.REFUSAL_REASONS`).

    C'est l'appelant qui compte : au chargement initial c'est un refus, à la
    nouvelle tentative la requête finit dans `usage_log`.
    """

    reason: str
    response: JSONResponse


async def _load_model(
    model_manager: ModelManager, model_id: str
) -> ServerManager | _LoadRefusal:
    """
    `ensure_model_loaded`, ou la réponse d'erreur OpenAI qui correspond à son
    échec. Partagé par le chargement initial et la nouvelle tentative.
    """
    try:
        return await model_manager.ensure_model_loaded(model_id)
    except LookupError:
        return _LoadRefusal("model_unknown", _model_not_found(model_id))
    except PermissionError:
        # Même 404 que pour un identifiant inconnu : ne pas révéler l'existence
        # d'un modèle désactivé ni les routes /admin qui le pilotent.
        return _LoadRefusal("model_disabled", _model_not_found(model_id))
    except (CapacityQueueFull, CapacityQueueTimeout, ModelReservedError) as exc:
        # Modèle réservé par le labo de performance : indisponibilité brève et
        # voulue, même contrat qu'une capacité pleine (le client réessaie).
        if isinstance(exc, CapacityQueueFull):
            reason = "queue_full"
        elif isinstance(exc, CapacityQueueTimeout):
            reason = "queue_timeout"
        else:
            reason = "model_reserved"
        return _LoadRefusal(reason, _capacity_unavailable(model_id, exc))
    except TimeoutError as exc:
        # Le message local est sûr par construction (server_manager.
        # _wait_for_health) : ni stderr, ni chemin, ni URL interne. On le
        # journalise côté serveur pour corrélation avec le détail technique
        # (OPS-004).
        log.error("Chargement de '%s' impossible (timeout) : %s", model_id, exc)
        return _LoadRefusal(
            "load_failed", _openai_error(503, _client_load_message(exc), "server_error")
        )
    except RuntimeError as exc:
        if _is_no_placement(exc):
            # COR-019 : aucun placement possible, temporaire comme la queue
            # d'admission locale — même Retry-After.
            return _LoadRefusal("no_capacity", _capacity_unavailable(model_id, exc))
        log.error("Chargement de '%s' impossible : %s", model_id, exc)
        # Modèle fermé par une opération d'administration : rien n'a échoué.
        reason = "model_reserved" if isinstance(exc, ModelDrainingError) else "load_failed"
        return _LoadRefusal(
            reason, _openai_error(503, _client_load_message(exc), "server_error")
        )
    except Exception:
        log.exception("Erreur inattendue lors du chargement du modèle '%s'", model_id)
        return _LoadRefusal(
            "internal", _openai_error(500, "Erreur interne du serveur.", "server_error")
        )


# ── Nouvelle tentative avant le premier octet (mode cluster) ─────────────────
#
# Un backend injoignable (`_BACKEND_UNREACHABLE_ERRORS`) AVANT que le moindre
# octet ne soit parti vers le client — pré-flight du stream, ou n'importe quel
# point d'un appel non streamant — a déjà été signalé : le ClusterManager a
# retiré ce placement. Un second `ensure_model_loaded` bascule alors sur une
# autre copie, ou recharge ailleurs, et la même requête est rejouée UNE fois.
#
# Jamais sur `ReadTimeout`/`PoolTimeout` (le backend travaille, ou le pool de
# la gateway est plein), jamais sur un statut HTTP reçu du backend, jamais
# après le premier octet SSE. En mode local, le seul llama-server du modèle
# n'a pas de placement de rechange : rejouer doublerait la latence de l'échec.

def _retry_before_first_byte_enabled() -> bool:
    return settings.cluster_mode != "local"


async def _reload_for_retry(
    model_manager: ModelManager,
    model_id: str,
    request_id: str,
    exc: BaseException,
) -> ServerManager | _LoadRefusal:
    """Nouveau handle pour l'unique nouvelle tentative, ou l'erreur mappée de son chargement."""
    log.warning(
        "Backend de '%s' injoignable avant le premier octet (%s) : nouvelle "
        "tentative unique sur un nouveau placement (rid=%s).",
        model_id, type(exc).__name__, request_id,
    )
    return await _load_model(model_manager, model_id)


def _stream_preflight_failure(
    exc: Exception,
    manager: ServerManager,
    user: dict,
    request_id: str,
    start_time: float,
    quota_lease: QuotaLease | None = None,
    trace: _RequestTrace | None = None,
    prompt_estimate: int = 0,
    prior_prompt_charge: bool = False,
) -> JSONResponse:
    """
    Réponse d'un pré-flight de stream en échec, sans nouvelle tentative, et sa
    ligne d'usage — aucun octet n'a encore été envoyé au client. Le pin de
    garde est déjà relâché et l'échec déjà signalé par l'appelant.
    """
    if isinstance(exc, httpx.TimeoutException):
        response = _openai_error(
            504, "Timeout : le modèle n'a pas répondu à temps.", "server_error"
        )
    elif isinstance(exc, httpx.RequestError):
        log.error("Erreur de connexion à llama-server '%s' : %s", manager.model.id, exc)
        response = _openai_error(
            502, "Impossible de joindre le backend d'inférence.", "server_error"
        )
    else:
        # Ni timeout ni erreur transport : panne inattendue du client HTTP
        # (client fermé au shutdown, StreamClosed…). On reflète le catch-all
        # du chargement de modèle plutôt que de laisser fuir le pin de garde
        # et la ligne d'usage dans un 500 framework nu.
        log.error(
            "Ouverture du stream impossible pour '%s'", manager.model.id, exc_info=exc
        )
        response = _openai_error(500, "Erreur interne du serveur.", "server_error")
    prompt_tokens, usage_estimated = _failure_accounting(exc, prompt_estimate)
    if prior_prompt_charge and not usage_estimated:
        prompt_tokens, usage_estimated = prompt_estimate, True
    _schedule_usage_log(
        user=user,
        model_id=manager.model.id,
        request_id=request_id,
        status_code=response.status_code,
        start_time=start_time,
        prompt_tokens=prompt_tokens,
        usage_estimated=usage_estimated,
        quota_lease=quota_lease,
        trace=trace,
    )
    return response


# ── Handler principal ─────────────────────────────────────────────────────────

async def proxy_request(
    request: Request,
    path: str,
    user: dict,
    model_manager: ModelManager,
    *,
    required_capability: str | None = None,
    allow_streaming: bool = True,
) -> Response:
    """
    Point d'entrée générique.
    - Lit le body et résout le modèle cible
    - Refuse la requête si la route exige une capability non déclarée
    - Assure que le modèle est chargé (charge si nécessaire, évinçe LRU si besoin)
    - Proxy la requête vers le bon llama-server (mode cluster : une nouvelle
      tentative si le backend est injoignable avant le premier octet)
    - Log l'usage

    required_capability : capability que le modèle doit déclarer pour cette
    route (``embeddings``). Contrôlée AVANT le chargement — voir
    `_capability_refusal`.

    allow_streaming : False pour une route dont le backend ne streame pas
    (embeddings). Le champ `stream` du corps est alors ignoré ET retiré avant
    le forward, pour que le client ne puisse pas pousser la requête sur un
    chemin SSE que le backend ne sait pas servir.

    Chaque issue laisse une trace et une seule (`_RequestTrace`) : une ligne
    `usage_log` ou un refus agrégé. Seule exception : un client parti pendant
    l'envoi de son corps, ou une requête annulée par l'arrêt du serveur.
    """
    trace = _RequestTrace(
        in_flight=live_stats.track(user.get("user_id", 0)),
        user_id=user.get("user_id", 0),
        endpoint=live_stats.endpoint_for(path),
    )
    try:
        return await _handle_request(
            request, path, user, model_manager, trace,
            required_capability=required_capability,
            allow_streaming=allow_streaming,
        )
    except ClientDisconnect:
        raise
    except Exception:
        # Converti en 500 par le gestionnaire global de main.py. Sans effet si
        # la requête a déjà sa ligne d'usage.
        trace.refuse_status("internal", 500)
        raise
    finally:
        if not trace.handed_off:
            trace.in_flight.close()


async def _handle_request(
    request: Request,
    path: str,
    user: dict,
    model_manager: ModelManager,
    trace: _RequestTrace,
    *,
    required_capability: str | None,
    allow_streaming: bool,
) -> Response:
    """Corps de `proxy_request` ; `trace` y est complétée au fil des étapes."""
    request_start_time = time.monotonic()

    # ── Lire le body ──────────────────────────────────────────────────────────
    try:
        body_bytes = await request.body()
        body = json.loads(body_bytes) if body_bytes else {}
    except (ValueError, RecursionError):
        # ValueError couvre JSONDecodeError et UnicodeDecodeError (corps qui
        # n'est pas de l'UTF-8) ; RecursionError, une imbrication démesurée.
        # Trois fautes du client, qui ne doivent pas ressortir en 500.
        return trace.refuse(
            "bad_request",
            _openai_error(400, "Corps JSON invalide.", "invalid_request_error"),
        )

    if not isinstance(body, dict):
        return trace.refuse(
            "bad_request",
            _openai_error(400, "Le corps JSON doit être un objet.", "invalid_request_error"),
        )
    if "model" in body and body["model"] is not None and not isinstance(body["model"], str):
        return trace.refuse(
            "bad_request",
            _openai_error(400, "Le champ 'model' doit être une chaîne.", "invalid_request_error"),
        )

    # ── Bornes de génération (avant tout travail de VRAM) ─────────────────────
    # Placé ici pour que le refus ne coûte ni chargement ni éviction : un client
    # mal formé ne doit pas pouvoir forcer un cold start.
    bounds_refusal = _validate_generation_bounds(body)
    if bounds_refusal is not None:
        trace.model = _registered_model(model_manager, body.get("model"))
        return trace.refuse("bad_request", bounds_refusal)
    body = _apply_generation_cap(body, path)

    # ── Résoudre le modèle ────────────────────────────────────────────────────
    model_id = _resolve_model_id(body, model_manager)
    if not model_id:
        return trace.refuse("bad_request", _openai_error(
            400,
            "Aucun modèle spécifié et aucun modèle activé dans le registre. "
            "Précisez le champ 'model' dans votre requête.",
            "invalid_request_error",
        ))
    trace.model = _registered_model(model_manager, model_id)

    # ── Capability exigée par la route ────────────────────────────────────────
    if required_capability is not None:
        refusal = _capability_refusal(model_manager, model_id, required_capability)
        if refusal is not None:
            return trace.refuse("capability", refusal)

    if allow_streaming:
        is_streaming = bool(body.get("stream", False))
    else:
        # Route non streamante : `stream` n'active pas le chemin SSE et ne part
        # pas vers le backend, qui répondrait une erreur ou un corps inattendu.
        is_streaming = False
        body = {
            key: value
            for key, value in body.items()
            if key not in ("stream", "stream_options")
        }

    trace.stream = is_streaming
    trace.has_tools = bool(body.get("tools") or body.get("functions"))
    trace.has_images = _has_images(body)

    # ── Quota mensuel strict (avant chargement du modèle) ─────────────────────
    # Réserve les tokens en vol et plafonne `max_tokens`/`n_predict` au budget
    # restant avant toute opération VRAM.
    quota_lease: QuotaLease | None = None
    monthly_limit = int(user.get("monthly_token_limit") or 0)
    # Toujours calculée sur les routes qui consomment des tokens : un échec
    # après envoi ou un stream interrompu (comptes illimités compris) garde au
    # moins l'estimation du prompt dans `usage_log`.
    prompt_estimate = (
        _estimate_prompt_tokens(body, path) if path in _QUOTA_CONSUMING_ROUTES else 0
    )
    if monthly_limit > 0 and path in _QUOTA_CONSUMING_ROUTES:
        is_gen = path in _GENERATION_ROUTES
        registry = getattr(model_manager, "registry", None)
        model_cfg = registry.get(model_id) if registry is not None else None
        if model_cfg is not None and not getattr(model_cfg, "enabled", True):
            # Même réservation qu'un modèle inconnu : un modèle désactivé ne
            # doit pas se distinguer par la taille de contexte réservée.
            model_cfg = None
        ctx_fallback = getattr(getattr(model_cfg, "llama_params", None), "ctx_size", None)
        quota_lease, output_budget, used_snapshot = await acquire_quota_lease(
            user_id=user["user_id"],
            monthly_limit=monthly_limit,
            prompt_estimate=prompt_estimate,
            is_streaming=is_streaming,
            requested_output=_requested_output_bound(body) if is_gen else None,
            max_output_fallback=ctx_fallback if is_gen else None,
            require_output_room=is_gen,
        )
        if quota_lease is None:
            return trace.refuse("quota", _openai_error(
                429,
                f"Quota de tokens atteint ou insuffisant pour cette requête "
                f"({used_snapshot:,}/{monthly_limit:,} sur 30 jours glissants).",
                "rate_limit_error",
            ))
        if is_gen:
            body = _cap_body_to_budget(body, path, output_budget, ctx_fallback)

    lease_handed_off = False
    try:
        # ── Charger le modèle ─────────────────────────────────────────────────
        model_events.set_load_source("v1")
        loaded = await _load_model(model_manager, model_id)
        if isinstance(loaded, _LoadRefusal):
            return trace.refuse(loaded.reason, loaded.response)
        manager = loaded
        trace.served_by(manager)

        # Identifiant posé par le middleware HTTP (OPS-004) : c'est celui que le
        # client a reçu dans `X-Request-Id` et celui que le journal d'accès a
        # écrit. Le tirer à nouveau ici donnerait trois identifiants différents
        # pour une seule requête. Le repli couvre les appels directs en test.
        request_id = current_or_new_request_id()
        start_time = time.monotonic()
        # File de capacité et chargement compris ; `duration_ms` prend la suite
        # à partir de `start_time`, sur toutes les lignes de cette requête.
        trace.admission_ms = _bounded_int((start_time - request_start_time) * 1000)

        if is_streaming:
            # Pré-flight : la connexion upstream est ouverte ICI, avant de renvoyer
            # la StreamingResponse. Un 4xx/5xx du backend (ou une erreur de
            # transport) est donc converti en vraie réponse HTTP AVANT le premier
            # octet SSE, au lieu d'être relayé comme un flux 200 contenant un JSON
            # d'erreur brut. Le générateur ne fait plus que relayer les chunks.
            # Chaque tentative pose son propre pin de garde (`_StreamGuard`).
            body_with_usage = {**body, "stream_options": {"include_usage": True}}
            retry_allowed = _retry_before_first_byte_enabled()
            prior_prompt_charge = False

            while True:
                guard = _StreamGuard(manager)
                try:
                    opened = await _open_upstream_stream(
                        manager, path, body_with_usage, request_id
                    )
                except BaseException as exc:
                    # Échec ou annulation (client parti, arrêt) : aucun timer
                    # n'est armé, le pin de garde est rendu ici, une fois.
                    guard.release()
                    if not isinstance(exc, Exception):
                        raise
                    await _report_if_unreachable(manager, exc)
                    if not (retry_allowed and isinstance(exc, _BACKEND_UNREACHABLE_ERRORS)):
                        lease_handed_off = True
                        return _stream_preflight_failure(
                            exc,
                            manager,
                            user,
                            request_id,
                            start_time,
                            quota_lease=quota_lease,
                            trace=trace,
                            prompt_estimate=prompt_estimate,
                            prior_prompt_charge=prior_prompt_charge,
                        )
                    failure = exc
                else:
                    break
                # Aucun octet n'est parti : unique nouvelle tentative sur le
                # placement que retient le gestionnaire après le signalement.
                retry_allowed = False
                prior_prompt_charge = prior_prompt_charge or _failure_accounting(
                    failure, prompt_estimate
                )[1]
                loaded = await _reload_for_retry(model_manager, model_id, request_id, failure)
                if isinstance(loaded, _LoadRefusal):
                    # Issue finale de la requête : sa ligne d'usage, une seule.
                    # La tentative précédente peut avoir atteint le backend avant
                    # d'échouer : elle conserve l'estimation du prompt.
                    lease_handed_off = True
                    charged, estimated = _failure_accounting(failure, prompt_estimate)
                    _schedule_usage_log(
                        user=user,
                        model_id=manager.model.id,
                        request_id=request_id,
                        status_code=loaded.response.status_code,
                        start_time=start_time,
                        prompt_tokens=charged,
                        completion_tokens=(
                            _retained_completion_tokens(quota_lease, prompt_estimate)
                            if estimated
                            else 0
                        ),
                        usage_estimated=estimated,
                        quota_lease=quota_lease,
                        trace=trace,
                    )
                    return loaded.response
                manager = loaded
                trace.served_by(manager)

            upstream_status = opened.response.status_code
            if upstream_status >= 400:
                # Statut d'erreur reçu avant tout octet SSE : on lit le corps pour
                # décider du relais, on referme le contexte (finally), puis on
                # répond avec une vraie erreur HTTP (mêmes sémantiques que
                # _non_stream_proxy).
                raw_body: bytes | None
                try:
                    raw_body = await opened.response.aread()
                except httpx.RequestError as exc:
                    # Reset en pleine lecture du corps d'erreur : pas de relais
                    # possible, on retombe sur l'enveloppe 502 générique.
                    log.error(
                        "Lecture du corps d'erreur de llama-server '%s' interrompue : %s",
                        manager.model.id, exc,
                    )
                    raw_body = None
                finally:
                    # Sur TOUS les chemins de cette branche : contexte rendu au
                    # pool et pin de garde relâché — jamais de fuite, même si la
                    # lecture du corps a échoué.
                    await _discard_opened(opened)
                    guard.release()
                try:
                    data = json.loads(raw_body) if raw_body is not None else None
                except ValueError:
                    data = None
                body_text = _upstream_error_body_for_log(raw_body or b"")
                if isinstance(data, dict):
                    # Le corps amont complet reste dans les journaux serveur
                    # (jamais renvoyé au client) pour corrélation par rid.
                    log.warning(
                        "Réponse d'erreur de llama-server '%s' (HTTP %d, rid=%s) : %s",
                        manager.model.id, upstream_status, request_id, body_text,
                    )
                    lease_handed_off = True
                    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                    if not usage:
                        usage = {
                            "prompt_tokens": data.get("tokens_evaluated", 0),
                            "completion_tokens": data.get("tokens_predicted", 0),
                        }
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or 0)
                    usage_estimated = False
                    if prior_prompt_charge and not (prompt_tokens or completion_tokens):
                        # Une erreur JSON sans compteurs ne doit pas effacer la
                        # charge d'une tentative précédente partie avant l'échec.
                        prompt_tokens = prompt_estimate
                        completion_tokens = _retained_completion_tokens(
                            quota_lease, prompt_estimate
                        )
                        usage_estimated = True
                    _schedule_usage_log(
                        user=user,
                        model_id=manager.model.id,
                        request_id=request_id,
                        status_code=upstream_status,
                        start_time=start_time,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        usage_estimated=usage_estimated,
                        quota_lease=quota_lease,
                        trace=trace,
                    )
                    return JSONResponse(
                        content=_sanitized_upstream_error(upstream_status, data),
                        status_code=upstream_status,
                    )
                log.error(
                    "Réponse non-JSON de llama-server '%s' (HTTP %d, rid=%s) "
                    "sur un stream : %s",
                    manager.model.id, upstream_status, request_id, body_text,
                )
                lease_handed_off = True
                _schedule_usage_log(
                    user=user,
                    model_id=manager.model.id,
                    request_id=request_id,
                    status_code=502,
                    start_time=start_time,
                    prompt_tokens=prompt_estimate,
                    usage_estimated=True,
                    quota_lease=quota_lease,
                    trace=trace,
                )
                return _openai_error(502, "Réponse invalide du backend d'inférence.", "server_error")

            # Aucun await d'ici au return : le timer ne court qu'à partir du
            # moment où seul le démarrage du générateur reste attendu.
            def _never_started() -> None:
                # Client parti avant que Starlette n'itère la réponse : le
                # modèle a travaillé, la requête garde au moins l'estimation du
                # prompt (499).
                trace.in_flight.close()
                _schedule_usage_log(
                    user=user,
                    model_id=manager.model.id,
                    request_id=request_id,
                    status_code=_CLIENT_CLOSED_STATUS,
                    start_time=start_time,
                    prompt_tokens=prompt_estimate,
                    usage_estimated=True,
                    quota_lease=quota_lease,
                    trace=trace,
                )

            trace.in_flight.mark_streaming()
            guard.arm(opened, quota_lease=quota_lease, on_unclaimed=_never_started)
            trace.handed_off = True
            lease_handed_off = True
            return StreamingResponse(
                _stream_proxy(
                    user=user,
                    request_id=request_id,
                    start_time=start_time,
                    manager=manager,
                    opened=opened,
                    on_start=guard.release,
                    telemetry_start_time=request_start_time,
                    quota_lease=quota_lease,
                    trace=trace,
                    prompt_estimate=prompt_estimate,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            retry_allowed = _retry_before_first_byte_enabled()
            prior_prompt_charge = False
            while True:
                manager.pin()
                try:
                    response = await _non_stream_proxy(
                        path, body, user, request_id, start_time, manager,
                        request=request, raise_unreachable=retry_allowed,
                        quota_lease=quota_lease, trace=trace,
                        prompt_estimate=prompt_estimate,
                        prior_prompt_charge=prior_prompt_charge,
                    )
                    lease_handed_off = True
                    return response
                except _BACKEND_UNREACHABLE_ERRORS as exc:
                    # Relevée seulement si `raise_unreachable` : déjà signalée,
                    # et aucune réponse client n'existe encore.
                    failure = exc
                finally:
                    manager.unpin()
                # Pin de cette tentative relâché : le placement fautif reste
                # évinçable pendant le rechargement.
                retry_allowed = False
                prior_prompt_charge = prior_prompt_charge or _failure_accounting(
                    failure, prompt_estimate
                )[1]
                loaded = await _reload_for_retry(model_manager, model_id, request_id, failure)
                if isinstance(loaded, _LoadRefusal):
                    # Issue finale de la requête : sa ligne d'usage, une seule,
                    # comme pour un échec de transport sans nouvelle tentative.
                    lease_handed_off = True
                    charged, estimated = _failure_accounting(failure, prompt_estimate)
                    _schedule_usage_log(
                        user=user,
                        model_id=manager.model.id,
                        request_id=request_id,
                        status_code=loaded.response.status_code,
                        start_time=start_time,
                        prompt_tokens=charged,
                        completion_tokens=(
                            _retained_completion_tokens(quota_lease, prompt_estimate)
                            if estimated
                            else 0
                        ),
                        usage_estimated=estimated,
                        quota_lease=quota_lease,
                        trace=trace,
                    )
                    return loaded.response
                manager = loaded
                trace.served_by(manager)
    finally:
        if quota_lease is not None and not lease_handed_off:
            quota_lease.release()


# ── Proxy non-streaming ───────────────────────────────────────────────────────

# Statut journalisé quand le client raccroche avant la réponse (convention
# nginx « client closed request »), comme le chemin streaming.
_CLIENT_CLOSED_STATUS = 499

# Détection légère des tokens dans un chunk SSE déjà au format public : tolère
# les espaces JSON et compte chaque choix porteur de contenu.
_CONTENT_TOKEN_RE = re.compile(
    r'"(?:content|reasoning_content|text)"\s*:\s*"(?!")'
)
_TOOL_CALLS_RE = re.compile(r'"tool_calls"\s*:\s*\[')
_TOOL_NONEMPTY_RE = re.compile(r'"(?:name|arguments)"\s*:\s*"(?!")')


async def _wait_for_disconnect(request: Request) -> bool:
    """
    Attend la déconnexion du client. True si elle est constatée.

    Le corps a déjà été lu par `proxy_request` : le prochain message ASGI ne
    peut être que `http.disconnect`, émis par uvicorn à la fermeture de la
    socket (ou, sous TestClient/ASGITransport, après la réponse — la tâche
    est annulée avant). Le `receive` vu ici est celui d'uvicorn : le
    middleware de main.py (`RequestLogMiddleware`, ASGI pur) le transmet
    sans intermédiaire.

    Tout autre résultat (message inattendu, pas de canal `receive`, erreur)
    rend False : on ne sait rien, et la requête upstream suit son cours
    normal — jamais d'annulation sur un doute.
    """
    try:
        message = await request.receive()
    except asyncio.CancelledError:
        raise
    except Exception:
        return False
    return message.get("type") == "http.disconnect"


async def _cancel_and_wait(task: asyncio.Task) -> None:
    """
    Annule `task` et attend sa fin, sans avaler une annulation de l'appelant.

    Annuler la requête httpx ferme sa connexion : c'est ce qui libère le slot
    llama.cpp (le serveur arrête la génération sur socket fermée).
    """
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
    except Exception as exc:
        log.debug("Requête upstream annulée : %s", exc)


async def _non_stream_proxy(
    path: str,
    body: dict,
    user: dict,
    request_id: str,
    start_time: float,
    manager: ServerManager,
    *,
    request: Request | None = None,
    raise_unreachable: bool = False,
    quota_lease: QuotaLease | None = None,
    trace: _RequestTrace | None = None,
    prompt_estimate: int = 0,
    prior_prompt_charge: bool = False,
) -> Response:
    """
    Relaie une requête non streamante.

    request : la requête entrante, pour surveiller la déconnexion du client.
    uvicorn n'annule PAS un handler non streamant quand le client raccroche :
    sans cette surveillance, la génération continuait jusqu'à son terme (sans
    borne si MAX_NEW_TOKENS_PER_REQUEST = 0), slot GPU occupé et modèle
    pinné pour une réponse que personne ne lira. On fait donc courir l'appel
    upstream contre la déconnexion ; si elle gagne, l'appel est annulé (la
    connexion fermée libère le slot llama.cpp) et une ligne d'usage 499 est
    écrite. Le pin reste relâché par le finally de `proxy_request`.

    raise_unreachable : une erreur de `_BACKEND_UNREACHABLE_ERRORS` est
    signalée puis relevée au lieu d'être convertie en 502/504, pour que
    `proxy_request` rejoue la requête sur un nouveau placement (mode cluster).
    """
    # Client partagé : on emprunte une connexion keep-alive du pool. Ne
    # jamais fermer ce client ici — il vit toute la durée du processus.
    client = get_http_client()
    upstream = asyncio.ensure_future(client.post(
        manager.llama_url(path),
        json=body,
        headers=_upstream_headers(manager, request_id),
    ))
    watcher: asyncio.Task | None = None
    if request is not None and getattr(request, "receive", None) is not None:
        watcher = asyncio.ensure_future(_wait_for_disconnect(request))

    def _log_failure(
        status_code: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        *,
        usage_estimated: bool = False,
    ) -> None:
        # Échec après envoi : au minimum l'estimation du prompt (et, en
        # non-streaming, la réservation de sortie conservée) ; un échec prouvé
        # avant envoi garde 0.
        _schedule_usage_log(
            user=user,
            model_id=manager.model.id,
            request_id=request_id,
            status_code=status_code,
            start_time=start_time,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            usage_estimated=usage_estimated,
            quota_lease=quota_lease,
            task_name="log_usage",
            trace=trace,
        )

    try:
        if watcher is not None:
            await asyncio.wait({upstream, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if (
                not upstream.done()
                and not watcher.cancelled()
                and watcher.result() is True
            ):
                await _cancel_and_wait(upstream)
                log.info(
                    "Client déconnecté avant la réponse de '%s' : requête "
                    "upstream annulée (rid=%s).",
                    manager.model.id, request_id,
                )
                _log_failure(
                    _CLIENT_CLOSED_STATUS,
                    prompt_estimate,
                    _retained_completion_tokens(quota_lease, prompt_estimate),
                    usage_estimated=True,
                )
                # Personne ne lira cette réponse ; elle ne sert qu'au journal
                # d'accès du middleware.
                return _openai_error(
                    _CLIENT_CLOSED_STATUS,
                    "Requête abandonnée : client déconnecté.",
                    "invalid_request_error",
                )
        response = await upstream
    except httpx.RequestError as exc:
        await _report_if_unreachable(manager, exc)
        if raise_unreachable and isinstance(exc, _BACKEND_UNREACHABLE_ERRORS):
            # Aucune ligne d'usage ici : la nouvelle tentative écrira celle de
            # l'issue finale de la requête.
            raise
        charged, estimated = _failure_accounting(exc, prompt_estimate)
        if prior_prompt_charge and not estimated:
            charged, estimated = prompt_estimate, True
        completion = (
            _retained_completion_tokens(quota_lease, prompt_estimate)
            if estimated
            else 0
        )
        if isinstance(exc, httpx.TimeoutException):
            _log_failure(504, charged, completion, usage_estimated=estimated)
            return _openai_error(504, "Timeout : le modèle n'a pas répondu à temps.", "server_error")
        log.error("Erreur de connexion à llama-server '%s' : %s", manager.model.id, exc)
        _log_failure(502, charged, completion, usage_estimated=estimated)
        return _openai_error(502, "Impossible de joindre le backend d'inférence.", "server_error")
    finally:
        if watcher is not None and not watcher.done():
            watcher.cancel()
        if not upstream.done():
            # Annulation du handler lui-même (arrêt du serveur…) : on ne
            # laisse pas la génération tourner sans propriétaire.
            upstream.cancel()

    large = len(response.content) >= _COOPERATIVE_JSON_MIN_BYTES
    try:
        if large:
            data = await _loads_cooperative(response.content)
        else:
            data = response.json()
    except ValueError:
        if response.status_code >= 400:
            log.error(
                "Réponse non-JSON de llama-server '%s' (HTTP %d, rid=%s) : %s",
                manager.model.id, response.status_code, request_id,
                _upstream_error_body_for_log(response.content),
            )
        else:
            # HTTP 2xx dont le JSON est tronqué/invalide : le corps peut porter
            # une complétion ou un extrait de prompt — jamais dans les journaux.
            log.error(
                "Réponse non-JSON de llama-server '%s' (HTTP %d, rid=%s, "
                "%d octets) : corps non journalisé.",
                manager.model.id, response.status_code, request_id,
                len(response.content),
            )
        _log_failure(
            502,
            prompt_estimate,
            _retained_completion_tokens(quota_lease, prompt_estimate),
            usage_estimated=True,
        )
        return _openai_error(502, "Réponse invalide du backend d'inférence.", "server_error")

    usage: dict = {}
    shape: dict[str, int | None] = {}
    finish_reason: str | None = None
    # Le backend répond déjà sous l'identifiant public (`--alias`) : ses octets
    # repartent tels quels, sans second encodage (la moitié du coût d'une
    # grosse réponse d'embeddings, PERF-009). `NaN`/`Infinity`, que le décodeur
    # Python accepte mais que JSON n'admet pas, gardent le chemin réencodé et
    # son refus : le relais brut ne doit pas transmettre un corps invalide.
    # Une seule clé `"model"` exigée : le décodeur ne garde que la dernière
    # d'une clé en double, l'autre partirait telle quelle chez le client.
    relay_raw = (
        response.status_code < 400
        and isinstance(data, dict)
        and data.get("model") == manager.model.id
        and response.content.count(b'"model"') == 1
        and b"NaN" not in response.content
        and b"Infinity" not in response.content
    )
    if response.status_code >= 400:
        # Corps amont complet seulement dans les journaux serveur ; le client
        # reçoit une enveloppe sanitisée (jamais de chemin ni de détail brut).
        log.warning(
            "Réponse d'erreur de llama-server '%s' (HTTP %d, rid=%s) : %s",
            manager.model.id, response.status_code, request_id,
            _upstream_error_body_for_log(response.content),
        )
    if isinstance(data, dict):
        if response.status_code < 400:
            data["model"] = manager.model.id
        # Forme de la requête, lue dans le corps déjà décodé (aucun second parse).
        shape = _request_shape(data.get("timings"))
        finish_reason = _finish_reason(data)

        # Supporte le format OpenAI {"usage": {...}} ET le format natif llama.cpp
        # /completion qui retourne {"tokens_predicted": N, "tokens_evaluated": M}.
        usage = data.get("usage") or {
            "prompt_tokens": data.get("tokens_evaluated", 0),
            "completion_tokens": data.get("tokens_predicted", 0),
        }

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    usage_estimated = False
    if (
        prior_prompt_charge
        and response.status_code >= 400
        and not (prompt_tokens or completion_tokens)
    ):
        # La 2e tentative a répondu une erreur JSON sans compteurs : la charge
        # de la 1re tentative, partie avant l'échec de transport, reste due.
        prompt_tokens = prompt_estimate
        completion_tokens = _retained_completion_tokens(quota_lease, prompt_estimate)
        usage_estimated = True

    _schedule_usage_log(
        user=user,
        model_id=manager.model.id,
        request_id=request_id,
        status_code=response.status_code,
        start_time=start_time,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        usage_estimated=usage_estimated,
        shape=shape,
        quota_lease=quota_lease,
        task_name="log_usage",
        trace=trace,
        finish_reason=finish_reason,
    )

    if response.status_code >= 400:
        # État extrait/usage déjà journalisé : on ne renvoie que l'enveloppe sure.
        data = _sanitized_upstream_error(response.status_code, data)
    if relay_raw:
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type="application/json",
        )
    if large:
        # Mêmes octets que `JSONResponse(content=data)` (verrouillé par
        # test_large_non_stream_body_is_byte_identical_to_jsonresponse).
        return Response(
            content=await _dumps_cooperative(data),
            status_code=response.status_code,
            media_type="application/json",
        )
    return JSONResponse(content=data, status_code=response.status_code)


# ── JSON volumineux : parse et sérialisation par tranches ─────────────────────
#
# Une réponse d'embeddings de 5,5 Mo coûtait ~84 ms de `json.loads` +
# `json.dumps` d'un seul tenant sur la boucle d'événements : pendant ce temps,
# plus aucun stream SSE n'avançait. `asyncio.to_thread` ne règle RIEN ici
# (mesuré : même blocage de 84 ms) — les codecs C du module json gardent le
# GIL du début à la fin de l'appel. On découpe donc le travail en appels C
# bornés, et la main est rendue à la boucle toutes les
# `_COOPERATIVE_SLICE_SECONDS` :
#
#   - le premier niveau du document (un objet) est parcouru à la main ;
#   - un tableau de premier niveau est décodé par FENÊTRES d'environ
#     `_ARRAY_WINDOW_CHARS` caractères : on coupe la fenêtre sur une virgule et
#     on décode « [ » + tranche + « ] » d'un seul appel C. La coupe n'est
#     acceptée que si ce décodage consomme exactement la tranche — une virgule
#     prise dans une chaîne ou un élément imbriqué laisse une chaîne ou un
#     crochet ouvert et échoue ; on essaie alors la virgule précédente.
#     Décoder élément par élément coûtait 7 à 15 fois le codec C sur un
#     tableau de scalaires (`/v1/tokenize`) : un appel Python par token ;
#   - un tableau dont le premier élément est gros (embeddings : ~20 Ko par
#     vecteur) est décodé élément par élément : le surcoût par élément y est
#     négligeable, et une fenêtre ne contiendrait que des virgules internes ;
#   - à l'encodage, un tableau de premier niveau est encodé par tranches de
#     taille comparable : l'encodage compact est compositionnel
#     (`encode(l) == "[" + ",".join(encode(tranche)[1:-1]) + "]"`).
#
# Résultat identique à `json.loads` et aux octets de `JSONResponse`.
#
# Limite connue, assumée : seul le PREMIER niveau est découpé. Un gros tableau
# imbriqué plus bas — `{"data":[{"embedding":[[…], …]}]}` d'un modèle
# d'embeddings sans pooling, 5,4 Mo — reste décodé d'un bloc (~57 ms).

# Taille de corps à partir de laquelle on passe au traitement par tranches.
# En dessous, le coût d'un bloc reste de l'ordre de la milliseconde.
_COOPERATIVE_JSON_MIN_BYTES = 256 * 1024
# Travail CPU maximal enchaîné avant de rendre la main à la boucle.
_COOPERATIVE_SLICE_SECONDS = 0.002
# Taille visée d'un appel C, au décodage comme à l'encodage (~0,2 ms).
_ARRAY_WINDOW_CHARS = 64 * 1024
# Coupes essayées dans une fenêtre avant de passer à l'élément par élément.
_ARRAY_CUT_ATTEMPTS = 4
# Au-delà de cette taille de premier élément, un tableau est décodé élément
# par élément (le surcoût Python par élément devient négligeable).
_ARRAY_WINDOWED_MAX_ELEMENT_CHARS = 2048

_json_scan_once = json.scanner.make_scanner(json.JSONDecoder())
_json_skip_ws = json.decoder.WHITESPACE.match
# Mêmes options que `JSONResponse.render`.
_json_encode = json.JSONEncoder(
    ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":"),
).encode


class _CpuSlice:
    """Rend la main à la boucle quand la tranche de CPU courante est épuisée."""

    def __init__(self) -> None:
        self._started = time.perf_counter()

    async def checkpoint(self) -> None:
        if time.perf_counter() - self._started >= _COOPERATIVE_SLICE_SECONDS:
            await asyncio.sleep(0)
            self._started = time.perf_counter()


def _skip_ws(text: str, index: int) -> int:
    return _json_skip_ws(text, index).end()


def _scan_value(text: str, index: int) -> tuple[object, int]:
    try:
        return _json_scan_once(text, index)
    except StopIteration as exc:
        raise json.JSONDecodeError("Expecting value", text, exc.value) from None


def _scan_array_window(text: str, index: int) -> tuple[list, int, bool] | None:
    """
    Décode d'un appel C les éléments du tableau à partir de `index` (début
    d'un élément), dans la limite d'une fenêtre.

    Retourne (éléments, index suivant, fermé) : `fermé` si le crochet du
    tableau a été atteint (index suivant = après « ] »), sinon l'index suit
    la virgule de coupe. None si aucune coupe valide n'a été trouvée.
    """
    limit = index + _ARRAY_WINDOW_CHARS
    cut = text.rfind(",", index, limit)
    for _ in range(_ARRAY_CUT_ATTEMPTS):
        if cut <= index:
            break
        chunk = "[" + text[index:cut] + "]"
        try:
            values, end = _json_scan_once(chunk, 0)
        except (StopIteration, ValueError):
            cut = text.rfind(",", index, cut)
            continue
        if end == len(chunk):
            return values, cut + 1, False
        # Le tableau s'est refermé AVANT la coupe, sur un « ] » du texte : le
        # décodage de cette portion est celui du texte original.
        return values, index + end - 1, True
    if limit >= len(text) or "]" in text[index:limit]:
        # Pas de coupe utilisable : le tableau se termine peut-être dans la
        # fenêtre (dernier élément, ou virgules toutes après la fermeture).
        try:
            values, end = _json_scan_once("[" + text[index:limit], 0)
        except (StopIteration, ValueError):
            return None
        return values, index + end - 1, True
    return None


async def _loads_array(text: str, index: int, cpu: _CpuSlice) -> tuple[list, int]:
    """Décode le tableau qui commence à `index`, par fenêtres ou par élément."""
    values: list = []
    index = _skip_ws(text, index + 1)
    if text.startswith("]", index):
        return values, index + 1
    # Premier élément décodé seul : sa taille choisit la stratégie.
    value, after = _scan_value(text, index)
    values.append(value)
    windowed = after - index < _ARRAY_WINDOWED_MAX_ELEMENT_CHARS
    index = after
    while True:
        await cpu.checkpoint()
        index = _skip_ws(text, index)
        if text.startswith("]", index):
            return values, index + 1
        if not text.startswith(",", index):
            raise json.JSONDecodeError("Expecting ',' delimiter", text, index)
        index = _skip_ws(text, index + 1)
        if windowed:
            window = _scan_array_window(text, index)
            if window is not None:
                batch, index, closed = window
                values.extend(batch)
                if closed:
                    return values, index
                # `index` suit déjà la virgule de coupe : l'élément suivant
                # commence là, sans séparateur à relire.
                await cpu.checkpoint()
                index = _skip_ws(text, index)
                value, index = _scan_value(text, index)
                values.append(value)
                continue
            # Aucune coupe valide (éléments imbriqués) : élément par élément
            # pour la suite de ce tableau.
            windowed = False
        value, index = _scan_value(text, index)
        values.append(value)


async def _loads_cooperative(raw: bytes) -> object:
    """Équivalent de `json.loads(raw)` qui rend la main entre les tranches."""
    text = raw.decode(json.detect_encoding(raw), "surrogatepass")
    index = _skip_ws(text, 0)
    if not text.startswith("{", index):
        return json.loads(text)
    cpu = _CpuSlice()
    result: dict = {}
    index = _skip_ws(text, index + 1)
    if text.startswith("}", index):
        index += 1
    else:
        while True:
            if not text.startswith('"', index):
                raise json.JSONDecodeError(
                    "Expecting property name enclosed in double quotes", text, index
                )
            key, index = _scan_value(text, index)
            index = _skip_ws(text, index)
            if not text.startswith(":", index):
                raise json.JSONDecodeError("Expecting ':' delimiter", text, index)
            index = _skip_ws(text, index + 1)
            if text.startswith("[", index):
                value, index = await _loads_array(text, index, cpu)
            else:
                value, index = _scan_value(text, index)
                await cpu.checkpoint()
            # Clé dupliquée : dernière valeur, première position — comme json.loads.
            result[key] = value
            index = _skip_ws(text, index)
            if text.startswith("}", index):
                index += 1
                break
            if not text.startswith(",", index):
                raise json.JSONDecodeError("Expecting ',' delimiter", text, index)
            index = _skip_ws(text, index + 1)
    if _skip_ws(text, index) != len(text):
        raise json.JSONDecodeError("Extra data", text, index)
    return result


async def _dumps_array(value: list, cpu: _CpuSlice) -> str:
    """Encode un tableau par tranches de ~`_ARRAY_WINDOW_CHARS` caractères."""
    if not value:
        return "[]"
    first = _json_encode(value[0])
    step = max(1, _ARRAY_WINDOW_CHARS // (len(first) + 1))
    parts = [first]
    for start in range(1, len(value), step):
        await cpu.checkpoint()
        parts.append(_json_encode(value[start:start + step])[1:-1])
    return "[" + ",".join(parts) + "]"


async def _dumps_cooperative(data: object) -> bytes:
    """Mêmes octets que `JSONResponse(content=data).body`, par tranches."""
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
        return _json_encode(data).encode("utf-8")
    cpu = _CpuSlice()
    members: list[str] = []
    for key, value in data.items():
        if isinstance(value, list):
            members.append(f"{_json_encode(key)}:{await _dumps_array(value, cpu)}")
        else:
            members.append(f"{_json_encode(key)}:{_json_encode(value)}")
        await cpu.checkpoint()
    return ("{" + ",".join(members) + "}").encode("utf-8")


# ── Proxy streaming SSE ───────────────────────────────────────────────────────

async def _stream_proxy(
    user: dict,
    request_id: str,
    start_time: float,
    manager: ServerManager,
    opened: _OpenedStream,
    *,
    on_start: Callable[[], None] | None = None,
    telemetry_start_time: float | None = None,
    quota_lease: QuotaLease | None = None,
    trace: _RequestTrace | None = None,
    prompt_estimate: int = 0,
) -> AsyncGenerator[bytes, None]:
    """
    Générateur async qui pipe les chunks SSE de llama-server vers le client.

    La connexion upstream est déjà ouverte (pré-flight de `proxy_request`,
    via `_open_upstream_stream`) : ce générateur n'ouvre plus rien, il
    devient propriétaire de `opened` et le rend au pool dans son finally.

    Chaque événement est relayé dès sa réception, y compris lorsque la
    requête contient des tools. Les extensions du backend comme
    ``reasoning_content`` sont préservées : les réécrire ou les supprimer
    casserait les harness compatibles DeepSeek et fausserait le TTFT visible.

    Pin/unpin : manager.pin() est appelé en premier (avant tout yield) et
    manager.unpin() est garanti dans le finally, même en cas de déconnexion
    client (GeneratorExit) ou d'exception réseau. Cela protège le modèle
    contre une éviction LRU pendant toute la durée du stream.

    Le finally planifie aussi la ligne d'usage terminale, UNE seule fois par
    requête (499 = déconnexion client). Rien après le finally d'un générateur
    fermé ne s'exécutant jamais, ce log ne peut plus vivre en dehors.

    on_start : callback appelé dès que le pin du stream est posé — utilisé par
    proxy_request pour relâcher son pin de garde.
    """
    manager.pin()
    if on_start is not None:
        on_start()
    prompt_tokens = 0
    completion_tokens = 0
    usage_reported = False
    usage_estimated = False
    quota_exceeded = False
    status_code = 200
    # Déjà vrai si le garde a clos la requête avant ce démarrage tardif.
    terminal_logged = trace is not None and trace.accounted
    ttft_recorded = False
    ttft_start = start_time if telemetry_start_time is None else telemetry_start_time
    # Forme de la requête pour `usage_log` : `timings` du dernier chunk qui en
    # porte (llama-server le pose sur le chunk final), et délai du premier
    # token depuis `start_time` (comme `duration_ms`, chargement du modèle exclu).
    timings: object = None
    ttft_ms: int | None = None
    finish_reason: str | None = None

    def _record_ttft(chunk: dict) -> None:
        nonlocal ttft_recorded, ttft_ms
        if ttft_recorded:
            return
        meaningful = any(
            bool(choice.get("delta", {}).get("content"))
            or bool(choice.get("delta", {}).get("reasoning_content"))
            or bool(choice.get("delta", {}).get("tool_calls"))
            for choice in chunk.get("choices", [])
        )
        if not meaningful:
            return
        now = time.monotonic()
        TTFT_SECONDS.observe(
            max(0.0, now - ttft_start),
            model=manager.model.id,
            node=getattr(manager, "telemetry_node", "local"),
        )
        ttft_ms = _bounded_int((now - start_time) * 1000)
        ttft_recorded = True

    # Champ `model` tel que llama-server l'écrit quand il répond déjà sous
    # l'identifiant public (`--alias`, JSON compact sans espace).
    public_model_field = '"model":' + json.dumps(manager.model.id)

    def _relay_unparsed(line: str) -> bool:
        """
        Vrai si `line` peut être relayée sans décodage : rien à lire ni à
        réécrire dedans. C'est le cas de presque tous les tokens d'un stream.

        Un guillemet non échappé n'existe dans un JSON qu'autour d'une clé ou
        d'une valeur chaîne : `"usage"` ou `"timings"` absents, la ligne ne
        porte ni usage ni timings ; `"model"` absent, ou présent une seule fois
        et déjà sous l'identifiant public, il n'y a rien à réécrire. Les
        marqueurs de contenu tolèrent les espaces JSON ; un champ `model`
        sérialisé avec espaces retombe simplement sur le décodage lent.
        `"finish_reason":null` accompagne CHAQUE token : la clé ne mène au
        décodage que si l'une de ses occurrences n'est pas ce `null`. Un doute
        (le mot dans le texte généré, un autre format) mène au décodage : le
        chemin lent reste le seul juge, jamais l'inverse.
        """
        if (
            quota_lease is not None
            or not ttft_recorded
            or '"usage"' in line
            or '"timings"' in line
            or (
                finish_reason is None
                and line.count('"finish_reason"') != line.count('"finish_reason":null')
            )
        ):
            return False
        if '"model"' not in line:
            return True
        return line.count('"model"') == 1 and public_model_field in line

    def _rewrite_line(line: str) -> str:
        nonlocal prompt_tokens, completion_tokens, timings, usage_reported, quota_exceeded
        nonlocal finish_reason
        if not line.startswith("data: ") or line == "data: [DONE]":
            return line
        if _relay_unparsed(line):
            # Chemin rapide : chaque delta de contenu non vide (ou fragment
            # tool_calls avec name/arguments non vide) vaut 1 token, même
            # heuristique que _count_stream_chunk_tokens ; deltas vides,
            # choices vides et tool_calls vides/null ne comptent pas.
            content_tokens = len(_CONTENT_TOKEN_RE.findall(line))
            has_tool_call = False
            for match in _TOOL_CALLS_RE.finditer(line):
                tail = line[match.end():].lstrip()
                if tail.startswith("{") and _TOOL_NONEMPTY_RE.search(tail):
                    has_tool_call = True
                    break
            completion_tokens += content_tokens + int(has_tool_call)
            return line
        try:
            chunk = json.loads(line[6:])
        except json.JSONDecodeError:
            return line
        if not isinstance(chunk, dict):
            return line
        chunk_tokens = _count_stream_chunk_tokens(chunk)
        if quota_lease is not None and chunk_tokens > 0:
            if not quota_lease.consume_stream_tokens(chunk_tokens):
                quota_exceeded = True
                return ""
        completion_tokens += chunk_tokens
        rewritten = False
        if "model" in chunk and chunk["model"] != manager.model.id:
            chunk["model"] = manager.model.id
            rewritten = True
        if isinstance(usage := chunk.get("usage"), dict):
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)
            if p_tok > 0 or c_tok > 0:
                prompt_tokens = p_tok
                completion_tokens = c_tok
                usage_reported = True
        elif "tokens_evaluated" in chunk or "tokens_predicted" in chunk:
            p_tok = int(chunk.get("tokens_evaluated") or 0)
            c_tok = int(chunk.get("tokens_predicted") or 0)
            if p_tok > 0 or c_tok > 0:
                prompt_tokens = p_tok
                completion_tokens = c_tok
                usage_reported = True
        if chunk.get("timings") is not None:
            timings = chunk["timings"]
        if finish_reason is None:
            finish_reason = _finish_reason(chunk)
        _record_ttft(chunk)
        if not rewritten:
            # Rien de modifié : les octets du backend, sans réencodage.
            return line
        return "data: " + json.dumps(chunk, ensure_ascii=False)

    # Un événement SSE = ses lignes non vides, terminées par une ligne vide.
    # On relaie chaque événement upstream en UN seul chunk (un seul envoi
    # ASGI) : lignes jointes par « \n », terminateur « \n\n ». Relayer ligne à
    # ligne coûtait deux envois par token (la ligne, puis un « \n » isolé),
    # envoyait trois sauts de ligne au client, et aurait coupé en deux un
    # événement multi-lignes (`event:` + `data:`).
    event_lines: list[str] = []

    def _frame() -> bytes:
        framed = ("\n".join(event_lines) + "\n\n").encode()
        event_lines.clear()
        return framed

    try:
        response = opened.response
        async for line in response.aiter_lines():
            if line:
                rewritten = _rewrite_line(line)
                if quota_exceeded:
                    event_lines.clear()
                    break
                event_lines.append(rewritten)
            elif event_lines:
                yield _frame()
        if quota_exceeded:
            status_code = 429
            yield _sse_error(
                "Quota de tokens atteint.",
                error_type="rate_limit_error",
                code="429",
            ).encode()
        elif event_lines:
            # Dernier événement sans ligne vide finale : relayé tel quel.
            yield _frame()

    except httpx.TimeoutException as exc:
        await _report_if_unreachable(manager, exc)
        err = _sse_error("Timeout d'inférence dépassé.")
        status_code = 504
        if event_lines:
            yield _frame()
        yield err.encode()
    except httpx.RequestError as exc:
        await _report_if_unreachable(manager, exc)
        log.error("Erreur stream llama-server '%s' : %s", manager.model.id, exc)
        err = _sse_error("Erreur de connexion au backend d'inférence.")
        status_code = 502
        if event_lines:
            yield _frame()
        yield err.encode()
    except (GeneratorExit, asyncio.CancelledError):
        # Déconnexion client (aclose/annulation) : aucun yield ni await de
        # flux ici — le nettoyage vit uniquement dans le finally, qui doit
        # pouvoir s'exécuter jusqu'au bout sans rien re-yielder.
        status_code = 499
        raise
    except Exception:
        status_code = 500
        log.exception("Erreur inattendue dans le stream '%s'", manager.model.id)
        raise
    finally:
        # Garantie absolue : fermeture du contexte upstream (rendu au pool du
        # client partagé — jamais le client lui-même), unpin, puis UNE ligne
        # d'usage terminale, même si le client se déconnecte (GeneratorExit),
        # si une exception réseau survient, ou si le stream se termine
        # normalement.
        #
        # Bouclier anyio : sous uvicorn (asgi spec_version 2.3), Starlette
        # itère la réponse dans un task group et ANNULE la scope à la
        # déconnexion client. anyio re-livre alors CancelledError à CHAQUE
        # await de la scope (boucle call_soon tant que la scope reste
        # annulée) : sans bouclier, le premier await du finally échouait et
        # sautait unpin + la ligne 499 — fuite de _active_requests, modèle
        # plus jamais idle-évictable. La scope bouclier réparente la tâche
        # hors de portée de la re-livraison : le nettoyage est ininterruptible.
        if trace is not None:
            trace.in_flight.close()
        with anyio.CancelScope(shield=True):
            try:
                await opened.ctx.__aexit__(None, None, None)
            except Exception as exc:
                log.debug("Fermeture du stream upstream ignorée : %s", exc)
            manager.unpin()
            if not terminal_logged:
                terminal_logged = True
                if not usage_reported:
                    # Pas de chunk `usage` (interruption, échec ou runtime qui
                    # ne le rapporte pas) : estimation du prompt et des chunks
                    # de contenu observés, marquée dans `usage_log`.
                    prompt_tokens = (
                        quota_lease.prompt_estimate
                        if quota_lease is not None
                        else prompt_estimate
                    )
                    usage_estimated = True
                usage_task = _schedule_usage_log(
                    user=user,
                    model_id=manager.model.id,
                    request_id=request_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    status_code=status_code,
                    start_time=start_time,
                    usage_estimated=usage_estimated,
                    shape={**_request_shape(timings), "ttft_ms": ttft_ms},
                    quota_lease=quota_lease,
                    trace=trace,
                    finish_reason=finish_reason,
                )
                # Sous annulation, la tâche fire-and-forget risque de ne jamais
                # tourner (loop en cours d'arrêt, task group en teardown) : on
                # l'attend ici, sous bouclier, UNIQUEMENT quand la tâche
                # courante est réellement annulée (cancelling() > 0). Chemin
                # normal : cancelling() == 0 → fire-and-forget pur, zéro
                # latence ajoutée. Une erreur DB ne doit jamais masquer la
                # GeneratorExit/CancelledError en cours de re-raise.
                if asyncio.current_task().cancelling() > 0:
                    try:
                        await usage_task
                    except Exception as exc:
                        log.debug(
                            "Ligne d'usage terminale non écrite (annulation) : %s",
                            exc,
                        )


# ── /v1/models ────────────────────────────────────────────────────────────────

# Date de création annoncée aux clients OpenAI. Le registre ne datant pas ses
# entrées, la valeur est constante et volontairement inerte — un timestamp
# fabriqué à la volée ferait croire à un modèle recréé à chaque appel.
_MODEL_CREATED = 1704067200


def _model_object(model) -> dict:
    """Entrée « model » au format OpenAI, partagée par la liste et l'unitaire."""
    return {
        "id": model.id,
        "object": "model",
        "created": _MODEL_CREATED,
        "owned_by": "local-uppa",
        "description": model.description,
        "capabilities": list(model.capabilities),
    }


def models_response(model_manager: ModelManager) -> JSONResponse:
    """
    Retourne la liste des modèles activés dans le registre.
    Compatible avec openai.models.list().
    """
    enabled_models = model_manager.registry.list_enabled()
    return JSONResponse(content={
        "object": "list",
        "data": [_model_object(model) for model in enabled_models],
    })


def model_response(model_manager: ModelManager, model_id: str) -> JSONResponse:
    """
    Retourne une entrée unique — contrat OpenAI « retrieve model ».
    Compatible avec openai.models.retrieve().

    Même visibilité que `models_response` : seuls les modèles activés sont
    exposés. Un identifiant inconnu ET un modèle désactivé renvoient le même
    404 `model_not_found` : la liste n'annonce pas les modèles désactivés, et
    l'unitaire ne doit pas être le canal qui révèle leur existence.
    """
    requested = (model_id or "").strip()
    for model in model_manager.registry.list_enabled():
        if model.id == requested:
            return JSONResponse(content=_model_object(model))
    return _model_not_found(requested)


def _capability_refusal(
    model_manager: ModelManager,
    model_id: str,
    capability: str,
) -> JSONResponse | None:
    """
    Refuse une route spécialisée quand le modèle ne déclare pas `capability`.

    Le contrôle précède `ensure_model_loaded` : charger plusieurs Go de VRAM
    pour répondre 400 offrirait un déni de service GPU à coût nul. Un modèle
    INCONNU du registre n'est pas tranché ici — on laisse le chargement
    produire le 404 `model_not_found` habituel, pour qu'un identifiant
    inexistant réponde la même chose sur toutes les routes.
    """
    model = model_manager.registry.get(model_id)
    if model is None or not getattr(model, "enabled", True):
        # Inconnu ou désactivé : même 404 `model_not_found` plus loin, sans
        # révéler l'existence du modèle par un 400 de capability.
        return None
    if capability in (getattr(model, "capabilities", ()) or ()):
        return None
    return _openai_error(
        400,
        f"Le modèle '{model.id}' ne déclare pas la capability "
        f"'{capability}' — route indisponible pour ce modèle.",
        "invalid_request_error",
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _model_not_found(model_id: str) -> JSONResponse:
    """404 générique partagé par inconnu, désactivé et routes publiques."""
    return _openai_error(
        404,
        f"Modèle '{model_id}' introuvable ou désactivé.",
        "model_not_found",
    )


# Taille maximale du corps d'erreur amont versée au journal serveur : un
# backend défaillant ne doit ni saturer les journaux ni bloquer l'event loop.
_UPSTREAM_ERROR_LOG_MAX_BYTES = 2048

# Champs `type`/`code` d'erreur amont jugés sûrs : identifiant court
# snake_case minuscule (pas de chemin, d'espace, de point ni de tiret). Tout
# le reste est remplacé par les valeurs génériques.
_SAFE_ERROR_FIELD_RE = re.compile(r"[a-z0-9_]{1,64}")


def _upstream_error_body_for_log(raw: bytes) -> str:
    """
    Extrait borné du corps amont pour le journal serveur, échappé sur une ligne.

    `repr` neutralise retours à la ligne et caractères de contrôle ; la
    troncature à 2048 octets garde les journaux bornés. Jamais renvoyé au client.
    """
    truncated = len(raw) > _UPSTREAM_ERROR_LOG_MAX_BYTES
    excerpt = raw[:_UPSTREAM_ERROR_LOG_MAX_BYTES].decode("utf-8", errors="replace")
    if truncated:
        return f"{excerpt!r} ... [tronqué, {len(raw)} octets]"
    return repr(excerpt)


_UPSTREAM_ERROR_MESSAGES = {
    400: "Requête invalide refusée par le backend d'inférence.",
    401: "Authentification refusée par le backend d'inférence.",
    403: "Accès refusé par le backend d'inférence.",
    404: "Ressource introuvable sur le backend d'inférence.",
    413: "Requête trop volumineuse refusée par le backend d'inférence.",
    429: "Le backend d'inférence est temporairement surchargé.",
    503: "Le backend d'inférence est temporairement indisponible.",
}


def _upstream_error_message(status_code: int) -> str:
    """Message générique français, sans aucun détail du backend."""
    message = _UPSTREAM_ERROR_MESSAGES.get(status_code)
    if message is not None:
        return message
    if 500 <= status_code < 600:
        return "Erreur du backend d'inférence."
    return "Le backend d'inférence a rejeté la requête."


def _upstream_error_type(status_code: int) -> str:
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_error"
    if status_code == 404:
        return "not_found_error"
    if status_code == 429:
        return "rate_limit_error"
    if 500 <= status_code < 600:
        return "server_error"
    return "invalid_request_error"


def _safe_upstream_error_field(value: object) -> str | None:
    """Retourne un `type`/`code` amont s'il est sûr, sinon None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return None
    if _SAFE_ERROR_FIELD_RE.fullmatch(value) is None:
        return None
    return value


def _sanitized_upstream_error(status_code: int, data: object) -> dict:
    """
    Enveloppe OpenAI sanitisée pour une erreur HTTP du backend.

    Ne recopie jamais `message` ni aucun champ brut : seuls `type` et `code`
    sûrs sont préservés, sinon remplacés par les valeurs génériques.
    """
    upstream = data.get("error") if isinstance(data, dict) else None
    error_type = None
    code = None
    if isinstance(upstream, dict):
        error_type = _safe_upstream_error_field(upstream.get("type"))
        code = _safe_upstream_error_field(upstream.get("code"))
    message = _upstream_error_message(status_code)
    if error_type == "exceed_context_size_error":
        message = "Le contexte de la requête dépasse la taille maximale du modèle."
    return {
        "error": {
            "message": message,
            "type": error_type or _upstream_error_type(status_code),
            "code": code or str(status_code),
        }
    }


def _openai_error(
    status_code: int,
    message: str,
    error_type: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "code": str(status_code),
            }
        },
    )


def _sse_error(
    message: str,
    *,
    error_type: str = "server_error",
    code: str | None = None,
) -> str:
    """Formate une erreur comme chunk SSE final."""
    error: dict[str, str] = {"message": message, "type": error_type}
    if code is not None:
        error["code"] = code
    payload = json.dumps({"error": error})
    return f"data: {payload}\n\ndata: [DONE]\n\n"
