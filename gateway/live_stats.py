"""
État instantané du trafic d'inférence et refus agrégés.

Deux besoins que `usage_log` ne couvre pas :

  - les requêtes refusées AVANT le modèle (clé invalide, débit, quota, file
    pleine…) n'y ont aucune ligne. Elles sont comptées ici par minute UTC,
    puis versées dans la table `refusals` toutes les FLUSH_INTERVAL_SECONDS.
    Une rafale de 401 coûte un incrément par requête et une ligne par minute,
    jamais une écriture par requête ;
  - ce qui se passe MAINTENANT (requêtes et streams en vol, arrivées sur
    60 s) n'existe dans aucune table.

Périmètre : les routes d'inférence seulement (`endpoint_for`). `GET /v1/models`
et `/v1/capacity` n'y entrent pas : ce sont des lectures sans modèle, souvent
interrogées en boucle par les clients, qui noieraient les vrais refus. Un 401
sur ces routes reste visible dans le journal d'accès.

Aucune donnée personnelle : des étiquettes à vocabulaire fermé, l'identifiant
d'un modèle du registre et un `user_id`.

Tout est synchrone et vit sur la boucle asyncio : pas d'`await`, donc pas de
verrou, entre la lecture et l'écriture d'un compteur.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Mapping

import database as db
from aio_compat import wait_for

log = logging.getLogger(__name__)

# Vocabulaire fermé des refus prononcés AVANT le modèle.
REFUSAL_REASONS: tuple[str, ...] = (
    "auth_missing", "auth_invalid", "rate_limit", "quota", "bad_request",
    "model_unknown", "model_disabled", "capability", "queue_full",
    "queue_timeout", "model_reserved", "no_capacity", "load_failed", "internal",
)
_REASONS = frozenset(REFUSAL_REASONS)

# Étiquette de chaque route d'inférence, par chemin public ou par chemin du
# backend (`proxy_request` ne connaît que le second pour la (dé)tokenisation).
_ENDPOINT_BY_PATH = {
    "/v1/chat/completions": "chat",
    "/v1/completions": "completions",
    "/v1/completion": "completion",
    "/completion": "completion",
    "/v1/embeddings": "embeddings",
    "/v1/tokenize": "tokenize",
    "/tokenize": "tokenize",
    "/v1/detokenize": "detokenize",
    "/detokenize": "detokenize",
}
ENDPOINTS = frozenset(_ENDPOINT_BY_PATH.values())

FLUSH_INTERVAL_SECONDS = 10.0
# Attente maximale de l'écriture en cours, puis du dernier vidage, à l'arrêt.
# Plus longue que le `busy_timeout` SQLite (5 s) : une base verrouillée rend
# son erreur d'elle-même, sans annulation au milieu de la transaction.
_STOP_TIMEOUT_SECONDS = 7.0
# Au-delà, le détail (modèle, route, utilisateur) d'une NOUVELLE clé est
# abandonné ; son compte, jamais.
_MAX_PENDING_KEYS = 2_000
# Place réservée aux clés repliées (minute, raison, statut). Dépassée seulement
# si la base refuse les écritures pendant longtemps : la minute se fige alors.
_MAX_FOLDED_KEYS = 500

_RATE_WINDOW_SECONDS = 60
_ACTIVE_WINDOW_SECONDS = 300.0
_MAX_ACTIVE_USERS = 10_000

# Horloges injectables par les tests.
_clock = time.monotonic
_wall_clock = time.time

# (minute, reason, status, model, endpoint, user_id)
_Key = tuple[str, str, int, str, str, int]

_UPSERT = (
    "INSERT INTO refusals (minute, reason, status, model, endpoint, user_id, count) "
    "VALUES (?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT (minute, reason, status, model, endpoint, user_id) "
    "DO UPDATE SET count = count + excluded.count"
)


def endpoint_for(path: str) -> str:
    """Étiquette de la route d'inférence, ou '' si `path` n'en est pas une."""
    return _ENDPOINT_BY_PATH.get(path, "")


def endpoint_for_scope(scope: Mapping[str, object]) -> str:
    """Étiquette de la route d'inférence depuis un scope ASGI, `root_path` retiré."""
    path = scope.get("path")
    if not isinstance(path, str):
        return ""
    root = scope.get("root_path")
    if isinstance(root, str) and root:
        prefix = root.rstrip("/")
        if prefix and path.startswith(prefix):
            rest = path[len(prefix):]
            if not rest or rest.startswith("/"):
                path = rest or "/"
    return endpoint_for(path)


class _SlidingCounter:
    """Événements des 60 dernières secondes, en 60 cases d'une seconde."""

    def __init__(self) -> None:
        self._counts = [0] * _RATE_WINDOW_SECONDS
        self._seconds = [-_RATE_WINDOW_SECONDS] * _RATE_WINDOW_SECONDS

    def add(self) -> None:
        second = int(_clock())
        slot = second % _RATE_WINDOW_SECONDS
        if self._seconds[slot] != second:
            self._seconds[slot] = second
            self._counts[slot] = 0
        self._counts[slot] += 1

    def total(self) -> int:
        oldest = int(_clock()) - _RATE_WINDOW_SECONDS
        return sum(
            count for second, count in zip(self._seconds, self._counts) if second > oldest
        )


class _Stats:
    """Tout l'état du module : `reset()` le remplace d'un bloc."""

    def __init__(self) -> None:
        self.in_flight = 0
        self.streaming = 0
        self.arrivals = _SlidingCounter()
        self.refusals = _SlidingCounter()
        # Cumul par raison depuis le démarrage, pour l'exposition Prometheus.
        self.refusal_totals = dict.fromkeys(REFUSAL_REASONS, 0)
        # user_id → requêtes en vol ; user_id → dernière activité (la plus
        # ancienne en tête, donc purge en O(1) amorti).
        self.busy_users: dict[object, int] = {}
        self.recent_users: OrderedDict[object, float] = OrderedDict()
        self.pending: dict[_Key, int] = {}
        # (reason, status) → clé d'accueil quand même les clés repliées débordent.
        self.last_resort: dict[tuple[str, int], _Key] = {}

    # ── Utilisateurs actifs ───────────────────────────────────────────────────

    def touch_user(self, user_id: object) -> None:
        self.recent_users[user_id] = _clock()
        self.recent_users.move_to_end(user_id)
        self._purge_users()

    def _purge_users(self) -> None:
        cutoff = _clock() - _ACTIVE_WINDOW_SECONDS
        while self.recent_users:
            oldest = next(iter(self.recent_users))
            if (
                self.recent_users[oldest] >= cutoff
                and len(self.recent_users) <= _MAX_ACTIVE_USERS
            ):
                break
            del self.recent_users[oldest]

    def active_users(self) -> int:
        self._purge_users()
        # Un stream plus long que la fenêtre garde son utilisateur actif.
        return len(self.recent_users) + sum(
            1 for user_id in self.busy_users if user_id not in self.recent_users
        )

    # ── Refus en attente d'écriture ───────────────────────────────────────────

    def add_refusal(self, key: _Key, count: int) -> None:
        key = self._bounded(key)
        self.pending[key] = self.pending.get(key, 0) + count

    def _bounded(self, key: _Key) -> _Key:
        if key in self.pending or len(self.pending) < _MAX_PENDING_KEYS:
            return key
        minute, reason, status = key[:3]
        folded: _Key = (minute, reason, status, "", "", 0)
        if (
            folded in self.pending
            or len(self.pending) < _MAX_PENDING_KEYS + _MAX_FOLDED_KEYS
        ):
            return folded
        return self.last_resort.setdefault((reason, status), folded)

    def take_pending(self) -> dict[_Key, int]:
        batch, self.pending = self.pending, {}
        self.last_resort = {}
        return batch

    def restore(self, batch: dict[_Key, int]) -> None:
        for key, count in batch.items():
            self.add_refusal(key, count)


class InFlight:
    """
    Une requête en vol, de son arrivée dans le proxy à son dernier octet.

    `close()` est idempotent : la requête, le générateur SSE et le garde d'un
    stream jamais démarré peuvent tous l'appeler sans décompter deux fois. Le
    jeton garde l'état sur lequel il a compté : après `reset()`, un
    retardataire ne rend pas négatif le compteur suivant.
    """

    __slots__ = ("_stats", "_user_id", "_open", "_streaming")

    def __init__(self, stats: _Stats, user_id: object) -> None:
        self._stats = stats
        self._user_id = user_id
        self._open = True
        self._streaming = False
        stats.in_flight += 1
        stats.busy_users[user_id] = stats.busy_users.get(user_id, 0) + 1
        stats.touch_user(user_id)

    def mark_streaming(self) -> None:
        """Le backend a accepté le stream : des tokens arrivent ou vont arriver."""
        if self._open and not self._streaming:
            self._streaming = True
            self._stats.streaming += 1

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        stats = self._stats
        stats.in_flight -= 1
        if self._streaming:
            stats.streaming -= 1
        remaining = stats.busy_users.get(self._user_id, 0) - 1
        if remaining > 0:
            stats.busy_users[self._user_id] = remaining
        else:
            stats.busy_users.pop(self._user_id, None)
        stats.touch_user(self._user_id)


_stats = _Stats()


# ── Comptage (chemin de requête) ──────────────────────────────────────────────

def note_arrival() -> None:
    """Une requête d'inférence arrive, qu'elle soit ensuite servie ou refusée."""
    _stats.arrivals.add()


def track(user_id: object) -> InFlight:
    """Compte une requête en vol jusqu'à `close()`."""
    return InFlight(_stats, user_id)


def record_refusal(
    reason: str, status: int, *, model: str = "", endpoint: str = "", user_id: int = 0
) -> None:
    """
    Compte un refus en mémoire ; l'écriture SQLite est périodique et agrégée.

    `model` doit être un identifiant du registre, ou '' : l'appelant le vérifie,
    car un nom inventé par le client est du texte libre (et une clé par nom).
    """
    if reason not in _REASONS:
        reason = "internal"
    if endpoint not in ENDPOINTS:
        endpoint = ""
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 0:
        user_id = 0
    minute = time.strftime("%Y-%m-%d %H:%M", time.gmtime(_wall_clock()))
    _stats.refusals.add()
    _stats.refusal_totals[reason] += 1
    _stats.add_refusal((minute, reason, int(status), model, endpoint, user_id), 1)


def refusal_totals() -> dict[str, int]:
    """Refus par raison depuis le démarrage : ne redescend jamais, zéros compris."""
    return dict(_stats.refusal_totals)


def snapshot() -> dict:
    """
    Compteurs instantanés lus par le collecteur de télémétrie.

    `requests_per_minute` compte les ARRIVÉES : les refus de
    `refusals_per_minute` en font partie.
    """
    # Import tardif : rate_limiter importe ce module pour compter ses refus.
    from rate_limiter import total_in_flight_tokens

    return {
        "in_flight": _stats.in_flight,
        "streaming": _stats.streaming,
        "requests_per_minute": _stats.arrivals.total(),
        "refusals_per_minute": _stats.refusals.total(),
        "active_users_5m": _stats.active_users(),
        "reserved_tokens": total_in_flight_tokens(),
    }


# ── Écriture périodique ───────────────────────────────────────────────────────

_flush_failing = False


async def flush() -> bool:
    """
    Verse les refus en attente dans `refusals`. False si la base a refusé : les
    comptes sont alors remis en mémoire et repartiront au prochain passage.

    Une seule transaction, sur une connexion dédiée : tout le lot est écrit ou
    rien ne l'est, donc le remettre en mémoire ne compte jamais deux fois.
    """
    global _flush_failing
    stats = _stats
    batch = stats.take_pending()
    if not batch:
        return True
    try:
        async with db.get_db() as conn:
            await conn.executemany(_UPSERT, [(*key, count) for key, count in batch.items()])
            await conn.commit()
    except BaseException as exc:
        stats.restore(batch)
        if not isinstance(exc, Exception):
            raise
        # Une ligne par panne, pas une toutes les dix secondes.
        if not _flush_failing:
            log.warning(
                "Écriture des refus agrégés impossible, conservés en mémoire : %s", exc
            )
        _flush_failing = True
        return False
    _flush_failing = False
    return True


class _Flusher:
    """Boucle d'écriture liée à UNE boucle d'événements."""

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._stopping = asyncio.Event()
        self.task = self.loop.create_task(self._run(), name="refusals-flush")

    async def _run(self) -> None:
        while not self._stopping.is_set():
            try:
                await wait_for(self._stopping.wait(), timeout=FLUSH_INTERVAL_SECONDS)
            except TimeoutError:
                try:
                    await flush()
                except Exception:
                    log.exception("Vidage des refus agrégés interrompu.")

    async def stop(self) -> None:
        # Arrêt par signal et non par annulation : annuler pendant le COMMIT
        # laisserait ignorer si le lot a été écrit.
        self._stopping.set()
        await asyncio.wait({self.task}, timeout=_STOP_TIMEOUT_SECONDS)
        if not self.task.done():
            self.task.cancel()
            await asyncio.wait({self.task}, timeout=1.0)


_flusher: _Flusher | None = None


def start() -> None:
    """
    Démarre l'écriture périodique des refus. Idempotent sur une même boucle ;
    une tâche restée sur une boucle précédente (lifespan relancé par
    TestClient) est oubliée, pas réutilisée.
    """
    global _flusher
    current = _flusher
    if (
        current is not None
        and current.loop is asyncio.get_running_loop()
        and not current.task.done()
    ):
        return
    _flusher = _Flusher()


async def stop() -> None:
    """Arrête l'écriture périodique après un dernier vidage. Idempotent."""
    global _flusher
    current, _flusher = _flusher, None
    if current is not None and current.loop is asyncio.get_running_loop():
        await current.stop()
    try:
        await wait_for(flush(), timeout=_STOP_TIMEOUT_SECONDS)
    except TimeoutError:
        log.warning("Dernier vidage des refus agrégés abandonné : base occupée.")


def reset() -> None:
    """Remet tous les compteurs à zéro (tests)."""
    global _stats, _flusher, _flush_failing
    _stats = _Stats()
    _flusher = None
    _flush_failing = False
