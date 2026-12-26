"""
Exécution des analyses hors de la boucle asyncio, avec un cache court.

Un calcul lit jusqu'à 30 jours de journal : il tourne dans un thread dédié, sur
sa propre connexion SQLite en lecture seule, jamais sur celles du chemin de
requête. Deux threads au plus : la console ne peut pas occuper toute la machine,
même avec dix onglets. Deux demandes identiques et simultanées n'en font qu'une.
"""
from __future__ import annotations

import asyncio
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import HTTPException

from config import settings

TTL_SECONDS = 12.0
MAX_ENTRIES = 64
MAX_IN_FLIGHT = 32

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="insights")
_results: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
_running: dict[Hashable, asyncio.Future] = {}
# Incrémentée à chaque invalidation : un calcul déjà lancé avant une mutation
# (anonymisation RGPD, révocation de clé…) ne peut plus réécrire sa photo dans
# le cache en se terminant.
_generation = 0
_in_flight = 0
_in_flight_lock = threading.Lock()


def _purge_expired(now: float) -> None:
    """Retire les entrées expirées pour ne pas garder en RAM des noms devenus périmés."""
    expired = [key for key, (expires, _) in _results.items() if now >= expires]
    for key in expired:
        _results.pop(key, None)


def _try_acquire_slot() -> bool:
    global _in_flight
    with _in_flight_lock:
        if _in_flight >= MAX_IN_FLIGHT:
            return False
        _in_flight += 1
        return True


def _release_slot() -> None:
    global _in_flight
    with _in_flight_lock:
        if _in_flight > 0:
            _in_flight -= 1


def _submit(loop: asyncio.AbstractEventLoop, compute: Callable[[], Any]) -> asyncio.Future:
    """Soumet un calcul au pool, borné à `MAX_IN_FLIGHT` tâches en attente ou actives."""
    if not _try_acquire_slot():
        raise HTTPException(
            status_code=503,
            detail="Trop d'analyses en cours ; réessayez dans quelques secondes.",
            headers={"Retry-After": "2"},
        )

    def _run() -> Any:
        try:
            return compute()
        finally:
            _release_slot()

    try:
        return loop.run_in_executor(_executor, _run)
    except BaseException:
        _release_slot()
        raise


def invalidate() -> None:
    """
    Oublie les résultats en cache et détache les calculs en cours.

    Appelé sur toute mutation admin (anonymisation RGPD, gestion des comptes,
    clés, modèles, acquittement d'événements) : aucune donnée effacée ou
    obsolète ne reste servie ni réinjectée par un calcul parti avant elle.
    """
    global _generation
    _generation += 1
    _results.clear()
    _running.clear()


def reset() -> None:
    """Oublie les résultats et les calculs en cours (tests)."""
    invalidate()


async def run(compute: Callable[[], Any]) -> Any:
    """Exécute `compute()` hors de la boucle asyncio dans le pool borné, sans cache."""
    loop = asyncio.get_running_loop()
    return await _submit(loop, compute)


async def cached(
    key: tuple,
    compute: Callable[[], Any],
    ttl: float = TTL_SECONDS,
    *,
    cache_none: bool = True,
) -> Any:
    """
    Résultat de `compute()` (fonction synchrone), au plus vieux de `ttl` secondes.
    Le résultat est partagé entre les appelants : ne jamais le modifier.
    """
    loop = asyncio.get_running_loop()
    # La base fait partie de la clé, et un futur ne se partage pas entre deux
    # boucles : les tests changent l'une et l'autre.
    key = (str(settings.db_path), *key)
    now = time.monotonic()
    _purge_expired(now)
    hit = _results.get(key)
    if hit is not None:
        _results.move_to_end(key)
        return hit[1]

    run_key = (id(loop), key)
    running = _running.get(run_key)
    if running is None:
        gen = _generation
        running = _submit(loop, compute)
        _running[run_key] = running

        def _store(done: asyncio.Future) -> None:
            if _running.get(run_key) is done:
                _running.pop(run_key, None)
            # `exception()` marque aussi l'erreur comme lue, si plus personne n'attend.
            if done.cancelled() or done.exception() is not None:
                return
            finished = time.monotonic()
            _purge_expired(finished)
            if gen != _generation or ttl <= 0:
                return
            value = done.result()
            if value is None and not cache_none:
                return
            _results[key] = (finished + ttl, value)
            _results.move_to_end(key)
            while len(_results) > MAX_ENTRIES:
                _results.popitem(last=False)

        running.add_done_callback(_store)
    # shield : un client qui part n'annule pas le calcul que d'autres attendent.
    return await asyncio.shield(running)
