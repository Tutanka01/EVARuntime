"""
Primitives asyncio correctes sur toutes les versions supportées (3.11+).

Python 3.11 (CI et Debian 12) a un défaut d'annulation que 3.12+ n'a plus : un
test qui passe sur un poste en 3.13/3.14 peut s'y figer. Ce module est la seule
porte d'entrée vers `asyncio.wait_for` dans le code produit (gateway et
node_agent) ; `tests/test_aio_compat.py` le vérifie.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")


async def wait_for(aw: Awaitable[T], timeout: float | None) -> T:
    """
    `asyncio.wait_for` qui ne perd jamais l'annulation de l'appelant.

    Python 3.11 : si la tâche appelante est annulée dans le même tour de boucle
    que la fin de `aw`, `asyncio.wait_for` rend le résultat au lieu de lever
    `CancelledError` (corrigé en 3.12, où `wait_for` repose sur
    `asyncio.timeout`). L'appelant continue alors pour une requête abandonnée :
    une attente de capacité évince et charge pour un client parti, une boucle de
    polling ne s'arrête qu'à son échéance en gardant ses locks.

    `asyncio.timeout` n'est pas un remplaçant sûr partout : en 3.11.0–3.11.2
    (Debian 12), dans une tâche déjà en cours d'annulation (nettoyage après un
    cancel), son échéance lève `CancelledError` au lieu de `TimeoutError` — un
    `except TimeoutError: SIGKILL` n'y tournerait jamais.

    L'annulation perdue reste comptée par `Task.cancelling()`, que seul
    `uncancel()` décrémente : un compteur qui a monté pendant l'attente alors
    que `wait_for` a rendu normalement est une annulation avalée, relevée ici.
    """
    task = asyncio.current_task()
    requested = task.cancelling() if task is not None else 0
    result = await asyncio.wait_for(aw, timeout)
    if task is not None and task.cancelling() > requested:
        raise asyncio.CancelledError
    return result
