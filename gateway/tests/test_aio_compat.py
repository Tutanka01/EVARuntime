"""
`aio_compat.wait_for` : `asyncio.wait_for` sans la perte d'annulation de
Python 3.11, et garde-fou qui l'impose dans le code produit.

Sous 3.11, `asyncio.wait_for` rend le résultat quand la tâche appelante est
annulée au tour de boucle où l'attendu se termine : trois tests cluster se
figeaient en CI (boucle de polling de 5 min) et une attente de capacité
annulée évinçait puis chargeait pour un client parti.
"""
from __future__ import annotations

import ast
import asyncio
import sys
from pathlib import Path

import pytest

import aio_compat

REPO_ROOT = Path(__file__).resolve().parents[2]
PRODUCT_DIRS = (REPO_ROOT / "gateway", REPO_ROOT / "node_agent")


async def _cancel_in_wake_up_round(wait) -> str:
    """Annule la tâche au tour même où son événement est posé."""
    event = asyncio.Event()

    async def waiter() -> str:
        await wait(event.wait(), 5.0)
        return "réveillée"

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0)  # la tâche attend l'événement
    event.set()
    task.cancel()
    try:
        return await task
    except asyncio.CancelledError:
        return "annulée"


@pytest.mark.anyio
async def test_cancellation_in_the_wake_up_round_is_delivered():
    assert await _cancel_in_wake_up_round(aio_compat.wait_for) == "annulée"


@pytest.mark.anyio
@pytest.mark.skipif(sys.version_info >= (3, 12), reason="défaut propre à 3.11")
async def test_control_stdlib_wait_for_swallows_it_on_311():
    # Contrôle positif : sans lui, le test ci-dessus passerait aussi avec
    # `asyncio.wait_for` sur un interpréteur qui n'a pas le défaut.
    assert await _cancel_in_wake_up_round(asyncio.wait_for) == "réveillée"


@pytest.mark.anyio
async def test_result_and_timeout_are_unchanged():
    async def value() -> int:
        await asyncio.sleep(0)
        return 42

    assert await aio_compat.wait_for(value(), 1.0) == 42
    assert await aio_compat.wait_for(value(), None) == 42
    with pytest.raises(TimeoutError):
        await aio_compat.wait_for(asyncio.Event().wait(), 0.01)


@pytest.mark.anyio
async def test_timeout_during_cleanup_after_a_cancellation_stays_a_timeout():
    # Nettoyage après un cancel (tâche déjà « cancelling ») : l'échéance doit
    # rester un TimeoutError, sinon un `except TimeoutError: SIGKILL` ne tourne
    # pas. C'est ce qui exclut `asyncio.timeout` en 3.11.0–3.11.2 (Debian 12).
    outcome: list[str] = []

    async def cleanup_after_cancel() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            try:
                await aio_compat.wait_for(asyncio.Event().wait(), 0.01)
            except TimeoutError:
                outcome.append("timeout")
            raise

    task = asyncio.create_task(cleanup_after_cancel())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert outcome == ["timeout"]


def _stdlib_wait_for_calls(path: Path) -> list[int]:
    """Lignes de `path` qui appellent `asyncio.wait_for` (ou l'importent)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "wait_for"
            and isinstance(node.value, ast.Name)
            and node.value.id == "asyncio"
        ):
            lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module == "asyncio":
            if any(alias.name == "wait_for" for alias in node.names):
                lines.append(node.lineno)
    return lines


def _product_files() -> list[Path]:
    return [
        path
        for root in PRODUCT_DIRS
        for path in root.rglob("*.py")
        if not {"tests", ".venv", "node_modules", "static"} & set(path.parts)
    ]


def test_product_code_never_calls_stdlib_wait_for():
    files = _product_files()
    found = {
        path.relative_to(REPO_ROOT).as_posix(): lines
        for path in files
        if (lines := _stdlib_wait_for_calls(path))
    }
    # Contrôle positif : le scan voit l'appel du helper lui-même, et assez de
    # fichiers produits des deux composants pour que l'absence ait un sens.
    assert "gateway/aio_compat.py" in found
    assert any(p.parts[-2:] == ("cluster", "cluster_manager.py") for p in files)
    assert any(p.parts[-2:] == ("node_agent", "main.py") for p in files)
    del found["gateway/aio_compat.py"]
    assert found == {}, (
        "asyncio.wait_for perd l'annulation sous Python 3.11 : utiliser "
        "aio_compat.wait_for"
    )
