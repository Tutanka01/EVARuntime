"""
Gardes de politique du dépôt : compatibilité annulation, asserts, audit CVE.

`aio_compat.wait_for` : `asyncio.wait_for` sans la perte d'annulation de
Python 3.11, et garde-fou qui l'impose dans le code produit.

Sous 3.11, `asyncio.wait_for` rend le résultat quand la tâche appelante est
annulée au tour de boucle où l'attendu se termine : trois tests cluster se
figeaient en CI (boucle de polling de 5 min) et une attente de capacité
annulée évinçait puis chargeait pour un client parti.

COR-021 — aucun invariant de production ne doit être porté par un `assert`.

`python -O` retire toutes les instructions `assert` du bytecode, et rien
n'interdit `-O` dans une unité systemd (`ExecStart=… python -O …`,
`PYTHONOPTIMIZE=1` dans l'`EnvironmentFile`). Un garde-fou écrit `assert x is not
None` disparaît alors en silence : le refus explicite se transforme en
`AttributeError` opaque quelques lignes plus loin, au pire moment et sans nommer
la cause.

Ce test balaie **tout le code de production** des deux composants et échoue à la
première instruction `assert` rencontrée. Il porte un contrôle positif : sans lui,
un scanner cassé (mauvaise racine, filtre trop large, AST muet) resterait vert
en devenant aveugle — exactement le mode de panne que ce dépôt a déjà rencontré
sur les tests d'absence.

La CI ne doit pas transformer une CVE en avertissement permanent.
"""
from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

import aio_compat

# `gateway/tests/` → `gateway/` → racine du dépôt.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import dependency_audit  # noqa: E402

PRODUCT_DIRS = (REPO_ROOT / "gateway", REPO_ROOT / "node_agent")

# Répertoires qui ne sont pas du code de production : les tests ont le droit
# d'employer `assert`, c'est leur langage. Les environnements virtuels et les
# caches ne sont pas notre code du tout.
EXCLUDED_DIRS = frozenset({
    "tests", ".venv", "venv", "__pycache__", ".git",
    ".pytest_cache", ".ruff_cache", ".mypy_cache",
})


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


def production_sources() -> list[Path]:
    """Modules Python de production des deux composants, tests exclus."""
    fichiers: list[Path] = []
    for racine in PRODUCT_DIRS:
        if not racine.is_dir():
            continue
        for chemin in racine.rglob("*.py"):
            if EXCLUDED_DIRS & set(chemin.relative_to(racine).parts):
                continue
            fichiers.append(chemin)
    return sorted(fichiers)


def assert_lines(source: str) -> list[int]:
    """Numéros de ligne des instructions `assert` d'un source Python."""
    return [
        noeud.lineno
        for noeud in ast.walk(ast.parse(source))
        if isinstance(noeud, ast.Assert)
    ]


# ── Contrôle positif ──────────────────────────────────────────────────────────

def test_the_scanner_can_actually_see_an_assert() -> None:
    """
    Sans ce contrôle, un scanner aveugle rendrait le test d'absence inerte.

    Trois choses sont prouvées : l'AST repère un `assert`, il ne confond pas un
    appel nommé `assert_something()` avec l'instruction, et il descend dans les
    corps imbriqués (une classe, une méthode, un `try`).
    """
    assert assert_lines("assert x is not None\n") == [1]
    assert assert_lines("assertions = 3\nself.assert_called_once()\n") == []
    imbrique = (
        "class A:\n"
        "    def m(self):\n"
        "        try:\n"
        "            assert self.x\n"
        "        except Exception:\n"
        "            pass\n"
    )
    assert assert_lines(imbrique) == [4]


def test_the_scanner_actually_sees_the_repository() -> None:
    """Contrôle positif du périmètre : la liste balayée n'est ni vide ni tronquée."""
    sources = production_sources()
    noms = {chemin.name for chemin in sources}
    assert len(sources) > 40, f"périmètre suspect : {len(sources)} fichiers seulement"
    # Des modules des deux composants, et du sous-paquet visé par COR-021.
    assert {"main.py", "llama_version.py", "runtime_resolver.py"} <= noms
    assert any(chemin.parent.name == "node_agent" for chemin in sources)
    assert not any("tests" in chemin.parts for chemin in sources)


# ── L'absence proprement dite ─────────────────────────────────────────────────

@pytest.mark.parametrize(
    "source", production_sources(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_no_assert_carries_a_production_invariant(source: Path) -> None:
    lignes = assert_lines(source.read_text(encoding="utf-8"))
    assert not lignes, (
        f"{source.relative_to(REPO_ROOT)} porte un invariant par `assert` (ligne(s) "
        f"{lignes}). Sous `python -O` il disparaît et le refus devient une erreur "
        "opaque : levez une exception nommée, ou retournez un refus explicite."
    )


# ── Politique d'audit des dépendances ────────────────────────────────────────

def test_exception_complete_is_transmise_a_chaque_audit(tmp_path):
    exceptions_file = tmp_path / "exceptions.txt"
    exceptions_file.write_text(
        "GHSA-abcd-1234-zzzz|2026-09-01|SEC-123|Pas de chemin atteignable\n",
        encoding="utf-8",
    )
    rules = dependency_audit.load_exceptions(
        exceptions_file, today=date(2026, 8, 3)
    )
    lock = tmp_path / "requirements.lock"
    lock.write_text("example==1.0 --hash=sha256:" + "a" * 64 + "\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(command, *, check):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    assert dependency_audit.run_audits([lock], rules, runner=runner) == 0
    assert calls and "--require-hashes" in calls[0]
    assert "--disable-pip" in calls[0]
    assert calls[0][calls[0].index("--ignore-vuln") + 1] == "GHSA-abcd-1234-zzzz"


@pytest.mark.parametrize(
    "line, expected",
    [
        ("CVE-2025-0001|2026-08-02|SEC-1|temporaire", "expirée"),
        ("CVE-2025-0001|jamais|SEC-1|temporaire", "date d'expiration"),
        ("CVE-2025-0001|2026-09-01||temporaire", "format attendu"),
    ],
)
def test_exception_expiree_ou_incomplete_bloque_avant_audit(tmp_path, line, expected):
    exceptions_file = tmp_path / "exceptions.txt"
    exceptions_file.write_text(line + "\n", encoding="utf-8")

    with pytest.raises(dependency_audit.ExceptionPolicyError, match=expected):
        dependency_audit.load_exceptions(exceptions_file, today=date(2026, 8, 3))


def test_fichier_reel_ne_contient_aucune_exception_active():
    assert dependency_audit.load_exceptions(
        dependency_audit.DEFAULT_EXCEPTIONS, today=date(2026, 8, 3)
    ) == ()
