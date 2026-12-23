"""
`merge-smoke-users` : regroupement des comptes jetables des anciennes recettes.

Chaque recette de premier token créait un utilisateur puis l'anonymisait, donc
laissait un `anonymized-user:<id>` par mise à jour. La commande rattache leur
usage à `evaruntime-smoke` sans jamais toucher un compte réel.
"""
from __future__ import annotations

import asyncio
import sqlite3

import pytest
from typer.testing import CliRunner

import cli
import database as db
from config import settings


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    path = tmp_path / "smoke.db"
    monkeypatch.setattr(settings, "db_path", path)
    asyncio.run(db.init_db())
    return path


async def _account(name: str, *, keys: int = 1, tokens: int = 10, anonymize: bool = True) -> int:
    user = await db.create_user(name)
    for _ in range(keys):
        _, key = await db.create_api_key(user["id"], name="k")
    async with db.get_db() as conn:
        await conn.execute(
            "INSERT INTO usage_log (user_id, api_key_id, model, total_tokens) VALUES (?, ?, 'm', ?)",
            (user["id"], key["id"], tokens),
        )
        await conn.commit()
    if anonymize:
        await db.anonymize_user(user["id"])
    return user["id"]


def _sql(path, query: str, *params):
    with sqlite3.connect(path) as conn:
        return conn.execute(query, params).fetchall()


def _seed(path) -> dict[str, int]:
    ids = {
        "smoke1": asyncio.run(_account("evaruntime-smoke-1")),
        "smoke2": asyncio.run(_account("evaruntime-smoke-2")),
        "alice": asyncio.run(_account("alice", anonymize=False)),
        "ancien": asyncio.run(_account("ancien")),
        "deux-cles": asyncio.run(_account("deux-cles", keys=2)),
    }
    # Un vrai compte : anonymisé longtemps après sa création.
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE users SET created_at = datetime(anonymized_at, '-31 minutes') WHERE id = ?",
            (ids["ancien"],),
        )
    return ids


def test_seuls_les_comptes_de_recette_sont_regroupes(temp_db):
    ids = _seed(temp_db)
    result = CliRunner().invoke(cli.app, ["merge-smoke-users", "--yes"])
    assert result.exit_code == 0, result.output
    assert "2 compte(s) regroupé(s)" in result.output

    restants = {row[0] for row in _sql(temp_db, "SELECT id FROM users WHERE username != ?", db.SMOKE_USERNAME)}
    assert restants == {ids["alice"], ids["ancien"], ids["deux-cles"]}

    # Usage et clés rattachés, rien de perdu, aucune référence orpheline.
    assert _sql(temp_db, "SELECT COUNT(*), SUM(total_tokens) FROM usage_log") == [(5, 50)]
    technique = _sql(temp_db, "SELECT id, is_active, monthly_token_limit FROM users WHERE username = ?",
                     db.SMOKE_USERNAME)
    assert [row[1:] for row in technique] == [(1, 0)]
    smoke_id = technique[0][0]
    assert _sql(temp_db, "SELECT SUM(total_tokens) FROM usage_log WHERE user_id = ?", smoke_id) == [(20,)]
    assert _sql(temp_db, "SELECT COUNT(*), SUM(is_active) FROM api_keys WHERE user_id = ?", smoke_id) == [(2, 0)]
    assert _sql(temp_db, "PRAGMA foreign_key_check") == []

    again = CliRunner().invoke(cli.app, ["merge-smoke-users", "--yes"])
    assert again.exit_code == 0 and "Aucun compte" in again.output


def test_un_compte_technique_existant_est_reutilise(temp_db):
    existing = asyncio.run(db.create_user(db.SMOKE_USERNAME))
    user_id = asyncio.run(_account("evaruntime-smoke-1"))
    assert asyncio.run(db.merge_smoke_residue([user_id])) == 1
    assert _sql(temp_db, "SELECT id FROM users") == [(existing["id"],)]


def test_un_id_hors_profil_est_ignore(temp_db):
    """Le profil est revérifié en base : demander un vrai compte ne le supprime pas."""
    ids = _seed(temp_db)
    before = _sql(temp_db, "SELECT id, username FROM users ORDER BY id")
    vrais = [ids["alice"], ids["ancien"], ids["deux-cles"]]
    assert asyncio.run(db.merge_smoke_residue(vrais)) == 0
    assert _sql(temp_db, "SELECT id, username FROM users ORDER BY id") == before


def test_sans_confirmation_rien_ne_change(temp_db):
    ids = _seed(temp_db)
    before = _sql(temp_db, "SELECT id, username FROM users ORDER BY id")
    result = CliRunner().invoke(cli.app, ["merge-smoke-users"], input="n\n")
    assert result.exit_code == 0 and "Annulé" in result.output
    # La liste à relire est affichée avant la question.
    assert f"{db.ANONYMIZED_USERNAME_PREFIX}{ids['smoke1']}" in result.output
    assert _sql(temp_db, "SELECT id, username FROM users ORDER BY id") == before
