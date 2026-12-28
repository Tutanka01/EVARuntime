"""
Couche base de données — SQLite avec WAL mode.
Suffisant pour une centaine d'utilisateurs universitaires.
On ne stocke jamais les clés API en clair, seulement leur hash SHA-256.

Le schéma est versionné par `PRAGMA user_version` et amené à niveau par le
moteur de migration de ce module (section « Migrations versionnées ») : voir
`docs/architecture.md` pour la procédure d'ajout d'une migration et le
comportement opérateur en cas d'échec.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import stat
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import AsyncGenerator, Awaitable, Callable, Sequence

import aiosqlite

import insights_data
from aio_compat import wait_for
from config import settings

logger = logging.getLogger(__name__)

# ── Schéma ────────────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    username              TEXT    UNIQUE NOT NULL,
    email                 TEXT    UNIQUE,
    created_at            TEXT    NOT NULL DEFAULT (datetime('now')),
    is_active             INTEGER NOT NULL DEFAULT 1,
    rpm_limit             INTEGER NOT NULL DEFAULT 20,
    monthly_token_limit   INTEGER NOT NULL DEFAULT 0,
    notes                 TEXT,
    -- Horodatage d'anonymisation (COR-002 / DEC-001). NULL = utilisateur
    -- ordinaire. Non NULL = données personnelles effacées définitivement.
    -- Distingue un compte anonymisé d'un compte simplement désactivé, et rend
    -- l'opération idempotente. Déclarée en dernière position, la place
    -- qu'`ALTER TABLE ADD COLUMN` lui donne sur une base migrée, ce qui garde
    -- une base neuve et une base migrée strictement identiques.
    anonymized_at         TEXT
);

CREATE TABLE IF NOT EXISTS api_keys (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    -- On ne stocke que le hash SHA-256, jamais la clé brute
    key_hash    TEXT    UNIQUE NOT NULL,
    -- 8 premiers caractères pour identification humaine (préfixe, pas secret)
    key_prefix  TEXT    NOT NULL,
    name        TEXT,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    last_used   TEXT,
    is_active   INTEGER NOT NULL DEFAULT 1,
    expires_at  TEXT
);

CREATE TABLE IF NOT EXISTS usage_log (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id             INTEGER NOT NULL REFERENCES users(id),
    api_key_id          INTEGER REFERENCES api_keys(id),
    timestamp           TEXT    NOT NULL DEFAULT (datetime('now')),
    model               TEXT    NOT NULL,
    prompt_tokens       INTEGER NOT NULL DEFAULT 0,
    completion_tokens   INTEGER NOT NULL DEFAULT 0,
    total_tokens        INTEGER NOT NULL DEFAULT 0,
    duration_ms         INTEGER,
    status_code         INTEGER,
    request_id          TEXT
);

-- Index pour requêtes de rapport fréquentes
CREATE INDEX IF NOT EXISTS idx_usage_user_time   ON usage_log(user_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_usage_timestamp   ON usage_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_keys_hash         ON api_keys(key_hash);
CREATE INDEX IF NOT EXISTS idx_keys_user         ON api_keys(user_id);
"""

# PRAGMA persistant (écrit dans le fichier) : posé une fois par la connexion de
# migration. Les réglages par connexion vivent dans `_SESSION_PRAGMAS`.
_PRAGMAS = """
PRAGMA journal_mode = WAL;
"""

# PRAGMAs appliqués à CHAQUE connexion (pas seulement à l'init) — ce sont des
# réglages de session, que SQLite ne persiste pas dans le fichier :
# - busy_timeout : attend au lieu d'échouer immédiatement en « database is locked ».
# - wal_autocheckpoint / journal_size_limit : bornent la croissance du WAL.
# - secure_delete : SQLite zérote le contenu des cellules supprimées ou réécrites
#   au lieu de le laisser dans les pages libérées du fichier. Sans lui, un nom
#   d'utilisateur effacé par `anonymize_user` restait lisible dans `gateway.db`
#   (`strings`), donc dans toute copie produite APRÈS l'anonymisation — ce qui
#   vidait DEC-001 de son sens. Il couvre aussi la purge de rétention, qui
#   supprime des lignes de `usage_log`.
# - synchronous / cache_size / temp_store : réglages de performance. Ils
#   n'étaient posés que sur la connexion de migration ; toutes les connexions
#   de trafic tournaient donc en synchronous=FULL (un fsync par COMMIT) avec un
#   cache de 2 Mo. NORMAL est sûr en WAL : une coupure de courant peut perdre
#   les dernières transactions validées, jamais corrompre la base.
# Tous sont légers et compatibles WAL (aucun changement de mode).
_SESSION_PRAGMAS = """
PRAGMA foreign_keys        = ON;
PRAGMA busy_timeout        = 5000;
PRAGMA wal_autocheckpoint  = 1000;
PRAGMA journal_size_limit  = 67108864;
PRAGMA secure_delete       = ON;
PRAGMA synchronous         = NORMAL;
PRAGMA cache_size          = -65536;
PRAGMA temp_store          = MEMORY;
"""


# ── Connexion ─────────────────────────────────────────────────────────────────

async def _apply_session_pragmas(db: aiosqlite.Connection) -> None:
    """Applique les PRAGMAs de session/robustesse sur une connexion ouverte."""
    for pragma in _SESSION_PRAGMAS.strip().splitlines():
        pragma = pragma.strip()
        if pragma:
            await db.execute(pragma)


@asynccontextmanager
async def get_db() -> AsyncGenerator[aiosqlite.Connection, None]:
    """
    Context manager : connexion DÉDIÉE aiosqlite avec Row factory.

    Réservée au travail multi-instructions ou transactionnel (administration,
    anonymisation, rapports, rétention, VACUUM). Le chemin chaud des requêtes
    passe par les connexions partagées ci-dessous.
    """
    async with aiosqlite.connect(settings.db_path) as db:
        db.row_factory = aiosqlite.Row
        await _apply_session_pragmas(db)
        yield db


# ── Connexions partagées du chemin chaud ─────────────────────────────────────
#
# `lookup_key` et `tokens_used_last_30_days` (lectures), `touch_key_last_used`
# et `log_usage` (écritures) ouvraient chacun une connexion neuve : un thread
# aiosqlite et huit PRAGMAs par appel, trois à quatre fois par requête. Ils
# passent désormais par des connexions longues, une par rôle. aiosqlite
# exécute tout sur UN thread par connexion : deux rôles qui partageraient une
# connexion se mettraient en file l'un derrière l'autre. D'où trois rôles :
#   - « read »  : `lookup_key`, l'authentification de CHAQUE requête. Une
#     lecture indexée de l'ordre de 0,1 ms ; en WAL, un lecteur n'attend
#     jamais un écrivain ;
#   - « quota » : `tokens_used_last_30_days`, une somme sur 30 jours (14 ms
#     pour 800 000 lignes, même couverte par l'index). Sur la connexion
#     « read », vingt authentifications concurrentes attendaient chacune la
#     fin de ce parcours ;
#   - « write » : écritures d'une instruction, toutes planifiées en
#     fire-and-forget par le chemin de requête. Une écriture qui attend le
#     verrou (busy_timeout, purge de rétention, CLI) ne retarde ainsi ni
#     l'authentification ni le quota.
#
# Invariants :
#   - autocommit (isolation_level=None) : des coroutines concurrentes
#     entrelacent leurs instructions sur la même connexion, elles ne doivent
#     jamais partager une transaction implicite ;
#   - chaque lecture est exécutée ET consommée en un seul aller-retour
#     (`execute_fetchall`) : aucune instruction ne reste active, donc aucune
#     transaction de lecture ne reste ouverte, et une révocation écrite par la
#     CLI (autre processus) est visible dès la requête suivante ;
#   - tout travail multi-instructions (anonymisation, migrations, rapports,
#     VACUUM) garde une connexion dédiée (`get_db()`) ;
#   - la connexion est indexée par (chemin de base, boucle d'événements) : les
#     tests changent `settings.db_path` et enchaînent des `asyncio.run`, et une
#     connexion n'est jamais réutilisée depuis une autre boucle.
#
# Cycle de vie : ouverte par le lifespan (`open_shared_db`), fermée au
# shutdown APRÈS le flush des tâches d'arrière-plan (`close_shared_db`) ; sans
# lifespan (tests, CLI, scripts), ouverte paresseusement au premier appel.
# Après `close_shared_db`, une tâche retardataire de la même boucle (ligne
# d'usage qui a survécu au flush) passe par une connexion dédiée, ouverte et
# fermée pour elle : rien n'est rouvert sans être refermé, et rien n'est perdu.

_SHARED_ROLES = ("read", "quota", "write")
# Attente maximale, à la fermeture, des opérations en cours sur une connexion
# partagée — au-delà du busy_timeout (5 s), une écriture aurait déjà échoué.
_SHARED_CLOSE_TIMEOUT_SECONDS = 6.0


@dataclass
class _SharedConnection:
    path: str
    loop: asyncio.AbstractEventLoop
    opening: asyncio.Task
    # Opérations en cours (connexion obtenue, instruction pas encore rendue).
    users: int = 0
    # Posé par `close_shared_db` : signalé quand `users` retombe à zéro.
    idle: asyncio.Event | None = None


_shared: dict[str, _SharedConnection] = {}
# Boucle dont les connexions partagées ont été fermées par `close_shared_db`.
_closed_loop: asyncio.AbstractEventLoop | None = None


def _daemonize(conn: aiosqlite.Connection) -> None:
    """
    Marque le thread de la connexion comme démon, AVANT son démarrage.

    Filet de sécurité pour les appelants sans lifespan (CLI, tests, scripts
    `asyncio.run`) qui ne ferment jamais la connexion partagée : un thread
    non-démon bloquerait la sortie de l'interpréteur, qui attend ces threads
    AVANT d'exécuter les handlers atexit. Sortir connexion ouverte est sûr :
    chaque écriture est déjà validée (autocommit) et SQLite rejoue le WAL à la
    prochaine ouverture.

    Depuis aiosqlite 0.22 (plancher de requirements.txt), le thread vit dans
    `Connection._thread` ; jusqu'à 0.21, la connexion ÉTAIT le thread et
    `Connection.stop()` n'existait pas. `test_shared_connection_thread_is_daemon`
    détecte une évolution de cette API interne.
    """
    thread = getattr(conn, "_thread", conn)
    if isinstance(thread, threading.Thread) and not thread.is_alive():
        thread.daemon = True


def _stop_in_background(conn: aiosqlite.Connection) -> None:
    """
    Arrête une connexion sans l'attendre, depuis un thread auxiliaire SANS
    boucle : aiosqlite n'attache alors aucune future de résultat à l'arrêt.
    Appelé depuis la boucle courante, `stop()` en attachait une ; si la boucle
    se fermait avant que le thread SQLite ne traite l'arrêt (fin d'un
    `asyncio.run`), ce thread mourait sur « Event loop is closed ».

    Ne lève jamais : appelé sur des chemins d'erreur dont l'exception
    d'origine doit rester celle qui remonte.
    """
    try:
        threading.Thread(
            target=conn.stop, name="sqlite-shared-stop", daemon=True
        ).start()
    except Exception as exc:
        logger.debug("Arrêt d'une connexion SQLite partagée impossible : %s", exc)


async def _open_shared(path: str) -> aiosqlite.Connection:
    conn = aiosqlite.connect(path, isolation_level=None)
    _daemonize(conn)
    await conn
    try:
        conn.row_factory = aiosqlite.Row
        await _apply_session_pragmas(conn)
    except BaseException:
        # L'erreur SQLite d'origine remonte, quoi que fasse l'arrêt.
        _stop_in_background(conn)
        raise
    return conn


def _discard_shared(entry: _SharedConnection) -> None:
    """
    Abandonne une connexion partagée devenue obsolète (autre chemin, autre
    boucle), sans l'attendre : sa boucle d'origine peut être fermée.
    `stop()` met en file la fermeture derrière les opérations déjà soumises,
    puis le thread se termine.
    """
    task = entry.opening
    try:
        if not task.done():
            task.cancel()
        elif not task.cancelled() and task.exception() is None:
            _stop_in_background(task.result())
    except Exception as exc:  # boucle d'origine fermée : rien d'autre à faire
        logger.debug("Connexion SQLite partagée abandonnée : %s", exc)


def _shared_entry(role: str) -> _SharedConnection:
    """Entrée du rôle pour (chemin, boucle) courants, créée au besoin."""
    loop = asyncio.get_running_loop()
    path = str(settings.db_path)
    entry = _shared.get(role)
    if entry is None or entry.path != path or entry.loop is not loop:
        if entry is not None:
            _discard_shared(entry)
        entry = _SharedConnection(
            path=path,
            loop=loop,
            opening=loop.create_task(_open_shared(path), name=f"sqlite-{role}"),
        )
        _shared[role] = entry
    return entry


async def _await_shared(role: str, entry: _SharedConnection) -> aiosqlite.Connection:
    task = entry.opening
    if task.done() and not task.cancelled() and task.exception() is None:
        return task.result()
    try:
        # shield : l'annulation d'UN appelant n'annule pas l'ouverture que
        # d'autres requêtes attendent peut-être.
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if task.cancelled() and _shared.get(role) is entry:
            del _shared[role]
        raise
    except Exception:
        # Ouverture en échec : on n'épingle pas l'erreur, le prochain appel
        # retente (base momentanément illisible, répertoire recréé…).
        if _shared.get(role) is entry:
            del _shared[role]
        raise


async def _shared_db(role: str) -> aiosqlite.Connection:
    """Connexion partagée du rôle `role`, ouverte au besoin (voir ci-dessus)."""
    return await _await_shared(role, _shared_entry(role))


@asynccontextmanager
async def _hot_db(role: str) -> AsyncGenerator[aiosqlite.Connection, None]:
    """
    Connexion du chemin chaud pour UNE instruction.

    Compte l'opération en cours, pour que `close_shared_db` l'attende au lieu
    de fermer la connexion sous elle (« Connection closed »). Après la
    fermeture, une tâche retardataire de la même boucle reçoit une connexion
    dédiée en autocommit, fermée en sortie.
    """
    if _closed_loop is asyncio.get_running_loop():
        async with aiosqlite.connect(settings.db_path, isolation_level=None) as conn:
            conn.row_factory = aiosqlite.Row
            await _apply_session_pragmas(conn)
            yield conn
        return
    entry = _shared_entry(role)
    entry.users += 1
    try:
        yield await _await_shared(role, entry)
    finally:
        entry.users -= 1
        if entry.users == 0 and entry.idle is not None:
            entry.idle.set()


async def open_shared_db() -> None:
    """Ouvre les connexions partagées (lifespan, après `init_db`)."""
    global _closed_loop
    _closed_loop = None
    reset_quota_cache()
    for role in _SHARED_ROLES:
        await _shared_db(role)


async def close_shared_db(timeout: float = _SHARED_CLOSE_TIMEOUT_SECONDS) -> None:
    """
    Ferme les connexions partagées. Appelé par le lifespan APRÈS
    `drain_pending` : les dernières lignes d'usage passent par la connexion
    d'écriture. Idempotent.

    Ordre déterministe : les nouveaux appels de cette boucle basculent d'abord
    sur des connexions dédiées, puis chaque connexion partagée n'est fermée
    qu'une fois ses opérations en cours terminées (borné par `timeout` ; au-delà,
    un avertissement chiffre les opérations qui vont échouer — elles sont
    alors journalisées par `background.fire_and_forget`).
    """
    global _closed_loop
    loop = asyncio.get_running_loop()
    _closed_loop = loop
    entries = list(_shared.items())
    _shared.clear()
    for role, entry in entries:
        task = entry.opening
        if entry.loop is not loop:
            _discard_shared(entry)
            continue
        if entry.users:
            entry.idle = asyncio.Event()
            try:
                await wait_for(entry.idle.wait(), timeout)
            except asyncio.TimeoutError:
                logger.warning(
                    "Fermeture de la connexion SQLite partagée '%s' : %d "
                    "opération(s) encore en cours après %.0f s, interrompues.",
                    role, entry.users, timeout,
                )
        if not task.done():
            _discard_shared(entry)
            continue
        if task.cancelled() or task.exception() is not None:
            continue  # ouverture annulée ou en échec : rien à fermer
        try:
            await task.result().close()
        except Exception as exc:
            logger.warning("Fermeture d'une connexion SQLite partagée : %s", exc)


# ── Migrations versionnées (OPS-006) ──────────────────────────────────────────
#
# Un `CREATE TABLE IF NOT EXISTS` n'atteint JAMAIS une base déjà créée : tout
# changement de contrainte (clé étrangère, NOT NULL, UNIQUE…) exige une
# migration explicite. Le versionnement repose sur `PRAGMA user_version` :
#
#   user_version = 0  → base neuve, ou base déployée avant ce mécanisme ;
#   user_version = N  → les migrations 1..N ont été appliquées.
#
# Invariants du moteur :
#   - une migration s'applique entièrement ou pas du tout, et `user_version`
#     n'avance qu'avec elle (même transaction) ;
#   - une sauvegarde est prise avant la première migration réellement
#     applicable, jamais si la base est déjà à jour ;
#   - une base plus récente que le code est refusée (rollback applicatif) au
#     lieu d'être « migrée » à l'aveugle ;
#   - toute erreur remonte : fail-closed, le service ne démarre pas sur une
#     base à moitié migrée.


class MigrationError(RuntimeError):
    """Échec de migration du schéma SQLite. Doit empêcher le démarrage du service."""


@dataclass(frozen=True)
class Migration:
    """
    Une étape de migration, déclarative et ordonnée.

    version
        `user_version` atteint après application. Strictement croissant.
    description
        Résumé opérationnel, journalisé. Ne doit contenir aucune donnée
        personnelle ni secret.
    statements
        Instructions SQL exécutées dans l'ordre, une par appel `execute()`.
        On n'utilise volontairement PAS `executescript()` : sqlite3 valide
        implicitement la transaction en cours avant de l'exécuter, ce qui
        casserait l'atomicité de la migration.
    apply
        Fonction Python exécutée après `statements`, dans la MÊME transaction.
        Nécessaire dès qu'une migration doit inspecter la base ou appliquer le
        motif « create table new → copy → drop old → rename » que SQLite impose
        pour changer une contrainte (cf. `_rebuild_table`).
    check_foreign_keys
        Lance `PRAGMA foreign_key_check` avant le COMMIT et échoue s'il reste
        des violations. À activer pour toute migration qui recrée une table.
        Laissé à False par défaut : une base historique peut porter des
        violations préexistantes, sans lien avec la migration en cours, et le
        démarrage du service ne doit pas en dépendre.
    """

    version: int
    description: str
    statements: tuple[str, ...] = ()
    apply: Callable[[aiosqlite.Connection], Awaitable[None]] | None = None
    check_foreign_keys: bool = False


def _split_statements(script: str) -> tuple[str, ...]:
    """
    Découpe un script DDL en instructions individuelles, exécutables une à une.

    Le schéma de ce module ne contient ni trigger ni littéral comportant un
    « ; » : le découpage naïf est donc sûr. Les lignes de commentaire sont
    retirées AVANT le découpage — un « ; » de ponctuation dans un commentaire
    français tronquerait sinon l'instruction qui l'entoure.
    """
    without_comments = "\n".join(
        line for line in script.splitlines() if not line.strip().startswith("--")
    )
    return tuple(
        chunk.strip() for chunk in without_comments.split(";") if chunk.strip()
    )


async def _rebuild_table(
    db: aiosqlite.Connection,
    table: str,
    create_new_sql: str,
    copy_columns: Sequence[str],
    index_statements: Sequence[str] = (),
) -> None:
    """
    Recrée `table` avec une nouvelle définition — seul moyen de changer une
    contrainte en SQLite (`ALTER TABLE` ne sait pas modifier une clé étrangère).

    Séquence appliquée : création de `<table>__new` → copie des `copy_columns`
    → `DROP` de l'ancienne table → renommage → recréation des index.

    `create_new_sql` doit créer la table sous le nom `<table>__new`. Les index
    de l'ancienne table disparaissent avec le `DROP` : `index_statements` doit
    les redéclarer.

    Les clés étrangères sont déjà désactivées par le moteur de migration
    (`PRAGMA foreign_keys = OFF`, positionné hors transaction) : sans cela le
    `DROP TABLE` casserait les références. Déclarer `check_foreign_keys=True`
    sur la migration pour faire vérifier l'intégrité avant le COMMIT.

    Les identifiants passés ici sont des littéraux du code, jamais des entrées
    utilisateur : l'interpolation de `table` dans le SQL est volontaire et sûre.
    """
    new_table = f"{table}__new"
    columns = ", ".join(copy_columns)
    await db.execute(create_new_sql)
    await db.execute(
        f"INSERT INTO {new_table} ({columns}) SELECT {columns} FROM {table}"
    )
    await db.execute(f"DROP TABLE {table}")
    await db.execute(f"ALTER TABLE {new_table} RENAME TO {table}")
    for statement in index_statements:
        await db.execute(statement)


async def _ensure_anonymized_at(db: aiosqlite.Connection) -> None:
    """
    Garantit la présence de `users.anonymized_at` (COR-002).

    La colonne fait partie de `_SCHEMA` : une base neuve la reçoit déjà par la
    migration de baseline, tandis qu'une base déployée avant COR-002 ne l'a pas.
    On inspecte donc l'état réel via `PRAGMA table_info` plutôt que de le
    supposer, et l'`ALTER TABLE` n'est émis que si la colonne manque — sans quoi
    SQLite rejetterait un « duplicate column name » sur base neuve.

    Aucune recréation de table n'est nécessaire : la politique DEC-001 conserve
    la ligne `users`, donc la clé étrangère `usage_log.user_id → users(id)`
    n'est jamais violée et sa contrainte reste inchangée.
    """
    rows = await (await db.execute("PRAGMA table_info(users)")).fetchall()
    if any(row["name"] == "anonymized_at" for row in rows):
        logger.debug("Colonne users.anonymized_at déjà présente.")
        return
    await db.execute("ALTER TABLE users ADD COLUMN anonymized_at TEXT")


_USAGE_SHAPE_COLUMNS = ("cached_tokens", "prompt_ms", "predicted_ms", "ttft_ms")


async def _ensure_usage_shape_columns(db: aiosqlite.Connection) -> None:
    """
    Garantit les colonnes de forme de requête de `usage_log` (nombres seulement).

    `PRAGMA table_info` plutôt qu'un `ALTER` aveugle : SQLite rejette un
    « duplicate column name », et une base partiellement migrée à la main ne
    doit pas bloquer le démarrage. Colonnes nullables, sans valeur par défaut :
    les lignes existantes (et celles que le runtime ne chronomètre pas) restent
    NULL, jamais un zéro qui passerait pour une mesure.
    """
    rows = await (await db.execute("PRAGMA table_info(usage_log)")).fetchall()
    present = {row["name"] for row in rows}
    for column in _USAGE_SHAPE_COLUMNS:
        if column not in present:
            await db.execute(f"ALTER TABLE usage_log ADD COLUMN {column} INTEGER")


# Contexte technique d'une requête : ni prompt, ni réponse, ni texte libre.
_USAGE_CONTEXT_COLUMNS = (
    ("endpoint", "TEXT"),
    ("stream", "INTEGER"),
    ("finish_reason", "TEXT"),
    ("admission_ms", "INTEGER"),
    ("draft_tokens", "INTEGER"),
    ("draft_accepted", "INTEGER"),
    ("has_tools", "INTEGER"),
    ("has_images", "INTEGER"),
    ("node", "TEXT"),
)


async def _ensure_usage_context_columns(db: aiosqlite.Connection) -> None:
    """Colonnes de contexte de `usage_log`, nullables : NULL = non mesuré, jamais zéro."""
    rows = await (await db.execute("PRAGMA table_info(usage_log)")).fetchall()
    present = {row["name"] for row in rows}
    for column, sql_type in _USAGE_CONTEXT_COLUMNS:
        if column not in present:
            await db.execute(f"ALTER TABLE usage_log ADD COLUMN {column} {sql_type}")


async def _ensure_usage_estimated_column(db: aiosqlite.Connection) -> None:
    """`usage_log.usage_estimated` : 1 = estimé, 0 = non estimé, NULL = legacy."""
    rows = await (await db.execute("PRAGMA table_info(usage_log)")).fetchall()
    if any(row["name"] == "usage_estimated" for row in rows):
        return
    await db.execute("ALTER TABLE usage_log ADD COLUMN usage_estimated INTEGER")


# Liste ordonnée des migrations. Ajouter une entrée en fin de tuple, jamais
# réécrire une entrée déjà livrée (une base en production l'a déjà appliquée).
MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        description="Baseline : tables users/api_keys/usage_log et index de reporting",
        # Toutes les instructions sont en `IF NOT EXISTS` : sur une base
        # préexistante (user_version = 0) cette migration ne fait qu'estampiller
        # la version, sans toucher aux données.
        statements=_split_statements(_SCHEMA),
    ),
    Migration(
        version=2,
        description="Colonne users.anonymized_at (politique d'anonymisation DEC-001)",
        apply=_ensure_anonymized_at,
    ),
    Migration(
        version=3,
        description="Index couvrant usage_log(user_id, timestamp, total_tokens) pour le quota",
        # Le contrôle de quota (`tokens_used_last_30_days`, à CHAQUE requête
        # d'un compte limité) somme 30 jours de `total_tokens` : avec l'ancien
        # index (user_id, timestamp), chaque ligne de la fenêtre coûtait un
        # accès à la table. L'index couvrant répond depuis l'index seul.
        # `idx_usage_user_time` en est un préfixe strict, donc redondant :
        # le garder doublerait le coût d'écriture de chaque `log_usage`.
        statements=(
            "CREATE INDEX IF NOT EXISTS idx_usage_user_time_tokens "
            "ON usage_log(user_id, timestamp, total_tokens)",
            "DROP INDEX IF EXISTS idx_usage_user_time",
        ),
    ),
    Migration(
        version=4,
        description="Tables perf_runs et load_reports (mesures de performance persistées)",
        # Mesures du benchmark et du labo, et dernier relevé mémoire de
        # llama-server par modèle (ADV-002). Ni utilisateur ni prompt : des
        # identifiants de modèle, des paramètres de lancement et des nombres.
        statements=(
            "CREATE TABLE IF NOT EXISTS perf_runs ("
            " id          TEXT PRIMARY KEY,"
            " kind        TEXT NOT NULL CHECK (kind IN ('benchmark', 'experiment')),"
            " model_id    TEXT NOT NULL,"
            " status      TEXT NOT NULL,"
            " started_at  TEXT NOT NULL,"
            " finished_at TEXT,"
            " payload     TEXT NOT NULL"
            ")",
            "CREATE INDEX IF NOT EXISTS idx_perf_runs_model "
            "ON perf_runs(model_id, kind, started_at)",
            "CREATE TABLE IF NOT EXISTS load_reports ("
            " model_id    TEXT PRIMARY KEY,"
            " measured_at TEXT NOT NULL,"
            " payload     TEXT NOT NULL"
            ")",
        ),
    ),
    Migration(
        version=5,
        description="Table model_events (journal des événements de cycle de vie des modèles)",
        # Chargements, échecs, crashs, évictions, déchargements d'inactivité et
        # changements de configuration, par modèle (`model_events.py`). Ni
        # utilisateur ni prompt : identifiant de modèle, identifiant technique
        # de requête, diagnostic déjà assaini et faits techniques (JSON).
        statements=(
            "CREATE TABLE IF NOT EXISTS model_events ("
            " id              INTEGER PRIMARY KEY AUTOINCREMENT,"
            " created_at      TEXT NOT NULL,"
            " model_id        TEXT NOT NULL,"
            " kind            TEXT NOT NULL,"
            " source          TEXT NOT NULL DEFAULT 'unknown',"
            " detail          TEXT,"
            " data            TEXT NOT NULL DEFAULT '{}',"
            " acknowledged_at TEXT"
            ")",
            "CREATE INDEX IF NOT EXISTS idx_model_events_model "
            "ON model_events(model_id, id)",
            "CREATE INDEX IF NOT EXISTS idx_model_events_created "
            "ON model_events(created_at)",
        ),
    ),
    Migration(
        version=6,
        description="Colonnes usage_log.cached_tokens/prompt_ms/predicted_ms/ttft_ms (forme de requête)",
        # Quatre nombres par requête, rapportés par llama-server : tokens du
        # prompt servis par le cache, durée de traitement du prompt, durée de
        # génération, délai avant le premier token. Ni prompt, ni réponse, ni
        # texte libre ; NULL quand le runtime ne les a pas fournis. Elles
        # servent au profil de trafic du conseiller (`advisor/usage.py`).
        apply=_ensure_usage_shape_columns,
    ),
    Migration(
        version=7,
        description="Colonnes de contexte de usage_log (route, fin, admission, draft, nœud)",
        # Route appelée, mode streaming, raison de fin, attente avant le modèle
        # (file de capacité + chargement), tokens draftés/acceptés, présence
        # d'outils ou d'images, nœud. Des étiquettes à vocabulaire fermé et des
        # nombres : ni prompt, ni réponse, ni texte libre.
        apply=_ensure_usage_context_columns,
    ),
    Migration(
        version=8,
        description="Tables refusals et telemetry_samples (refus agrégés, historique de télémétrie)",
        # `refusals` : requêtes refusées AVANT le modèle (clé invalide, débit,
        # quota, file pleine…), agrégées par minute. Un compteur par clé
        # primaire, jamais une ligne par refus : une rafale de 401 ne doit pas
        # pouvoir faire grossir la base. `user_id` = 0 : non attribuable.
        # `telemetry_samples` : moyennes et maxima par minute des capteurs
        # (GPU, hôte, gateway, modèles). Aucune donnée d'utilisateur.
        statements=(
            "CREATE TABLE IF NOT EXISTS refusals ("
            " minute   TEXT    NOT NULL,"
            " reason   TEXT    NOT NULL,"
            " status   INTEGER NOT NULL,"
            " model    TEXT    NOT NULL DEFAULT '',"
            " endpoint TEXT    NOT NULL DEFAULT '',"
            " user_id  INTEGER NOT NULL DEFAULT 0,"
            " count    INTEGER NOT NULL DEFAULT 0,"
            " PRIMARY KEY (minute, reason, status, model, endpoint, user_id)"
            ") WITHOUT ROWID",
            "CREATE INDEX IF NOT EXISTS idx_refusals_user "
            "ON refusals(user_id, minute)",
            "CREATE TABLE IF NOT EXISTS telemetry_samples ("
            " ts      INTEGER NOT NULL,"
            " scope   TEXT    NOT NULL,"
            " key     TEXT    NOT NULL,"
            " payload TEXT    NOT NULL,"
            " PRIMARY KEY (scope, key, ts)"
            ") WITHOUT ROWID",
            "CREATE INDEX IF NOT EXISTS idx_telemetry_ts "
            "ON telemetry_samples(ts)",
            "CREATE INDEX IF NOT EXISTS idx_usage_model_time "
            "ON usage_log(model, timestamp)",
        ),
    ),
    Migration(
        version=9,
        description="Colonne usage_log.usage_estimated (compteurs estimés ou non)",
        # 1 quand au moins un compteur vient du repli heuristique (échec après
        # envoi, stream interrompu sans chunk d'usage), 0 sinon (compteurs exacts
        # rapportés par llama-server, échec avant envoi ou réponse d'erreur sans
        # compteurs), NULL pour les lignes antérieures.
        apply=_ensure_usage_estimated_column,
    ),
)

# Version de schéma attendue par ce code.
SCHEMA_VERSION = MIGRATIONS[-1].version


def _target_version() -> int:
    """Version cible = version de la dernière migration déclarée."""
    return MIGRATIONS[-1].version if MIGRATIONS else 0


async def _read_user_version(db: aiosqlite.Connection) -> int:
    row = await (await db.execute("PRAGMA user_version")).fetchone()
    return int(row[0]) if row else 0


async def _write_user_version(db: aiosqlite.Connection, version: int) -> None:
    # Un PRAGMA n'accepte pas de paramètre lié ; la valeur est un entier validé
    # issu des migrations déclarées dans ce module, jamais d'une entrée externe.
    await db.execute(f"PRAGMA user_version = {int(version)}")


def _backup_path(db_path: Path, from_version: int) -> Path:
    """Chemin de sauvegarde dérivé de la base, incluant la version d'origine."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return db_path.with_name(
        f"{db_path.name}.pre-migration.v{from_version}.{stamp}.bak"
    )


async def _backup_database(
    db: aiosqlite.Connection, db_path: Path, from_version: int
) -> Path:
    """
    Sauvegarde cohérente de la base via l'API de sauvegarde SQLite.

    On n'utilise pas une copie de fichier : en mode WAL, le fichier principal
    seul est incomplet. `Connection.backup()` produit une image cohérente,
    WAL inclus.

    Le fichier est créé en 0600 AVANT toute écriture (O_EXCL : on n'écrase
    jamais une sauvegarde existante), puis restreint à ce que la base autorise
    déjà — une sauvegarde ne doit jamais être plus largement accessible que
    l'original.
    """
    target = _backup_path(db_path, from_version)
    os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        async with aiosqlite.connect(target) as dest:
            await db.backup(dest)
        # Restriction appliquée après l'écriture : un mode source en lecture
        # seule (0400) empêcherait sinon d'écrire la sauvegarde.
        os.chmod(target, stat.S_IMODE(db_path.stat().st_mode) & 0o600)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target


def purge_pre_migration_backups(db_path: Path, keep: int = 2) -> int:
    """
    Borne la rétention des sauvegardes `*.pre-migration.*.bak` (RGPD / OPS-002).

    Ces sauvegardes contiennent une copie complète de la base (users, api_keys,
    usage_log) : sans purge, elles survivent indéfiniment à `anonymize_user`
    et DEC-001 ne garantit plus rien — une copie personnelle datée traîne
    à côté de la base. La purge ne touche QUE le motif
    `<nom_db>.pre-migration.` : jamais les sauvegardes `.pre-admin.` /
    `.pre-bootstrap.` du registre, jamais les archives du script de sauvegarde.

    Les `keep` sauvegardes les plus récentes sont conservées (au moins une,
    même si `keep` vaut moins : la procédure de rollback documentée repose sur
    la plus récente). Retourne le nombre de fichiers supprimés.
    """
    keep = max(1, keep)
    prefix = f"{db_path.name}.pre-migration."
    candidates = sorted(
        (p for p in db_path.parent.glob(f"{prefix}*.bak") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    removed = 0
    for stale in candidates[keep:]:
        try:
            stale.unlink()
            removed += 1
        except OSError:
            # Best-effort : un fichier retenu (permission, antivirus) ne doit
            # pas empêcher le démarrage ; il sera retenté à la prochaine passe.
            logger.warning("Purge impossible de la sauvegarde %s.", stale)
    return removed


async def _apply_migration(db: aiosqlite.Connection, migration: Migration) -> None:
    """
    Applique une migration de façon atomique : SQL, hook Python et
    `user_version` sont validés ensemble ou annulés ensemble.
    """
    logger.info(
        "Migration SQLite %d — %s", migration.version, migration.description
    )
    await db.execute("BEGIN IMMEDIATE")
    try:
        # Relecture sous verrou d'écriture : un autre processus (service et CLI
        # démarrés en parallèle) a pu appliquer la migration entre la lecture
        # initiale de `user_version` et l'obtention du verrou. Sans ce contrôle,
        # une migration de recréation de table serait rejouée.
        if await _read_user_version(db) >= migration.version:
            await db.execute("COMMIT")
            logger.info(
                "Migration SQLite %d déjà appliquée par un autre processus, ignorée.",
                migration.version,
            )
            return
        for statement in migration.statements:
            await db.execute(statement)
        if migration.apply is not None:
            await migration.apply(db)
        if migration.check_foreign_keys:
            violations = await (
                await db.execute("PRAGMA foreign_key_check")
            ).fetchall()
            if violations:
                raise MigrationError(
                    f"Migration {migration.version} : {len(violations)} violation(s) "
                    "de clé étrangère détectée(s) avant validation."
                )
        await _write_user_version(db, migration.version)
        await db.execute("COMMIT")
    except BaseException as exc:
        try:
            await db.execute("ROLLBACK")
        except Exception:  # pragma: no cover — transaction déjà refermée
            logger.warning("ROLLBACK impossible après échec de migration.")
        logger.error(
            "Migration SQLite %d échouée, transaction annulée : %s",
            migration.version,
            exc,
        )
        if isinstance(exc, MigrationError):
            raise
        raise MigrationError(
            f"Migration {migration.version} ({migration.description}) échouée : {exc}"
        ) from exc
    logger.info(
        "Migration SQLite %d appliquée (user_version = %d).",
        migration.version,
        migration.version,
    )


async def _migrate(db_path: Path) -> None:
    """
    Amène la base au niveau `SCHEMA_VERSION`.

    Idempotent : si la base est déjà à jour, aucune transaction de migration
    n'est ouverte et aucune sauvegarde n'est produite.
    """
    # L'état d'existence est évalué AVANT la connexion : aiosqlite crée le
    # fichier à l'ouverture, ce qui rendrait le test inopérant ensuite.
    pre_existing = db_path.is_file() and db_path.stat().st_size > 0

    # isolation_level=None : contrôle manuel des transactions. Par défaut
    # sqlite3 ouvre et valide des transactions implicites qui interfèrent avec
    # les BEGIN/COMMIT explicites du moteur de migration.
    async with aiosqlite.connect(db_path, isolation_level=None) as db:
        db.row_factory = aiosqlite.Row
        for pragma in _PRAGMAS.strip().splitlines():
            pragma = pragma.strip()
            if pragma:
                await db.execute(pragma)
        await _apply_session_pragmas(db)

        current = await _read_user_version(db)
        target = _target_version()

        if current > target:
            raise MigrationError(
                f"Base SQLite en version de schéma {current}, code compatible "
                f"jusqu'à {target} : rollback applicatif détecté. Redéployer une "
                "version du code au moins égale au schéma, ou restaurer une "
                "sauvegarde antérieure. Aucune modification effectuée."
            )

        pending = [m for m in MIGRATIONS if m.version > current]
        if not pending:
            logger.debug(
                "Schéma SQLite déjà en version %d, aucune migration à appliquer.",
                current,
            )
            return

        if pre_existing:
            backup = await _backup_database(db, db_path, current)
            logger.info(
                "Sauvegarde avant migration (version %d) : %s", current, backup
            )
        else:
            logger.info(
                "Base SQLite absente ou vide : création du schéma en version %d.",
                target,
            )

        # `PRAGMA foreign_keys` est silencieusement IGNORÉ dans une transaction :
        # il doit donc être basculé ici, hors transaction, pour toute la série de
        # migrations. C'est une nécessité du motif de recréation de table
        # (`_rebuild_table`), dont le `DROP TABLE` casserait sinon les
        # références. L'état est restauré à ON quoi qu'il arrive.
        await db.execute("PRAGMA foreign_keys = OFF")
        try:
            for migration in pending:
                await _apply_migration(db, migration)
        finally:
            await db.execute("PRAGMA foreign_keys = ON")

        # Borne la rétention des sauvegardes produites (RGPD / OPS-002) —
        # uniquement après un succès complet : en cas d'échec, toutes les
        # sauvegardes de la série restent disponibles pour le rollback.
        purged = purge_pre_migration_backups(
            db_path, settings.migration_backups_to_keep
        )
        if purged:
            logger.info(
                "Rétention des sauvegardes pre-migration : %d fichier(s) purgé(s).",
                purged,
            )


async def init_db() -> None:
    """
    Crée ou migre le schéma et applique les pragmas. Idempotent.

    Fail-closed : toute erreur de migration remonte sous forme de
    `MigrationError` et empêche le démarrage plutôt que de laisser le service
    tourner sur une base à moitié migrée.
    """
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    await _migrate(settings.db_path)


# ── Helpers clés API ──────────────────────────────────────────────────────────

def generate_api_key() -> tuple[str, str, str]:
    """
    Génère une clé API.
    Retourne (raw_key, key_hash, key_prefix).
    Stocker uniquement key_hash et key_prefix, jamais raw_key.
    """
    raw = "llmgw-" + secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(raw.encode()).hexdigest()
    # Le préfixe inclut "llmgw-" + 8 chars pour identification visuelle
    key_prefix = raw[:14]
    return raw, key_hash, key_prefix


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


# ── Helpers utilisateurs ──────────────────────────────────────────────────────

# Préfixe du pseudonyme attribué par `anonymize_user()`. Le « : » est refusé par
# le motif de `UserCreate` (`^[a-zA-Z0-9_.-]+$`) : l'API admin ne peut donc pas
# créer un nom entrant en collision avec un compte anonymisé.
ANONYMIZED_USERNAME_PREFIX = "anonymized-user:"


# Compte technique permanent des recettes de premier token : même nom dans
# `deploy/smoke_test.sh`.
SMOKE_USERNAME = "evaruntime-smoke"

# Les recettes utilisaient auparavant un compte jetable, anonymisé en fin
# d'exécution. Son nom étant effacé, il ne se reconnaît plus qu'à sa durée de vie
# et à sa clé unique.
SMOKE_RESIDUE_MAX_LIFETIME_S = 1800

_SMOKE_RESIDUE_SQL = f"""
    SELECT u.id, u.username, u.created_at, u.anonymized_at,
           (SELECT COUNT(*) FROM usage_log l WHERE l.user_id = u.id) AS request_count,
           (SELECT COALESCE(SUM(l.total_tokens), 0) FROM usage_log l
             WHERE l.user_id = u.id) AS total_tokens
      FROM users u
     WHERE u.anonymized_at IS NOT NULL
       AND julianday(u.anonymized_at) - julianday(u.created_at)
           < {SMOKE_RESIDUE_MAX_LIFETIME_S} / 86400.0
       AND (SELECT COUNT(*) FROM api_keys k WHERE k.user_id = u.id) <= 1
     ORDER BY u.id
"""


def is_anonymized(user: dict) -> bool:
    """True si la ligne utilisateur porte un horodatage d'anonymisation."""
    return bool(user.get("anonymized_at"))


async def create_user(
    username: str,
    email: str | None = None,
    rpm_limit: int | None = None,
    monthly_token_limit: int | None = None,
    notes: str | None = None,
) -> dict:
    rpm = rpm_limit if rpm_limit is not None else settings.default_rpm_limit
    mtl = monthly_token_limit if monthly_token_limit is not None else settings.default_monthly_token_limit
    async with get_db() as db:
        cursor = await db.execute(
            """
            INSERT INTO users (username, email, rpm_limit, monthly_token_limit, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username, email, rpm, mtl, notes),
        )
        await db.commit()
        row = await (await db.execute(
            "SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)
        )).fetchone()
        return dict(row)


async def get_user_by_username(username: str) -> dict | None:
    async with get_db() as db:
        row = await (await db.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        )).fetchone()
        return dict(row) if row else None


async def list_users() -> list[dict]:
    async with get_db() as db:
        rows = await (await db.execute(
            "SELECT * FROM users ORDER BY created_at DESC"
        )).fetchall()
        return [dict(r) for r in rows]


async def update_user(user_id: int, **fields: object) -> dict | None:
    allowed = {"email", "is_active", "rpm_limit", "monthly_token_limit", "notes"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return None
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    async with get_db() as db:
        await db.execute(
            f"UPDATE users SET {set_clause} WHERE id = ?",
            (*updates.values(), user_id),
        )
        await db.commit()
        row = await (await db.execute(
            "SELECT * FROM users WHERE id = ?", (user_id,)
        )).fetchone()
        return dict(row) if row else None


# ── Helpers clés ──────────────────────────────────────────────────────────────

async def create_api_key(
    user_id: int,
    name: str | None = None,
    expires_at: str | None = None,
) -> tuple[str, dict]:
    """
    Retourne (raw_key, key_row).
    raw_key doit être montré à l'utilisateur UNE SEULE FOIS puis oublié.
    """
    raw, key_hash, key_prefix = generate_api_key()
    async with get_db() as db:
        cursor = await db.execute(
            """
            INSERT INTO api_keys (user_id, key_hash, key_prefix, name, expires_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, key_hash, key_prefix, name, expires_at),
        )
        await db.commit()
        row = await (await db.execute(
            "SELECT * FROM api_keys WHERE id = ?", (cursor.lastrowid,)
        )).fetchone()
        return raw, dict(row)


async def lookup_key(raw_key: str) -> dict | None:
    """
    Lookup complet user+key depuis la clé brute.
    Retourne None si invalide, révoquée ou expirée.
    """
    key_hash = hash_key(raw_key)
    async with _hot_db("read") as db:
        rows = await db.execute_fetchall(
            """
            SELECT
                u.id             AS user_id,
                u.username,
                u.email,
                u.is_active      AS user_active,
                u.rpm_limit,
                u.monthly_token_limit,
                k.id             AS key_id,
                k.key_prefix,
                k.name           AS key_name,
                k.is_active      AS key_active,
                k.expires_at
            FROM api_keys k
            JOIN users u ON u.id = k.user_id
            WHERE k.key_hash = ?
              AND k.is_active = 1
              AND u.is_active = 1
            """,
            (key_hash,),
        )
    if not rows:
        return None

    row = dict(rows[0])
    if row["expires_at"]:
        # Parsing réel plutôt que comparaison lexicale : les formats ISO 8601
        # ("2026-01-01", "2026-01-01 12:00:00", avec/sans timezone) ne se
        # comparent pas correctement en tant que chaînes. Fail-closed si le
        # format est invalide.
        try:
            expires = datetime.fromisoformat(str(row["expires_at"]))
        except ValueError:
            return None
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires < datetime.now(timezone.utc):
            return None

    return row


async def revoke_key(key_prefix: str) -> bool:
    """
    Révoque la clé active portant exactement ce préfixe.

    Comparaison d'égalité, pas de motif : le préfixe est de longueur fixe
    (`generate_api_key` : `"llmgw-" + 8` caractères) et identifie une seule clé.
    L'ancien `WHERE key_prefix LIKE ?` interprétait les jokers SQL du préfixe
    reçu du chemin d'URL : `DELETE /admin/keys/%25` produisait `LIKE '%%'` et
    révoquait TOUTES les clés actives de TOUS les comptes en une requête, en
    répondant 200 sans dire combien de comptes venaient d'être coupés. `_` était
    aussi un joker mono-caractère.

    `is_active = 1` rend la révocation franchement idempotente : une seconde
    demande sur une clé déjà révoquée renvoie False, donc un 404 côté route —
    ce que l'appelant attend d'une ressource qui n'existe plus à l'état actif.

    Le paramètre est cherché tel quel dans la base : un préfixe qui n'est pas
    exactement celui stocké ne révoque rien.
    """
    async with get_db() as db:
        cursor = await db.execute(
            "UPDATE api_keys SET is_active = 0 WHERE key_prefix = ? AND is_active = 1",
            (key_prefix,),
        )
        await db.commit()
        return cursor.rowcount > 0


async def list_keys_for_user(user_id: int) -> list[dict]:
    async with get_db() as db:
        rows = await (await db.execute(
            """
            SELECT id, user_id, key_prefix, name, created_at, last_used, is_active, expires_at
            FROM api_keys
            WHERE user_id = ?
            ORDER BY created_at DESC
            """,
            (user_id,),
        )).fetchall()
        return [dict(r) for r in rows]


async def anonymize_user(user_id: int) -> dict | None:
    """
    Anonymise un utilisateur — chemin du droit à l'effacement RGPD (COR-002).

    Politique DEC-001 : la ligne `users` est CONSERVÉE, ses données personnelles
    sont effacées, le compte est désactivé et toutes ses clés sont révoquées.

    Pourquoi pas un `DELETE` : `usage_log.user_id` référence `users(id)` sans
    `ON DELETE CASCADE`, et `PRAGMA foreign_keys = ON` est appliqué à chaque
    connexion — un `DELETE FROM users` échouait donc en `IntegrityError` dès que
    l'utilisateur avait servi une seule requête. `ON DELETE CASCADE` ferait
    perdre la traçabilité de facturation et `SET NULL` casserait les jointures
    des rapports : les deux ont été écartés.

    Effacé      : `username` (remplacé par un pseudonyme stable), `email`,
                  `notes`, et le champ libre `api_keys.name`.
    Conservé    : `id`, `created_at`, les lignes `usage_log` et les métadonnées
                  non identifiantes des clés (préfixe, dates, hash) — l'historique
                  agrégé reste exploitable pour la facturation et l'audit.
    Irréversible: aucune donnée effacée n'est récupérable.

    Idempotent : un second appel ne réécrit pas `anonymized_at` et n'échoue pas.
    Retourne None si l'utilisateur n'existe pas (le caller décide du 404).

    Le pseudonyme dérive de l'`id` (clé primaire AUTOINCREMENT, jamais réattribuée)
    et contient un « : », caractère refusé par le motif de `UserCreate` : deux
    anonymisations ne peuvent pas entrer en collision sur la contrainte UNIQUE, et
    l'ancien nom redevient disponible pour un utilisateur recréé plus tard.
    """
    async with get_db() as db:
        row = await (await db.execute(
            "SELECT id, anonymized_at FROM users WHERE id = ?", (user_id,)
        )).fetchone()
        if row is None:
            return None

        # L'effacement est irréversible au niveau du FICHIER, pas seulement de
        # l'API : `_SESSION_PRAGMAS` pose `secure_delete = ON` sur chaque
        # connexion (voir sa définition), donc la cellule de l'index
        # `username TEXT UNIQUE` et les pages libérées sont zérotées. Sans lui,
        # `strings gateway.db` retrouvait le nom que cette fonction venait
        # d'effacer, et toute copie produite APRÈS l'anonymisation (sauvegarde
        # pre-migration, llm-gateway-backup.sh, copie remise au DPO) le
        # contenait encore : le contrat « irréversible » n'était vrai que pour
        # l'API.

        # `WHERE anonymized_at IS NULL` : le premier horodatage est préservé sans
        # relecture préalable, donc sans fenêtre de course avec un second appel.
        cursor = await db.execute(
            """
            UPDATE users
               SET username      = ?,
                   email         = NULL,
                   notes         = NULL,
                   is_active     = 0,
                   anonymized_at = datetime('now')
             WHERE id = ?
               AND anonymized_at IS NULL
            """,
            (f"{ANONYMIZED_USERNAME_PREFIX}{user_id}", user_id),
        )
        already_anonymized = cursor.rowcount == 0

        # Révocation des clés : inconditionnelle et idempotente. Une clé déjà
        # révoquée le reste, et le champ libre `name` est effacé dans tous les cas
        # (il peut porter un nom de personne ou de machine).
        revoked = await db.execute(
            "UPDATE api_keys SET is_active = 0 WHERE user_id = ? AND is_active = 1",
            (user_id,),
        )
        revoked_now = revoked.rowcount
        await db.execute(
            "UPDATE api_keys SET name = NULL WHERE user_id = ? AND name IS NOT NULL",
            (user_id,),
        )
        await db.commit()

        # Le WAL peut encore contenir les anciennes pages (nom, e-mail, notes)
        # jusqu'au prochain checkpoint automatique : on le tronque tout de suite
        # sur la même connexion. Un lecteur concurrent peut empêcher la
        # troncature sans invalider l'anonymisation déjà validée : on le signale.
        # On borne l'attente du checkpoint à 200 ms (au lieu du busy_timeout de
        # session de 5 s) pour ne jamais bloquer la route admin derrière une
        # sauvegarde ou une requête analytique, puis on restaure le réglage.
        await db.execute("PRAGMA busy_timeout = 200")
        try:
            ckpt = await (await db.execute("PRAGMA wal_checkpoint(TRUNCATE)")).fetchone()
        finally:
            await db.execute("PRAGMA busy_timeout = 5000")
        if ckpt is not None and (ckpt[0] or ckpt[2] < ckpt[1]):
            logger.warning(
                "Checkpoint WAL incomplet après anonymisation : busy=%s, log=%s, checkpointed=%s",
                ckpt[0], ckpt[1], ckpt[2],
            )

        final = await (await db.execute(
            "SELECT username, anonymized_at FROM users WHERE id = ?", (user_id,)
        )).fetchone()
        keys_total = await (await db.execute(
            "SELECT COUNT(*) AS n FROM api_keys WHERE user_id = ?", (user_id,)
        )).fetchone()

    return {
        "user_id": user_id,
        "username": final["username"],
        "anonymized_at": final["anonymized_at"],
        "already_anonymized": already_anonymized,
        "keys_revoked": revoked_now,
        "keys_total": int(keys_total["n"] or 0),
    }


async def list_smoke_residue() -> list[dict]:
    """Comptes anonymisés qui ont le profil d'une ancienne recette jetable."""
    async with get_db() as db:
        rows = await (await db.execute(_SMOKE_RESIDUE_SQL)).fetchall()
        return [dict(r) for r in rows]


async def merge_smoke_residue(user_ids: list[int]) -> int:
    """
    Rattache clés et usage des comptes `user_ids` à `SMOKE_USERNAME`, puis supprime
    leurs lignes `users`. Retourne le nombre de comptes fusionnés.

    Seule exception à DEC-001 (ligne conservée) : ces comptes n'ont jamais désigné
    une personne. Aucune ligne `usage_log` n'est supprimée, les totaux globaux ne
    changent pas. Le profil est revérifié dans la transaction : un `id` qui n'y
    correspond pas est ignoré, même s'il est demandé.
    """
    requested = set(user_ids)
    async with get_db() as db:
        await db.execute("BEGIN IMMEDIATE")
        rows = await (await db.execute(_SMOKE_RESIDUE_SQL)).fetchall()
        targets = [(row["id"],) for row in rows if row["id"] in requested]
        if not targets:
            await db.rollback()
            return 0
        await db.execute(
            """
            INSERT INTO users (username, rpm_limit, monthly_token_limit, notes)
            VALUES (?, 60, 0, ?)
            ON CONFLICT(username) DO NOTHING
            """,
            (SMOKE_USERNAME, "Compte technique des recettes EVARuntime, réutilisé à chaque exécution."),
        )
        smoke_id = (await (await db.execute(
            "SELECT id FROM users WHERE username = ?", (SMOKE_USERNAME,)
        )).fetchone())["id"]
        moves = [(smoke_id, user_id) for (user_id,) in targets]
        await db.executemany("UPDATE usage_log SET user_id = ? WHERE user_id = ?", moves)
        await db.executemany("UPDATE api_keys SET user_id = ? WHERE user_id = ?", moves)
        await db.executemany(
            """
            INSERT INTO refusals (minute, reason, status, model, endpoint, user_id, count)
            SELECT minute, reason, status, model, endpoint, ?, count
            FROM refusals WHERE user_id = ?
            ON CONFLICT (minute, reason, status, model, endpoint, user_id)
            DO UPDATE SET count = count + excluded.count
            """,
            moves,
        )
        await db.executemany("DELETE FROM refusals WHERE user_id = ?", targets)
        await db.executemany("DELETE FROM users WHERE id = ?", targets)
        await db.commit()
    forget_quota_totals()
    return len(targets)


async def touch_key_last_used(key_id: int) -> None:
    """
    Horodate la dernière utilisation d'une clé (connexion partagée, autocommit).
    Appelée au plus une fois par clé et par minute : voir `auth.py`.
    """
    async with _hot_db("write") as db:
        await db.execute(
            "UPDATE api_keys SET last_used = datetime('now') WHERE id = ?",
            (key_id,),
        )


# ── Helpers usage ─────────────────────────────────────────────────────────────

async def tokens_used_last_30_days(user_id: int) -> int:
    """
    Total de tokens consommés sur les 30 derniers jours (fenêtre glissante).
    Utilisé pour appliquer monthly_token_limit — même fenêtre que le dashboard
    (tokens_30d dans get_user_period_stats). Requête couverte par l'index
    `idx_usage_user_time_tokens` (migration 3) : la somme est lue dans l'index,
    sans accès à la table.
    """
    async with _hot_db("quota") as db:
        rows = await db.execute_fetchall(
            """
            SELECT COALESCE(SUM(total_tokens), 0) AS total
            FROM usage_log
            WHERE user_id = ?
              AND timestamp >= datetime('now', '-30 days')
            """,
            (user_id,),
        )
    return int(rows[0]["total"] or 0)


# ── Total de quota en mémoire ─────────────────────────────────────────────────
#
# Le contrôle de quota interrogeait SQLite à CHAQUE requête d'un compte limité,
# AVANT l'appel au modèle : une somme sur 30 jours, 14 ms pour 800 000 lignes
# même couverte par l'index. Le total est désormais tenu en mémoire : relu
# depuis SQLite au plus toutes les QUOTA_CACHE_TTL_SECONDS, et augmenté par
# `log_usage` de chaque ligne écrite entre-temps. Il ne peut donc que
# surestimer (lignes sorties de la fenêtre de 30 jours ou supprimées par la
# rétention depuis la dernière lecture), jamais sous-estimer la consommation
# de ce processus : le quota n'est jamais assoupli, au pire appliqué un peu
# tôt pendant au plus un TTL.
QUOTA_CACHE_TTL_SECONDS = 60.0
# user_id → [total, instant de lecture (horloge monotone)]
_quota_totals: dict[int, list] = {}
# user_id → tokens écrits par `log_usage` depuis le démarrage (compteur
# croissant), pour rattraper les écritures concurrentes d'une relecture.
_quota_logged: dict[int, int] = {}


def reset_quota_cache() -> None:
    """Oublie les totaux en mémoire et le compteur d'écritures (nouvelle base, tests)."""
    _quota_totals.clear()
    _quota_logged.clear()


def forget_quota_totals() -> None:
    """
    Totaux relus à la prochaine requête, après une suppression de lignes.

    `_quota_logged` est conservé : il ne fait que croître. Le vider sous une
    relecture en cours rendrait son rattrapage négatif, donc le total sous-estimé.
    """
    _quota_totals.clear()


def _record_quota_usage(user_id: int, tokens: int) -> None:
    if tokens <= 0:
        return
    _quota_logged[user_id] = _quota_logged.get(user_id, 0) + tokens
    entry = _quota_totals.get(user_id)
    if entry is not None:
        entry[0] += tokens


def quota_logged_counter(user_id: int) -> int:
    """Compteur monotone des tokens écrits par ce processus pour `user_id`."""
    return _quota_logged.get(user_id, 0)


def quota_used_live(user_id: int, base_used: int, base_logged: int) -> int:
    """
    Total de quota courant sans I/O : cache mémoire si présent, sinon le
    relevé de départ augmenté des écritures survenues depuis.
    """
    entry = _quota_totals.get(user_id)
    if entry is not None:
        return entry[0]
    delta = _quota_logged.get(user_id, 0) - base_logged
    return base_used + max(0, delta)


async def tokens_used_for_quota(user_id: int) -> int:
    """
    `tokens_used_last_30_days` pour le contrôle de quota, servi depuis la
    mémoire tant que la dernière lecture a moins de QUOTA_CACHE_TTL_SECONDS.

    Une ligne écrite PENDANT la relecture peut y figurer ou non : elle est
    rajoutée au total lu. Le compte peut alors la compter deux fois, jusqu'à
    la relecture suivante ; il ne peut jamais l'oublier.
    """
    entry = _quota_totals.get(user_id)
    if entry is not None and time.monotonic() - entry[1] < QUOTA_CACHE_TTL_SECONDS:
        return entry[0]
    logged_before = _quota_logged.get(user_id, 0)
    started_at = time.monotonic()
    total = await tokens_used_last_30_days(user_id)
    total += _quota_logged.get(user_id, 0) - logged_before
    # Aucun await entre la lecture du compteur et l'écriture de l'entrée :
    # une écriture ultérieure s'ajoute à cette entrée-ci.
    _quota_totals[user_id] = [total, started_at]
    return total


async def log_usage(
    user_id: int,
    key_id: int | None,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    duration_ms: int,
    status_code: int,
    request_id: str,
    *,
    cached_tokens: int | None = None,
    prompt_ms: int | None = None,
    predicted_ms: int | None = None,
    ttft_ms: int | None = None,
    endpoint: str | None = None,
    stream: bool | None = None,
    finish_reason: str | None = None,
    admission_ms: int | None = None,
    draft_tokens: int | None = None,
    draft_accepted: int | None = None,
    has_tools: bool | None = None,
    has_images: bool | None = None,
    node: str | None = None,
    usage_estimated: bool | None = None,
) -> None:
    """
    Une ligne d'usage, sur la connexion partagée d'écriture (autocommit).

    Les champs nommés sont des nombres déjà bornés ou des étiquettes à
    vocabulaire fermé, choisis par l'appelant ; None quand l'information n'a
    pas été mesurée. `duration_ms` court depuis que le modèle est prêt :
    `admission_ms` (file de capacité et chargement) s'y ajoute.
    """
    async with _hot_db("write") as db:
        await db.execute(
            """
            INSERT INTO usage_log
                (user_id, api_key_id, model,
                 prompt_tokens, completion_tokens, total_tokens,
                 duration_ms, status_code, request_id,
                 cached_tokens, prompt_ms, predicted_ms, ttft_ms,
                 endpoint, stream, finish_reason, admission_ms,
                 draft_tokens, draft_accepted, has_tools, has_images, node,
                 usage_estimated)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id, key_id, model,
                prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
                duration_ms, status_code, request_id,
                cached_tokens, prompt_ms, predicted_ms, ttft_ms,
                endpoint, stream, finish_reason, admission_ms,
                draft_tokens, draft_accepted, has_tools, has_images, node,
                None if usage_estimated is None else int(usage_estimated),
            ),
        )
    _record_quota_usage(user_id, prompt_tokens + completion_tokens)


async def _delete_usage_rows(db: aiosqlite.Connection, days: int) -> int:
    """DELETE partagé des entrées usage_log plus anciennes que `days` jours."""
    cursor = await db.execute(
        "DELETE FROM usage_log WHERE timestamp < datetime('now', ? || ' days')",
        (f"-{days}",),
    )
    deleted = cursor.rowcount
    await db.commit()
    return deleted


async def delete_usage_older_than(days: int) -> int:
    """
    Suppression LIVE des entrées `usage_log` plus anciennes que `days` jours.

    Contrairement à `purge_usage_older_than`, aucun `VACUUM` : la requête
    s'exécute pendant que la gateway sert (WAL, transaction courte). L'espace
    disque n'est rendu que par la prochaine purge manuelle hors ligne.
    Retourne le nombre de lignes supprimées.
    """
    if days < 0:
        raise ValueError("days doit être >= 0")
    async with get_db() as db:
        deleted = await _delete_usage_rows(db, days)
    if deleted:
        # Totaux de quota relus à la prochaine requête (lignes disparues).
        forget_quota_totals()
    return deleted


async def purge_usage_older_than(days: int) -> int:
    """
    Purge de rétention MANUELLE (opt-in) des entrées `usage_log` et `refusals`
    plus anciennes que `days` jours, puis `VACUUM` complet pour restituer
    l'espace disque.

    Le `timestamp` est stocké en UTC au format SQLite (`datetime('now')`), donc la
    comparaison à `datetime('now', '-N days')` est correcte. Retourne le nombre de
    lignes `usage_log` supprimées. À exécuter hors ligne (VACUUM verrouille la
    base) — la rétention automatique quotidienne passe par
    `delete_usage_older_than`, qui ne fait pas de VACUUM. Le VACUUM s'exécute
    sur la MÊME connexion que le DELETE : une seconde connexion porte encore des
    statements ouverts.
    """
    if days < 0:
        raise ValueError("days doit être >= 0")
    async with get_db() as db:
        cursor = await db.execute(
            "DELETE FROM usage_log WHERE timestamp < datetime('now', ? || ' days')",
            (f"-{days}",),
        )
        deleted = cursor.rowcount
        await db.execute(
            "DELETE FROM refusals WHERE minute < strftime('%Y-%m-%d %H:%M', 'now', ? || ' days')",
            (f"-{days}",),
        )
        await db.commit()
        # VACUUM complet (pas de PRAGMA incremental_vacuum : auto_vacuum n'est pas
        # activé, et on ne le change pas sur une base existante).
        await db.execute("VACUUM")
    if deleted:
        forget_quota_totals()
    return deleted


async def delete_telemetry_older_than(days: int) -> int:
    """Supprime l'historique de télémétrie au-delà de `days` jours (sans VACUUM)."""
    if days < 0:
        raise ValueError("days doit être >= 0")
    async with get_db() as db:
        cursor = await db.execute(
            "DELETE FROM telemetry_samples "
            "WHERE ts < CAST(strftime('%s', 'now', ? || ' days') AS INTEGER)",
            (f"-{days}",),
        )
        await db.commit()
        return cursor.rowcount


async def delete_refusals_older_than(days: int) -> int:
    """Supprime les refus agrégés au-delà de `days` jours (même durée que usage_log)."""
    if days < 0:
        raise ValueError("days doit être >= 0")
    async with get_db() as db:
        cursor = await db.execute(
            "DELETE FROM refusals WHERE minute < strftime('%Y-%m-%d %H:%M', 'now', ? || ' days')",
            (f"-{days}",),
        )
        await db.commit()
        return cursor.rowcount


async def run_retention_pass(
    usage_days: int, bak_keep: int, telemetry_days: int = 0
) -> dict[str, int]:
    """
    Une passe de rétention RGPD, appelée par le lifespan de la gateway au
    démarrage puis toutes les 24 h : usage_log au-delà de `usage_days` jours
    (0 = désactivé), refus agrégés sur la même durée, historique de télémétrie
    au-delà de `telemetry_days` jours (0 = désactivé) et sauvegardes
    pre-migration au-delà des `bak_keep` plus récentes.

    Vivre-sûr : suppression seule, jamais de VACUUM (la purge des .bak est
    sync FS — déportée hors de la boucle d'événements).
    """
    deleted_usage = deleted_refusals = deleted_telemetry = 0
    if usage_days > 0:
        deleted_usage = await delete_usage_older_than(usage_days)
        deleted_refusals = await delete_refusals_older_than(usage_days)
    if telemetry_days > 0:
        deleted_telemetry = await delete_telemetry_older_than(telemetry_days)
    purged_backups = await asyncio.to_thread(
        purge_pre_migration_backups, settings.db_path, bak_keep
    )
    return {
        "usage_deleted": deleted_usage,
        "refusals_deleted": deleted_refusals,
        "telemetry_deleted": deleted_telemetry,
        "backups_purged": purged_backups,
    }


_BARE_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _to_date_condition(to_date: str) -> str:
    """
    Borne de fin d'un rapport d'usage. Une date seule (« 2025-01-31 ») inclut
    toute la journée : comparée telle quelle à « 2025-01-31 10:00:00 », elle
    en excluait chaque requête (comparaison de chaînes).
    """
    if _BARE_DATE.fullmatch(to_date):
        return "l.timestamp < date(?, '+1 day')"
    return "l.timestamp <= ?"


async def get_usage_report(
    user_id: int | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    limit: int = 1000,
) -> list[dict]:
    conditions: list[str] = []
    params: list[object] = []

    if user_id is not None:
        conditions.append("l.user_id = ?")
        params.append(user_id)
    if from_date:
        conditions.append("l.timestamp >= ?")
        params.append(from_date)
    if to_date:
        conditions.append(_to_date_condition(to_date))
        params.append(to_date)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    params.append(limit)

    async with get_db() as db:
        rows = await (await db.execute(
            f"""
            SELECT
                l.id, l.timestamp, l.model,
                l.prompt_tokens, l.completion_tokens, l.total_tokens,
                l.duration_ms, l.status_code, l.request_id,
                u.username
            FROM usage_log l
            JOIN users u ON u.id = l.user_id
            {where}
            ORDER BY l.timestamp DESC
            LIMIT ?
            """,
            params,
        )).fetchall()
        return [dict(r) for r in rows]


async def get_usage_summary(
    from_date: str | None = None,
    to_date: str | None = None,
) -> list[dict]:
    """Agrégat par utilisateur pour le reporting mensuel."""
    conditions: list[str] = []
    params: list[object] = []

    if from_date:
        conditions.append("l.timestamp >= ?")
        params.append(from_date)
    if to_date:
        conditions.append(_to_date_condition(to_date))
        params.append(to_date)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    async with get_db() as db:
        rows = await (await db.execute(
            f"""
            SELECT
                u.username,
                COUNT(*)              AS request_count,
                SUM(l.prompt_tokens)  AS total_prompt_tokens,
                SUM(l.completion_tokens) AS total_completion_tokens,
                SUM(l.total_tokens)   AS total_tokens,
                AVG(l.duration_ms)    AS avg_duration_ms,
                MIN(l.timestamp)      AS first_request,
                MAX(l.timestamp)      AS last_request
            FROM usage_log l
            JOIN users u ON u.id = l.user_id
            {where}
            GROUP BY u.id, u.username
            ORDER BY total_tokens DESC
            """,
            params,
        )).fetchall()
        return [dict(r) for r in rows]


async def get_usage_daily(
    user_id: int | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
) -> list[dict]:
    """
    Agrégat par jour (UTC) et par modèle, mêmes filtres que le journal.

    Alimente les graphiques de la vue Usage : calculés sur le journal, ils
    seraient faux dès que celui-ci est tronqué par sa limite. Les jours sans
    requête ne sont pas renvoyés ; au client de combler les trous.
    """
    conditions: list[str] = []
    params: list[object] = []

    if user_id is not None:
        conditions.append("l.user_id = ?")
        params.append(user_id)
    if from_date:
        conditions.append("l.timestamp >= ?")
        params.append(from_date)
    if to_date:
        conditions.append(_to_date_condition(to_date))
        params.append(to_date)

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    async with get_db() as db:
        rows = await (await db.execute(
            f"""
            SELECT
                date(l.timestamp)                       AS day,
                l.model,
                COUNT(*)                                AS request_count,
                COALESCE(SUM(l.prompt_tokens), 0)       AS prompt_tokens,
                COALESCE(SUM(l.completion_tokens), 0)   AS completion_tokens,
                COALESCE(SUM(l.total_tokens), 0)        AS total_tokens,
                -- Même définition de l'erreur que le dashboard (get_timeseries).
                COUNT(CASE WHEN l.status_code IS NOT NULL
                           AND l.status_code NOT IN (200, 499) THEN 1 END) AS error_count
            FROM usage_log l
            {where}
            GROUP BY day, l.model
            ORDER BY day ASC, total_tokens DESC
            """,
            params,
        )).fetchall()
        return [dict(r) for r in rows]


# ── Dashboard analytics ───────────────────────────────────────────────────────

async def get_overview_stats() -> dict:
    """
    Agrégats KPI pour le dashboard :
    - Compteurs aujourd'hui et hier (pour Δ%)
    - Compteurs, erreurs, abandons, refus et latence sur les dernières 24h
    - Utilisateurs actifs sur 7 jours

    Mêmes définitions que `/admin/insights/*` (`insights_data`) :
    - `errors_24h` et `error_rate_24h` : réponses 4xx et 5xx du modèle, rapportées
      à toutes les requêtes journalisées. Un client parti avant la fin (499) n'est
      pas une erreur, il est compté dans `aborted_24h` ; un refus avant le modèle
      n'est pas journalisé, il est compté dans `refused_24h` ;
    - `avg_latency_24h_ms` : requêtes réussies seulement. Un échec immédiat ou un
      abandon ferait passer un service lent pour rapide.
    """
    async with get_db() as db:
        row = await (await db.execute(
            f"""
            SELECT
                -- Aujourd'hui (UTC)
                COUNT(CASE WHEN date(l.timestamp) = date('now') THEN 1 END)
                    AS requests_today,
                COALESCE(SUM(CASE WHEN date(l.timestamp) = date('now')
                    THEN l.total_tokens END), 0)
                    AS tokens_today,
                COALESCE(SUM(CASE WHEN date(l.timestamp) = date('now')
                    THEN l.prompt_tokens END), 0)
                    AS prompt_tokens_today,
                COALESCE(SUM(CASE WHEN date(l.timestamp) = date('now')
                    THEN l.completion_tokens END), 0)
                    AS completion_tokens_today,

                -- Hier (pour calcul Δ%)
                COUNT(CASE WHEN date(l.timestamp) = date('now', '-1 day') THEN 1 END)
                    AS requests_yesterday,
                COALESCE(SUM(CASE WHEN date(l.timestamp) = date('now', '-1 day')
                    THEN l.total_tokens END), 0)
                    AS tokens_yesterday,

                -- 24 dernières heures
                COUNT(CASE WHEN l.timestamp >= datetime('now', '-24 hours') THEN 1 END)
                    AS requests_24h,
                COALESCE(SUM(CASE WHEN l.timestamp >= datetime('now', '-24 hours')
                    THEN l.total_tokens END), 0)
                    AS tokens_24h,
                COALESCE(SUM(CASE WHEN l.timestamp >= datetime('now', '-24 hours')
                    THEN l.prompt_tokens END), 0)
                    AS prompt_tokens_24h,
                COALESCE(SUM(CASE WHEN l.timestamp >= datetime('now', '-24 hours')
                    THEN l.completion_tokens END), 0)
                    AS completion_tokens_24h,
                COUNT(CASE WHEN l.timestamp >= datetime('now', '-24 hours')
                    AND {insights_data.ERROR} THEN 1 END)
                    AS errors_24h,
                COUNT(CASE WHEN l.timestamp >= datetime('now', '-24 hours')
                    AND {insights_data.ABORTED} THEN 1 END)
                    AS aborted_24h,
                AVG(CASE WHEN l.timestamp >= datetime('now', '-24 hours')
                    AND {insights_data.OK} THEN l.duration_ms END)
                    AS avg_latency_24h_ms,

                -- Total utilisateurs ayant fait au moins une requête en 7j
                COUNT(DISTINCT CASE WHEN l.timestamp >= datetime('now', '-7 days')
                    THEN l.user_id END)
                    AS active_users_7d
            FROM usage_log l
            -- Fenêtre la plus large utilisée ci-dessus (7 jours) : aujourd'hui,
            -- hier et les 24 h y sont inclus. Prédicat sargable sur
            -- idx_usage_timestamp — sans lui, chaque rafraîchissement du
            -- dashboard (30 s par onglet) parcourait toute la table.
            WHERE l.timestamp >= datetime('now', '-7 days')
            """
        )).fetchone()

        total_users_row = await (await db.execute(
            "SELECT COUNT(*) AS n FROM users WHERE is_active = 1"
        )).fetchone()
        refused_row = await (await db.execute(
            "SELECT COALESCE(SUM(count), 0) AS n FROM refusals "
            "WHERE minute >= strftime('%Y-%m-%d %H:%M', 'now', '-24 hours')"
        )).fetchone()

    result = dict(row)
    result["total_users"] = total_users_row["n"] if total_users_row else 0
    result["refused_24h"] = refused_row["n"]

    # Taux d'erreur 24h
    r24h = result["requests_24h"] or 0
    result["error_rate_24h"] = (
        round(result["errors_24h"] / r24h, 4) if r24h > 0 else 0.0
    )
    return result


async def get_timeseries(bucket: str = "hour", lookback_hours: int = 24) -> list[dict]:
    """
    Série temporelle agrégée par heure ou par jour.

    bucket : "hour" → GROUP BY heure  |  "day" → GROUP BY jour
    lookback_hours : fenêtre en heures (24, 168, 720…)
    """
    if bucket == "day":
        fmt = "%Y-%m-%d"
    else:
        fmt = "%Y-%m-%d %H:00"

    async with get_db() as db:
        rows = await (await db.execute(
            f"""
            SELECT
                strftime('{fmt}', timestamp)    AS bucket,
                COUNT(*)                         AS request_count,
                COALESCE(SUM(prompt_tokens), 0)     AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(total_tokens), 0)      AS total_tokens,
                COUNT(CASE WHEN status_code IS NOT NULL
                           AND status_code NOT IN (200, 499) THEN 1 END) AS error_count,
                AVG(duration_ms)                 AS avg_latency_ms
            FROM usage_log
            WHERE timestamp >= datetime('now', ? || ' hours')
            GROUP BY bucket
            ORDER BY bucket ASC
            """,
            (f"-{lookback_hours}",),
        )).fetchall()
        return [dict(r) for r in rows]


async def get_user_period_stats(period_days: int = 30) -> list[dict]:
    """
    Statistiques par utilisateur sur une période donnée.
    Inclut les limites quota pour afficher les barres de progression.

    - total_tokens / prompt_tokens / completion_tokens / request_count :
      agrégés sur la fenêtre glissante `period_days`.
    - tokens_30d : toujours calculé sur les 30 derniers jours, utilisé
      pour comparer correctement au monthly_token_limit quelle que soit
      la période d'affichage sélectionnée.
    """
    async with get_db() as db:
        rows = await (await db.execute(
            """
            SELECT
                u.username,
                u.is_active,
                u.rpm_limit,
                u.monthly_token_limit,
                COUNT(l.id)                          AS request_count,
                COALESCE(SUM(l.total_tokens), 0)     AS total_tokens,
                COALESCE(SUM(l.prompt_tokens), 0)    AS prompt_tokens,
                COALESCE(SUM(l.completion_tokens), 0) AS completion_tokens,
                COUNT(CASE WHEN l.status_code IS NOT NULL
                           AND l.status_code NOT IN (200, 499) THEN 1 END) AS error_count,
                AVG(l.duration_ms)                   AS avg_latency_ms,
                MAX(l.timestamp)                     AS last_request,
                -- Toujours sur 30 jours fixes pour le calcul de quota mensuel
                COALESCE((
                    SELECT SUM(l2.total_tokens)
                    FROM usage_log l2
                    WHERE l2.user_id = u.id
                      AND l2.timestamp >= datetime('now', '-30 days')
                ), 0)                                AS tokens_30d
            FROM users u
            LEFT JOIN usage_log l
                ON l.user_id = u.id
                AND l.timestamp >= datetime('now', ? || ' days')
            GROUP BY u.id, u.username
            ORDER BY total_tokens DESC
            """,
            (f"-{period_days}",),
        )).fetchall()
        return [dict(r) for r in rows]


async def get_status_code_stats(period_hours: int = 24) -> list[dict]:
    """Distribution des codes HTTP sur la période."""
    async with get_db() as db:
        rows = await (await db.execute(
            """
            SELECT
                COALESCE(CAST(status_code AS TEXT), 'unknown') AS status_code,
                COUNT(*) AS count
            FROM usage_log
            WHERE timestamp >= datetime('now', ? || ' hours')
            GROUP BY status_code
            ORDER BY count DESC
            """,
            (f"-{period_hours}",),
        )).fetchall()
        return [dict(r) for r in rows]


async def get_latency_samples(
    period_hours: int = 168,
    limit: int = 10_000,
) -> list[int]:
    """
    Durées brutes (ms) des requêtes RÉUSSIES, la plus récente d'abord, pour le
    calcul des percentiles en Python : un refus du modèle en 5 ms ou un client
    parti en route ne dit rien de la latence servie.
    On utilise l'index idx_usage_timestamp.
    """
    async with get_db() as db:
        rows = await (await db.execute(
            f"""
            SELECT l.duration_ms
            FROM usage_log l
            WHERE l.timestamp >= datetime('now', ? || ' hours')
              AND l.duration_ms IS NOT NULL AND {insights_data.OK}
            ORDER BY l.timestamp DESC
            LIMIT ?
            """,
            (f"-{period_hours}", limit),
        )).fetchall()
        return [r["duration_ms"] for r in rows]


async def get_model_traffic_samples(
    model: str,
    period_hours: int = 168,
    limit: int = 20_000,
) -> list[dict]:
    """
    Requêtes récentes d'un modèle, réduites à des nombres, pour le conseiller.

    Ni utilisateur ni clé : seuls l'horodatage de fin, la durée, les volumes de
    tokens et la forme de la requête (tokens servis par le cache, temps de
    prompt, de génération et du premier token, NULL si non rapportés) servent à
    estimer la concurrence, la taille des contextes et l'attente réelle.
    """
    async with get_db() as db:
        rows = await (await db.execute(
            """
            SELECT timestamp, duration_ms, prompt_tokens, completion_tokens, status_code,
                   cached_tokens, prompt_ms, predicted_ms, ttft_ms
            FROM usage_log
            WHERE timestamp >= datetime('now', ? || ' hours')
              AND model = ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (f"-{period_hours}", model, limit),
        )).fetchall()
        return [dict(r) for r in rows]


async def get_hourly_request_counts(period_hours: int = 168) -> dict[int, int]:
    """
    Requêtes par heure de la journée (UTC, 0–23), tous modèles confondus.

    Lecture seule, pour l'auto-tune planifié (`perf_scheduler.py`) : un simple
    histogramme, sans utilisateur, clé ni modèle. Les heures sans requête sont
    absentes du résultat.
    """
    async with get_db() as db:
        rows = await (await db.execute(
            """
            SELECT CAST(strftime('%H', timestamp) AS INTEGER) AS hour, COUNT(*) AS n
            FROM usage_log
            WHERE timestamp >= datetime('now', ? || ' hours')
            GROUP BY hour
            """,
            (f"-{period_hours}",),
        )).fetchall()
    return {int(r["hour"]): int(r["n"]) for r in rows if r["hour"] is not None}


# ── Mesures de performance (benchmark, labo) et relevés mémoire ──────────────
#
# Écritures rares (une par mesure terminée, une par chargement de modèle) :
# connexion dédiée, hors du chemin chaud. Les payloads sont les dicts JSON
# déjà servis par l'API admin ; ils ne contiennent ni utilisateur ni prompt.

PERF_RUNS_KEEP_PER_MODEL = 50
_PERF_KINDS = ("benchmark", "experiment")


async def save_perf_run(kind: str, run: dict) -> None:
    """Enregistre (ou remplace) une mesure terminée ; rétention bornée par modèle."""
    if kind not in _PERF_KINDS:
        raise ValueError(f"Type de mesure inconnu : {kind!r}")
    run_id = run.get("job_id") or run.get("experiment_id")
    model_id = run.get("model_id")
    if not run_id or not model_id:
        raise ValueError("Mesure sans identifiant ni modèle : non enregistrée.")
    async with get_db() as db:
        await db.execute(
            """
            INSERT OR REPLACE INTO perf_runs
                (id, kind, model_id, status, started_at, finished_at, payload)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id, kind, model_id, str(run.get("status") or "unknown"),
                str(run.get("started_at") or datetime.now(timezone.utc).isoformat()),
                run.get("finished_at"), json.dumps(run, separators=(",", ":")),
            ),
        )
        await db.execute(
            """
            DELETE FROM perf_runs
            WHERE model_id = ? AND kind = ? AND id NOT IN (
                SELECT id FROM perf_runs WHERE model_id = ? AND kind = ?
                ORDER BY started_at DESC LIMIT ?
            )
            """,
            (model_id, kind, model_id, kind, PERF_RUNS_KEEP_PER_MODEL),
        )
        await db.commit()


async def list_perf_runs(model_id: str, kind: str, limit: int = 30) -> list[dict]:
    """Mesures persistées d'un modèle, la plus récente d'abord."""
    async with get_db() as db:
        rows = await (await db.execute(
            """
            SELECT payload FROM perf_runs
            WHERE model_id = ? AND kind = ?
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (model_id, kind, int(limit)),
        )).fetchall()
    out: list[dict] = []
    for row in rows:
        try:
            out.append(json.loads(row["payload"]))
        except (TypeError, ValueError):
            logger.warning("Mesure de performance illisible ignorée.")
    return out


async def get_perf_run(run_id: str) -> dict | None:
    """Une mesure persistée par son identifiant (job ou expérience)."""
    async with get_db() as db:
        row = await (await db.execute(
            "SELECT payload FROM perf_runs WHERE id = ?", (run_id,),
        )).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row["payload"])
    except (TypeError, ValueError):
        logger.warning("Mesure de performance illisible ignorée.")
        return None


async def save_load_report(model_id: str, measured_at: str, payload: dict) -> None:
    """Dernier relevé mémoire de llama-server pour un modèle (un par modèle)."""
    async with get_db() as db:
        await db.execute(
            "INSERT OR REPLACE INTO load_reports (model_id, measured_at, payload) VALUES (?, ?, ?)",
            (model_id, measured_at, json.dumps(payload, separators=(",", ":"))),
        )
        await db.commit()


async def delete_load_report(model_id: str) -> None:
    async with get_db() as db:
        await db.execute("DELETE FROM load_reports WHERE model_id = ?", (model_id,))
        await db.commit()


async def list_load_reports() -> list[tuple[str, dict]]:
    """Tous les relevés persistés, pour réhydrater `load_report` au démarrage."""
    async with get_db() as db:
        rows = await (await db.execute(
            "SELECT model_id, payload FROM load_reports ORDER BY measured_at"
        )).fetchall()
    out: list[tuple[str, dict]] = []
    for row in rows:
        try:
            out.append((row["model_id"], json.loads(row["payload"])))
        except (TypeError, ValueError):
            logger.warning("Relevé mémoire illisible ignoré.")
    return out


# ── Journal des événements de modèle (model_events.py) ───────────────────────
#
# Écritures rares (un chargement, un crash, une éviction) : connexion dédiée,
# planifiée hors du chemin de requête par `events_api`. La rétention est
# appliquée à chaque insertion — deux DELETE indexés, sur une table petite par
# construction : au-delà de `MODEL_EVENTS_RETENTION_DAYS` jours, et au-delà
# des `MODEL_EVENTS_KEEP_PER_MODEL` événements les plus récents d'un modèle.

MODEL_EVENTS_RETENTION_DAYS = 90
MODEL_EVENTS_KEEP_PER_MODEL = 200
_INCIDENT_KINDS_SQL = "('load_failed', 'crashed')"


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


async def save_model_event(event: dict) -> None:
    """Enregistre un événement (`ModelEvent.to_dict()`) puis applique la rétention."""
    model_id = event["model_id"]
    cutoff = _utc_iso(
        datetime.now(timezone.utc) - timedelta(days=MODEL_EVENTS_RETENTION_DAYS)
    )
    async with get_db() as db:
        await db.execute(
            """
            INSERT INTO model_events (created_at, model_id, kind, source, detail, data)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event["created_at"], model_id, event["kind"],
                event.get("source") or "unknown", event.get("detail"),
                json.dumps(event.get("data") or {}, separators=(",", ":")),
            ),
        )
        await db.execute("DELETE FROM model_events WHERE created_at < ?", (cutoff,))
        await db.execute(
            """
            DELETE FROM model_events
            WHERE model_id = ? AND id NOT IN (
                SELECT id FROM model_events WHERE model_id = ?
                ORDER BY id DESC LIMIT ?
            )
            """,
            (model_id, model_id, MODEL_EVENTS_KEEP_PER_MODEL),
        )
        await db.commit()


def _event_row(row: aiosqlite.Row) -> dict:
    try:
        data = json.loads(row["data"] or "{}")
    except (TypeError, ValueError):
        data = {}
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "model_id": row["model_id"],
        "kind": row["kind"],
        "source": row["source"],
        "detail": row["detail"],
        "data": data if isinstance(data, dict) else {},
        "acknowledged_at": row["acknowledged_at"],
    }


async def list_model_events(
    model_id: str, limit: int = 50, since: str | None = None, kind: str | None = None,
) -> list[dict]:
    """
    Événements d'un modèle, le plus récent d'abord (optionnellement depuis
    `since`, optionnellement d'un seul `kind`).
    """
    query = "SELECT * FROM model_events WHERE model_id = ?"
    params: list[object] = [model_id]
    if since is not None:
        query += " AND created_at >= ?"
        params.append(since)
    if kind is not None:
        query += " AND kind = ?"
        params.append(kind)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    async with get_db() as db:
        rows = await (await db.execute(query, params)).fetchall()
    return [_event_row(row) for row in rows]


async def acknowledge_model_events(model_id: str) -> int:
    """Acquitte tous les événements non acquittés d'un modèle ; rend leur nombre."""
    async with get_db() as db:
        cursor = await db.execute(
            "UPDATE model_events SET acknowledged_at = ? "
            "WHERE model_id = ? AND acknowledged_at IS NULL",
            (_utc_iso(datetime.now(timezone.utc)), model_id),
        )
        await db.commit()
        return cursor.rowcount


async def unacked_incident_summaries() -> list[dict]:
    """Par modèle : nombre d'incidents non acquittés et le plus récent (démarrage)."""
    async with get_db() as db:
        rows = await (await db.execute(
            f"""
            SELECT e.model_id, e.kind, e.created_at, c.n
            FROM model_events e
            JOIN (
                SELECT model_id, COUNT(*) AS n, MAX(id) AS last_id
                FROM model_events
                WHERE acknowledged_at IS NULL AND kind IN {_INCIDENT_KINDS_SQL}
                GROUP BY model_id
            ) c ON c.last_id = e.id
            """
        )).fetchall()
    return [
        {"model_id": r["model_id"], "kind": r["kind"], "created_at": r["created_at"], "count": r["n"]}
        for r in rows
    ]
