"""
`evaruntime` (alias `eva`) — la commande d'exploitation d'EVARuntime.

Installée, elle passe par le lanceur posé par install.sh, qui exporte les
variables EVARUNTIME_* (fichier d'environnement, installation, plateforme) puis
lance ce module. En développement, `python cli.py …` fonctionne sans elles :
la configuration vient alors de `.env` et de l'environnement.

Usage :
  evaruntime status
  evaruntime add-user alice --email alice@univ-pau.fr --rpm 30
  evaruntime create-key alice --name "these-2025"
  evaruntime revoke-key llmgw-abc12345
  evaruntime anonymize-user alice --yes   # RGPD, irréversible
  evaruntime usage-report --month 2025-03
  evaruntime logs -f
  evaruntime update
"""
from __future__ import annotations

import asyncio
import os
import pwd
import sys
from pathlib import Path
from typing import Callable, NoReturn, Optional, Sequence

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from typer.core import TyperGroup

import ops
from version import VERSION

ENV_FILE_VARIABLE = ops.ENV_FILE_VARIABLE


def declared_env_file() -> Path | None:
    """Fichier désigné par `$EVARUNTIME_ENV_FILE`, ou None hors du shim."""
    raw = os.environ.get(ENV_FILE_VARIABLE, "").strip()
    return Path(raw) if raw else None


def __getattr__(name: str):
    """Compatibilité paresseuse (`cli.settings`, `cli.ModelRegistry`)."""
    if name == "settings":
        import config as config_module
        return config_module.settings
    if name == "ModelRegistry":
        from model_registry import ModelRegistry
        return ModelRegistry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Panneaux de `--help`. quickstart_cli (setup, models, runtime) emploie les mêmes
# libellés : les changer ici impose de les changer là-bas.
PANEL_INSTALL = "Installation"
PANEL_MODELS = "Modèles"
PANEL_SERVICE = "Service"
PANEL_USERS = "Utilisateurs et clés"
PANEL_MAINTENANCE = "Maintenance"
_PANEL_ORDER = (PANEL_INSTALL, PANEL_MODELS, PANEL_SERVICE, PANEL_USERS, PANEL_MAINTENANCE)

# Commandes qui ouvrent la base. Lancées en root (le lanceur passe par sudo),
# elles prennent d'abord l'identité du service : une base, un WAL ou une
# sauvegarde pré-migration créés par root deviendraient illisibles pour lui.
DB_COMMANDS = frozenset({
    "add-user", "list-users", "disable-user", "enable-user", "anonymize-user",
    "merge-smoke-users", "create-key", "list-keys", "revoke-key", "usage-report", "purge-usage",
})

# Commandes qui ne lisent pas la configuration du service : elles tournent même
# sans fichier d'environnement lisible. `version` doit marcher sans root ;
# doctor, update et uninstall sont justement les outils de réparation, et
# doctor contrôle lui-même ce fichier.
COMMANDS_WITHOUT_CONFIG = frozenset({
    "version", "doctor", "start", "stop", "restart", "logs", "update", "uninstall", "smoke",
})


def _is_help_only(cmd, args: Sequence[str]) -> bool:
    """True uniquement si Typer/Click affichera l'aide et sortira sans exécuter la commande."""
    if cmd is None:
        return False
    subcommands = getattr(cmd, "commands", None)
    if isinstance(subcommands, dict):
        if not args:
            return bool(getattr(cmd, "no_args_is_help", False))
        if args[0] in ("-h", "--help"):
            return True
        sub = subcommands.get(args[0])
        if sub is not None:
            return _is_help_only(sub, args[1:])
        return False
    value_opts: set[str] = set()
    for param in getattr(cmd, "params", ()):
        if getattr(param, "is_flag", None) is False:
            value_opts.update(getattr(param, "opts", ()))
            value_opts.update(getattr(param, "secondary_opts", ()))
    skip_next = False
    for arg in args:
        if skip_next:
            skip_next = False
            continue
        if arg == "--":
            return False
        if arg in ("-h", "--help"):
            return True
        if arg in value_opts:
            skip_next = True
    return False


class _PanelOrderedGroup(TyperGroup):
    """Liste les commandes panneau par panneau, quel que soit l'ordre d'enregistrement."""

    def list_commands(self, ctx):
        rank = {panel: index for index, panel in enumerate(_PANEL_ORDER)}
        return sorted(
            super().list_commands(ctx),
            key=lambda name: rank.get(getattr(self.commands[name], "rich_help_panel", None), len(rank)),
        )

    def resolve_command(self, ctx, args):
        cmd_name, cmd, rest = super().resolve_command(ctx, args)
        ctx.meta["_help_only"] = _is_help_only(cmd, rest)
        return cmd_name, cmd, rest


app = typer.Typer(
    name="evaruntime",
    help="EVARuntime — passerelle d'inférence compatible OpenAI : service, modèles, utilisateurs, maintenance.",
    no_args_is_help=True,
    add_completion=False,
    cls=_PanelOrderedGroup,
)
console = Console()
err_console = Console(stderr=True)


def _run(coro):
    """Helper pour exécuter un coroutine depuis le CLI synchrone."""
    return asyncio.run(coro)


def _fail(message: str, code: int = 2) -> NoReturn:
    """Erreur opérateur sur stderr. Code 2 : usage/environnement ; 1 : échec d'opération."""
    err_console.print(f"[red]Erreur :[/red] {escape(message)}", soft_wrap=True, highlight=False)
    raise typer.Exit(code)


# ── Point d'entrée : version, configuration, identité ─────────────────────────

def _print_version(value: bool) -> None:
    if value:
        console.print(f"evaruntime {VERSION}", highlight=False)
        raise typer.Exit()


def _require_env_file(*, dropped_user: str | None = None) -> None:
    """
    Refuse (code 2) un `$EVARUNTIME_ENV_FILE` absent ou illisible.

    pydantic-settings ignore en silence un fichier manquant : la commande
    tournerait avec les valeurs par défaut du code (quotas, base, chemins) au
    lieu de la configuration du service, sans que personne ne le voie.
    """
    path = declared_env_file()
    if path is None:
        return
    # os.path.isfile, pas Path.is_file : sous Python 3.11, ce dernier lève
    # PermissionError quand /etc/llm-gateway n'est pas traversable.
    if not os.path.isfile(path):
        _fail(
            f"fichier de configuration introuvable : {path} ({ENV_FILE_VARIABLE}). "
            "Sans lui, la commande tournerait avec les valeurs par défaut du code. "
            "Relancez install.sh, ou corrigez le lanceur evaruntime."
        )
    if not os.access(path, os.R_OK):
        if dropped_user:
            _fail(
                f"fichier de configuration illisible par le compte de service '{dropped_user}' : "
                f"{path} ({ENV_FILE_VARIABLE}). Vérifiez ses droits (attendu : chmod 640, "
                f"root:{dropped_user})."
            )
        _fail(
            f"fichier de configuration illisible pour l'utilisateur courant : {path} "
            f"({ENV_FILE_VARIABLE}). Relancez la commande avec sudo."
        )


def _drop_to_service_user() -> str | None:
    """Root + `$EVARUNTIME_SERVICE_USER` : prend l'identité du service, définitivement."""
    user = os.environ.get("EVARUNTIME_SERVICE_USER", "").strip()
    if not user or os.geteuid() != 0:
        return None
    try:
        entry = pwd.getpwnam(user)
    except KeyError:
        _fail(
            f"utilisateur de service introuvable : {user} (EVARUNTIME_SERVICE_USER). "
            "La base appartient à cet utilisateur : relancez install.sh pour le recréer."
        )
    # Groupes puis gid tant que l'on est root ; uid en dernier, car après
    # setuid plus aucun changement de groupe n'est permis.
    os.initgroups(user, entry.pw_gid)
    os.setgid(entry.pw_gid)
    os.setuid(entry.pw_uid)
    return user


@app.callback()
def _entry(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", is_eager=True, callback=_print_version,
        help="Affiche la version et quitte.",
    ),
) -> None:
    command = ctx.invoked_subcommand
    if command in COMMANDS_WITHOUT_CONFIG or ctx.meta.get("_help_only"):
        return
    # Descente de privilèges AVANT le contrôle de lisibilité : un env 0600
    # root:root passerait sinon en root puis serait ignoré en silence par
    # config._settings_env_file() une fois sous l'identité du service.
    dropped_user = _drop_to_service_user() if command in DB_COMMANDS else None
    _require_env_file(dropped_user=dropped_user)


def _load_runtime_config():
    """
    Charge `config.settings` à la demande ; en cas de fichier d'environnement
    invalide, affiche un message sans secret et quitte en code 2.
    """
    try:
        import config as config_module
        return config_module.settings
    except Exception as exc:  # noqa: BLE001 — une ValidationError peut citer un secret
        declared = declared_env_file()
        source = f" dans {declared}" if declared is not None else ""
        _fail(
            f"configuration invalide{source} ({type(exc).__name__}). "
            "Lancez `evaruntime doctor` pour un diagnostic détaillé (sans secrets)."
        )


def _load_db():
    """Charge le module `database` après validation de la configuration."""
    _load_runtime_config()
    import database as db_module
    return db_module


def _get_model_registry():
    patched = globals().get("ModelRegistry")
    if patched is not None:
        return patched
    from model_registry import ModelRegistry
    return ModelRegistry


def _import_doctor():
    """
    Importe `doctor` sans que `config.Settings()` n'échoue sur un
    `$EVARUNTIME_ENV_FILE` cassé : `doctor.run_doctor()` le charge et le rédige
    lui-même.
    """
    if "doctor" in sys.modules or "config" in sys.modules:
        import doctor as doctor_module
        return doctor_module
    saved = os.environ.get(ENV_FILE_VARIABLE)
    if saved:
        os.environ[ENV_FILE_VARIABLE] = os.devnull
    try:
        import doctor as doctor_module
        return doctor_module
    finally:
        if saved:
            os.environ[ENV_FILE_VARIABLE] = saved


def _resolve_llama_server_bin() -> Path:
    raw = ops.read_env_setting("LLAMA_SERVER_BIN")
    if raw:
        return Path(raw)
    config_module = sys.modules.get("config")
    if config_module is not None:
        loaded = getattr(config_module, "settings", None)
        if loaded is not None:
            return Path(loaded.llama_server_bin)
    return ops.DEFAULT_LLAMA_SERVER_BIN


def _install_context() -> ops.InstallContext:
    """Contexte du lanceur, ou sortie 2 avec l'explication."""
    try:
        return ops.install_context()
    except ops.OpsError as exc:
        _fail(str(exc))


def _delegate(build_argv: Callable[[], list[str]], cwd: Path | None = None) -> NoReturn:
    """Construit la commande déléguée puis s'y substitue ; échec → code 1."""
    try:
        ops.exec_argv(build_argv(), cwd=cwd)
    except ops.OpsError as exc:
        _fail(str(exc), code=1)


# ── Bootstrap DB ──────────────────────────────────────────────────────────────

async def _ensure_db():
    db_module = _load_db()
    await db_module.init_db()
    return db_module


async def _user_or_exit(db, username: str) -> dict:
    user = await db.get_user_by_username(username)
    if not user:
        console.print(f"[red]Utilisateur '{username}' introuvable.[/red]")
        raise typer.Exit(1)
    return user


# ── Utilisateurs ──────────────────────────────────────────────────────────────

@app.command("add-user", rich_help_panel=PANEL_USERS)
def add_user(
    username: str = typer.Argument(..., help="Nom d'utilisateur (alphanumérique)"),
    email: Optional[str] = typer.Option(None, "--email", "-e", help="Email institutionnel"),
    rpm: Optional[int] = typer.Option(None, "--rpm", help="Limite req/minute (défaut: config)"),
    monthly_tokens: Optional[int] = typer.Option(None, "--monthly-tokens", help="Quota tokens/mois (0=illimité)"),
    notes: Optional[str] = typer.Option(None, "--notes", help="Notes libres"),
):
    """Crée un nouvel utilisateur."""
    async def _do():
        db = await _ensure_db()
        try:
            user = await db.create_user(
                username=username,
                email=email,
                rpm_limit=rpm,
                monthly_token_limit=monthly_tokens,
                notes=notes,
            )
            console.print(f"[green]Utilisateur créé :[/green] {user['username']} (ID: {user['id']})")
            console.print(f"  RPM limit     : {user['rpm_limit']}")
            console.print(f"  Token quota   : {user['monthly_token_limit'] or 'illimité'}")
        except Exception as exc:
            if "UNIQUE" in str(exc):
                console.print(f"[red]Erreur :[/red] Un utilisateur '{username}' existe déjà.")
                raise typer.Exit(1)
            raise

    _run(_do())


@app.command("list-users", rich_help_panel=PANEL_USERS)
def list_users(
    show_inactive: bool = typer.Option(False, "--all", "-a", help="Inclure les utilisateurs désactivés"),
):
    """Liste tous les utilisateurs."""
    async def _do():
        db = await _ensure_db()
        users = await db.list_users()
        if not show_inactive:
            users = [u for u in users if u["is_active"]]

        table = Table(title="Utilisateurs", show_header=True, header_style="bold cyan")
        table.add_column("ID", style="dim", width=4)
        table.add_column("Username", min_width=16)
        table.add_column("Email", min_width=24)
        table.add_column("Actif", width=6)
        table.add_column("RPM", width=5)
        table.add_column("Créé le", width=12)

        for u in users:
            active = "[green]oui[/green]" if u["is_active"] else "[red]non[/red]"
            table.add_row(
                str(u["id"]),
                u["username"],
                u["email"] or "—",
                active,
                str(u["rpm_limit"]),
                u["created_at"][:10],
            )

        console.print(table)

    _run(_do())


@app.command("disable-user", rich_help_panel=PANEL_USERS)
def disable_user(username: str = typer.Argument(...)):
    """Désactive un utilisateur (toutes ses clés deviennent invalides immédiatement)."""
    async def _do():
        db = await _ensure_db()
        user = await _user_or_exit(db, username)
        await db.update_user(user["id"], is_active=False)
        console.print(f"[yellow]Utilisateur '{username}' désactivé.[/yellow]")

    _run(_do())


@app.command("enable-user", rich_help_panel=PANEL_USERS)
def enable_user(username: str = typer.Argument(...)):
    """Réactive un utilisateur désactivé."""
    async def _do():
        db = await _ensure_db()
        user = await _user_or_exit(db, username)
        await db.update_user(user["id"], is_active=True)
        console.print(f"[green]Utilisateur '{username}' réactivé.[/green]")

    _run(_do())


@app.command("anonymize-user", rich_help_panel=PANEL_USERS)
def anonymize_user(
    username: str = typer.Argument(..., help="Nom d'utilisateur à anonymiser"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirmer sans demander"),
):
    """
    Anonymise un utilisateur — IRRÉVERSIBLE. Droit à l'effacement RGPD.

    Efface définitivement le nom d'utilisateur, l'e-mail, les notes et le nom
    des clés API ; désactive le compte et révoque toutes ses clés.
    CONSERVE la ligne utilisateur et tout l'historique usage_log, pour que la
    facturation et l'audit restent exploitables (politique DEC-001).

    Ce n'est PAS une suppression de ligne : l'historique d'usage reste agrégeable
    sous un pseudonyme, la personne n'est plus ré-identifiable.
    """
    async def _do():
        db = await _ensure_db()
        user = await _user_or_exit(db, username)

        if not yes:
            console.print(
                "[yellow]Anonymisation irréversible :[/yellow] nom, e-mail, notes et "
                "noms de clés seront effacés définitivement ; les clés seront "
                "révoquées. L'historique d'usage est conservé sous un pseudonyme."
            )
            if not typer.confirm(f"Anonymiser '{username}' ?", default=False):
                console.print("Annulé.")
                return

        result = await db.anonymize_user(user["id"])
        if result is None:
            console.print(f"[red]Utilisateur '{username}' introuvable.[/red]")
            raise typer.Exit(1)

        if result["already_anonymized"]:
            console.print(
                f"[yellow]Déjà anonymisé le {result['anonymized_at']}[/yellow] — "
                "horodatage initial conservé, clés revérifiées."
            )
        else:
            console.print("[green]Utilisateur anonymisé.[/green]")
        console.print(f"  Pseudonyme      : {result['username']}")
        console.print(f"  Anonymisé le    : {result['anonymized_at']}")
        console.print(f"  Clés révoquées  : {result['keys_revoked']} / {result['keys_total']}")
        console.print("  Effacé          : username, email, notes, nom des clés")
        console.print("  Conservé        : id, created_at, journal usage_log")

    _run(_do())


@app.command("merge-smoke-users", rich_help_panel=PANEL_USERS)
def merge_smoke_users(
    yes: bool = typer.Option(False, "--yes", "-y", help="Confirmer sans demander"),
):
    """
    Regroupe les comptes anonymisés laissés par les anciennes recettes — IRRÉVERSIBLE.

    Chaque mise à jour créait un compte de test puis l'anonymisait. Leur usage est
    rattaché au compte technique evaruntime-smoke et leurs lignes sont supprimées ;
    les totaux ne changent pas. Leur nom étant effacé, ils sont reconnus à leur
    durée de vie (moins de 30 minutes) et à leur clé unique : relisez la liste.
    """
    async def _do():
        db = await _ensure_db()
        residue = await db.list_smoke_residue()
        if not residue:
            console.print("Aucun compte de recette à regrouper.")
            return

        table = Table(title="Comptes de recette présumés", header_style="bold cyan")
        for column in ("Compte", "Créé le", "Anonymisé le", "Requêtes", "Tokens"):
            table.add_column(column)
        for u in residue:
            table.add_row(
                u["username"], u["created_at"], u["anonymized_at"],
                str(u["request_count"]), str(u["total_tokens"]),
            )
        console.print(table)

        if not yes:
            console.print(
                "[yellow]Opération irréversible :[/yellow] sauvegardez la base avant. Un vrai "
                "compte anonymisé moins de 30 minutes après sa création figurerait aussi ici."
            )
            if not typer.confirm(
                f"Regrouper ces {len(residue)} compte(s) sous '{db.SMOKE_USERNAME}' ?", default=False
            ):
                console.print("Annulé.")
                return

        merged = await db.merge_smoke_residue([u["id"] for u in residue])
        console.print(
            f"[green]{merged} compte(s) regroupé(s)[/green] sous '{db.SMOKE_USERNAME}' ; "
            "historique d'usage conservé."
        )

    _run(_do())


# ── Clés API ──────────────────────────────────────────────────────────────────

@app.command("create-key", rich_help_panel=PANEL_USERS)
def create_key(
    username: str = typer.Argument(..., help="Nom de l'utilisateur"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Nom de la clé (ex: 'these-2025')"),
    expires: Optional[str] = typer.Option(None, "--expires", help="Date d'expiration ISO 8601"),
):
    """
    Génère une clé API pour un utilisateur (affichée une seule fois).

    La clé brute est affichée UNE SEULE FOIS — copiez-la maintenant.
    """
    async def _do():
        db = await _ensure_db()
        user = await _user_or_exit(db, username)

        raw_key, key_row = await db.create_api_key(
            user_id=user["id"],
            name=name,
            expires_at=expires,
        )

        console.print()
        console.print("[bold green]Clé API créée avec succès[/bold green]")
        console.print(f"  Utilisateur : [cyan]{username}[/cyan]")
        console.print(f"  Nom         : {key_row['name'] or '—'}")
        console.print(f"  Préfixe     : {key_row['key_prefix']}")
        console.print(f"  Expire le   : {key_row['expires_at'] or 'jamais'}")
        console.print()
        console.print("[bold yellow]CLEF API (à copier maintenant — non récupérable) :[/bold yellow]")
        console.print(f"  [bold white]{raw_key}[/bold white]")
        console.print()

    _run(_do())


@app.command("list-keys", rich_help_panel=PANEL_USERS)
def list_keys(username: str = typer.Argument(...)):
    """Liste les clés API d'un utilisateur."""
    async def _do():
        db = await _ensure_db()
        user = await _user_or_exit(db, username)

        keys = await db.list_keys_for_user(user["id"])
        if not keys:
            console.print(f"Aucune clé pour '{username}'.")
            return

        table = Table(title=f"Clés API — {username}", header_style="bold cyan")
        table.add_column("Préfixe", width=16)
        table.add_column("Nom", min_width=14)
        table.add_column("Active", width=7)
        table.add_column("Dernière utilisation", width=20)
        table.add_column("Expire le", width=12)

        for k in keys:
            active = "[green]oui[/green]" if k["is_active"] else "[red]non[/red]"
            table.add_row(
                k["key_prefix"],
                k["name"] or "—",
                active,
                k["last_used"] or "jamais",
                k["expires_at"] or "jamais",
            )

        console.print(table)

    _run(_do())


@app.command("revoke-key", rich_help_panel=PANEL_USERS)
def revoke_key(
    key_prefix: str = typer.Argument(..., help="Préfixe de la clé (ex: llmgw-abc12345)"),
):
    """Révoque une clé API. Immédiatement effectif."""
    async def _do():
        db = await _ensure_db()
        ok = await db.revoke_key(key_prefix)
        if ok:
            console.print(f"[yellow]Clé '{key_prefix}' révoquée.[/yellow]")
        else:
            console.print(f"[red]Aucune clé active avec le préfixe '{key_prefix}'.[/red]")
            raise typer.Exit(1)

    _run(_do())


# ── Rapports d'usage ──────────────────────────────────────────────────────────

@app.command("usage-report", rich_help_panel=PANEL_USERS)
def usage_report(
    username: Optional[str] = typer.Option(None, "--user", "-u", help="Filtrer par utilisateur"),
    from_date: Optional[str] = typer.Option(None, "--from", help="Date début (ex: 2025-01-01)"),
    to_date: Optional[str] = typer.Option(None, "--to", help="Date fin (ex: 2025-12-31)"),
    month: Optional[str] = typer.Option(None, "--month", "-m", help="Mois YYYY-MM (ex: 2025-03)"),
    summary: bool = typer.Option(False, "--summary", "-s", help="Vue agrégée par utilisateur"),
):
    """Rapport d'usage (tokens consommés, requêtes, etc.)."""
    async def _do():
        db = await _ensure_db()

        # Convertir --month en --from/--to
        _from = from_date
        _to = to_date
        if month:
            import calendar
            year, mon = int(month.split("-")[0]), int(month.split("-")[1])
            last_day = calendar.monthrange(year, mon)[1]
            _from = f"{year:04d}-{mon:02d}-01"
            _to = f"{year:04d}-{mon:02d}-{last_day:02d}"

        if summary:
            rows = await db.get_usage_summary(from_date=_from, to_date=_to)
            table = Table(title="Résumé d'usage", header_style="bold cyan")
            table.add_column("Utilisateur", min_width=16)
            table.add_column("Requêtes", width=10, justify="right")
            table.add_column("Tokens prompt", width=14, justify="right")
            table.add_column("Tokens réponse", width=15, justify="right")
            table.add_column("Total tokens", width=13, justify="right")
            table.add_column("Durée moy. (ms)", width=16, justify="right")
            table.add_column("Dernière req.", width=14)

            for r in rows:
                avg = f"{r['avg_duration_ms']:.0f}" if r["avg_duration_ms"] else "—"
                table.add_row(
                    r["username"],
                    str(r["request_count"]),
                    f"{r['total_prompt_tokens']:,}",
                    f"{r['total_completion_tokens']:,}",
                    f"{r['total_tokens']:,}",
                    avg,
                    (r["last_request"] or "—")[:16],
                )
            console.print(table)
        else:
            user_id = None
            if username:
                user = await _user_or_exit(db, username)
                user_id = user["id"]

            rows = await db.get_usage_report(
                user_id=user_id,
                from_date=_from,
                to_date=_to,
                limit=500,
            )

            table = Table(title="Journal d'usage", header_style="bold cyan")
            table.add_column("Date", width=18)
            table.add_column("Utilisateur", min_width=14)
            table.add_column("Modèle", min_width=16)
            table.add_column("Prompt", width=8, justify="right")
            table.add_column("Réponse", width=8, justify="right")
            table.add_column("Total", width=8, justify="right")
            table.add_column("ms", width=6, justify="right")
            table.add_column("HTTP", width=4, justify="right")

            for r in rows:
                table.add_row(
                    r["timestamp"][:16],
                    r["username"],
                    r["model"],
                    str(r["prompt_tokens"]),
                    str(r["completion_tokens"]),
                    str(r["total_tokens"]),
                    str(r["duration_ms"] or "—"),
                    str(r["status_code"] or "—"),
                )
            console.print(table)
            console.print(f"  {len(rows)} entrée(s)")

    _run(_do())


# ── Rétention / purge ─────────────────────────────────────────────────────────

@app.command("purge-usage", rich_help_panel=PANEL_USERS)
def purge_usage(
    older_than_days: int = typer.Option(
        ..., "--older-than-days", help="Supprime les entrées usage_log plus anciennes que N jours"
    ),
):
    """
    Purge le journal d'usage ancien puis VACUUM (hors ligne).

    Purge de rétention MANUELLE. À exécuter hors ligne : VACUUM verrouille la base.
    """
    if older_than_days < 0:
        console.print("[red]--older-than-days doit être >= 0.[/red]")
        raise typer.Exit(1)

    async def _do():
        db = await _ensure_db()
        deleted = await db.purge_usage_older_than(older_than_days)
        console.print(
            f"[green]Purge terminée :[/green] {deleted} entrée(s) usage_log "
            f"supprimée(s) (> {older_than_days} jours)."
        )

    _run(_do())


# ── Service ───────────────────────────────────────────────────────────────────

def _service_action(action: Callable[[], None], done: str) -> None:
    """Pilote le service puis attend /health : « démarré » doit vouloir dire « répond »."""
    _install_context()
    try:
        action()
    except ops.OpsError as exc:
        _fail(str(exc), code=1)
    url = ops.gateway_url()
    console.print(f"Attente de {url}/health…", highlight=False)
    if not ops.wait_healthy():
        _fail(f"la gateway ne répond pas sur {url}/health. Journal : evaruntime logs -n 100", code=1)
    console.print(f"[green]Gateway {done}[/green] — {url}", highlight=False)


@app.command("start", rich_help_panel=PANEL_SERVICE)
def start():
    """Démarre la gateway et attend qu'elle réponde."""
    _service_action(ops.service_start, "démarrée")


@app.command("stop", rich_help_panel=PANEL_SERVICE)
def stop():
    """Arrête la gateway (les modèles chargés sont déchargés)."""
    _install_context()
    console.print(f"[dim]{ops.STOP_NOTICE}[/dim]")
    try:
        ops.service_stop()
    except ops.OpsError as exc:
        _fail(str(exc), code=1)
    console.print("[yellow]Gateway arrêtée.[/yellow]")


@app.command("restart", rich_help_panel=PANEL_SERVICE)
def restart():
    """Redémarre la gateway et attend qu'elle réponde."""
    console.print(f"[dim]{ops.STOP_NOTICE}[/dim]")
    _service_action(ops.service_restart, "redémarrée")


def _describe_health(probe: tuple[int, dict] | None) -> str:
    if probe is None:
        return "[red]injoignable[/red]"
    return "[green]OK[/green]" if probe[0] == 200 else f"[red]HTTP {probe[0]}[/red]"


def _describe_ready(probe: tuple[int, dict] | None) -> str:
    if probe is None:
        return "[dim]non interrogée[/dim]"
    code, body = probe
    if code == 200:
        return "[green]prête[/green]"
    # `reason` est un code de contrôle stable du corps public : ni chemin ni secret.
    reason = body.get("reason") or f"HTTP {code}"
    return f"[yellow]pas prête[/yellow] ({escape(str(reason))})"


def _print_service_overview(cfg) -> None:
    """Service, sondes /health et /ready, runtime en service — en quelques secondes au pire."""
    console.print()
    console.print("[bold cyan]Service[/bold cyan]")
    try:
        ops.install_context()
        state = ops.service_state()
        colour = "green" if state in ops.ACTIVE_STATES else "red"
        console.print(f"  État            : [{colour}]{escape(state)}[/{colour}]")
    except ops.OpsError:
        console.print("  État            : [dim]non piloté (hors du lanceur evaruntime)[/dim]")
    url = ops.gateway_url()
    health = ops.http_get("/health")
    console.print(f"  URL             : {url}", highlight=False)
    console.print(f"  /health         : {_describe_health(health)}")
    # Inutile d'attendre /ready si /health n'a pas répondu.
    console.print(f"  /ready          : {_describe_ready(ops.http_get('/ready') if health else None)}")
    console.print(
        f"  Runtime         : {escape(ops.runtime_in_use(cfg.llama_server_bin))}",
        highlight=False, soft_wrap=True,
    )


@app.command("status", rich_help_panel=PANEL_SERVICE)
def status():
    """État du service, /health, /ready, runtime, configuration VRAM et modèles."""
    cfg = _load_runtime_config()
    _print_service_overview(cfg)
    registry_cls = _get_model_registry()
    try:
        registry = registry_cls(
            config_path=cfg.models_config_path,
            allowed_model_dirs=cfg.allowed_model_dirs if cfg.allowed_model_dirs else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Erreur registre :[/red] {exc}")
        raise typer.Exit(1)

    budget = cfg.effective_vram_budget_gb()
    console.print()
    console.print("[bold cyan]Configuration VRAM[/bold cyan]")
    console.print(f"  Total GPU       : {cfg.total_vram_gb:.1f} GB")
    console.print(f"  Overhead        : {cfg.vram_overhead_gb:.1f} GB")
    console.print(f"  Marge sécurité  : {cfg.vram_safety_margin * 100:.0f}%")
    console.print(f"  Budget net      : [bold green]{budget:.1f} GB[/bold green]")
    console.print(f"  Max modèles     : {cfg.max_loaded_models}")
    console.print(f"  Pool de ports   : {cfg.base_llama_port}–{cfg.base_llama_port + cfg.max_loaded_models - 1}")
    console.print(f"  Idle timeout    : {cfg.idle_timeout_seconds}s")
    console.print()

    models = registry.list_all()
    table = Table(title="Registre des modèles", header_style="bold cyan")
    table.add_column("ID", min_width=20)
    table.add_column("VRAM", width=8, justify="right")
    table.add_column("Activé", width=8)
    table.add_column("Capacités", min_width=24)
    table.add_column("Chemin", min_width=30)

    for m in models:
        enabled = "[green]oui[/green]" if m.enabled else "[red]non[/red]"
        caps = ", ".join(m.capabilities)
        table.add_row(m.id, f"{m.vram_gb:.1f} GB", enabled, caps, str(m.path))

    console.print(table)
    console.print()
    console.print("[dim]Note : L'état live (READY/LOADING) n'est visible que via GET /admin/status[/dim]")
    console.print()


@app.command("logs", rich_help_panel=PANEL_SERVICE)
def logs(
    follow: bool = typer.Option(False, "--follow", "-f", help="Suivre le journal en continu"),
    lines: int = typer.Option(100, "--lines", "-n", min=1, help="Nombre de lignes affichées"),
):
    """Journal de la gateway (journald, ou fichiers déclarés par le plist launchd)."""
    context = _install_context()
    _delegate(lambda: ops.logs_argv(context, follow=follow, lines=lines))


# ── Maintenance : scripts délégués et versions ────────────────────────────────
# Arguments transmis tels quels, `--help` compris : c'est l'aide du script qui
# s'affiche, la seule qui décrive ses options.
_PASSTHROUGH = {"allow_extra_args": True, "ignore_unknown_options": True}


@app.command(
    "update", rich_help_panel=PANEL_MAINTENANCE,
    context_settings=_PASSTHROUGH, add_help_option=False,
)
def update(ctx: typer.Context):
    """Met à jour depuis le checkout git (update.sh ; options : evaruntime update --help)."""
    context = _install_context()
    _delegate(lambda: ops.update_argv(context, ctx.args))


@app.command(
    "uninstall", rich_help_panel=PANEL_MAINTENANCE,
    context_settings=_PASSTHROUGH, add_help_option=False,
)
def uninstall(ctx: typer.Context):
    """Désinstalle EVARuntime (uninstall.sh ; options : evaruntime uninstall --help)."""
    context = _install_context()
    # Depuis /, pas depuis l'installation que le script va supprimer.
    _delegate(lambda: ops.uninstall_argv(context, ctx.args), cwd=Path("/"))


@app.command(
    "smoke", rich_help_panel=PANEL_MAINTENANCE,
    context_settings=_PASSTHROUGH, add_help_option=False,
)
def smoke(ctx: typer.Context):
    """Recette premier token de bout en bout (smoke_test.sh ; options : evaruntime smoke --help)."""
    context = _install_context()
    _delegate(lambda: ops.smoke_argv(context, ctx.args))


@app.command("version", rich_help_panel=PANEL_MAINTENANCE)
def version():
    """Versions de la gateway, du checkout et de llama-server."""
    try:
        context = ops.install_context()
    except ops.OpsError:
        context = None
    # Hors lanceur : le dépôt qui contient ce fichier (checkout de développement).
    src = context.src if context is not None and context.src is not None else Path(__file__).resolve().parent
    binary = _resolve_llama_server_bin()
    console.print(f"EVARuntime      : {VERSION}", highlight=False)
    commit = ops.checkout_commit(src) or "inconnu"
    # soft_wrap : un chemin coupé au milieu ne se copie plus.
    console.print(f"Checkout        : {escape(str(src))} @ {commit}", highlight=False, soft_wrap=True)
    console.print(f"llama-server    : {escape(ops.llama_server_version(binary))}", highlight=False, soft_wrap=True)
    console.print(f"Runtime         : {escape(ops.runtime_in_use(binary))}", highlight=False, soft_wrap=True)
    declared = declared_env_file()
    if declared is not None and not os.access(declared, os.R_OK):
        console.print(
            "[dim]Configuration illisible sans root : chemins par défaut "
            "(sudo evaruntime version pour ceux du service).[/dim]"
        )


# ── Diagnostic préflight (AUT-012) ────────────────────────────────────────────

@app.command("doctor", rich_help_panel=PANEL_MAINTENANCE)
def doctor(
    json_output: bool = typer.Option(
        False, "--json", help="Rapport JSON (schéma stable) au lieu du texte"
    ),
    env_file: Optional[str] = typer.Option(
        None, "--env-file",
        help="EnvironmentFile à valider (défaut : EnvironmentFile= de l'unité systemd, sinon $EVARUNTIME_ENV_FILE, sinon /etc/llm-gateway/env)",
    ),
    nginx_conf: Optional[str] = typer.Option(
        None, "--nginx-conf",
        help="Configuration nginx à contrôler (défaut : /etc/nginx/sites-available/llm-gateway)",
    ),
    systemd_unit: Optional[str] = typer.Option(
        None, "--systemd-unit",
        help="Unité systemd à contrôler (défaut : /etc/systemd/system/llm-gateway.service)",
    ),
    verify_hashes: bool = typer.Option(
        False, "--verify-hashes",
        help="Vérifie les empreintes SHA-256 des GGUF — COÛTEUX (lecture intégrale, plusieurs centaines de Go)",
    ),
    strict: bool = typer.Option(
        False, "--strict", help="Traite les avertissements comme des échecs bloquants"
    ),
):
    """
    Diagnostic préflight de l'hôte et de la configuration (aucun service requis).

    Exit codes : 0 conforme, 1 échec bloquant, 3 avertissements seulement,
    4 erreur interne de doctor (2 est réservé aux erreurs d'usage de la CLI).
    Aucun secret n'apparaît dans le rapport. Détails : docs/admin.md.
    Sur une installation macOS, délègue à deploy-macos/doctor-macos.sh.
    """
    if os.environ.get("EVARUNTIME_PLATFORM", "").strip() == ops.PLATFORM_MACOS:
        if json_output or env_file or nginx_conf or systemd_unit or verify_hashes or strict:
            _fail(
                "sur macOS, doctor délègue à doctor-macos.sh, qui produit une sortie texte "
                "uniquement et n'accepte aucune option (--json, --strict, --env-file, etc.)."
            )
        context = _install_context()
        _delegate(lambda: ops.doctor_macos_argv(context))

    doctor_module = _import_doctor()

    try:
        options = doctor_module.DoctorOptions(
            env_file=Path(env_file) if env_file else None,
            nginx_conf=Path(nginx_conf) if nginx_conf else None,
            systemd_unit=Path(systemd_unit) if systemd_unit else None,
            verify_hashes=verify_hashes,
        )
        report = _run(doctor_module.run_doctor(options))
    except Exception as exc:
        console.print(f"[red]doctor a échoué :[/red] {type(exc).__name__}: {exc}")
        raise typer.Exit(doctor_module.EXIT_ERROR)

    if json_output:
        # Écriture brute : le rendu rich reformaterait le document JSON.
        sys.stdout.write(doctor_module.render_json(report, strict=strict) + "\n")
    else:
        console.print(
            doctor_module.render_human(report, strict=strict),
            markup=False,
            highlight=False,
            soft_wrap=True,
        )

    raise typer.Exit(report.exit_code(strict=strict))


# ── Commandes d'installation (setup, models, runtime) ────────────────────────
# Elles s'enregistrent ici, sur `app`, avec les panneaux PANEL_INSTALL et
# PANEL_MODELS ; `_PanelOrderedGroup` les place en tête de l'aide quel que soit
# l'ordre d'enregistrement.
import quickstart_cli  # noqa: E402 — après la définition de `app`, par construction

quickstart_cli.register(app)


def main() -> None:
    app(prog_name="evaruntime")


if __name__ == "__main__":
    main()
