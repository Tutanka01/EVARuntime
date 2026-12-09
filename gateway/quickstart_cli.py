"""
`evaruntime setup`, `evaruntime runtime …`, `evaruntime models …`.

Couche terminal de `bootstrap.quickstart` : questions, lignes d'étape ✓/✗,
résumé final. Toute la logique (sélection, vérification, publication, API
d'administration) vit dans `bootstrap.quickstart` et s'y teste sans terminal.

`register(app)` est appelé par `cli.py` ; ce module n'importe pas `cli` (pas
d'import circulaire) et n'importe `ops` qu'à l'usage.

Règles d'interaction
--------------------
- toutes les questions sont posées AVANT les longues étapes : l'opérateur peut
  partir pendant le téléchargement ;
- sans terminal (stdin non interactif), rien n'est demandé : `--yes` choisit le
  modèle recommandé et n'accepte que les licences permissives ; sinon, code 2 ;
- la clé API brute est écrite UNE fois, sur le terminal seulement (jamais dans
  un journal ni dans une sortie redirigée vers un fichier).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, NoReturn, Optional, TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from bootstrap import catalog as catalog_mod
from bootstrap import quickstart as qs
from bootstrap import runtime_pins

# Mêmes libellés que les panneaux de `cli.py`.
PANEL_INSTALL = "Installation"
PANEL_MODELS = "Modèles"

console = Console(highlight=False)
err_console = Console(stderr=True, highlight=False)

runtime_app = typer.Typer(
    help=f"Runtime llama.cpp épinglé ({runtime_pins.RELEASE_TAG}) : binaire officiel vérifié, ou compilation locale.",
    no_args_is_help=True,
)
models_app = typer.Typer(
    help="Catalogue de modèles approuvés : lister, télécharger, prouver, activer.",
    no_args_is_help=True,
)

T = TypeVar("T")


def _ops():
    import ops
    return ops


def _fail(message: str, code: int = 2) -> NoReturn:
    err_console.print(f"[red]Erreur :[/red] {escape(message)}", soft_wrap=True)
    raise typer.Exit(code)


def _interactive() -> bool:
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


# ── Contexte ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Env:
    settings: Any
    layout: qs.Layout
    allow_no_gpu: bool


def _load_env() -> _Env:
    """Installation (lanceur), configuration EXACTE du service, refus du mode cluster."""
    ops = _ops()
    try:
        context = ops.install_context()
    except ops.OpsError as exc:
        _fail(str(exc))
    import doctor

    env_file = Path(context.env_file)
    try:
        settings = doctor.load_settings_from_env_file(env_file)
    except Exception as exc:  # noqa: BLE001 — une ValidationError peut citer un secret
        _fail(
            f"configuration invalide dans {env_file} ({type(exc).__name__}) — "
            "« evaruntime doctor » en donne le détail"
        )
    if settings.cluster_mode == "cluster":
        _fail(
            "CLUSTER_MODE=cluster : setup, runtime et models opèrent une gateway locale. "
            "En cluster, runtime et modèles vivent sur les nœuds (node_agent)."
        )
    layout = qs.layout_for(context, settings.allowed_model_dirs)
    waiver = doctor.gpu_waiver_declared(doctor.parse_env_file(env_file))
    return _Env(settings=settings, layout=layout, allow_no_gpu=waiver)


def _gateway_host(env: _Env) -> str:
    """Adresse loopback déduite de la configuration du service (`0.0.0.0`/`::` → `127.0.0.1`)."""
    raw = str(getattr(env.settings, "gateway_host", "") or "").strip()
    if not raw or raw in ("0.0.0.0", "::", "*"):
        return "127.0.0.1"
    return raw


def _gateway_port(env: _Env) -> int:
    return int(getattr(env.settings, "gateway_port", 8000))


def _gateway_url(env: _Env) -> str:
    host = _gateway_host(env)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{_gateway_port(env)}"


def _admin_secret(env: _Env) -> str:
    """Même règle que la gateway, qui ferme /admin/* à un secret faible."""
    from config import SECRET_MIN_LENGTH, secret_is_weak

    secret = str(env.settings.admin_secret or "")
    if secret_is_weak(secret):
        raise qs.QuickstartError(
            f"ADMIN_SECRET absent, laissé à sa valeur d'exemple ou de moins de {SECRET_MIN_LENGTH} "
            f"caractères dans {env.layout.env_file} : la gateway refuserait l'API d'administration"
        )
    return secret


def _require_admin_secret(env: _Env) -> str:
    """Refuse dès le départ (code 2) les commandes qui exigent l'API d'administration."""
    try:
        return _admin_secret(env)
    except qs.QuickstartError as exc:
        _fail(str(exc))


def _load_catalog() -> catalog_mod.Catalog:
    try:
        return catalog_mod.load_catalog()
    except catalog_mod.CatalogError as exc:
        _fail(f"catalogue de modèles illisible : {exc}", 1)


def _catalog_entry(catalog: catalog_mod.Catalog, model_id: str) -> catalog_mod.CatalogEntry:
    entry = catalog.get(model_id)
    if entry is None:
        known = ", ".join(e.id for e in catalog.plannable_entries())
        _fail(f"« {model_id} » n'est pas dans le catalogue. Disponibles : {known}")
    if not entry.plannable:
        _fail(" ; ".join(f.message for f in entry.blocking_findings), 1)
    return entry


def _validate_backend(backend: str) -> str:
    if backend not in runtime_pins.BACKEND_CHOICES:
        _fail(f"--backend {backend} inconnu (attendu : {'|'.join(runtime_pins.BACKEND_CHOICES)})")
    return backend


# ── Étapes ────────────────────────────────────────────────────────────────────

def _notice(message: str) -> None:
    console.print(f"[yellow]{escape(message)}[/yellow]", soft_wrap=True)


def _report(ok: bool, label: str, detail: str, started: float) -> None:
    mark = "[green]✓[/green]" if ok else "[red]✗[/red]"
    elapsed = time.monotonic() - started
    console.print(f"{mark} {escape(label)} — {escape(detail)} [dim]({elapsed:.1f} s)[/dim]", soft_wrap=True)


def _step(label: str, action: Callable[[], tuple[str, T]]) -> T:
    """Une ligne par étape : ✓/✗, ce qui s'est passé, la durée. Un échec arrête la commande (code 1)."""
    started = time.monotonic()
    try:
        detail, value = action()
    except (qs.QuickstartError, _ops().OpsError, OSError) as exc:
        # OSError : droits ou disque (« sudo » oublié, volume plein) — un ✗ lisible, pas une trace.
        _report(False, label, str(exc), started)
        if isinstance(exc, qs.SmokeFailed):
            tail = "\n".join(exc.result.output.strip().splitlines()[-25:])
            if tail:
                console.print(escape(tail), style="dim", soft_wrap=True)
            console.print("  Diagnostic : evaruntime logs -n 200 · evaruntime doctor", soft_wrap=True)
        raise typer.Exit(1)
    _report(True, label, detail, started)
    return value


def _detect_host(env: _Env) -> qs.HostFacts:
    cuda = str(getattr(env.settings, "cuda_visible_devices", "") or "").strip() or None
    return qs.detect_host(env.layout.models_dir, cuda_visible_devices=cuda)


def _host_step(env: _Env) -> qs.HostFacts:
    def action() -> tuple[str, qs.HostFacts]:
        host = _detect_host(env)
        return host.summary(), host
    return _step("Matériel détecté", action)


def _runtime_step(env: _Env, host: qs.HostFacts, backend: str, *, keep_current: bool = False) -> bool:
    """
    Installe le binaire épinglé ; True si le service doit redémarrer.

    `keep_current` (setup en `--backend auto`) : un `current` du tag épinglé qui
    passe encore la vérification — une compilation locale par exemple — est gardé
    au lieu de resélectionner le binaire officiel (COR-034).
    """
    def action() -> tuple[str, bool]:
        qs.check_floor(int(env.settings.llama_server_min_build))
        probe = partial(qs.run_probe, user=env.layout.service_user)
        if keep_current and backend == runtime_pins.BACKEND_AUTO:
            kept = qs.current_release(env.layout.runtime_root, probe)
            if kept is not None:
                env_changed = qs.publish_runtime_env(env.layout.env_file, env.layout.binary)
                return f"{kept.release.name} déjà en place (current conservé) · {kept.version}", env_changed
        selection = qs.select_for_host(host, backend, allow_no_gpu=env.allow_no_gpu)
        if selection.pin is None:
            raise qs.QuickstartError(selection.reason)
        pin = selection.pin
        with console.status(f"{pin.release_name} : archives vérifiées ({pin.download_bytes / 1e6:.0f} Mo)…"):
            outcome = qs.install_prebuilt(pin, env.layout.runtime_root, probe=probe)
        env_changed = qs.publish_runtime_env(env.layout.env_file, env.layout.binary)
        state = "installé" if outcome.installed else "déjà en place"
        return f"{pin.release_name} {state} ({selection.reason}) · {outcome.version}", outcome.switched or env_changed
    return _step(f"Runtime llama.cpp {runtime_pins.RELEASE_TAG}", action)


def _service_step(env: _Env, restart: bool) -> None:
    ops = _ops()

    def action() -> tuple[str, None]:
        if restart:
            ops.service_restart()
            what = "redémarré"
        elif not ops.service_is_active():
            ops.service_start()
            what = "démarré"
        else:
            what = "actif"
        if not ops.wait_healthy(port=_gateway_port(env), host=_gateway_host(env)):
            raise qs.QuickstartError(
                "la gateway ne répond pas sur /health — consultez « evaruntime logs -n 100 »"
            )
        return f"{what}, /health OK", None
    _step("Service", action)


def _budget(env: _Env, host: qs.HostFacts) -> float:
    return qs.vram_budget_gb(
        host,
        service_budget_gb=float(env.settings.effective_vram_budget_gb()),
        overhead_gb=float(env.settings.vram_overhead_gb),
    )


def _cpu_backend(env: _Env, host: qs.HostFacts, backend: str) -> bool:
    """Le runtime retenu pour cet hôte sera-t-il le backend CPU ?"""
    selection = qs.select_for_host(host, backend, allow_no_gpu=env.allow_no_gpu)
    return selection.pin is not None and selection.pin.backend == runtime_pins.BACKEND_CPU


def _recommend(env: _Env, host: qs.HostFacts, catalog: catalog_mod.Catalog, backend: str) -> tuple[
    catalog_mod.CatalogEntry | None, str,
]:
    if _cpu_backend(env, host, backend):
        return (
            qs.recommend_model(catalog, _budget(env, host), smallest=True),
            "backend CPU : le plus petit (les autres : evaruntime models list)",
        )
    return qs.recommend_model(catalog, _budget(env, host)), "le plus gros qui tient dans le budget"


# ── Licence, téléchargement, activation ───────────────────────────────────────

def _show_license(entry: catalog_mod.CatalogEntry) -> None:
    lic = entry.license
    console.print(f"\nLicence de [bold]{escape(entry.id)}[/bold] :", soft_wrap=True)
    for label, ref in (("modèle de base", lic.base_model), ("quantisation", lic.fine_tune)):
        url = f" — {ref.url}" if ref.url else ""
        console.print(f"  {label} : {escape(ref.id)}{escape(url)}", soft_wrap=True)
    if lic.usage_terms:
        console.print(f"  conditions : {escape(lic.usage_terms)}", soft_wrap=True)
    if lic.notes:
        console.print(f"  [dim]{escape(lic.notes)}[/dim]", soft_wrap=True)
    console.print(
        "  permissive : oui" if lic.permissive
        else "  [yellow]permissive : NON — usage et redistribution à valider par votre organisation[/yellow]"
    )


def _license_preflight(
    env: _Env, catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry, *, assume_yes: bool, interactive: bool,
) -> bool:
    """True si une acceptation reste à obtenir. Refuse (code 2) ce qu'aucune question ne pourra trancher."""
    if qs.license_recorded(catalog, entry, env.layout.models_dir):
        return False
    if assume_yes and not entry.license.permissive:
        _fail(
            f"« {entry.id} » est sous licence non permissive ({entry.license.base_model.id}) : "
            "--yes n'accepte que les licences permissives. Relancez sans --yes, dans un terminal, "
            "pour la lire et l'accepter."
        )
    if not assume_yes and not interactive:
        _fail(
            f"l'acceptation de la licence de « {entry.id} » est requise et aucun terminal n'est "
            "disponible : relancez avec --yes (licences permissives seulement) ou dans un terminal."
        )
    return True


def _license_step(
    env: _Env, catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry, *, assume_yes: bool,
) -> None:
    def action() -> tuple[str, None]:
        if qs.license_recorded(catalog, entry, env.layout.models_dir):
            return "déjà acceptée", None
        _show_license(entry)
        if assume_yes:
            reference = "evaruntime --yes (licence permissive)"
        elif typer.confirm("Acceptez-vous cette licence ?", default=False):
            reference = "evaruntime : acceptation interactive"
        else:
            raise qs.QuickstartError("licence refusée : rien n'a été téléchargé")
        qs.record_license(catalog, entry, env.layout.models_dir, reference=reference)
        return f"acceptée ({entry.license.base_model.id})", None
    _step(f"Licence {entry.id}", action)


def _download_step(env: _Env, catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry) -> None:
    def action() -> tuple[str, None]:
        size = (entry.files.total_bytes or 0) / 1e9
        with console.status(f"Téléchargement de {entry.id} ({size:.2f} Go, SHA-256 vérifié)…"):
            wrote = qs.download_model(catalog, entry, env.layout.models_dir)
        qs.chown_model_files(entry, env.layout.models_dir, env.layout.service_user)
        detail = "téléchargé et vérifié" if wrote else "déjà présent et vérifié"
        return f"{detail} dans {env.layout.models_dir}", None
    _step(f"Téléchargement {entry.id}", action)


def _activation_step(env: _Env, entry: catalog_mod.CatalogEntry, *, skip_smoke: bool) -> qs.Activation:
    secret = _require_admin_secret(env)
    layout = env.layout
    load_timeout = int(env.settings.model_load_timeout_seconds)
    lease = qs.lease_seconds_for(load_timeout)
    smoke = None if skip_smoke else partial(
        qs.run_smoke_test,
        layout.smoke_script,
        layout.env_file,
        timeout=float(lease - 60),
        load_timeout=load_timeout,
        no_unload=True,
        notify=_notice,
    )

    def action() -> tuple[str, qs.Activation]:
        body = qs.registry_entry_for(entry, layout.models_dir, env.settings.allowed_model_dirs)
        with qs.AdminClient(_gateway_url(env), secret) as client:
            with console.status(f"{entry.id} : enregistrement et recette du premier token…"):
                activation = qs.activate_model(
                    client, body,
                    registry_path=Path(env.settings.models_config_path),
                    smoke=smoke, lease_seconds=lease,
                )
        return activation.detail, activation
    return _step(f"Activation {entry.id}", action)


# ── setup ─────────────────────────────────────────────────────────────────────

def _choose_model(
    env: _Env, host: qs.HostFacts, catalog: catalog_mod.Catalog,
    requested: Optional[str], *, backend: str, assume_yes: bool, interactive: bool,
) -> catalog_mod.CatalogEntry:
    budget = _budget(env, host)
    if requested:
        entry = _catalog_entry(catalog, requested)
        why = "choisi par --model"
    else:
        recommended, why = _recommend(env, host, catalog, backend)
        if recommended is None:
            _fail(
                f"aucun modèle épinglé et permissif du catalogue ne tient dans {budget:.1f} Go : "
                "choisissez-en un avec --model (evaruntime models list).", 1,
            )
        entry = recommended
        if interactive and not assume_yes:
            answer = typer.prompt("Modèle à installer", default=recommended.id).strip()
            if answer != recommended.id:
                entry, why = _catalog_entry(catalog, answer), "choisi"
    if not qs.fits(entry, budget):
        console.print(
            f"[yellow]⚠ {escape(entry.id)} : ~{entry.resources.initial_vram_gb:g} Go estimés pour "
            f"un budget de {budget:.1f} Go — le chargement peut échouer.[/yellow]", soft_wrap=True,
        )
    console.print(
        f"→ Modèle : {escape(entry.id)} — ~{entry.resources.initial_vram_gb:g} Go estimés, "
        f"budget {budget:.1f} Go ({why})", soft_wrap=True,
    )
    return entry


def _terminal_writer() -> Callable[[str], None] | None:
    """Où écrire un secret : le terminal seulement. None si aucun n'est joignable."""
    try:
        if sys.stdout.isatty():
            def write_stdout(line: str) -> None:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            return write_stdout
    except (AttributeError, ValueError):
        pass
    try:
        with open("/dev/tty", "w", encoding="utf-8"):
            pass
    except OSError:
        return None

    def write_tty(line: str) -> None:
        with open("/dev/tty", "w", encoding="utf-8") as tty:
            tty.write(line + "\n")
    return write_tty


def _user_step(env: _Env, username: str, writer: Callable[[str], None] | None) -> qs.FirstUser:
    secret = _require_admin_secret(env)

    def action() -> tuple[str, qs.FirstUser]:
        with qs.AdminClient(_gateway_url(env), secret) as client:
            result = qs.ensure_first_user(client, username, issue_key=writer is not None)
        if not result.created:
            return f"{username} existe déjà — aucune nouvelle clé (evaruntime create-key {username})", result
        if result.api_key is None:
            return f"{username} créé ; pas de terminal pour afficher une clé : evaruntime create-key {username}", result
        return f"{username} créé, une clé API émise", result
    return _step("Premier utilisateur", action)


def _summary(
    env: _Env, model_id: str, activation: qs.Activation, username: str, first_user: qs.FirstUser,
    writer: Callable[[str], None] | None,
) -> None:
    base = f"{_gateway_url(env)}/v1"
    ready = activation.state != "registered_disabled"
    console.print()
    if ready:
        console.print("[bold green]EVARuntime est prêt.[/bold green]")
    else:
        console.print(f"[bold yellow]Installé, mais {escape(model_id)} reste désactivé (recette sautée).[/bold yellow]")
    console.print(f"  Modèle      : {escape(model_id)}", soft_wrap=True)
    console.print(f"  URL de base : {base}", soft_wrap=True)
    console.print(f"  Utilisateur : {escape(username)}", soft_wrap=True)
    console.print("\nDans votre shell :")
    console.print(f"  export OPENAI_BASE_URL={base}", markup=False)
    if first_user.api_key and writer is not None:
        console.print("  # clé API affichée UNE SEULE FOIS — copiez-la maintenant", markup=False)
        sys.stdout.flush()
        writer(f"  export OPENAI_API_KEY={first_user.api_key}")
    else:
        console.print(f"  export OPENAI_API_KEY=<votre clé>   # evaruntime create-key {username}", markup=False)
    console.print("\nPremier token en streaming :")
    console.print(
        f'  curl -N "$OPENAI_BASE_URL/chat/completions" \\\n'
        f'    -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \\\n'
        f"    -d '{{\"model\": \"{model_id}\", \"stream\": true, "
        f"\"messages\": [{{\"role\": \"user\", \"content\": \"Bonjour !\"}}]}}'",
        markup=False, soft_wrap=True,
    )
    console.print("\nEnsuite :")
    if ready:
        console.print("  evaruntime status                  # état du service et des modèles", markup=False)
    else:
        console.print(f"  evaruntime models pull {model_id}  # prouver puis activer", markup=False)
    console.print("  evaruntime models list             # catalogue et modèles installés", markup=False)
    console.print("  evaruntime add-user NOM            # puis evaruntime create-key NOM", markup=False)


def setup(
    yes: bool = typer.Option(
        False, "--yes", "-y",
        help="Sans question : modèle recommandé, licences permissives acceptées.",
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Modèle du catalogue à installer (défaut : le plus gros qui tient)."
    ),
    backend: str = typer.Option(
        runtime_pins.BACKEND_AUTO, "--backend", help="|".join(runtime_pins.BACKEND_CHOICES),
    ),
    user: Optional[str] = typer.Option(
        None, "--user", help="Premier utilisateur à créer (défaut : votre login)."
    ),
    skip_smoke: bool = typer.Option(
        False, "--skip-smoke",
        help="Ne pas prouver le premier token : le modèle est enregistré mais reste désactivé.",
    ),
) -> None:
    """Du runtime au premier token : runtime épinglé, modèle vérifié, premier utilisateur et sa clé."""
    interactive = _interactive()
    _validate_backend(backend)
    if not interactive and not yes and not model:
        _fail(
            "aucun terminal pour choisir le modèle : relancez avec --yes (modèle recommandé, "
            "licences permissives) ou --model ID (voir evaruntime models list)."
        )
    if user is not None:
        try:
            qs.validate_username(user)
        except qs.QuickstartError as exc:
            _fail(str(exc))
    env = _load_env()
    _require_admin_secret(env)
    catalog = _load_catalog()
    if model:
        _catalog_entry(catalog, model)

    # 1. Questions d'abord, pour que l'opérateur puisse s'absenter ensuite.
    host = _host_step(env)
    entry = _choose_model(env, host, catalog, model, backend=backend, assume_yes=yes, interactive=interactive)
    if _license_preflight(env, catalog, entry, assume_yes=yes, interactive=interactive):
        _license_step(env, catalog, entry, assume_yes=yes)
    username = user or qs.default_login()
    if user is None and interactive and not yes:
        username = typer.prompt("Premier utilisateur", default=username or None).strip()
    if not username:
        _fail("aucun nom d'utilisateur par défaut : précisez --user NOM")
    try:
        qs.validate_username(username)
    except qs.QuickstartError as exc:
        _fail(str(exc))

    # 2. Le long cours.
    restart = _runtime_step(env, host, backend, keep_current=True)
    _service_step(env, restart)
    _download_step(env, catalog, entry)
    activation = _activation_step(env, entry, skip_smoke=skip_smoke)
    writer = _terminal_writer()
    first_user = _user_step(env, username, writer)
    _summary(env, entry.id, activation, username, first_user, writer)


# ── runtime ───────────────────────────────────────────────────────────────────

@runtime_app.command("install")
def runtime_install(
    backend: str = typer.Option(
        runtime_pins.BACKEND_AUTO, "--backend", help="|".join(runtime_pins.BACKEND_CHOICES),
    ),
) -> None:
    """Installe le llama-server officiel épinglé (taille et SHA-256 vérifiés), bascule `current`."""
    _validate_backend(backend)
    env = _load_env()
    host = _host_step(env)
    _service_step(env, _runtime_step(env, host, backend))


@runtime_app.command("build")
def runtime_build() -> None:
    """Compile llama-server au tag épinglé (CUDA, Metal ou CPU) quand le binaire officiel ne tourne pas."""
    env = _load_env()
    host = _host_step(env)
    backend = qs.build_backend_for(host)
    prerequisites = qs.build_prerequisites(backend, system=host.system)
    if prerequisites.missing:
        console.print(f"Prérequis manquants pour une compilation {backend} :")
        for line in prerequisites.missing:
            console.print(f"  • {escape(line)}", soft_wrap=True)
        _fail("installez-les, puis relancez « evaruntime runtime build »", 1)

    def action() -> tuple[str, bool]:
        qs.check_floor(int(env.settings.llama_server_min_build))
        console.print(
            f"Compilation de llama-server {runtime_pins.RELEASE_TAG} ({backend}) dans "
            f"{env.layout.runtime_root} — quelques minutes, davantage avec CUDA.", soft_wrap=True,
        )
        outcome = qs.build_from_source(
            env.layout.runtime_root, backend,
            probe=partial(qs.run_probe, user=env.layout.service_user),
            extra_cmake_args=prerequisites.cmake_args,
        )
        env_changed = qs.publish_runtime_env(env.layout.env_file, env.layout.binary)
        state = "compilé" if outcome.installed else "déjà en place"
        return f"{outcome.release.name} {state} · {outcome.version}", outcome.switched or env_changed
    _service_step(env, _step(f"Compilation llama.cpp {runtime_pins.RELEASE_TAG}", action))


# ── models ────────────────────────────────────────────────────────────────────

@models_app.command("list")
def models_list() -> None:
    """Catalogue : taille, VRAM estimée, licence, adéquation à cet hôte, état installé/activé."""
    env = _load_env()
    catalog = _load_catalog()
    host = _detect_host(env)
    budget = _budget(env, host)
    recommended, _why = _recommend(env, host, catalog, runtime_pins.BACKEND_AUTO)

    registered: dict[str, dict] = {}
    unknown_state = False
    try:
        with qs.AdminClient(_gateway_url(env), _admin_secret(env), timeout=5.0) as client:
            registered = {str(m.get("id")): m for m in client.models()}
    except qs.QuickstartError:
        unknown_state = True

    table = Table(title=f"Catalogue EVARuntime — budget {budget:.1f} Go ({host.summary()})")
    for column in ("ID", "Taille", "VRAM est.", "Licence", "Adapté", "État"):
        table.add_column(column)
    for entry in catalog.entries:
        lic = entry.license
        licence = lic.base_model.id
        if lic.fine_tune.id != lic.base_model.id:
            licence += f"/{lic.fine_tune.id}"
        if not lic.permissive:
            licence += " ⚠"
        if not entry.plannable:
            state = "non épinglé"
        elif entry.id in registered:
            state = "activé" if registered[entry.id].get("enabled") else "désactivé"
        elif qs.weights_present(entry, env.layout.models_dir):
            state = "téléchargé"
        else:
            state = "?" if unknown_state else "—"
        size = entry.files.total_bytes
        table.add_row(
            entry.id + (" ★" if recommended is not None and entry.id == recommended.id else ""),
            f"{size / 1e9:.2f} Go" if size else "?",
            f"{entry.resources.initial_vram_gb:g} Go",
            licence,
            "oui" if qs.fits(entry, budget) else "non",
            state,
        )
    console.print(table)
    if recommended is not None:
        console.print(f"★ recommandé : evaruntime models pull {recommended.id}", markup=False)
    if unknown_state:
        console.print(
            "[dim]Gateway injoignable ou ADMIN_SECRET non configuré : "
            "état du registre inconnu (evaruntime status).[/dim]"
        )


@models_app.command("pull")
def models_pull(
    model_id: str = typer.Argument(..., help="Identifiant du catalogue (evaruntime models list)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Accepte sans question une licence PERMISSIVE."),
) -> None:
    """Licence, téléchargement vérifié, enregistrement, premier token prouvé, puis activation."""
    interactive = _interactive()
    env = _load_env()
    _require_admin_secret(env)
    catalog = _load_catalog()
    entry = _catalog_entry(catalog, model_id)
    if _license_preflight(env, catalog, entry, assume_yes=yes, interactive=interactive):
        _license_step(env, catalog, entry, assume_yes=yes)
    _service_step(env, False)
    _download_step(env, catalog, entry)
    activation = _activation_step(env, entry, skip_smoke=False)
    if activation.state == "enabled":
        console.print(
            f"[green]{escape(entry.id)} est servi.[/green] "
            f"Recette à la demande : evaruntime smoke --model {escape(entry.id)}"
        )


def register(app: typer.Typer) -> None:
    """Branche setup, runtime et models sur l'application `evaruntime`."""
    app.command("setup", rich_help_panel=PANEL_INSTALL)(setup)
    app.add_typer(runtime_app, name="runtime", rich_help_panel=PANEL_INSTALL)
    app.add_typer(models_app, name="models", rich_help_panel=PANEL_MODELS)


__all__ = ["models_app", "register", "runtime_app", "setup"]
