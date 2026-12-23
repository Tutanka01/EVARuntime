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
- dans un terminal, `setup` montre le catalogue avant de demander le modèle ; la
  réponse est un numéro, un identifiant, ou un dépôt Hugging Face (`org/nom`),
  résolu par `bootstrap.hub` — une réponse refusée est redemandée ;
- la clé API brute est écrite UNE fois, sur le terminal seulement (jamais dans
  un journal ni dans une sortie redirigée vers un fichier).
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, NoReturn, Optional, TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn, TransferSpeedColumn
from rich.table import Table

from bootstrap import catalog as catalog_mod
from bootstrap import hub
from bootstrap import quickstart as qs
from bootstrap import runtime_channel, runtime_pins, runtime_update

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
    help="Modèles du catalogue approuvé ou d'un dépôt Hugging Face : lister, télécharger, prouver, activer.",
    no_args_is_help=True,
)

T = TypeVar("T")


def _ops():
    import ops
    return ops


# Lignes d'étape recopiées dans `status.json` quand la console a demandé
# l'opération (`runtime update --from-console`) ; None sinon.
_JOURNAL: list[str] | None = None
_JOURNAL_CALLBACK: Callable[[], None] | None = None


def _journal(line: str) -> None:
    if _JOURNAL is not None:
        _JOURNAL.append(line)
        if _JOURNAL_CALLBACK is not None:
            _JOURNAL_CALLBACK()


def _fail(message: str, code: int = 2) -> NoReturn:
    _journal(f"Erreur : {message}")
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
    proxy: Any = None           # public_https.Proxy des téléchargements, None = connexion directe
    proxy_saved: bool = False   # DOWNLOAD_PROXY vient d'être posé : le service doit redémarrer


def _load_env(*, downloads: bool = False) -> _Env:
    """
    Installation (lanceur), configuration EXACTE du service, refus du mode cluster.

    `downloads` : la commande télécharge — le proxy sortant est résolu et annoncé
    avant de servir (`DOWNLOAD_PROXY`, sinon `https_proxy` de l'environnement).
    Un proxy venu de l'environnement est posé en `DOWNLOAD_PROXY` pour le service
    (`_save_proxy`), qui ne voit pas l'environnement de l'opérateur.
    """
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
    proxy = None
    proxy_saved = False
    if downloads:
        try:
            found = qs.outbound_proxy(str(getattr(settings, "download_proxy", "") or ""), os.environ)
        except qs.QuickstartError as exc:
            _fail(str(exc))
        if found is not None:
            proxy, source = found
            console.print(f"Proxy sortant des téléchargements : {proxy} ({source})", soft_wrap=True)
            if source != qs.DOWNLOAD_PROXY_SOURCE:
                proxy_saved = _save_proxy(env_file, proxy)
    return _Env(settings=settings, layout=layout, allow_no_gpu=waiver, proxy=proxy, proxy_saved=proxy_saved)


def _save_proxy(env_file: Path, proxy: Any) -> bool:
    """
    Le proxy de l'opérateur, posé en `DOWNLOAD_PROXY` pour le service ; True si écrit.

    Sans lui, la console d'administration (`/admin/hub/*`) télécharge en direct :
    systemd ne transmet au service ni /etc/environment ni le profil du shell.
    Un échec n'arrête pas la commande, qui a déjà son proxy : il est signalé.
    """
    try:
        saved = qs.persist_download_proxy(env_file, proxy)
    except (qs.QuickstartError, OSError) as exc:
        _notice(
            f"DOWNLOAD_PROXY non enregistré ({exc}) : la console d'administration téléchargera "
            f"en direct. Renseignez DOWNLOAD_PROXY={proxy} dans {env_file}, puis redémarrez le service."
        )
        return False
    if saved:
        console.print(
            f"DOWNLOAD_PROXY={proxy} enregistré dans {env_file} : la console d'administration "
            "passera par le même proxy une fois le service redémarré.",
            soft_wrap=True,
        )
    return saved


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


class _ChoiceError(Exception):
    """Choix de modèle refusé : redemandé dans un terminal, fatal (`code`) sinon."""

    def __init__(self, message: str, code: int = 2, *, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.hint = hint            # complément utile hors terminal, redondant après la liste

    def full(self) -> str:
        return f"{self} {self.hint}".strip()


def _catalogued(catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry) -> bool:
    """False pour une entrée construite depuis Hugging Face (`bootstrap.hub`)."""
    return catalog.get(entry.id) is not None


def _validate_backend(backend: str) -> str:
    if backend not in runtime_pins.BACKEND_CHOICES:
        _fail(f"--backend {backend} inconnu (attendu : {'|'.join(runtime_pins.BACKEND_CHOICES)})")
    return backend


# ── Étapes ────────────────────────────────────────────────────────────────────

def _notice(message: str) -> None:
    _journal(message)
    console.print(f"[yellow]{escape(message)}[/yellow]", soft_wrap=True)


def _report(ok: bool, label: str, detail: str, started: float) -> None:
    mark = "[green]✓[/green]" if ok else "[red]✗[/red]"
    elapsed = time.monotonic() - started
    _journal(f"{'✓' if ok else '✗'} {label} — {detail}")
    console.print(f"{mark} {escape(label)} — {escape(detail)} [dim]({elapsed:.1f} s)[/dim]", soft_wrap=True)


def _step(label: str, action: Callable[[], tuple[str, T]]) -> T:
    """Une ligne par étape : ✓/✗, ce qui s'est passé, la durée. Un échec arrête la commande (code 1)."""
    started = time.monotonic()
    try:
        detail, value = action()
    except (qs.QuickstartError, runtime_update.UpdateError, _ops().OpsError, OSError) as exc:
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
        root = env.layout.runtime_root
        measure = partial(qs.staged_bytes, root, qs.staging_names(root))
        with _download_progress(
            pin.release_name, pin.download_bytes, measure,
            then=f"{pin.release_name} : extraction et vérification…",
        ):
            outcome = qs.install_prebuilt(
                pin, env.layout.runtime_root, probe=probe, transport=qs.runtime_transport(env.proxy),
            )
        env_changed = qs.publish_runtime_env(env.layout.env_file, env.layout.binary)
        state = "installé" if outcome.installed else "déjà en place"
        return f"{pin.release_name} {state} ({selection.reason}) · {outcome.version}", outcome.switched or env_changed
    return _step(f"Runtime llama.cpp {runtime_pins.RELEASE_TAG}", action)


def _build_requirements(host: qs.HostFacts, *, retry: str) -> tuple[str, qs.BuildPrerequisites]:
    """Backend à compiler pour cet hôte ; s'arrête (code 1) en listant ce qui manque."""
    backend = qs.build_backend_for(host)
    prerequisites = qs.build_prerequisites(backend, system=host.system)
    if prerequisites.missing:
        console.print(f"Prérequis manquants pour une compilation {backend} :")
        for line in prerequisites.missing:
            console.print(f"  • {escape(line)}", soft_wrap=True)
        _fail(f"installez-les, puis relancez « {retry} »", 1)
    return backend, prerequisites


def _build_step(env: _Env, backend: str, prerequisites: qs.BuildPrerequisites) -> bool:
    """Compile le tag épinglé pour cet hôte ; True si le service doit redémarrer."""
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
    return _step(f"Compilation llama.cpp {runtime_pins.RELEASE_TAG}", action)


def _offer_build(
    env: _Env, host: qs.HostFacts, backend: str, *, assume_yes: bool, interactive: bool,
) -> tuple[str, qs.BuildPrerequisites] | None:
    """
    Le binaire officiel ne peut pas servir cet hôte (glibc, pilote, architecture) :
    propose de compiler le même tag sur place. None = parcours ordinaire.

    Posée avec les autres questions, avant le long cours ; les prérequis sont
    vérifiés avant d'accepter quoi que ce soit. `--yes` vaut accord. Sans terminal
    ni `--yes`, rien n'est demandé : l'étape runtime échoue avec la raison, comme
    avec un `--backend` explicite, qui n'est jamais remplacé par autre chose.
    """
    if backend != runtime_pins.BACKEND_AUTO or not (assume_yes or interactive):
        return None
    selection = qs.select_for_host(host, backend, allow_no_gpu=env.allow_no_gpu)
    if not selection.buildable:
        return None
    probe = partial(qs.run_probe, user=env.layout.service_user)
    if qs.current_release(env.layout.runtime_root, probe) is not None:
        return None                                   # déjà compilé : gardé par l'étape runtime
    _notice(f"Binaire llama.cpp officiel écarté — {selection.reason}")
    build_backend, prerequisites = _build_requirements(host, retry="evaruntime setup")
    question = (
        f"Compiler llama.cpp {runtime_pins.RELEASE_TAG} ({build_backend}) sur cet hôte ? "
        "Quelques minutes, davantage avec CUDA"
    )
    if assume_yes:
        _notice(f"--yes : llama.cpp {runtime_pins.RELEASE_TAG} ({build_backend}) sera compilé sur cet hôte.")
    elif not typer.confirm(question, default=False):
        _fail("compilation refusée : sans runtime, setup s'arrête ici. Rien n'a été modifié.", 1)
    return build_backend, prerequisites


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


_PROGRESS_INTERVAL_S = 0.5


@contextmanager
def _download_progress(
    label: str, total: int, measure: Callable[[], int], *, then: str = "",
) -> Iterator[None]:
    """
    Barre d'avancement d'un téléchargement : octets, débit, temps restant.

    L'avancement est relu sur le disque (`measure`) deux fois par seconde ; le
    téléchargeur n'a rien à publier. Il ne recule jamais : une archive retirée
    après extraction ne fait pas repartir la barre. `then` remplace le libellé
    une fois tout reçu (extraction, vérification). Sans terminal, rien n'est tracé.
    """
    progress = Progress(
        TextColumn("  {task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
        TimeRemainingColumn(), console=console, transient=True, disable=not console.is_terminal,
    )
    task = progress.add_task(f"{escape(label)} (SHA-256 vérifié)", total=total)
    done = threading.Event()

    def poll() -> None:
        completed = 0
        while not done.wait(_PROGRESS_INTERVAL_S):
            completed = max(completed, measure())
            progress.update(task, completed=completed)
            if then and completed >= total:
                progress.update(task, description=escape(then))

    watcher = threading.Thread(target=poll, name="download-progress", daemon=True)
    with progress:
        watcher.start()
        try:
            yield
        finally:
            done.set()
            watcher.join(timeout=2.0)


def _download_step(
    env: _Env, catalog: catalog_mod.Catalog, entry: catalog_mod.CatalogEntry,
) -> catalog_mod.CatalogEntry:
    """Rend l'entrée à enregistrer : hors catalogue, son estimation est refaite sur l'en-tête du GGUF vérifié."""
    def action() -> tuple[str, catalog_mod.CatalogEntry]:
        measure = partial(qs.downloaded_bytes, entry, env.layout.models_dir)
        with _download_progress(entry.id, entry.files.total_bytes, measure):
            wrote = qs.download_model(
                catalog, entry, env.layout.models_dir, transport=qs.model_transport(env.proxy),
            )
        qs.chown_model_files(entry, env.layout.models_dir, env.layout.service_user)
        detail = "téléchargé et vérifié" if wrote else "déjà présent et vérifié"
        detail += f" dans {env.layout.models_dir}"
        measured = qs.refine_estimate(entry, env.layout.models_dir)
        if measured is not entry:
            detail += f" · ~{measured.resources.initial_vram_gb:g} Go estimés d'après l'en-tête GGUF"
        return detail, measured
    return _step(f"Téléchargement {entry.id}", action)


def _activation_step(
    env: _Env, entry: catalog_mod.CatalogEntry, *, skip_smoke: bool, catalogued: bool = True,
) -> qs.Activation:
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
        body = qs.registry_entry_for(
            entry, layout.models_dir, env.settings.allowed_model_dirs, catalogued=catalogued,
        )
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

def _licence_label(entry: catalog_mod.CatalogEntry) -> str:
    lic = entry.license
    label = lic.base_model.id
    if lic.fine_tune.id != lic.base_model.id:
        label += f"/{lic.fine_tune.id}"
    return label if lic.permissive else label + " ⚠"


def _catalog_table(
    title: str, catalog: catalog_mod.Catalog, budget: float, recommended: catalog_mod.CatalogEntry | None,
    *, numbered: bool = False, state: Callable[[catalog_mod.CatalogEntry], str] | None = None,
) -> tuple[Table, list[catalog_mod.CatalogEntry]]:
    """Le catalogue pour cet hôte. `numbered` : les entrées téléchargeables reçoivent un numéro, rendu en liste."""
    table = Table(title=title)
    columns = ["ID", "Taille", "Mémoire est.", "Licence", "Adapté"]
    for column in (["#"] if numbered else []) + columns + (["État"] if state else []):
        table.add_column(column)
    choices: list[catalog_mod.CatalogEntry] = []
    for entry in catalog.entries:
        if entry.plannable:
            choices.append(entry)
        size = entry.files.total_bytes
        row = [
            entry.id + (" ★" if recommended is not None and entry.id == recommended.id else ""),
            f"{size / 1e9:.2f} Go" if size else "?",
            f"{entry.resources.initial_vram_gb:g} Go",
            _licence_label(entry),
            "oui" if qs.fits(entry, budget) else "non",
        ]
        if numbered:
            row.insert(0, str(len(choices)) if entry.plannable else "—")
        if state:
            row.append(state(entry))
        table.add_row(*row)
    return table, choices


def _show_resolution(resolution: hub.Resolution) -> None:
    source, variant = resolution.source, resolution.variant
    origin = source.repo_id
    if resolution.converted:
        origin = f"{resolution.reference.repo_id} → {source.repo_id} (conversion GGUF)"
    console.print(
        f"→ Hugging Face : {escape(origin)} · {escape(variant.label)} · {variant.total_bytes / 1e9:.2f} Go",
        soft_wrap=True,
    )
    if resolution.catalogued:
        console.print(
            f"  C'est l'entrée {escape(resolution.entry.id)} du catalogue : révision et empreintes revues.",
            soft_wrap=True,
        )
        return
    _notice(
        f"  Hors catalogue : révision {source.revision[:12]} et SHA-256 relevés à l'instant sur "
        "Hugging Face, sans revue par EVARuntime."
    )
    others = [v.label for v in source.variants if v is not variant]
    if others:
        shown = ", ".join(others[:12]) + (" …" if len(others) > 12 else "")
        console.print(
            f"  [dim]Autres quantisations : {escape(shown)} ({escape(source.repo_id)}:NOM)[/dim]", soft_wrap=True,
        )


def _ask_variant(
    resolution: hub.Resolution, catalog: catalog_mod.Catalog, budget: float, sizing: hub.Sizing,
) -> hub.Resolution:
    """
    Les quantisations du dépôt, estimées au contexte servi, la plus fidèle qui tient en ★.

    Même calcul que la console (`hub.Sizing`) : coût KV lu sur l'en-tête GGUF
    distant, sinon estimation d'après la taille des fichiers.
    """
    source = resolution.source
    variants = source.variants
    ctx = hub.default_ctx_size(sizing, source)
    recommended = hub.recommend_variant(variants, sizing, budget, ctx)
    table = Table(title=f"Quantisations de {source.repo_id} — budget {budget:.1f} Go")
    for column in ("#", "Quantisation", "Taille", f"Mémoire est. ({ctx} tokens)", "Contexte max", "Adapté"):
        table.add_column(column)
    for index, variant in enumerate(variants, 1):
        estimate = sizing.estimate_gb(variant.total_bytes, ctx)
        max_ctx = sizing.max_ctx_size(variant.total_bytes, budget)
        label = escape(variant.label) + (" ★" if variant is recommended else "")
        if hub.degraded(variant.label):
            label += " [dim](dégradée)[/dim]"
        table.add_row(
            str(index), label,
            f"{variant.total_bytes / 1e9:.2f} Go", f"~{estimate:g} Go",
            "?" if max_ctx is None else (f"{max_ctx:,}".replace(",", " ") if max_ctx else "—"),
            "oui" if estimate <= budget else "non",
        )
    console.print(table)
    if recommended is not None:
        console.print(
            f"★ conseillée : la plus fidèle qui tient dans {budget:.1f} Go à {ctx} tokens "
            "(une plus petite répond plus vite et laisse de la place aux autres modèles).",
            markup=False, soft_wrap=True,
        )
    else:
        _notice(f"Aucune quantisation de {source.repo_id} ne tient dans {budget:.1f} Go à {ctx} tokens.")
    if sizing.basis == hub.ESTIMATION_ROUGH:
        console.print(
            "[dim]En-tête GGUF illisible à distance : estimation d'après la taille des fichiers, "
            "affinée après téléchargement.[/dim]", soft_wrap=True,
        )
    default = (recommended or resolution.variant).label
    while True:
        answer = typer.prompt("Quantisation (numéro ou nom)", default=default).strip()
        if answer.isdigit() and 1 <= int(answer) <= len(variants):
            answer = variants[int(answer) - 1].label
        try:
            return hub.with_variant(resolution, answer, catalog)
        except hub.HubError as exc:
            err_console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)


def _ask_conversion(refusal: hub.NoConversion) -> str:
    """Le dépôt demandé n'a pas de GGUF de confiance : propose les conversions de tiers, sans en choisir une."""
    _notice(refusal.summary)
    console.print("Conversions de tiers déclarées sur Hugging Face, non vérifiées par EVARuntime :", soft_wrap=True)
    for index, repo_id in enumerate(refusal.candidates, 1):
        console.print(f"  {index}. {escape(repo_id)}", soft_wrap=True)
    while True:
        answer = typer.prompt("Conversion à utiliser (numéro, ou 0 pour choisir un autre modèle)").strip()
        if answer == "0":
            raise _ChoiceError("aucune conversion retenue")
        if answer.isdigit() and 1 <= int(answer) <= len(refusal.candidates):
            return refusal.candidates[int(answer) - 1]
        err_console.print(f"[red]Répondez par un numéro de 0 à {len(refusal.candidates)}.[/red]")


def _hub_transport(env: _Env) -> Any | None:
    return qs.model_transport(env.proxy, timeout=hub.API_TIMEOUT_SECONDS)


def _resolve_model(
    env: _Env, catalog: catalog_mod.Catalog, text: str, *, ask: bool, budget: float | None = None,
    vision: bool | None = None,
) -> catalog_mod.CatalogEntry:
    """
    Identifiant du catalogue, modèle hors catalogue déjà téléchargé, ou dépôt Hugging Face.

    `ask` (terminal, sans `--yes`) : un dépôt qui publie plusieurs quantisations
    les montre et laisse choisir, sauf si la référence en nomme déjà une ; un
    dépôt qui publie un projecteur multimodal demande si la vision est voulue.
    `vision` : `--vision` / `--no-vision` (None : question, ou défaut du dépôt).
    """
    text = text.strip()
    entry = catalog.get(text)
    if entry is not None:
        if not entry.plannable:
            raise _ChoiceError(" ; ".join(f.message for f in entry.blocking_findings), 1)
        return entry
    reference = text if hub.looks_like_reference(text) else qs.local_hub_reference(text, env.layout.models_dir)
    if reference is None:
        known = ", ".join(e.id for e in catalog.plannable_entries())
        raise _ChoiceError(
            f"« {text} » n'est ni un modèle du catalogue ni un dépôt Hugging Face (org/nom).",
            hint=f"Catalogue : {known}.",
        )
    try:
        try:
            with console.status(f"Hugging Face : {escape(reference)}…"):
                resolution = qs.resolve_hub_model(reference, catalog, transport=_hub_transport(env))
        except hub.NoConversion as exc:
            if not ask or not exc.candidates:
                raise
            # Un tiers n'est jamais retenu d'office : l'opérateur le désigne lui-même.
            reference = _ask_conversion(exc)
            with console.status(f"Hugging Face : {escape(reference)}…"):
                resolution = qs.resolve_hub_model(reference, catalog, transport=_hub_transport(env))
        if ask and resolution.reference.selector is None and len(resolution.source.variants) > 1:
            if budget is None:
                budget = _budget(env, _detect_host(env))
            with console.status("Hugging Face : lecture de l'en-tête GGUF…"):
                sizing = qs.hub_sizing(resolution, transport=_hub_transport(env))
            resolution = _ask_variant(resolution, catalog, budget, sizing)
        resolution = _choose_vision(env, resolution, catalog, vision, ask=ask)
    except hub.HubError as exc:
        raise _ChoiceError(str(exc), exc.exit_code) from exc
    _show_resolution(resolution)
    return resolution.entry


def _choose_vision(
    env: _Env, resolution: hub.Resolution, catalog: catalog_mod.Catalog, vision: bool | None, *, ask: bool,
) -> hub.Resolution:
    """
    La vision : le projecteur multimodal (mmproj) que publie le dépôt, avec les poids.

    `--vision` / `--no-vision` tranchent. Sinon, en terminal, la question est
    posée (oui par défaut) ; sans terminal ou avec `--yes`, la vision suit le
    dépôt : activée quand il publie un projecteur compatible. Le projecteur est
    vérifié sur son en-tête distant AVANT le téléchargement.
    """
    if vision is False:
        return resolution
    source = resolution.source
    if resolution.catalogued:
        if vision and "vision" not in resolution.entry.runtime.capabilities:
            raise _ChoiceError(
                f"« {resolution.entry.id} » est une entrée revue du catalogue, sans vision : "
                "son contenu est fixé par le catalogue."
            )
        return resolution
    if not source.projectors:
        if vision:
            raise _ChoiceError(
                f"« {source.repo_id} » ne publie aucun projecteur multimodal (mmproj) : "
                "la vision n'est pas disponible depuis ce dépôt.", 1,
                hint="Relancez sans --vision, ou désignez un dépôt qui publie un mmproj.",
            )
        return resolution
    projector = hub.pick_projector(source.projectors, None, source.repo_id)
    with console.status("Hugging Face : lecture de l'en-tête du projecteur…"):
        check = qs.hub_projector_check(resolution, projector, transport=_hub_transport(env))
    if check.status == hub.PROJECTOR_INCOMPATIBLE:
        if vision:
            raise _ChoiceError(f"Projecteur {projector.label} de {source.repo_id} refusé : {check.detail}.", 1)
        _notice(f"Projecteur {projector.label} écarté : {check.detail}. Le modèle sera servi en texte seul.")
        return resolution
    size = f"{projector.size_bytes / 1e9:.2f} Go"
    if vision is None:
        vision = typer.confirm(
            f"Ce dépôt publie un projecteur vision ({projector.label}, {size}, chargé en mémoire GPU avec "
            "le modèle). Activer la vision (images en entrée) ?",
            default=True,
        ) if ask else True
    if not vision:
        return resolution
    console.print(
        f"→ Vision : projecteur {projector.label} ({size}) — {check.detail}. "
        "Chaque image consomme des centaines de tokens de contexte.",
        markup=False, soft_wrap=True,
    )
    return hub.with_projector(resolution, projector, catalog)


def _ask_model(
    env: _Env, host: qs.HostFacts, catalog: catalog_mod.Catalog, budget: float,
    recommended: catalog_mod.CatalogEntry | None, why: str, *, vision: bool | None = None,
) -> tuple[catalog_mod.CatalogEntry, str]:
    """Montre le catalogue, puis demande : numéro, identifiant ou dépôt Hugging Face. Redemande après un refus."""
    table, choices = _catalog_table(
        f"Modèles proposés — budget {budget:.1f} Go ({host.summary()})", catalog, budget, recommended,
        numbered=True,
    )
    console.print(table)
    if recommended is not None:
        console.print(f"★ recommandé — {why}", markup=False, soft_wrap=True)
    else:
        _notice(f"Aucun modèle permissif du catalogue ne tient dans {budget:.1f} Go.")
    console.print(
        "Répondez par un numéro, un identifiant, ou un dépôt Hugging Face : org/nom "
        "(ex. Qwen/Qwen3.5-0.8B), org/nom:Q8_0 pour une quantisation précise.",
        markup=False, soft_wrap=True,
    )
    while True:
        answer = typer.prompt("Modèle à installer", default=recommended.id if recommended else None).strip()
        if recommended is not None and answer == recommended.id:
            return recommended, why
        try:
            if answer.isdigit():
                if not 1 <= int(answer) <= len(choices):
                    raise _ChoiceError(f"numéro hors liste : {answer} (1 à {len(choices)})")
                return choices[int(answer) - 1], "choisi"
            return _resolve_model(env, catalog, answer, ask=True, budget=budget, vision=vision), "choisi"
        except _ChoiceError as exc:
            err_console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)


def _warn_unless_fits(entry: catalog_mod.CatalogEntry, budget: float) -> None:
    if not qs.fits(entry, budget):
        console.print(
            f"[yellow]⚠ {escape(entry.id)} : ~{entry.resources.initial_vram_gb:g} Go estimés pour "
            f"un budget de {budget:.1f} Go — le chargement peut échouer.[/yellow]", soft_wrap=True,
        )


def _choose_model(
    env: _Env, host: qs.HostFacts, catalog: catalog_mod.Catalog,
    requested: Optional[str], *, backend: str, assume_yes: bool, interactive: bool,
    vision: bool | None = None,
) -> catalog_mod.CatalogEntry:
    budget = _budget(env, host)
    ask = interactive and not assume_yes
    if requested:
        try:
            entry = _resolve_model(env, catalog, requested, ask=ask, budget=budget, vision=vision)
        except _ChoiceError as exc:
            _fail(exc.full(), exc.code)
        why = "choisi par --model"
    else:
        recommended, why = _recommend(env, host, catalog, backend)
        if ask:
            entry, why = _ask_model(env, host, catalog, budget, recommended, why, vision=vision)
        elif recommended is None:
            _fail(
                f"aucun modèle épinglé et permissif du catalogue ne tient dans {budget:.1f} Go : "
                "choisissez-en un avec --model (evaruntime models list).", 1,
            )
        else:
            entry = recommended
    _warn_unless_fits(entry, budget)
    estimate = f"~{entry.resources.initial_vram_gb:g} Go estimés"
    if entry.resources.estimation_basis == hub.ESTIMATION_ROUGH:
        estimate += " (d'après la taille du fichier, affiné après téléchargement)"
    console.print(
        f"→ Modèle : {escape(entry.id)} — {estimate}, budget {budget:.1f} Go ({why})", soft_wrap=True,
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
        help="Sans question : modèle recommandé, licences permissives acceptées, "
             "llama.cpp compilé sur l'hôte si le binaire officiel n'y tourne pas.",
    ),
    model: Optional[str] = typer.Option(
        None, "--model",
        help="Identifiant du catalogue ou dépôt Hugging Face org/nom[:quantisation] "
             "(défaut : le plus gros du catalogue qui tient).",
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
    vision: Optional[bool] = typer.Option(
        None, "--vision/--no-vision",
        help="Dépôt Hugging Face : télécharger aussi son projecteur multimodal (mmproj) pour accepter "
             "des images. Défaut : question en terminal, sinon activée quand le dépôt en publie un.",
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
    env = _load_env(downloads=True)
    _require_admin_secret(env)
    catalog = _load_catalog()

    # 1. Questions d'abord, pour que l'opérateur puisse s'absenter ensuite.
    host = _host_step(env)
    local_build = _offer_build(env, host, backend, assume_yes=yes, interactive=interactive)
    entry = _choose_model(
        env, host, catalog, model, backend=backend, assume_yes=yes, interactive=interactive, vision=vision,
    )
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
    if local_build is not None:
        restart = _build_step(env, *local_build)
    else:
        restart = _runtime_step(env, host, backend, keep_current=True)
    _service_step(env, restart or env.proxy_saved)
    measured = _download_step(env, catalog, entry)
    if measured is not entry:
        _warn_unless_fits(measured, _budget(env, host))
    activation = _activation_step(
        env, measured, skip_smoke=skip_smoke, catalogued=_catalogued(catalog, entry),
    )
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
    env = _load_env(downloads=True)
    host = _host_step(env)
    _service_step(env, _runtime_step(env, host, backend) or env.proxy_saved)


@runtime_app.command("build")
def runtime_build() -> None:
    """Compile llama-server au tag épinglé (CUDA, Metal ou CPU) quand le binaire officiel ne tourne pas."""
    env = _load_env()
    host = _host_step(env)
    _service_step(env, _build_step(env, *_build_requirements(host, retry="evaruntime runtime build")))


@runtime_app.command("update")
def runtime_update_cmd(
    check: bool = typer.Option(
        False, "--check", help="Montre la dernière release et la release installée, sans rien changer.",
    ),
    from_console: Optional[Path] = typer.Option(
        None, "--from-console", hidden=True,
        help="Répertoire du canal de la console (unité evaruntime-runtime-update).",
    ),
) -> None:
    """Passe à la dernière release officielle de llama.cpp : vérifiée, flags contrôlés, retour si /health échoue."""
    if from_console is not None:
        _console_request(from_console)
        return
    env = _load_env(downloads=True)
    with _update_lock(env.layout.runtime_root):
        _update(env, check=check)


@runtime_app.command("rollback")
def runtime_rollback_cmd() -> None:
    """Revient à la release précédente (lien `previous`), vérifiée et redémarrée comme une mise à jour."""
    env = _load_env()
    with _update_lock(env.layout.runtime_root):
        _rollback(env)


@contextmanager
def _update_lock(root: Path) -> Iterator[None]:
    """Une seule mise à jour ou un seul retour arrière à la fois, CLI et console confondues."""
    import fcntl

    if not root.is_dir():
        _fail(f"{root} absent : aucun runtime installé — lancez d'abord « evaruntime setup »", 1)
    try:
        fd = os.open(root / ".update.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        _fail(f"verrou de mise à jour impossible sous {root} ({exc.strerror or exc}) : sudo oublié ?", 1)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _fail("une mise à jour du runtime est déjà en cours", 1)
        yield
    finally:
        os.close(fd)


def _github_transport(env: _Env) -> Any:
    from bootstrap import downloader

    return qs.model_transport(env.proxy, timeout=60.0) or downloader.UrllibTransport(timeout=60.0)


def _registered_models(env: _Env) -> list[Any]:
    from model_registry import ModelRegistry

    allowed = getattr(env.settings, "allowed_model_dirs", None) or None
    try:
        registry = ModelRegistry(Path(env.settings.models_config_path), allowed_model_dirs=allowed)
    except Exception as exc:  # noqa: BLE001 — même règle que doctor
        raise qs.QuickstartError(
            f"registre des modèles illisible ({type(exc).__name__}) : « evaruntime doctor » en donne le détail"
        ) from exc
    return registry.list_all()


def _flags_step(env: _Env, release: Path, probe: qs.Probe) -> None:
    """Chaque modèle enregistré doit démarrer avec ce binaire : sinon, pas de bascule."""
    def action() -> tuple[str, None]:
        models = _registered_models(env)
        _code, output = probe(release / qs.BINARY_NAME, "--help")
        problems = runtime_update.flag_problems(output, models)
        if problems:
            shown = " ; ".join(problems[:8]) + (f" ; … (+{len(problems) - 8})" if len(problems) > 8 else "")
            raise qs.QuickstartError(
                f"bascule refusée, {release.name} rejetterait des commandes de la gateway : {shown}"
            )
        return f"{len(models)} modèle(s) : commandes acceptées par {release.name}", None
    _step("Flags llama-server", action)


def _switch_step(env: _Env, target: Path) -> None:
    """
    Bascule `current`, redémarre, attend /health ; si la gateway ne répond pas
    (ou si la publication d'environnement / le redémarrage échoue), revient à
    l'ancienne release, à l'ancien `previous` et à l'environnement initial.
    """
    ops = _ops()
    root = env.layout.runtime_root
    env_file = env.layout.env_file
    floor = max(int(env.settings.llama_server_min_build), runtime_pins.RELEASE_BUILD)

    def healthy() -> bool:
        return ops.wait_healthy(port=_gateway_port(env), host=_gateway_host(env))

    def action() -> tuple[str, None]:
        before = qs.release_link(root)
        before_previous = qs.release_link(root, qs.PREVIOUS_LINK)
        before_env: bytes | None = None
        if env_file.is_file():
            try:
                before_env, _ = qs.service_env._read_regular(env_file)
            except qs.service_env.ServiceEnvError:
                before_env = None
        env_changed = False

        def restore_links() -> None:
            if before is not None:
                qs.switch_current(root, before[0])
            if before_previous is not None:
                qs.set_link(root, qs.PREVIOUS_LINK, before_previous[0])
            elif (root / qs.PREVIOUS_LINK).is_symlink():
                (root / qs.PREVIOUS_LINK).unlink()

        def restore_env() -> str:
            if not env_changed or before_env is None:
                return ""
            try:
                cur_bytes, cur_info = qs.service_env._read_regular(env_file)
                qs.service_env._replace_if_changed(
                    env_file, cur_bytes, cur_info, qs.service_env._decode(before_env),
                )
            except (qs.service_env.ServiceEnvError, OSError) as exc:
                return f" ({env_file.name} non restauré : {exc})"
            return ""

        def rollback_message(reason: str, *, restart_failed: str = "", back: bool | None = None) -> str:
            env_note = restore_env()
            if before is None:
                return (
                    f"{reason} avec {target.name}{env_note}"
                    " — consultez « evaruntime logs -n 100 »"
                )
            if restart_failed:
                return (
                    f"{reason} avec {target.name} : retour à {before[0].name}, "
                    f"mais {restart_failed}{env_note} — consultez « evaruntime logs -n 100 »"
                )
            suffix = "" if back else ", qui ne répond pas non plus"
            return (
                f"{reason} avec {target.name} : retour à {before[0].name}{suffix}{env_note}"
                " — consultez « evaruntime logs -n 100 »"
            )

        console.print(f"[dim]{ops.STOP_NOTICE}[/dim]", soft_wrap=True)
        qs.switch_keeping_previous(root, target)
        try:
            env_changed = qs.publish_runtime_env(env_file, env.layout.binary, min_build=floor)
        except (qs.QuickstartError, OSError) as exc:
            restore_links()
            raise qs.QuickstartError(f"{exc} (liens restaurés)") from exc

        try:
            ops.service_restart()
        except ops.OpsError as exc:
            restore_links()
            restart_failed = ""
            if before is not None:
                try:
                    ops.service_restart()
                except ops.OpsError as back_exc:
                    restart_failed = f"redémarrage après retour arrière impossible ({back_exc})"
            raise qs.QuickstartError(
                rollback_message(f"redémarrage impossible ({exc})", restart_failed=restart_failed, back=True)
            ) from exc

        if healthy():
            return f"current → {target.name}, service redémarré, /health OK", None
        if before is None:
            raise qs.QuickstartError(rollback_message("la gateway ne répond pas sur /health"))
        restore_links()
        env_note = restore_env()
        try:
            ops.service_restart()
        except ops.OpsError as back_exc:
            raise qs.QuickstartError(
                f"la gateway ne répond pas sur /health avec {target.name} : retour à {before[0].name}, "
                f"mais redémarrage impossible ({back_exc}){env_note} — consultez « evaruntime logs -n 100 »"
            ) from back_exc
        back = healthy()
        raise qs.QuickstartError(
            f"la gateway ne répond pas sur /health avec {target.name} : retour à {before[0].name}"
            + ("" if back else ", qui ne répond pas non plus")
            + env_note
            + " — consultez « evaruntime logs -n 100 »"
        )
    _step("Bascule", action)


def _prune_step(env: _Env) -> None:
    """Ménage des anciennes releases officielles ; un échec n'annule pas la mise à jour."""
    try:
        removed = qs.prune_releases(env.layout.runtime_root)
    except OSError as exc:
        _notice(f"Anciennes releases non supprimées ({exc}) : à faire à la main sous {env.layout.runtime_root}")
        return
    if removed:
        console.print(f"Anciennes releases supprimées : {', '.join(removed)}", soft_wrap=True)
        _journal(f"Anciennes releases supprimées : {', '.join(removed)}")


def _update(env: _Env, *, check: bool) -> str:
    """`runtime update` ; rend la phrase de conclusion (aussi publiée à la console)."""
    root = env.layout.runtime_root
    host = _host_step(env)
    current = qs.release_link(root)
    # Garder le backend en place (un cuda-12.8 choisi exprès le reste) ; une
    # compilation locale repasse par la règle automatique.
    requested = current[1].backend if current is not None and not current[1].local else runtime_pins.BACKEND_AUTO
    if requested not in runtime_pins.BACKEND_CHOICES:
        requested = runtime_pins.BACKEND_AUTO

    def resolve() -> tuple[str, runtime_pins.RuntimePin]:
        transport = _github_transport(env)
        candidates = asyncio.run(runtime_update.latest_releases(transport))
        skipped: list[str] = []
        for candidate in candidates:
            selection = qs.select_for_host(host, requested, allow_no_gpu=env.allow_no_gpu, pins=candidate.pins)
            if selection.pin is None:
                skipped.append(candidate.release.tag)
                continue
            chosen = asyncio.run(runtime_update.with_commit(candidate, transport))
            pin = qs.select_for_host(host, requested, allow_no_gpu=env.allow_no_gpu, pins=chosen.pins).pin
            if pin is None:
                raise qs.QuickstartError(f"sélection incohérente pour {chosen.release.tag}")
            note = f" · {', '.join(skipped)} sans binaire pour cet hôte, ignorée(s)" if skipped else ""
            return f"{chosen.release.tag} du {chosen.published_at[:10]} · {selection.reason}{note}", pin
        raise qs.QuickstartError(
            f"aucune des {len(candidates)} dernières releases ne publie de binaire pour cet hôte "
            f"({requested}) : {selection.reason}"
        )
    pin = _step("Dernière release llama.cpp", resolve)

    installed = current[0].name if current is not None else "aucune"
    if (
        current is not None and not current[1].local
        and current[1].backend == pin.backend and current[1].release.build >= pin.release.build
    ):
        message = f"Déjà à jour : {installed}"
        console.print(message)
        return message
    if check:
        message = (
            f"Disponible : {pin.release_name} (installée : {installed}) — "
            "« evaruntime runtime update » pour basculer"
        )
        console.print(message, soft_wrap=True)
        return message
    floor = int(env.settings.llama_server_min_build)
    if floor > pin.release.build:
        _fail(f"LLAMA_SERVER_MIN_BUILD={floor} dépasse {pin.release.tag} : la gateway refuserait de démarrer", 1)

    probe = partial(qs.run_probe, user=env.layout.service_user)

    def install() -> tuple[str, qs.RuntimeOutcome]:
        measure = partial(qs.staged_bytes, root, qs.staging_names(root))
        with _download_progress(
            pin.release_name, pin.download_bytes, measure,
            then=f"{pin.release_name} : extraction et vérification…",
        ):
            outcome = qs.install_prebuilt(
                pin, root, probe=probe, transport=qs.runtime_transport(env.proxy), switch=False,
            )
        state = "installée" if outcome.installed else "déjà présente"
        return f"{pin.release_name} {state} à côté de {installed} · {outcome.version}", outcome
    outcome = _step(f"Runtime llama.cpp {pin.release.tag}", install)
    _flags_step(env, outcome.release, probe)
    _switch_step(env, outcome.release)
    _prune_step(env)
    message = (
        f"llama.cpp {pin.release_name} actif (précédente : {installed}, "
        "« evaruntime runtime rollback » pour y revenir)"
    )
    console.print(message, soft_wrap=True)
    return message


def _rollback(env: _Env) -> str:
    root = env.layout.runtime_root
    probe = partial(qs.run_probe, user=env.layout.service_user)

    def find() -> tuple[str, Path]:
        found = qs.release_link(root, qs.PREVIOUS_LINK)
        if found is None:
            raise qs.QuickstartError("aucune release précédente (lien previous absent) : rien à restaurer")
        target, name = found
        if not target.is_dir():
            raise qs.QuickstartError(f"{target.name} a été supprimée : rien à restaurer")
        floor = int(env.settings.llama_server_min_build)
        if floor > name.release.build:
            raise qs.QuickstartError(
                f"LLAMA_SERVER_MIN_BUILD={floor} dépasse {name.release.tag} : la gateway refuserait de démarrer"
            )
        return f"{target.name} · {qs.verify_release(target, probe, name.backend, name.release)}", target
    target = _step("Release précédente", find)
    _flags_step(env, target, probe)
    _switch_step(env, target)
    message = f"llama.cpp {target.name} de nouveau actif"
    console.print(message)
    return message


def _console_request(directory: Path) -> None:
    """
    Exécute la demande déposée par la console (unité root `evaruntime-runtime-update`).

    La demande est consommée AVANT tout le reste : un échec, même au chargement
    de la configuration, ne fait pas relancer l'unité en boucle. L'avancement
    et la conclusion sont publiés dans `status.json`.
    """
    global _JOURNAL, _JOURNAL_CALLBACK
    try:
        action, started = runtime_channel.take_request_and_start(directory)
    except runtime_channel.ChannelError as exc:
        _fail(str(exc), 1)
    _JOURNAL = []

    def publish(state: str, message: str = "", finished: str | None = None) -> None:
        try:
            runtime_channel.publish_status(
                directory, action=action, state=state, started_at=started,
                steps=list(_JOURNAL or []), message=message, finished_at=finished,
            )
        except (runtime_channel.ChannelError, OSError) as exc:
            err_console.print(f"status.json non publié : {escape(str(exc))}", soft_wrap=True)

    def publish_running() -> None:
        publish(runtime_channel.STATE_RUNNING)

    _JOURNAL_CALLBACK = publish_running
    code, message = 0, ""
    try:
        try:
            env = _load_env(downloads=action == runtime_channel.ACTION_UPDATE)
            with _update_lock(env.layout.runtime_root):
                message = _update(env, check=False) if action == runtime_channel.ACTION_UPDATE else _rollback(env)
        except typer.Exit as exc:
            code = int(exc.exit_code or 0)
        except Exception as exc:  # noqa: BLE001 — l'unité doit publier un statut final quoi qu'il arrive
            code = 1
            _JOURNAL_CALLBACK = None
            _journal(f"Erreur inattendue : {type(exc).__name__} — journalctl -u evaruntime-runtime-update")
            err_console.print_exception()
        if code != 0 and not message:
            message = next((line for line in reversed(_JOURNAL) if line.startswith(("✗", "Erreur"))), "échec")
        publish(
            runtime_channel.STATE_SUCCEEDED if code == 0 else runtime_channel.STATE_FAILED,
            message, runtime_channel.now_iso(),
        )
    finally:
        _JOURNAL_CALLBACK = None
        _JOURNAL = None
    if code:
        raise typer.Exit(code)


# ── models ────────────────────────────────────────────────────────────────────

@models_app.command("list")
def models_list() -> None:
    """Catalogue et modèles installés : taille, mémoire estimée, licence, adéquation à cet hôte, état."""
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

    def state(entry: catalog_mod.CatalogEntry) -> str:
        if not entry.plannable:
            return "non épinglé"
        if entry.id in registered:
            return "activé" if registered[entry.id].get("enabled") else "désactivé"
        if qs.weights_present(entry, env.layout.models_dir):
            return "téléchargé"
        return "?" if unknown_state else "—"

    table, _choices = _catalog_table(
        f"Catalogue EVARuntime — budget {budget:.1f} Go ({host.summary()})", catalog, budget, recommended,
        state=state,
    )
    # Modèles enregistrés hors catalogue (dépôt Hugging Face, ou déclarés à la main).
    for model_id, model in registered.items():
        if catalog.get(model_id) is not None:
            continue
        vram = model.get("vram_gb")
        known = isinstance(vram, (int, float)) and not isinstance(vram, bool)
        table.add_row(
            escape(model_id), "—", f"{vram:g} Go" if known else "?", "hors catalogue",
            ("oui" if vram <= budget else "non") if known else "?",
            "activé" if model.get("enabled") else "désactivé",
        )
    console.print(table)
    if recommended is not None:
        console.print(f"★ recommandé : evaruntime models pull {recommended.id}", markup=False)
    console.print(
        "Hors catalogue : evaruntime models pull org/nom[:quantisation] — un dépôt Hugging Face "
        "(ex. Qwen/Qwen3.5-0.8B).", markup=False, soft_wrap=True,
    )
    if unknown_state:
        console.print(
            "[dim]Gateway injoignable ou ADMIN_SECRET non configuré : "
            "état du registre inconnu (evaruntime status).[/dim]"
        )


@models_app.command("pull")
def models_pull(
    model_id: str = typer.Argument(
        ..., help="Identifiant du catalogue (evaruntime models list) ou dépôt Hugging Face org/nom[:quantisation].",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Accepte sans question une licence PERMISSIVE."),
    vision: Optional[bool] = typer.Option(
        None, "--vision/--no-vision",
        help="Dépôt Hugging Face : télécharger aussi son projecteur multimodal (mmproj) pour accepter "
             "des images. Défaut : question en terminal, sinon activée quand le dépôt en publie un.",
    ),
) -> None:
    """Licence, téléchargement vérifié, enregistrement, premier token prouvé, puis activation."""
    interactive = _interactive()
    env = _load_env(downloads=True)
    _require_admin_secret(env)
    catalog = _load_catalog()
    try:
        entry = _resolve_model(env, catalog, model_id, ask=interactive and not yes, vision=vision)
    except _ChoiceError as exc:
        _fail(exc.full(), exc.code)
    if _license_preflight(env, catalog, entry, assume_yes=yes, interactive=interactive):
        _license_step(env, catalog, entry, assume_yes=yes)
    # Pas de redémarrage pour un DOWNLOAD_PROXY tout juste posé : il déchargerait les modèles servis.
    _service_step(env, False)
    measured = _download_step(env, catalog, entry)
    activation = _activation_step(env, measured, skip_smoke=False, catalogued=_catalogued(catalog, entry))
    if activation.state == "enabled":
        console.print(
            f"[green]{escape(entry.id)} est servi.[/green] "
            f"Recette à la demande : evaruntime smoke --model {escape(entry.id)}"
        )
    if env.proxy_saved:
        _notice(
            "Redémarrez le service pour que la console d'administration emploie ce proxy : "
            "evaruntime restart"
        )


def register(app: typer.Typer) -> None:
    """Branche setup, runtime et models sur l'application `evaruntime`."""
    app.command("setup", rich_help_panel=PANEL_INSTALL)(setup)
    app.add_typer(runtime_app, name="runtime", rich_help_panel=PANEL_INSTALL)
    app.add_typer(models_app, name="models", rich_help_panel=PANEL_MODELS)


__all__ = ["models_app", "register", "runtime_app", "setup"]
