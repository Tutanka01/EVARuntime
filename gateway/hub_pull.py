"""
Modèles Hugging Face depuis la console d'administration : estimer, puis télécharger.

`evaruntime models pull org/nom[:quantisation]` reste le chemin de la CLI. Ce
module offre le même parcours à la gateway elle-même, pour `/admin/hub/*` :

1. **estimation** (`analyze`) : `bootstrap.hub` choisit le dépôt GGUF et épingle
   sa révision ; l'en-tête GGUF, lu à distance sur ses premiers mégaoctets,
   donne le coût du cache KV par token. Chaque quantisation reçoit une
   estimation mémoire, le plus grand contexte qui tient dans le budget, et la
   plus fidèle qui tient est conseillée ;
2. **téléchargement** (`HubPullRunner`) : un job de fond à la fois. Révision et
   SHA-256 sont imposés par `bootstrap.downloader` (le même que la CLI), un
   partiel est repris, une annulation le conserve ;
3. **enregistrement** `enabled: false`, par la même validation que
   `POST /admin/models`.

Différences avec la CLI, voulues
--------------------------------
- Pas de recette du premier token : le modèle est enregistré désactivé ;
  l'opérateur l'active, puis le mesure par le benchmark, depuis la console.
- Le service n'écrit que dans `<répertoire des modèles>/hub`. Sous Linux,
  `/models` appartient à root et reste en lecture seule pour le service ;
  `install.sh` et `update.sh` créent ce seul sous-dossier au nom du service.
- La licence est acceptée par une case explicite de la console ; la référence
  enregistrée nomme la console, jamais une personne.

Le téléchargement tourne dans un thread, sur sa propre boucle : le hachage
SHA-256 en flux et l'écriture des blocs ne touchent jamais la boucle qui sert
les requêtes. L'annulation passe par un transport qui s'interrompt entre deux
blocs.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from bootstrap import catalog as catalog_mod
from bootstrap import downloader, gguf_meta, hub
from bootstrap import quickstart as qs

log = logging.getLogger(__name__)

HUB_SUBDIR = "hub"
MAX_JOBS = 20
MAX_CTX_SIZE = 1_048_576
# La référence d'acceptation nomme l'outil, jamais une personne (RGPD).
LICENSE_REFERENCE = "console d'administration EVARuntime"
_SIZING_CACHE_MAX = 32
_GATEWAY_HOME = Path(__file__).resolve().parent

Register = Callable[[dict[str, Any]], Awaitable[None]]


class HubPullError(RuntimeError):
    """Refus explicable à l'opérateur. `status_code` : le code HTTP de la route."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


# ── Emplacement des téléchargements ───────────────────────────────────────────

def models_root(allowed_model_dirs: Sequence[str | Path]) -> Path | None:
    """
    Le répertoire des modèles, choisi comme le fait la CLI (`quickstart.layout_for`).

    None sans `ALLOWED_MODEL_DIRS` : la gateway ne devine pas où elle a le droit
    d'écrire, et le registre refuserait de toute façon un chemin non autorisé.
    """
    roots = [str(item).strip() for item in allowed_model_dirs if str(item).strip()]
    if not roots:
        return None
    default = _GATEWAY_HOME.parent / "models" if sys.platform == "darwin" else qs.LINUX_MODELS_DIR
    return qs.choose_models_dir(default, roots)


def download_dir(allowed_model_dirs: Sequence[str | Path]) -> Path | None:
    root = models_root(allowed_model_dirs)
    return None if root is None else root / HUB_SUBDIR


def download_problem(directory: Path | None) -> str | None:
    """Pourquoi le service ne peut pas télécharger ici, ou None."""
    if directory is None:
        return (
            "ALLOWED_MODEL_DIRS est vide : la gateway ne sait pas où elle a le droit d'écrire. "
            "Déclarez le répertoire des modèles dans le fichier d'environnement du service."
        )
    if directory.is_dir():
        if os.access(directory, os.W_OK | os.X_OK):
            return None
    elif directory.parent.is_dir() and os.access(directory.parent, os.W_OK | os.X_OK):
        return None
    return (
        f"le service ne peut pas écrire dans {directory}. « sudo evaruntime update » crée ce "
        "dossier pour le compte du service ; sinon, téléchargez en ligne de commande : "
        "sudo evaruntime models pull <référence>."
    )


# ── Estimation ────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_catalog() -> catalog_mod.Catalog:
    return catalog_mod.load_catalog()


class _SizingCache:
    """L'en-tête d'un dépôt à une révision donnée ne change jamais : il n'est lu qu'une fois."""

    def __init__(self, limit: int = _SIZING_CACHE_MAX) -> None:
        self._items: OrderedDict[tuple[str, str], hub.Sizing] = OrderedDict()
        self._limit = limit

    def get(self, key: tuple[str, str]) -> hub.Sizing | None:
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)
        return value

    def put(self, key: tuple[str, str], value: hub.Sizing) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self._limit:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()


sizing_cache = _SizingCache()


async def _parse_off_loop(data: bytes, size: int, label: str) -> gguf_meta.GgufHeader:
    return await asyncio.to_thread(gguf_meta.parse_header_prefix, data, size, label)


async def sizing_for(resolution: hub.Resolution, *, transport: Any | None = None) -> hub.Sizing:
    """Coût KV par token du dépôt retenu ; estimation grossière si l'en-tête est illisible."""
    source = resolution.source
    key = (source.repo_id.lower(), source.revision)
    cached = sizing_cache.get(key)
    if cached is not None:
        return cached
    header = await hub.probe_header(source, resolution.variant, transport=transport, parse=_parse_off_loop)
    sizing = hub.sizing_of(header, source)
    if header is not None:
        # Un échec n'est pas mis en cache : il peut être passager (réseau).
        sizing_cache.put(key, sizing)
    return sizing


# Verdicts sur les projecteurs : même immuabilité que l'en-tête (dépôt, révision, fichier).
_projector_cache: OrderedDict[tuple[str, str, str, int | None], hub.ProjectorCheck] = OrderedDict()


async def projector_checks(
    resolution: hub.Resolution,
    sizing: hub.Sizing,
    *,
    transport: Any | None = None,
    only: hub.Projector | None = None,
) -> dict[str, hub.ProjectorCheck]:
    """
    Verdict de compatibilité de chaque projecteur du dépôt (ou du seul `only`), par libellé.

    Lus en parallèle sur leurs premiers mégaoctets ; un en-tête illisible donne
    `unknown`, jamais une erreur : llama-server tranchera au chargement.
    """
    source = resolution.source
    projectors = (only,) if only is not None else source.projectors

    async def one(projector: hub.Projector) -> tuple[str, hub.ProjectorCheck]:
        key = (source.repo_id.lower(), source.revision, projector.file.remote_path, sizing.embedding_length)
        cached = _projector_cache.get(key)
        if cached is not None:
            _projector_cache.move_to_end(key)
            return projector.label, cached
        header = await hub.probe_projector(source, projector, transport=transport, parse=_parse_off_loop)
        check = hub.check_projector(header, sizing.embedding_length)
        if header is not None:
            _projector_cache[key] = check
            while len(_projector_cache) > _SIZING_CACHE_MAX:
                _projector_cache.popitem(last=False)
        return projector.label, check

    return dict(await asyncio.gather(*(one(p) for p in projectors)))


def vision_choices(
    resolution: hub.Resolution, checks: Mapping[str, hub.ProjectorCheck],
) -> dict[str, Any]:
    """
    Ce que la console demande à l'opérateur : la vision, avec quel projecteur, à quel prix.

    `default_enabled` : cochée d'office quand un projecteur utilisable existe —
    l'éditeur l'a publié pour ce modèle. Un projecteur `incompatible` n'est
    jamais proposé par défaut. Une entrée revue du catalogue fixe elle-même son
    projecteur : la question ne se pose pas (`available` faux).
    """
    source = resolution.source
    items = []
    for projector in source.projectors:
        check = checks.get(projector.label) or hub.ProjectorCheck(
            hub.PROJECTOR_UNKNOWN, "non vérifié avant téléchargement",
        )
        items.append({
            "label": projector.label,
            "file_name": projector.remote_name,
            "size_bytes": projector.size_bytes,
            **check.to_dict(),
        })
    usable = tuple(
        p for p in source.projectors
        if (checks.get(p.label) is None or checks[p.label].status != hub.PROJECTOR_INCOMPATIBLE)
    )
    recommended = hub.pick_projector(usable, None, source.repo_id) if usable else None
    available = bool(usable) and not resolution.catalogued
    return {
        "available": available,
        "default_enabled": available,
        "recommended": recommended.label if recommended else None,
        "task": source.task,
        "projectors": items,
    }


def _license(entry: catalog_mod.CatalogEntry) -> dict[str, Any]:
    lic = entry.license
    return {
        "base_model": lic.base_model.to_dict(),
        "fine_tune": lic.fine_tune.to_dict(),
        "permissive": lic.permissive,
        "acceptance_required": lic.operator_acceptance_required,
        "usage_terms": lic.usage_terms,
        "notes": lic.notes,
    }


def describe(
    resolution: hub.Resolution,
    sizing: hub.Sizing,
    *,
    catalog: catalog_mod.Catalog,
    budget_gb: float,
    ctx_size: int | None,
    registered: Callable[[str], bool],
    directory: Path | None,
    outbound_proxy: str | None = None,
    projectors: Mapping[str, hub.ProjectorCheck] | None = None,
) -> dict[str, Any]:
    """
    Le corps de `POST /admin/hub/resolve` : chaque quantisation, estimée à ce contexte.

    `outbound_proxy` : le proxy par lequel la gateway a joint le Hub (None : en
    direct), pour que la console montre le chemin réellement emprunté.
    `projectors` : verdicts de `projector_checks`, pour la question de la vision.
    Les estimations des quantisations sont en texte seul ; la console ajoute la
    taille du projecteur retenu (`vision.projectors[].size_bytes`).
    """
    source = resolution.source
    ctx = ctx_size or hub.default_ctx_size(sizing, source)
    recommended = hub.recommend_variant(source.variants, sizing, budget_gb, ctx)
    chosen = recommended or resolution.variant
    def build(variant: hub.Variant) -> hub.Resolution | None:
        if variant is resolution.variant:
            return resolution
        try:
            return hub.with_variant(resolution, variant.primary_name, catalog)
        except hub.HubError:
            return None             # identifiant en collision avec le catalogue : non proposable

    variants = []
    for variant in source.variants:
        built = build(variant)
        if built is None:
            continue
        estimate = sizing.estimate_gb(variant.total_bytes, ctx)
        variants.append({
            "label": variant.label,
            "file_count": len(variant.files),
            "size_bytes": variant.total_bytes,
            "estimated_gb": estimate,
            "fits": estimate <= budget_gb,
            "max_ctx_size": sizing.max_ctx_size(variant.total_bytes, budget_gb),
            "degraded": hub.degraded(variant.label),
            "unquantized": variant.label.upper() in hub.UNQUANTIZED,
            "catalogued": built.catalogued,
            "model_id": built.entry.id,
            "registered": registered(built.entry.id),
        })
    license_entry = (build(chosen) or resolution).entry
    return {
        "requested_repo_id": resolution.reference.repo_id,
        "repo_id": source.repo_id,
        # Construite ici, d'un identifiant validé : la console n'embarque aucune URL distante.
        "repo_url": f"{hub.DEFAULT_ENDPOINT}/{source.repo_id}",
        "revision": source.revision,
        "converted": resolution.converted,
        "architecture": sizing.architecture,
        "is_moe": sizing.is_moe,
        "context_length": sizing.context_length,
        "estimation_basis": sizing.basis,
        "kv_bytes_per_token": sizing.kv_bytes_per_token,
        "runtime_overhead_bytes": hub.RUNTIME_OVERHEAD_BYTES,
        "safety_margin": hub.SAFETY_MARGIN,
        "budget_gb": round(budget_gb, 2),
        "ctx_size": ctx,
        "default_variant": resolution.variant.label,
        "recommended": recommended.label if recommended else None,
        "variants": variants,
        "license": _license(license_entry),
        "download_dir": str(directory) if directory else None,
        "download_problem": download_problem(directory),
        "outbound_proxy": outbound_proxy,
        "vision": vision_choices(resolution, projectors or {}),
    }


def outbound_transport(
    configured_proxy: str, environ: Mapping[str, str], *, timeout: float | None = None,
) -> Any | None:
    """Même proxy sortant que la CLI : `DOWNLOAD_PROXY`, sinon `https_proxy`. None : connexion directe."""
    try:
        found = qs.outbound_proxy(configured_proxy, environ)
    except qs.QuickstartError as exc:
        raise HubPullError(str(exc), 503) from exc
    return qs.model_transport(found[0] if found else None, timeout=timeout)


def proxy_of(transport: Any | None) -> str | None:
    """Le proxy d'un transport rendu par `outbound_transport`, affichable ; None : connexion directe."""
    proxy = getattr(transport, "proxy", None)
    return None if proxy is None else str(proxy)


# ── Job de téléchargement ─────────────────────────────────────────────────────

class _Cancelled(downloader.DownloadError):
    pass


class _CancellableResponse:
    def __init__(self, inner: Any, cancelled: threading.Event) -> None:
        self._inner = inner
        self._cancelled = cancelled
        self.status = inner.status
        self.headers = inner.headers

    async def chunks(self):
        async for block in self._inner.chunks():
            if self._cancelled.is_set():
                raise _Cancelled("téléchargement annulé par l'opérateur")
            yield block

    async def close(self) -> None:
        await self._inner.close()


class _CancellableTransport:
    """Le transport du téléchargeur, interrompu entre deux blocs quand l'opérateur annule."""

    def __init__(self, inner: Any, cancelled: threading.Event) -> None:
        self._inner = inner
        self._cancelled = cancelled

    async def open(self, url: str, headers: Mapping[str, str]) -> Any:
        if self._cancelled.is_set():
            raise _Cancelled("téléchargement annulé par l'opérateur")
        return _CancellableResponse(await self._inner.open(url, headers), self._cancelled)


@dataclass
class PullPlan:
    """Tout ce que le job exécute, décidé et validé avant son départ."""
    catalog: catalog_mod.Catalog
    entry: catalog_mod.CatalogEntry
    catalogued: bool
    directory: Path
    allowed_model_dirs: tuple[str, ...]
    record_license: bool
    transport: Any | None
    register: Register


@dataclass
class PullJob:
    job_id: str
    reference: str
    repo_id: str
    revision: str
    variant: str
    model_id: str
    ctx_size: int
    total_bytes: int
    estimated_gb: float
    estimation_basis: str
    download_dir: str
    # model : inscrit au registre (désactivé) ; draft : fichier seul, destiné au
    # speculative decoding d'un autre modèle.
    purpose: str = "model"
    # Projecteur multimodal téléchargé avec les poids (libellé), None : texte seul.
    projector: str | None = None
    status: str = "pending"       # pending | running | completed | failed | cancelled
    phase: str = "queued"         # queued | license | downloading | registering | done
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None
    error: str | None = None
    vram_gb: float | None = None
    artifact_path: str | None = None
    cancel_requested: bool = False
    _entry: catalog_mod.CatalogEntry | None = field(default=None, repr=False)
    _cancelled: threading.Event = field(default_factory=threading.Event, repr=False)

    def downloaded_bytes(self) -> int:
        if self.status == "completed" or self.phase == "registering":
            return self.total_bytes
        if self._entry is None or self.phase != "downloading":
            return 0
        return min(qs.downloaded_bytes(self._entry, Path(self.download_dir)), self.total_bytes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "purpose": self.purpose,
            "status": self.status,
            "phase": self.phase,
            "reference": self.reference,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "variant": self.variant,
            "vision": self.projector is not None,
            "projector": self.projector,
            "model_id": self.model_id,
            "ctx_size": self.ctx_size,
            "total_bytes": self.total_bytes,
            "downloaded_bytes": self.downloaded_bytes(),
            "estimated_gb": self.estimated_gb,
            "estimation_basis": self.estimation_basis,
            "vram_gb": self.vram_gb,
            "download_dir": self.download_dir,
            "artifact_path": self.artifact_path,
            "cancel_requested": self.cancel_requested,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }


class HubPullRunner:
    """Un téléchargement à la fois (bande passante, disque), historique borné en mémoire."""

    def __init__(self) -> None:
        self._jobs: dict[str, PullJob] = {}
        self._order: deque[str] = deque()
        self._active_task: asyncio.Task[None] | None = None
        self._active_job_id: str | None = None

    def reset(self) -> None:
        """Réinitialise l'état — réservé aux tests."""
        self.shutdown()
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
        self._jobs.clear()
        self._order.clear()
        self._active_task = None
        self._active_job_id = None

    def shutdown(self) -> None:
        """Arrêt de la gateway : le thread de téléchargement s'arrête au bloc suivant, le partiel reste."""
        job = self._jobs.get(self._active_job_id or "")
        if job is not None and self.is_running:
            job._cancelled.set()

    @property
    def is_running(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    @property
    def active_job_id(self) -> str | None:
        return self._active_job_id if self.is_running else None

    def get_job(self, job_id: str) -> PullJob | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        return [self._jobs[jid].to_dict() for jid in reversed(self._order) if jid in self._jobs]

    def start(self, job: PullJob, plan: PullPlan) -> PullJob:
        if self.is_running:
            raise HubPullError(
                f"Un téléchargement est déjà en cours (job {self._active_job_id}). "
                "Attendez sa fin ou annulez-le.",
                409,
            )
        job._entry = plan.entry
        self._jobs[job.job_id] = job
        self._order.append(job.job_id)
        while len(self._order) > MAX_JOBS:
            evicted = self._order.popleft()
            if evicted != job.job_id:
                self._jobs.pop(evicted, None)
        self._active_job_id = job.job_id
        self._active_task = asyncio.create_task(self._execute(job, plan), name=f"hub-pull-{job.job_id}")
        return job

    def cancel(self, job_id: str) -> PullJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job.status in ("pending", "running"):
            job.cancel_requested = True
            job._cancelled.set()
        return job

    @staticmethod
    def _download(job: PullJob, plan: PullPlan) -> None:
        """Dans un thread, sur sa propre boucle : rien de ce travail ne bloque la gateway."""
        inner = plan.transport if plan.transport is not None else downloader.UrllibTransport()
        qs.download_model(
            plan.catalog, plan.entry, plan.directory,
            transport=_CancellableTransport(inner, job._cancelled),
        )

    def _check_cancelled(self, job: PullJob) -> None:
        if job._cancelled.is_set():
            raise _Cancelled("téléchargement annulé par l'opérateur")

    async def _execute(self, job: PullJob, plan: PullPlan) -> None:
        job.status = "running"
        try:
            if plan.record_license:
                job.phase = "license"
                await asyncio.to_thread(
                    qs.record_license, plan.catalog, plan.entry, plan.directory, reference=LICENSE_REFERENCE,
                )
            self._check_cancelled(job)
            job.phase = "downloading"
            await asyncio.to_thread(self._download, job, plan)
            self._check_cancelled(job)
            job.phase = "registering"
            measured = await asyncio.to_thread(qs.refine_estimate, plan.entry, plan.directory)
            body = qs.registry_entry_for(
                measured, plan.directory, plan.allowed_model_dirs, catalogued=plan.catalogued,
            )
            if job.purpose == "model":
                await plan.register(body)
            job.artifact_path = str(body["path"])
            job.vram_gb = float(body["vram_gb"])
            job.estimation_basis = measured.resources.estimation_basis
            job.status, job.phase = "completed", "done"
            if job.purpose == "model":
                log.info("Hub : %s téléchargé et enregistré (désactivé)", job.model_id)
            else:
                log.info("Hub : %s téléchargé comme draft (non inscrit au registre)", job.model_id)
        except asyncio.CancelledError:
            job.status, job.error = "cancelled", "Interrompu par l'arrêt de la gateway : le partiel est conservé."
            raise
        except Exception as exc:  # noqa: BLE001 — le job rend l'échec, il ne le propage pas
            if job._cancelled.is_set():
                job.status = "cancelled"
                job.error = (
                    "Annulé par l'opérateur. Le téléchargement partiel est conservé : "
                    "relancé, il reprend où il s'était arrêté."
                )
            else:
                job.status = "failed"
                if isinstance(exc, (HubPullError, qs.QuickstartError, downloader.DownloadError, OSError)):
                    job.error = str(exc)
                else:
                    log.exception("Hub : échec inattendu du job %s", job.job_id)
                    job.error = f"échec inattendu ({type(exc).__name__}) : voir les journaux de la gateway"
                log.warning("Hub : job %s (%s) en échec — %s", job.job_id, job.model_id, job.error)
        finally:
            job.finished_at = datetime.now(timezone.utc).isoformat()


hub_pull_runner = HubPullRunner()


def new_job(
    resolution: hub.Resolution, entry: catalog_mod.CatalogEntry, *, ctx_size: int,
    estimated_gb: float, estimation_basis: str, directory: Path, purpose: str = "model",
) -> PullJob:
    return PullJob(
        job_id=f"pull-{uuid.uuid4().hex[:10]}",
        reference=resolution.pull_reference,
        repo_id=resolution.source.repo_id,
        revision=resolution.source.revision,
        variant=resolution.variant.label,
        model_id=entry.id,
        ctx_size=ctx_size,
        total_bytes=entry.files.total_bytes or resolution.variant.total_bytes,
        estimated_gb=estimated_gb,
        estimation_basis=estimation_basis,
        download_dir=str(directory),
        purpose=purpose,
        projector=(
            resolution.projector.label
            if resolution.projector is not None and "vision" in entry.runtime.capabilities else None
        ),
    )


def with_ctx_size(entry: catalog_mod.CatalogEntry, ctx_size: int) -> catalog_mod.CatalogEntry:
    """L'entrée servie au contexte choisi par l'opérateur (le registre en hérite)."""
    defaults = replace(entry.runtime.defaults, ctx_size=ctx_size)
    return replace(entry, runtime=replace(entry.runtime, defaults=defaults))


__all__ = [
    "HUB_SUBDIR", "LICENSE_REFERENCE", "MAX_CTX_SIZE",
    "HubPullError", "HubPullRunner", "PullJob", "PullPlan",
    "describe", "download_dir", "download_problem", "hub_pull_runner", "load_catalog",
    "models_root", "new_job", "outbound_transport", "projector_checks", "proxy_of", "sizing_cache", "sizing_for",
    "vision_choices", "with_ctx_size",
]
