"""
Runtime llama.cpp depuis la console (/admin/runtime*).

- `GET /admin/runtime` : release servie (`current`), précédente (`previous`),
  build annoncé, dernière opération et si la console peut en déclencher une ;
- `GET /admin/runtime/latest` : dernière release officielle publiée sur GitHub
  (mise en cache 10 minutes : l'API anonyme est limitée à 60 requêtes/heure) ;
- `POST /admin/runtime/actions` : dépose une demande `update` ou `rollback`.

La gateway n'installe rien elle-même : elle n'a pas le droit d'écrire dans le
runtime (`ProtectSystem=strict`). La demande est exécutée en root par l'unité
`evaruntime-runtime-update`, qui redémarre la gateway ; voir
`bootstrap/runtime_channel.py`. Mode local uniquement (501 en cluster).
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

import hub_pull
from auth import require_admin
from bootstrap import quickstart as qs
from bootstrap import runtime_channel, runtime_pins, runtime_update
from config import settings
from llama_version import probe_llama_version
from schemas import RuntimeActionRequest, RuntimeActionResponse, RuntimeLatestResponse, RuntimeStatusResponse

log = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["runtime"])

LATEST_CACHE_SECONDS = 600.0
COMMAND = "sudo evaruntime runtime update"

_latest_lock = asyncio.Lock()
_action_lock = asyncio.Lock()
_latest_cache: tuple[float, runtime_update.LatestRelease] | None = None
_probe_cache: tuple[tuple[str, str, int, int], int] | None = None


def _require_local() -> None:
    if settings.cluster_mode != "local":
        raise HTTPException(
            status_code=501,
            detail="Le runtime n'est géré depuis la console qu'en mode local : en cluster, il vit sur les nœuds.",
        )


def _channel() -> Path:
    return runtime_channel.channel_dir(Path(settings.db_path))


def _runtime_root() -> Path | None:
    """`/opt/llama.cpp` quand LLAMA_SERVER_BIN traverse `current`, sinon None (binaire posé à la main)."""
    current = Path(settings.llama_server_bin).parent
    return current.parent if current.name == qs.CURRENT_LINK else None


def _release_info(root: Path | None, link: str) -> dict[str, Any] | None:
    found = qs.release_link(root, link) if root is not None else None
    if found is None:
        return None
    target, name = found
    return {
        "name": target.name,
        "tag": name.release.tag,
        "build": name.release.build,
        "backend": name.backend,
        "local": name.local,
    }


def _job(status: dict[str, Any] | None) -> dict[str, Any] | None:
    """Statut publié par l'unité, gardé seulement s'il a la forme attendue."""
    if not status:
        return None
    if status.get("action") not in runtime_channel.ACTIONS or status.get("state") not in (
        runtime_channel.STATE_RUNNING, runtime_channel.STATE_SUCCEEDED, runtime_channel.STATE_FAILED,
    ):
        return None
    steps = status.get("steps")
    state = status["state"]
    message = status.get("message") if isinstance(status.get("message"), str) else ""
    if runtime_channel.is_stale_running(status):
        state = runtime_channel.STATE_FAILED
        message = "Opération interrompue ou délai dépassé (status.json obsolète)"
    return {
        "action": status["action"],
        "state": state,
        "started_at": status.get("started_at") if isinstance(status.get("started_at"), str) else None,
        "finished_at": status.get("finished_at") if isinstance(status.get("finished_at"), str) else None,
        "message": message,
        "steps": [step for step in steps if isinstance(step, str)] if isinstance(steps, list) else [],
    }


def _snapshot() -> dict[str, Any]:
    root = _runtime_root()
    channel = _channel()
    return {
        "current": _release_info(root, qs.CURRENT_LINK),
        "previous": _release_info(root, qs.PREVIOUS_LINK),
        "console_updates": runtime_channel.available(channel),
        "pending": runtime_channel.request_pending(channel),
        "job": _job(runtime_channel.read_status(channel)),
    }


def _probe_key(binary: Path) -> tuple[str, str, int, int] | None:
    try:
        resolved = binary.resolve(strict=True)
        info = os.stat(resolved)
    except OSError:
        return None
    return (str(binary), str(resolved), info.st_mtime_ns, info.st_size)


async def _probed_build() -> int | None:
    global _probe_cache
    binary = Path(settings.llama_server_bin)
    key = await asyncio.to_thread(_probe_key, binary)
    if key is not None and _probe_cache is not None and _probe_cache[0] == key:
        return _probe_cache[1]
    try:
        build = (await probe_llama_version(settings.llama_server_bin)).build
    except Exception:  # noqa: BLE001 — l'affichage ne dépend pas de la sonde
        return None
    if key is not None and isinstance(build, int):
        _probe_cache = (key, build)
    return build


@router.get("/runtime", response_model=RuntimeStatusResponse)
async def get_runtime(_: None = Depends(require_admin)) -> dict:
    """Release llama.cpp servie, précédente, et dernière opération lancée depuis la console."""
    _require_local()
    snapshot = await asyncio.to_thread(_snapshot)
    build = await _probed_build()
    return {
        **snapshot,
        "llama_build": build,
        "pinned_tag": runtime_pins.RELEASE_TAG,
        "command": COMMAND,
    }


@router.get("/runtime/latest", response_model=RuntimeLatestResponse)
async def get_runtime_latest(_: None = Depends(require_admin)) -> dict:
    """Dernière release officielle de llama.cpp sur GitHub, comparée à celle servie."""
    _require_local()
    global _latest_cache
    async with _latest_lock:
        if _latest_cache is None or time.monotonic() - _latest_cache[0] > LATEST_CACHE_SECONDS:
            try:
                transport = hub_pull.outbound_transport(
                    str(settings.download_proxy or ""), os.environ, timeout=30.0,
                )
            except hub_pull.HubPullError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            try:
                found = await runtime_update.latest_releases(transport or _default_transport(), limit=5)
            except runtime_update.UpdateError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            chosen = next((item for item in found if item.pins), found[0])
            _latest_cache = (time.monotonic(), chosen)
        latest = _latest_cache[1]
    current = await asyncio.to_thread(_release_info, _runtime_root(), qs.CURRENT_LINK)
    if current is not None:
        newer = latest.release.build > current["build"]
    else:
        build = await _probed_build()
        newer = build is None or latest.release.build > build
    return {
        "tag": latest.release.tag,
        "build": latest.release.build,
        "published_at": latest.published_at,
        "backends": sorted({f"{pin.backend}/{pin.arch}" for pin in latest.pins}),
        "newer": newer,
    }


def _default_transport() -> Any:
    from bootstrap import downloader

    return downloader.UrllibTransport(timeout=30.0)


@router.post("/runtime/actions", response_model=RuntimeActionResponse, status_code=202)
async def post_runtime_action(
    body: RuntimeActionRequest,
    _: None = Depends(require_admin),
) -> dict:
    """
    Demande une mise à jour (dernière release officielle) ou un retour à la
    release précédente. Exécutée par l'unité root, qui redémarre la gateway.
    """
    _require_local()
    async with _action_lock:
        channel = _channel()
        if not await asyncio.to_thread(runtime_channel.available, channel):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Mise à jour depuis la console indisponible sur cet hôte (unité "
                    f"evaruntime-runtime-update absente) : lancez « {COMMAND} »."
                ),
            )
        root = await asyncio.to_thread(_runtime_root)
        if body.action == runtime_channel.ACTION_ROLLBACK:
            previous = await asyncio.to_thread(_release_info, root, qs.PREVIOUS_LINK)
            if previous is None:
                raise HTTPException(
                    status_code=409,
                    detail="Aucune release précédente (lien previous absent) : retour arrière impossible.",
                )
        elif body.action == runtime_channel.ACTION_UPDATE and root is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"LLAMA_SERVER_BIN ne pointe pas vers un runtime géré (current) : "
                    f"lancez « {COMMAND} » ou installez le runtime via evaruntime setup."
                ),
            )
        try:
            request = await asyncio.to_thread(runtime_channel.submit, channel, body.action)
        except runtime_channel.ChannelBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (runtime_channel.ChannelError, OSError) as exc:
            log.warning("Demande runtime %s non déposée : %s", body.action, exc)
            raise HTTPException(
                status_code=503, detail="Demande non déposée : canal de mise à jour inaccessible."
            ) from exc
    log.info("Demande runtime %s déposée pour l'unité evaruntime-runtime-update", body.action)
    return request
