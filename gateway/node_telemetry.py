"""
Relevé complet d'UNE machine : GPU, hôte et llama-server.

Assemble les sondes `gpu_telemetry`, `host_telemetry` et `llama_telemetry`. La
gateway l'utilise pour sa propre machine, le node-agent pour la sienne : les
deux modes mesurent exactement la même chose.

Chaque sonde tourne dans sa propre tâche. Un `nvidia-smi` bloqué ou un
llama-server absorbé par un long calcul n'est pas attendu : son dernier relevé
sert encore un peu, puis ses champs deviennent None.

Aucun import de configuration : les réglages sont passés par l'appelant.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import httpx

from aio_compat import wait_for
from gpu_telemetry import GpuTelemetryProbe
from host_telemetry import HostProbe, disk_usage, is_apple_silicon
from llama_telemetry import LlamaProbe

log = logging.getLogger(__name__)

# llama-server ne répond qu'entre deux passes de calcul : un gros lot de prompt
# peut le retenir plusieurs secondes sans que rien n'aille mal.
LLAMA_HTTP_TIMEOUT_SECONDS = 8.0
PROBE_TIMEOUT_SECONDS = 20.0

_EMPTY_MODEL: dict[str, Any] = {
    "decode_tps": None, "prefill_tps": None, "per_request_tps": None,
    "slots_busy": None, "slots_total": None, "requests_deferred": None,
    "context_used_tokens": None, "context_total_tokens": None,
    "longest_sequence": None, "ctx_per_request": None, "cache_hit_ratio": None,
    "acceptance_ratio": None, "acceptance_by_position": [],
    "tokens_per_decode": None, "slots": [],
}


def _consume_future(fut: asyncio.Future[Any]) -> None:
    """Consomme l'exception d'un future wrappé si l'attente a expiré avant sa fin."""
    if not fut.cancelled():
        fut.exception()


class ProbeSlot:
    """Une sonde, sa tâche en cours, son dernier relevé et son dernier échec."""

    def __init__(
        self,
        name: str,
        run: Callable[[], Awaitable[Any]],
        *,
        timeout: float = PROBE_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        _executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> None:
        self.name = name
        self.error: str | None = None
        self._run = run
        self._timeout = timeout
        self._clock = clock
        self._executor = _executor
        self._task: asyncio.Task | None = None
        self._value: Any = None
        self._at: float | None = None

    @classmethod
    def blocking(
        cls,
        name: str,
        fn: Callable[..., Any],
        args: Callable[[], tuple[Any, ...]] = tuple,
        *,
        timeout: float = PROBE_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> ProbeSlot:
        """
        Sonde synchrone sur un thread dédié unique.

        Un appel bloqué (montage réseau figé, commande système) n'occupe jamais
        le pool par défaut d'asyncio et n'est jamais relancé en parallèle tant
        que son thread tourne encore.
        """
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"telemetry-{name}",
        )
        worker: concurrent.futures.Future[Any] | None = None
        slot: ProbeSlot

        async def run() -> Any:
            nonlocal worker
            if slot._executor is None:
                raise RuntimeError("sonde arrêtée")
            if worker is None or worker.done():
                worker = slot._executor.submit(fn, *args())
            wrapped = asyncio.wrap_future(worker, loop=asyncio.get_running_loop())
            wrapped.add_done_callback(_consume_future)
            return await asyncio.shield(wrapped)

        slot = cls(name, run, timeout=timeout, clock=clock, _executor=executor)
        return slot

    def kick(self) -> asyncio.Task:
        """Lance la sonde, sauf si la précédente tourne encore."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._guarded(), name=f"telemetry-{self.name}")
        return self._task

    async def _guarded(self) -> None:
        try:
            value = await wait_for(self._run(), self._timeout)
        except asyncio.TimeoutError:
            self.error = "timeout"
        except Exception as exc:  # noqa: BLE001 — une sonde n'en arrête jamais une autre
            code = getattr(exc, "code", None)
            if not isinstance(code, str):
                code = "probe_error"
                if self.error != code:
                    # Type seul : un message d'erreur système peut citer un chemin.
                    log.warning("Sonde '%s' en échec : %s", self.name, type(exc).__name__)
            self.error = code
        else:
            self._value, self._at, self.error = value, self._clock(), None

    def current(self, max_age: float) -> Any:
        """Dernier relevé réussi s'il a moins de `max_age` secondes, sinon None."""
        if self._at is None or self._clock() - self._at > max_age:
            return None
        return self._value

    async def stop(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self._executor is not None:
            executor, self._executor = self._executor, None
            executor.shutdown(wait=False, cancel_futures=True)


class NodeTelemetry:
    """
    Sondes d'une machine.

    `managers()` rend les gestionnaires de modèles par identifiant ;
    `disk_roles()` les répertoires à mesurer. `gpu=False` pour un orchestrateur,
    dont la machine n'exécute aucun modèle.
    """

    def __init__(
        self,
        node: str,
        *,
        managers: Callable[[], Mapping[str, Any]] = dict,
        disk_roles: Callable[[], Iterable[tuple[str, Path]]] = tuple,
        cuda_visible_devices: str | None = None,
        idle_timeout_seconds: int | None = None,
        gpu: bool = True,
        host_probe: HostProbe | None = None,
        gpu_probe: GpuTelemetryProbe | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.node = node
        self._managers = managers
        self._idle_timeout = idle_timeout_seconds
        # trust_env=False : les sondes portent la clé interne, qu'un proxy
        # d'environnement ne doit jamais recevoir.
        # Sans keep-alive : une connexion gardée ouverte occuperait en
        # permanence un des rares threads HTTP de llama-server.
        self._client = http_client or httpx.AsyncClient(
            timeout=LLAMA_HTTP_TIMEOUT_SECONDS, trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        host = host_probe or HostProbe()
        self._host = ProbeSlot.blocking("host", host.sample, lambda: (self._pids(),))
        # À part : un montage réseau figé bloque statvfs, pas /proc.
        # `disk_roles()` est évalué dans le thread (peut appeler `Path.resolve()`).
        self._disks = ProbeSlot.blocking("disks", lambda: disk_usage(tuple(disk_roles())))
        probe = gpu_probe or GpuTelemetryProbe(cuda_visible_devices=cuda_visible_devices)
        self._gpu = ProbeSlot("gpu", probe.sample) if gpu else None
        # Clé = objet gestionnaire : un modèle rechargé est un autre processus,
        # dont les compteurs repartent de zéro.
        self._llama: dict[str, tuple[Any, ProbeSlot]] = {}

    @staticmethod
    def _pid(manager: Any) -> int | None:
        process = getattr(manager, "_process", None)
        if process is None or getattr(process, "returncode", None) is not None:
            return None
        pid = getattr(process, "pid", None)
        return pid if isinstance(pid, int) else None

    def _pids(self) -> list[int]:
        pids = [self._pid(manager) for manager in self._managers().values()]
        return [os.getpid(), *(pid for pid in pids if pid)]

    async def sample(self, grace: float, max_age: float) -> dict[str, Any]:
        """
        Relance les sondes libres, attend `grace` secondes au plus, et assemble
        les derniers relevés de moins de `max_age` secondes.
        """
        managers = dict(self._managers())
        slots = await self._sync_llama(managers)
        probes = [self._host, self._disks, *([self._gpu] if self._gpu else []), *slots.values()]
        await asyncio.wait([probe.kick() for probe in probes], timeout=grace)

        host = self._host.current(max_age) or {"host": {}, "processes": {}}
        processes = host["processes"]
        gpus = (self._gpu.current(max_age) if self._gpu else None) or []
        owners = {pid: mid for mid, mgr in managers.items() if (pid := self._pid(mgr))}
        return {
            "node": self.node,
            "gpus": [self._gpu_entry(gpu, owners) for gpu in gpus],
            "host": {
                **host["host"],
                "node": self.node,
                "unified_memory": is_apple_silicon() or self._is_unified(gpus),
                "disks": self._disks.current(max_age) or [],
            },
            "models": [
                self._model_entry(
                    model_id, manager, slots.get(model_id), max_age, gpus, processes
                )
                for model_id, manager in managers.items()
            ],
            "llama": {
                model_id: measured["llama"]
                for model_id, slot in slots.items()
                if (measured := slot.current(max_age))
            },
            "process": processes.get(os.getpid(), {}),
            "unavailable": {probe.name: probe.error for probe in probes if probe.error},
        }

    async def _sync_llama(self, managers: Mapping[str, Any]) -> dict[str, ProbeSlot]:
        """Aligne les sondes sur les modèles READY ; une par processus."""
        ready = {
            model_id: manager for model_id, manager in managers.items()
            if self._state(manager) == "ready" and not getattr(manager, "process_exited", False)
        }
        for model_id, (manager, slot) in list(self._llama.items()):
            if ready.get(model_id) is not manager:
                del self._llama[model_id]
                await slot.stop()
        for model_id, manager in ready.items():
            if model_id not in self._llama:
                probe = LlamaProbe(manager, self._client)
                self._llama[model_id] = manager, ProbeSlot(f"llama:{model_id}", probe.sample)
        return {model_id: slot for model_id, (_, slot) in self._llama.items()}

    @staticmethod
    def _state(manager: Any) -> str:
        state = getattr(manager, "state", "unknown")
        return str(getattr(state, "value", state))

    @staticmethod
    def _is_unified(gpus: list[dict[str, Any]]) -> bool:
        """Un GPU mesuré mais sans mémoire propre partage celle de l'hôte (GB10)."""
        visible = [gpu for gpu in gpus if gpu.get("visible", True)]
        target = visible or gpus
        return bool(target) and all(gpu["memory_total_mb"] is None for gpu in target)

    def _gpu_entry(self, gpu: dict[str, Any], owners: Mapping[int, str]) -> dict[str, Any]:
        processes = gpu["processes"] if gpu.get("visible", True) else []
        return {
            **gpu,
            "node": self.node,
            "processes": [
                {
                    **process,
                    "name": process["name"] or "inconnu",
                    "model_id": owners.get(process["pid"]),
                }
                for process in processes
            ],
        }

    def _model_entry(
        self,
        model_id: str,
        manager: Any,
        slot: ProbeSlot | None,
        max_age: float,
        gpus: list[dict[str, Any]],
        processes: Mapping[int, dict[str, Any]],
    ) -> dict[str, Any]:
        measured = slot.current(max_age) if slot else None
        pid = self._pid(manager)
        usage = processes.get(pid, {}) if pid else {}
        memory = [
            process["memory_mb"]
            for gpu in gpus if gpu.get("visible", True)
            for process in gpu["processes"]
            if pid and process["pid"] == pid and process["memory_mb"] is not None
        ]
        own_timeout = getattr(getattr(manager, "model", None), "idle_timeout_seconds", None)
        timeout = self._idle_timeout if own_timeout is None else own_timeout
        return {
            **_EMPTY_MODEL,
            **(measured["model"] if measured else {}),
            "id": model_id,
            "node": self.node,
            "state": self._state(manager),
            "uptime_seconds": getattr(manager, "uptime_seconds", None),
            "idle_seconds": (
                0.0 if getattr(manager, "is_pinned", False)
                else getattr(manager, "idle_seconds", None)
            ),
            # 0 = jamais déchargé pour inactivité : aucun délai à afficher.
            "idle_timeout_seconds": timeout or None,
            "rss_bytes": usage.get("rss_bytes"),
            "cpu_pct": usage.get("cpu_pct"),
            "gpu_memory_mb": sum(memory) if memory else None,
        }

    async def stop(self) -> None:
        probes = [self._host, self._disks, *(slot for _, slot in self._llama.values())]
        if self._gpu:
            probes.append(self._gpu)
        await asyncio.gather(*(probe.stop() for probe in probes))
        self._llama.clear()
        await self._client.aclose()
