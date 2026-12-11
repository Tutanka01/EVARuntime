"""
Benchmark d'un modèle pour la console d'administration EVARuntime.

Exécute un job asynchrone borné contre le ``llama-server`` réel (mode local) :
  1. Charge le modèle si nécessaire et mesure le démarrage à froid ; le
     chargement produit aussi le relevé mémoire exact (`load_report.py`) ;
  2. Épingle le modèle (`pin()`/`unpin()` dans un `finally`) pendant toute la
     mesure afin qu'aucune éviction LRU ne puisse survenir ;
  3. Exécute la charge déterministe de `perf_workload.py` : échauffement,
     génération répétée à longueur imposée (médiane et dispersion), prefill à
     taille exacte (512 tokens et la taille médiane du trafic), puis autant de
     flux simultanés que de slots ;
  4. Sonde la VRAM GPU réelle via `gpu_inventory.probe_gpu_memory()` ;
  5. Propose un `recommended_vram_gb` (pic mesuré + 10 % de marge) et calcule le
     delta par rapport au benchmark précédent du même modèle.

Le benchmark ne réserve PAS le modèle : il mesure pendant le service, et dit
combien de requêtes de clients l'ont perturbé. Pour comparer des
configurations sans trafic parasite, le labo (`perf_lab.py`) prend le modèle
en exclusivité.

Invariants :
- Un seul benchmark actif à la fois, jamais pendant une expérience du labo.
- Historique borné en mémoire (`MAX_JOBS = 30`) ; les runs terminés sont
  confiés à `on_finished` (persistance SQLite, câblée par `main.py`).
- En mode cluster : refus explicite (501), jamais de faux résultat.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from config import settings
from gpu_inventory import probe_gpu_memory
import load_report
import model_events
import perf_workload
from server_manager import admin_load_error_message, describe_exit, exit_signal_hint

log = logging.getLogger(__name__)

MAX_JOBS = 30
CALIBRATION_SAFETY_MARGIN = 0.10
# Après une coupure de connexion : délai laissé à llama-server pour finir de
# s'arrêter avant de conclure à un crash (10 × 0,1 s).
CRASH_CONFIRM_ATTEMPTS = 10
CRASH_CONFIRM_INTERVAL_SECONDS = 0.1


def http_client() -> httpx.AsyncClient:
    """Client des mesures : boucle locale, aucun proxy d'environnement."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
        limits=httpx.Limits(max_connections=perf_workload.MAX_CONCURRENCY + 4),
        trust_env=False,
    )


def memory_summary(model_id: str, llama_params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Relevé mémoire du dernier chargement, s'il a été pris avec ces paramètres."""
    stored = load_report.latest(model_id)
    if stored is None or (llama_params is not None and stored.llama_params != llama_params):
        return None
    report = stored.report
    target = report.get("target") or {}
    return {
        "device_total_mib": report.get("device_total_mib"),
        "host_total_mib": report.get("host_total_mib"),
        "kv_bytes_per_token": target.get("kv_bytes_per_token"),
        "layers_offloaded": target.get("layers_offloaded"),
        "layers_total": target.get("layers_total"),
        "measured_at": stored.measured_at,
    }


@dataclass
class BenchmarkJob:
    job_id: str
    model_id: str
    status: str = "pending"  # pending | running | completed | failed
    phase: str = "queued"    # queued | loading | warmup | decode | prefill | concurrency | done
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None
    error: str | None = None
    # Résultats mesurés (champs historiques, lus par les clients existants)
    cold_start_seconds: float | None = None
    short_ttft_ms: float | None = None
    decode_tokens_per_second: float | None = None
    prefill_tokens_per_second: float | None = None
    long_ttft_ms: float | None = None
    prompt_tokens_measured: int | None = None
    completion_tokens_measured: int | None = None
    vram_peak_gb: float | None = None
    recommended_vram_gb: float | None = None
    speculative_acceptance_ratio: float | None = None
    # Mesure détaillée (perf_workload) : dispersion, prefill par taille, concurrence
    decode_spread_pct: float | None = None
    aggregate_tokens_per_second: float | None = None
    concurrency_streams: int | None = None
    foreign_requests: int = 0
    workload: dict[str, Any] | None = None
    memory: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    # Comparaison avec le run précédent du même modèle
    delta_decode_pct: float | None = None
    delta_ttft_pct: float | None = None
    # Snapshot des paramètres actifs lors de ce benchmark
    llama_params: dict[str, Any] | None = None
    speculative: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "status": self.status,
            "phase": self.phase,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "cold_start_seconds": self.cold_start_seconds,
            "short_ttft_ms": self.short_ttft_ms,
            "decode_tokens_per_second": self.decode_tokens_per_second,
            "prefill_tokens_per_second": self.prefill_tokens_per_second,
            "long_ttft_ms": self.long_ttft_ms,
            "prompt_tokens_measured": self.prompt_tokens_measured,
            "completion_tokens_measured": self.completion_tokens_measured,
            "vram_peak_gb": self.vram_peak_gb,
            "recommended_vram_gb": self.recommended_vram_gb,
            "speculative_acceptance_ratio": self.speculative_acceptance_ratio,
            "decode_spread_pct": self.decode_spread_pct,
            "aggregate_tokens_per_second": self.aggregate_tokens_per_second,
            "concurrency_streams": self.concurrency_streams,
            "foreign_requests": self.foreign_requests,
            "workload": self.workload,
            "memory": self.memory,
            "notes": list(self.notes),
            "delta_decode_pct": self.delta_decode_pct,
            "delta_ttft_pct": self.delta_ttft_pct,
            "llama_params": self.llama_params,
            "speculative": self.speculative,
        }

    def apply_workload(self, result: perf_workload.WorkloadResult) -> None:
        """Projette la mesure détaillée sur les champs historiques du job."""
        self.workload = result.to_dict()
        self.decode_tokens_per_second = (
            round(result.decode_tps.median, 1) if result.decode_tps else None
        )
        self.decode_spread_pct = (
            round(result.decode_tps.spread_pct, 1) if result.decode_tps else None
        )
        self.short_ttft_ms = round(result.ttft_ms.median, 1) if result.ttft_ms else None
        largest = result.largest_prefill
        if largest is not None:
            tps = largest.get("tps") or {}
            ttft = largest.get("ttft_ms") or {}
            self.prefill_tokens_per_second = (
                round(tps["median"], 1) if tps.get("median") else None
            )
            self.long_ttft_ms = round(ttft["median"], 1) if ttft.get("median") else None
            self.prompt_tokens_measured = largest.get("tokens")
        self.completion_tokens_measured = result.completion_tokens
        if result.concurrency:
            self.aggregate_tokens_per_second = result.concurrency.get("aggregate_tps")
            self.concurrency_streams = result.concurrency.get("streams")
        if result.speculative:
            self.speculative_acceptance_ratio = result.speculative.get("acceptance")
        self.foreign_requests = result.foreign_requests
        self.notes = list(result.notes)


class BenchmarkRunner:
    """Orchestrateur de benchmarks asynchrones (singleton côté gateway)."""

    def __init__(
        self,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._jobs: dict[str, BenchmarkJob] = {}
        self._order: deque[str] = deque()
        self._active_task: asyncio.Task[None] | None = None
        self._active_job_id: str | None = None
        self._client_factory = client_factory
        # Persistance d'un run terminé (main.py) ; absente en test.
        self.on_finished: Callable[[dict[str, Any]], None] | None = None
        # Autre mesure en cours (labo) : message de refus, ou None.
        self.exclusive_check: Callable[[], str | None] | None = None

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return http_client()

    def reset(self) -> None:
        """Réinitialise l'état — réservé aux tests."""
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
        self._jobs.clear()
        self._order.clear()
        self._active_task = None
        self._active_job_id = None

    @property
    def is_running(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    @property
    def active_model_id(self) -> str | None:
        job = self._jobs.get(self._active_job_id or "")
        return job.model_id if job is not None and self.is_running else None

    async def shutdown(self, timeout: float = 5.0) -> None:
        """Arrêt de la gateway : annule le run en cours et attend sa fin (borné)."""
        task = self._active_task
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.wait({task}, timeout=timeout)

    def get_job(self, job_id: str) -> BenchmarkJob | None:
        return self._jobs.get(job_id)

    def list_for_model(self, model_id: str) -> list[dict[str, Any]]:
        return [
            self._jobs[jid].to_dict()
            for jid in reversed(self._order)
            if jid in self._jobs and self._jobs[jid].model_id == model_id
        ]

    def _previous_completed(self, model_id: str, exclude_job_id: str) -> BenchmarkJob | None:
        for jid in reversed(self._order):
            if jid == exclude_job_id:
                continue
            job = self._jobs.get(jid)
            if job and job.model_id == model_id and job.status == "completed":
                return job
        return None

    def remember_previous(self, job: dict[str, Any]) -> None:
        """
        Reprend un run persisté comme point de comparaison (après redémarrage).

        Sans lui, le premier benchmark suivant un redémarrage n'aurait aucun
        delta. Le job repris est en lecture seule : il n'entre que s'il manque.
        """
        job_id = job.get("job_id")
        if not job_id or job_id in self._jobs or job.get("status") != "completed":
            return
        known = {k: v for k, v in job.items() if k in BenchmarkJob.__dataclass_fields__}
        try:
            restored = BenchmarkJob(**known)
        except TypeError:
            return
        self._jobs[job_id] = restored
        self._order.appendleft(job_id)
        while len(self._order) > MAX_JOBS:
            self._jobs.pop(self._order.popleft(), None)

    def start(
        self,
        model_manager: Any,
        model_id: str,
        *,
        representative_prompt: int | None = None,
    ) -> BenchmarkJob:
        if self.is_running:
            raise RuntimeError(
                f"Un benchmark est déjà en cours (job {self._active_job_id}). "
                "Attendez sa fin avant d'en lancer un autre."
            )
        if self.exclusive_check is not None and (reason := self.exclusive_check()):
            raise RuntimeError(reason)
        model = model_manager.registry.get(model_id)
        if model is None:
            raise LookupError(f"Modèle '{model_id}' introuvable dans le registre.")
        if not model.enabled:
            raise PermissionError(f"Le modèle '{model_id}' est désactivé.")

        job_id = f"bench-{uuid.uuid4().hex[:10]}"
        model_dict = model.to_dict() if hasattr(model, "to_dict") else {}
        job = BenchmarkJob(
            job_id=job_id,
            model_id=model_id,
            status="pending",
            phase="queued",
            llama_params=model_dict.get("llama_params"),
            speculative=model_dict.get("speculative"),
        )
        spec = perf_workload.spec_for(
            [model_dict.get("llama_params") or {}],
            representative_prompt=representative_prompt,
        )
        self._jobs[job_id] = job
        self._order.append(job_id)
        while len(self._order) > MAX_JOBS:
            evicted = self._order.popleft()
            if evicted != self._active_job_id:
                self._jobs.pop(evicted, None)

        self._active_job_id = job_id
        self._active_task = asyncio.create_task(
            self._execute(model_manager, job, spec), name=f"benchmark-{job_id}"
        )
        return job

    async def _probe_vram_gb(self) -> float | None:
        try:
            measurement = await probe_gpu_memory(
                cuda_visible_devices=settings.cuda_visible_devices
            )
            if measurement.status == "measured" and measurement.visible_used_mb is not None:
                return round(measurement.visible_used_mb / 1024.0, 2)
        except Exception:
            pass
        return None

    async def _crash_explanation(self, server_mgr: Any) -> str | None:
        """
        Connexion perdue pendant une passe : llama-server s'est-il arrêté ?

        Le constat (reap_if_crashed) rend aussi le port, si bien que le run
        suivant recharge le modèle au lieu de viser un port mort. Le processus
        peut mettre un instant à disparaître après la coupure : courte attente.
        """
        return await crash_explanation(server_mgr, during="le benchmark")

    async def _execute(
        self, model_manager: Any, job: BenchmarkJob, spec: perf_workload.WorkloadSpec,
    ) -> None:
        model_events.set_load_source("benchmark")
        job.status = "running"
        job.phase = "loading"
        vram_peaks: list[float] = []
        pinned_mgr = None
        try:
            # Déjà chargé (ou en cours de chargement par une autre requête) :
            # aucun démarrage à froid n'est mesuré par ce run. Ne pas reprendre
            # last_load_seconds, qui date d'un chargement précédent.
            already_loaded = model_manager.is_model_loaded(job.model_id)
            t_load = time.monotonic()
            server_mgr = await model_manager.ensure_model_loaded(job.model_id)
            load_elapsed = round(time.monotonic() - t_load, 2)
            if already_loaded:
                job.cold_start_seconds = None
            else:
                job.cold_start_seconds = (
                    server_mgr.last_load_seconds
                    if getattr(server_mgr, "last_load_seconds", None) is not None
                    else load_elapsed
                )

            # Invariant EVARuntime : pin() pendant toute la durée des passes
            server_mgr.pin()
            pinned_mgr = server_mgr

            v1 = await self._probe_vram_gb()
            if v1 is not None:
                vram_peaks.append(v1)

            def on_phase(name: str) -> None:
                job.phase = name

            async with self._new_client() as client:
                result = await perf_workload.run(client, server_mgr, spec, on_phase=on_phase)
            job.apply_workload(result)

            v2 = await self._probe_vram_gb()
            if v2 is not None:
                vram_peaks.append(v2)
            if vram_peaks:
                peak = max(vram_peaks)
                job.vram_peak_gb = round(peak, 2)
                job.recommended_vram_gb = round(
                    math.ceil(peak * (1.0 + CALIBRATION_SAFETY_MARGIN) * 10) / 10, 1
                )
            job.memory = memory_summary(job.model_id, job.llama_params)

            prev = self._previous_completed(job.model_id, job.job_id)
            if prev is not None:
                if (
                    prev.decode_tokens_per_second
                    and prev.decode_tokens_per_second > 0
                    and job.decode_tokens_per_second
                ):
                    job.delta_decode_pct = round(
                        (job.decode_tokens_per_second - prev.decode_tokens_per_second)
                        / prev.decode_tokens_per_second
                        * 100.0,
                        1,
                    )
                if prev.short_ttft_ms and prev.short_ttft_ms > 0 and job.short_ttft_ms:
                    job.delta_ttft_pct = round(
                        (job.short_ttft_ms - prev.short_ttft_ms) / prev.short_ttft_ms * 100.0,
                        1,
                    )

            job.status = "completed"
            job.phase = "done"
        except asyncio.CancelledError:
            job.status = "failed"
            job.phase = "cancelled"
            job.error = "Benchmark annulé."
            raise
        except Exception as exc:
            log.error("Benchmark '%s' (%s) échoué : %s", job.job_id, job.model_id, exc)
            job.status = "failed"
            job.phase = "error"
            # Route admin : le diagnostic llama-server (sans chemin) y est utile.
            job.error = admin_load_error_message(exc)
            if pinned_mgr is not None and isinstance(exc, httpx.TransportError):
                crash = await self._crash_explanation(pinned_mgr)
                if crash is not None:
                    job.error = crash
        finally:
            if pinned_mgr is not None:
                pinned_mgr.unpin()
            job.finished_at = datetime.now(timezone.utc).isoformat()
            if self._active_job_id == job.job_id:
                self._active_job_id = None
            if self.on_finished is not None and job.status in ("completed", "failed"):
                try:
                    self.on_finished(job.to_dict())
                except Exception:  # noqa: BLE001 — la persistance ne casse pas la mesure
                    log.exception("Benchmark '%s' : persistance impossible", job.job_id)


async def crash_explanation(server_mgr: Any, *, during: str) -> str | None:
    """Message admin quand llama-server s'arrête pendant une mesure, ou None."""
    reap = getattr(server_mgr, "reap_if_crashed", None)
    if reap is None:
        return None
    for _ in range(CRASH_CONFIRM_ATTEMPTS):
        if await reap():
            break
        await asyncio.sleep(CRASH_CONFIRM_INTERVAL_SECONDS)
    code = getattr(server_mgr, "last_crash_returncode", None)
    if code is None:
        return None
    message = (
        f"llama-server s'est arrêté pendant {during} ({describe_exit(code)}) ; "
        "le modèle sera rechargé au prochain run."
    )
    # Route admin : la cause probable (qui nomme systemd) y a sa place.
    hint = exit_signal_hint(code)
    if hint:
        message += f" Cause probable : {hint}."
    diagnostic = getattr(server_mgr, "last_crash_diagnostic", None)
    if diagnostic:
        message += f" Détail llama-server : {diagnostic}"
    return message


benchmark_runner = BenchmarkRunner()
