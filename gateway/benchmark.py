"""
Benchmark & Calibration 1-clic pour l'interface d'administration EVARuntime.

Exécute un job asynchrone borné contre le ``llama-server`` réel (mode local) :
  1. Charge le modèle si nécessaire et mesure le cold-start ;
  2. Épingle le modèle (`pin()`/`unpin()` dans un `finally`) pendant toute la
     mesure afin qu'aucune éviction LRU ne puisse survenir ;
  3. Envoie deux requêtes synthétiques déterministes (aucune donnée utilisateur,
     aucun prompt libre persisté) :
       - Passe courte (~64 tokens prompt → 128 tokens générés) : TTFT + decode tok/s ;
       - Passe contexte (~1 500 tokens prompt → 64 tokens générés) : prefill tok/s + pic VRAM ;
  4. Sonde la VRAM GPU réelle via `gpu_inventory.probe_gpu_memory()` et lit
     `/metrics` de llama-server (taux d'acceptation speculative si exposé) ;
  5. Propose un `recommended_vram_gb` (pic mesuré + 10 % de marge) et calcule le
     delta par rapport au benchmark précédent du même modèle.

Invariants :
- Un seul benchmark actif à la fois (évite de fausser les mesures ou saturer le GPU).
- Historique borné en mémoire (`MAX_JOBS = 30`) : aucune croissance illimitée.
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
from metrics import _parse_prometheus
from server_manager import admin_load_error_message, describe_exit, exit_signal_hint

log = logging.getLogger(__name__)

MAX_JOBS = 30
CALIBRATION_SAFETY_MARGIN = 0.10
# Après une coupure de connexion : délai laissé à llama-server pour finir de
# s'arrêter avant de conclure à un crash (10 × 0,1 s).
CRASH_CONFIRM_ATTEMPTS = 10
CRASH_CONFIRM_INTERVAL_SECONDS = 0.1

# Prompts synthétiques déterministes : zéro donnée personnelle, zéro prompt libre.
_SHORT_PROMPT = (
    "Explain in a clear, structured list the five key steps of how a GPU executes "
    "matrix multiplication for transformer inference."
)
_LONG_CONTEXT_BLOCK = (
    "EVARuntime telemetry block: latency, KV cache occupancy, memory bandwidth, "
    "speculative decoding verification, continuous batching slots, and deterministic "
    "VRAM budgeting across local and clustered GPU hosts. "
)


def _build_long_prompt(target_words: int = 900) -> str:
    repeats = max(1, target_words // len(_LONG_CONTEXT_BLOCK.split()))
    body = (_LONG_CONTEXT_BLOCK * repeats).strip()
    return (
        f"Context summary reference:\n{body}\n\n"
        "Based strictly on the text above, list three monitored metrics in one short paragraph."
    )


@dataclass
class BenchmarkJob:
    job_id: str
    model_id: str
    status: str = "pending"  # pending | running | completed | failed
    phase: str = "queued"
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None
    error: str | None = None
    # Résultats mesurés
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
            "delta_decode_pct": self.delta_decode_pct,
            "delta_ttft_pct": self.delta_ttft_pct,
            "llama_params": self.llama_params,
            "speculative": self.speculative,
        }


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

    def _new_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=5.0),
            trust_env=False,
        )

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

    def start(self, model_manager: Any, model_id: str) -> BenchmarkJob:
        if self.is_running:
            raise RuntimeError(
                f"Un benchmark est déjà en cours (job {self._active_job_id}). "
                "Attendez sa fin avant d'en lancer un autre."
            )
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
        self._jobs[job_id] = job
        self._order.append(job_id)
        while len(self._order) > MAX_JOBS:
            evicted = self._order.popleft()
            if evicted != self._active_job_id:
                self._jobs.pop(evicted, None)

        self._active_job_id = job_id
        self._active_task = asyncio.create_task(
            self._execute(model_manager, job), name=f"benchmark-{job_id}"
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

    async def _run_pass(
        self,
        client: httpx.AsyncClient,
        server_mgr: Any,
        prompt: str,
        max_tokens: int,
    ) -> dict[str, Any]:
        """Exécute une passe streaming SSE pour mesurer TTFT et débit réels."""
        url = server_mgr.llama_url("/v1/chat/completions")
        payload = {
            "model": server_mgr.model.id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            # Les prompts sont identiques d'un run à l'autre : sans ceci, le
            # cache de prompt de llama-server resservirait tout le préfixe dès
            # le 2e run (1 token recalculé sur ~900) et le prefill/TTFT mesurés
            # n'auraient plus de sens (−98 % affiché à tort).
            "cache_prompt": False,
        }
        headers = {**server_mgr.auth_headers(), "Content-Type": "application/json"}
        t0 = time.monotonic()
        first_token_at: float | None = None
        chunks_seen = 0
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        timings: dict[str, Any] = {}

        import json

        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")[:300]
                raise RuntimeError(
                    f"llama-server a renvoyé HTTP {resp.status_code} pendant le benchmark : {body}"
                )
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except ValueError:
                    continue
                if "usage" in obj and isinstance(obj["usage"], dict):
                    pt = obj["usage"].get("prompt_tokens")
                    ct = obj["usage"].get("completion_tokens")
                    if isinstance(pt, int):
                        prompt_tokens = pt
                    if isinstance(ct, int):
                        completion_tokens = ct
                if "timings" in obj and isinstance(obj["timings"], dict):
                    timings = obj["timings"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                        chunks_seen += 1

        elapsed = max(0.001, time.monotonic() - t0)
        ttft_ms = round(((first_token_at - t0) if first_token_at else elapsed) * 1000.0, 1)
        gen_time = max(0.001, elapsed - ((first_token_at - t0) if first_token_at else 0.0))
        effective_completion = completion_tokens if completion_tokens is not None else chunks_seen

        # Préférer les timings précis de llama-server lorsqu'ils sont présents
        decode_tps = timings.get("predicted_per_second")
        if not isinstance(decode_tps, (int, float)) or decode_tps <= 0:
            decode_tps = (effective_completion / gen_time) if effective_completion > 0 else 0.0
        prefill_tps = timings.get("prompt_per_second")
        if not isinstance(prefill_tps, (int, float)) or prefill_tps <= 0:
            if prompt_tokens and ttft_ms > 0:
                prefill_tps = prompt_tokens / (ttft_ms / 1000.0)
            else:
                prefill_tps = None

        return {
            "ttft_ms": ttft_ms,
            "decode_tps": round(float(decode_tps), 1) if decode_tps else None,
            "prefill_tps": round(float(prefill_tps), 1) if prefill_tps else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": effective_completion,
        }

    async def _read_speculative_ratio(
        self, client: httpx.AsyncClient, server_mgr: Any
    ) -> float | None:
        try:
            resp = await client.get(
                server_mgr.llama_url("/metrics"),
                headers=server_mgr.auth_headers(),
            )
            if resp.status_code != 200:
                return None
            raw = _parse_prometheus(resp.text)
            drafted = (
                raw.get("llamacpp:n_tokens_drafted_total")
                or raw.get("llamacpp:speculative_draft_tokens_total")
            )
            accepted = (
                raw.get("llamacpp:n_tokens_drafted_accepted_total")
                or raw.get("llamacpp:speculative_accepted_tokens_total")
            )
            if drafted and drafted > 0 and accepted is not None:
                return round(min(1.0, max(0.0, accepted / drafted)), 3)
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
            f"llama-server s'est arrêté pendant le benchmark ({describe_exit(code)}) ; "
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

    async def _execute(self, model_manager: Any, job: BenchmarkJob) -> None:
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

            async with self._new_client() as client:
                job.phase = "short_pass"
                short_res = await self._run_pass(client, server_mgr, _SHORT_PROMPT, max_tokens=128)
                job.short_ttft_ms = short_res["ttft_ms"]
                job.decode_tokens_per_second = short_res["decode_tps"]

                v2 = await self._probe_vram_gb()
                if v2 is not None:
                    vram_peaks.append(v2)

                # Passe contexte long uniquement si le modèle n'est pas minuscule en ctx
                ctx_size = getattr(server_mgr.model.llama_params, "ctx_size", 4096)
                if ctx_size >= 2048:
                    job.phase = "long_pass"
                    target_words = 900 if ctx_size >= 4096 else 400
                    long_res = await self._run_pass(
                        client, server_mgr, _build_long_prompt(target_words), max_tokens=64
                    )
                    job.long_ttft_ms = long_res["ttft_ms"]
                    job.prefill_tokens_per_second = long_res["prefill_tps"]
                    job.prompt_tokens_measured = long_res["prompt_tokens"]
                    job.completion_tokens_measured = (
                        (short_res["completion_tokens"] or 0) + (long_res["completion_tokens"] or 0)
                    )
                else:
                    job.prefill_tokens_per_second = short_res["prefill_tps"]
                    job.prompt_tokens_measured = short_res["prompt_tokens"]
                    job.completion_tokens_measured = short_res["completion_tokens"]

                v3 = await self._probe_vram_gb()
                if v3 is not None:
                    vram_peaks.append(v3)

                job.speculative_acceptance_ratio = await self._read_speculative_ratio(
                    client, server_mgr
                )

            if vram_peaks:
                peak = max(vram_peaks)
                job.vram_peak_gb = round(peak, 2)
                job.recommended_vram_gb = round(
                    math.ceil(peak * (1.0 + CALIBRATION_SAFETY_MARGIN) * 10) / 10, 1
                )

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


benchmark_runner = BenchmarkRunner()
