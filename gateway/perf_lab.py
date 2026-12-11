"""
Labo de performance : mesurer une configuration contre une autre, en exclusivité.

Trois sortes d'expériences, un seul protocole :

- `baseline` : la configuration du registre, rechargée puis mesurée seule. Le
  rechargement produit aussi le relevé mémoire exact du journal ;
- `ab` : la configuration du registre (A) contre une ou plusieurs variantes
  (B…), typiquement le patch d'un constat du conseiller ;
- `autotune` : recherche par coordonnées sur les dimensions de
  `advisor/search.py`, dans un budget d'essais.

Protocole :

1. Le modèle est réservé (`LocalModelManager.reserve`) : clients refusés en
   503 + Retry-After, requêtes en cours drainées (jamais interrompues sans
   `force`), modèle déchargé.
2. Chaque essai charge sa variante (validée comme un PATCH, jamais écrite au
   registre), relève sa mémoire dans le journal de llama-server, exécute la
   MÊME charge (`perf_workload`), puis décharge. Une variante dont le plan
   mémoire calculé ne tient pas n'est pas lancée.
3. Le score suit l'objectif (`perf_workload.Objective`). Une variante ne
   « gagne » que si son gain dépasse le bruit mesuré : la demi-étendue des
   répétitions de A et de B, et 3 % au minimum.
4. La réservation est rendue dans un `finally` ; le relevé mémoire de la
   configuration du registre est restauré ; si le modèle servait avant, il est
   rechargé avec la configuration du registre.

Rien n'est appliqué automatiquement : la recommandation est un patch que
l'opérateur applique depuis la console (`PATCH /admin/models/{id}`).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

import benchmark
import load_report
import model_events
import perf_workload
from advisor import report, search
from model_registry import ModelRegistry
from server_manager import admin_load_error_message

log = logging.getLogger(__name__)

KINDS = ("baseline", "ab", "autotune")
MAX_EXPERIMENTS = 20
DEFAULT_MAX_TRIALS = 6
MAX_TRIALS = 12
MAX_VARIANTS = 4
# Gain minimal pour conclure, même quand les répétitions sont parfaitement stables.
MIN_GAIN_PCT = 3.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Trial:
    trial_id: str
    label: str
    patch: dict[str, Any]
    source: str  # baseline | manual | advisor:<constat> | search
    dimension: str | None = None
    status: str = "pending"  # pending | running | completed | failed | skipped
    phase: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    cold_start_seconds: float | None = None
    estimated_vram_gb: float | None = None
    memory: dict[str, Any] | None = None
    workload: dict[str, Any] | None = None
    score: float | None = None
    noise_pct: float | None = None
    delta_pct: float | None = None  # écart de score sur la configuration actuelle (t0)
    verdict: str | None = None  # baseline | faster | slower | same | failed | skipped
    reference: str | None = None  # essai contre lequel le verdict a été rendu

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "label": self.label,
            "patch": self.patch,
            "source": self.source,
            "dimension": self.dimension,
            "status": self.status,
            "phase": self.phase,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "cold_start_seconds": self.cold_start_seconds,
            "estimated_vram_gb": self.estimated_vram_gb,
            "memory": self.memory,
            "workload": self.workload,
            "score": round(self.score, 6) if self.score is not None else None,
            "noise_pct": self.noise_pct,
            "delta_pct": self.delta_pct,
            "verdict": self.verdict,
            "reference": self.reference,
        }


@dataclass
class Experiment:
    experiment_id: str
    model_id: str
    kind: str
    objective: perf_workload.Objective
    spec: perf_workload.WorkloadSpec
    max_trials: int
    force: bool = False
    status: str = "pending"  # pending | running | completed | failed
    phase: str = "queued"
    started_at: str = field(default_factory=_now)
    finished_at: str | None = None
    error: str | None = None
    trials: list[Trial] = field(default_factory=list)
    plan: list[dict[str, Any]] = field(default_factory=list)
    recommendation: dict[str, Any] | None = None
    was_loaded: bool | None = None
    restored: bool | None = None
    notes: list[str] = field(default_factory=list)
    llama_params: dict[str, Any] | None = None
    speculative: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "kind": self.kind,
            "objective": self.objective.to_dict(),
            "workload_spec": self.spec.to_dict(),
            "max_trials": self.max_trials,
            "status": self.status,
            "phase": self.phase,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "trials": [t.to_dict() for t in self.trials],
            "plan": self.plan,
            "recommendation": self.recommendation,
            "was_loaded": self.was_loaded,
            "restored": self.restored,
            "notes": list(self.notes),
            "llama_params": self.llama_params,
            "speculative": self.speculative,
        }


@dataclass(frozen=True)
class Variant:
    label: str
    patch: dict[str, Any]


# ── Jugement ─────────────────────────────────────────────────────────────────

def _noise_pct(objective: str, result: perf_workload.WorkloadResult) -> float:
    """Demi-étendue relative des répétitions qui portent le score de l'objectif."""
    spreads: list[float] = []
    if objective in ("decode", "latency", "throughput") and result.decode_tps:
        spreads.append(result.decode_tps.spread_pct)
    if objective in ("prefill", "latency"):
        for point in result.prefill:
            if point.get("tps"):
                spreads.append(float(point["tps"].get("spread_pct") or 0.0))
    if objective == "throughput" and result.concurrency:
        per_stream = result.concurrency.get("per_stream_tps") or {}
        spreads.append(float(per_stream.get("spread_pct") or 0.0))
    return round(max(spreads, default=0.0) / 2.0, 2)


def judge(reference: Trial, candidate: Trial) -> tuple[float | None, str]:
    """Écart du candidat sur la référence, et verdict au-delà du bruit."""
    if candidate.status != "completed" or candidate.score is None:
        return None, "failed" if candidate.status == "failed" else "skipped"
    if not reference.score:
        return None, "same"
    delta = (candidate.score - reference.score) / reference.score * 100.0
    threshold = max(MIN_GAIN_PCT, (reference.noise_pct or 0.0) + (candidate.noise_pct or 0.0))
    if delta > threshold:
        return round(delta, 1), "faster"
    if delta < -threshold:
        return round(delta, 1), "slower"
    return round(delta, 1), "same"


# ── Le labo ──────────────────────────────────────────────────────────────────

class PerfLab:
    """Une expérience à la fois, toutes modèles confondus (le GPU est partagé)."""

    def __init__(self, client_factory: Callable[[], httpx.AsyncClient] | None = None) -> None:
        self._experiments: dict[str, Experiment] = {}
        self._order: deque[str] = deque()
        self._active_task: asyncio.Task[None] | None = None
        self._active_id: str | None = None
        self._client_factory = client_factory
        self.on_finished: Callable[[dict[str, Any]], None] | None = None

    def reset(self) -> None:
        """Réinitialise l'état — réservé aux tests."""
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
        self._experiments.clear()
        self._order.clear()
        self._active_task = None
        self._active_id = None

    @property
    def is_running(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    @property
    def active_task(self) -> asyncio.Task[None] | None:
        return self._active_task

    def busy_reason(self) -> str | None:
        if not self.is_running:
            return None
        exp = self._experiments.get(self._active_id or "")
        model = f" sur '{exp.model_id}'" if exp else ""
        return (
            f"Une expérience du labo de performance est en cours{model} : "
            "attendez sa fin pour lancer une autre mesure."
        )

    def get(self, experiment_id: str) -> Experiment | None:
        return self._experiments.get(experiment_id)

    def list_for_model(self, model_id: str) -> list[dict[str, Any]]:
        return [
            self._experiments[eid].to_dict()
            for eid in reversed(self._order)
            if eid in self._experiments and self._experiments[eid].model_id == model_id
        ]

    def cancel(self, experiment_id: str) -> bool:
        task = self._active_task
        if experiment_id != self._active_id or task is None or task.done():
            return False
        task.cancel()
        return True

    async def shutdown(self, timeout: float = 10.0) -> None:
        """Arrêt de la gateway : annule l'expérience et attend la libération (borné)."""
        task = self._active_task
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.wait({task}, timeout=timeout)

    def _client(self) -> httpx.AsyncClient:
        return self._client_factory() if self._client_factory else benchmark.http_client()

    # ── Lancement ────────────────────────────────────────────────────────────

    async def start(
        self,
        model_manager: Any,
        model_id: str,
        inputs: report.Inputs,
        *,
        kind: str,
        variants: Sequence[Variant] = (),
        objective: str = "auto",
        max_trials: int = DEFAULT_MAX_TRIALS,
        force: bool = False,
        other_measure: str | None = None,
    ) -> Experiment:
        """
        Prépare l'expérience (validation complète, plan de recherche) et la lance.

        Toute erreur de préparation est levée ici, avant la réservation : une
        variante invalide (ValueError) ne coupe jamais le service du modèle.
        """
        if self.is_running:
            raise RuntimeError(self.busy_reason() or "Une expérience est déjà en cours.")
        if other_measure:
            raise RuntimeError(other_measure)
        if kind not in KINDS:
            raise ValueError(f"Type d'expérience inconnu : {kind!r}.")
        registry: ModelRegistry = model_manager.registry
        model = registry.get(model_id)
        if model is None:
            raise LookupError(f"Modèle '{model_id}' introuvable dans le registre.")
        if not model.enabled:
            raise PermissionError(f"Le modèle '{model_id}' est désactivé.")
        if kind == "ab" and not variants:
            raise ValueError("Une expérience A/B demande au moins une variante.")
        if len(variants) > MAX_VARIANTS:
            raise ValueError(f"Au plus {MAX_VARIANTS} variantes par expérience A/B.")
        max_trials = max(2, min(int(max_trials), MAX_TRIALS))

        model_dict = model.to_dict()
        base_params = dict(inputs.llama_params)
        base_spec = dict(inputs.speculative) if inputs.speculative else None
        chosen = perf_workload.choose_objective(
            objective, parallel=int(base_params.get("parallel") or 1), usage=inputs.usage,
        )

        def prepare() -> tuple[report.Replan, list[search.Dimension]]:
            # Bloquant (en-têtes GGUF, chemins de drafts) : hors boucle asyncio.
            advice = report.build(inputs)
            _, replan = report.planner(inputs)
            dims: list[search.Dimension] = []
            if kind == "autotune":
                header = advice.get("gguf") or {}
                dims = search.dimensions(
                    llama_params=base_params,
                    speculative=base_spec,
                    findings=advice.get("findings") or [],
                    objective=chosen.key,
                    unified=inputs.unified,
                    cpu_cores=int((inputs.hardware or {}).get("cpu_cores") or 8),
                    block_count=header.get("block_count"),
                )
            # Chaque variante annoncée est validée comme un PATCH avant toute
            # réservation : une erreur ici ne coupe jamais le service.
            for patch in [v.patch for v in variants] + [o.patch for d in dims for o in d.options]:
                self._definition(registry, model_id, model.vram_gb, patch, replan)
            return replan, dims

        replan, dims = await asyncio.to_thread(prepare)

        exp = Experiment(
            experiment_id=f"exp-{uuid.uuid4().hex[:10]}",
            model_id=model_id,
            kind=kind,
            objective=chosen,
            spec=perf_workload.WorkloadSpec(),  # remplacée ci-dessous
            max_trials=max_trials if kind == "autotune" else 1 + len(variants),
            force=force,
            llama_params=model_dict.get("llama_params"),
            speculative=model_dict.get("speculative"),
        )
        exp.trials.append(Trial("t0", "Configuration actuelle", {}, "baseline"))
        for i, variant in enumerate(variants, start=1):
            exp.trials.append(Trial(f"t{i}", variant.label, dict(variant.patch), "manual"))
        exp.plan = [d.to_dict() for d in dims]

        candidates = [t.patch for t in exp.trials[1:]]
        candidates += [o.patch for d in dims for o in d.options]
        configs = [base_params] + [
            search.effective(base_params, base_spec, patch)[0] for patch in candidates
        ]
        exp.spec = perf_workload.spec_for(configs, representative_prompt=chosen.prompt_tokens)
        if any(str((v.patch.get("speculative") or {}).get("type", "")).startswith("ngram") for v in variants):
            exp.notes.append(
                "Speculative n-gramme : son gain vient des passages répétés du trafic réel "
                "(code, RAG), que la charge synthétique ne contient pas. La mesure le "
                "sous-estime ; jugez-le aussi sur l'acceptation live après application."
            )
        if kind == "autotune" and not dims:
            exp.notes.append(
                "Aucune dimension à explorer pour ce modèle : seule la configuration "
                "actuelle est mesurée."
            )

        self._experiments[exp.experiment_id] = exp
        self._order.append(exp.experiment_id)
        while len(self._order) > MAX_EXPERIMENTS:
            evicted = self._order.popleft()
            if evicted != exp.experiment_id:
                self._experiments.pop(evicted, None)
        self._active_id = exp.experiment_id
        self._active_task = asyncio.create_task(
            self._execute(model_manager, exp, replan, dims, base_params, base_spec),
            name=f"perf-lab-{exp.experiment_id}",
        )
        return exp

    @staticmethod
    def _definition(
        registry: ModelRegistry,
        model_id: str,
        declared_vram: float,
        patch: Mapping[str, Any],
        replan: report.Replan,
    ) -> tuple[Any, Any]:
        """Définition d'essai validée et plan mémoire de la variante."""
        plan = replan(patch) if patch else replan({})
        vram = declared_vram
        if plan is not None:
            # Réservation VRAM de l'essai : au moins le plan de la variante, sans
            # dépasser le budget d'un modèle (refus de l'ordonnanceur sinon).
            vram = max(declared_vram, plan.recommended_vram_gb())
            vram = round(min(vram, max(declared_vram, plan.budget_gb)), 1)
        kwargs: dict[str, Any] = {"llama_params": patch.get("llama_params"), "vram_gb": vram}
        if "speculative" in patch:
            kwargs["speculative"] = patch["speculative"]
        definition = registry.trial_definition(model_id, **kwargs)
        return definition, plan

    # ── Exécution ────────────────────────────────────────────────────────────

    async def _execute(
        self,
        model_manager: Any,
        exp: Experiment,
        replan: report.Replan,
        dims: Sequence[search.Dimension],
        base_params: Mapping[str, Any],
        base_spec: Mapping[str, Any] | None,
    ) -> None:
        model_events.set_load_source("lab")
        token = object()
        reserved = False
        cancelled = False
        before = load_report.latest(exp.model_id)
        baseline_report: load_report.StoredReport | None = None
        exp.status = "running"
        try:
            exp.phase = "reserving"
            exp.was_loaded = await model_manager.reserve(exp.model_id, token, force=exp.force)
            reserved = True

            baseline = exp.trials[0]
            await self._run_trial(model_manager, exp, baseline, token, replan)
            if baseline.status != "completed":
                raise RuntimeError(
                    f"La configuration actuelle n'a pas pu être mesurée : {baseline.error}"
                )
            baseline.verdict = "baseline"
            baseline.delta_pct = 0.0
            stored = load_report.latest(exp.model_id)
            if stored is not None and stored.llama_params == exp.llama_params:
                baseline_report = stored

            if exp.kind == "autotune":
                await self._autotune(model_manager, exp, token, replan, dims, base_params, base_spec)
            else:
                for trial in exp.trials[1:]:
                    await self._run_trial(model_manager, exp, trial, token, replan)
                    trial.delta_pct, trial.verdict = judge(baseline, trial)
                    trial.reference = baseline.trial_id
                self._recommend_best(exp)

            exp.status = "completed"
            exp.phase = "done"
        except asyncio.CancelledError:
            cancelled = True
            exp.status = "failed"
            exp.phase = "cancelled"
            exp.error = "Expérience annulée."
            raise
        except Exception as exc:  # noqa: BLE001 — l'expérience rapporte, le service survit
            log.error("Expérience '%s' (%s) échouée : %s", exp.experiment_id, exp.model_id, exc)
            exp.status = "failed"
            exp.phase = "error"
            exp.error = admin_load_error_message(exc)
        finally:
            for trial in exp.trials:
                if trial.status in ("pending", "running"):
                    trial.status = "skipped" if trial.status == "pending" else "failed"
                    trial.verdict = trial.verdict or trial.status
            if reserved:
                exp.phase = "restoring" if exp.status != "failed" else exp.phase
                try:
                    await asyncio.shield(model_manager.release(exp.model_id, token))
                except Exception:  # noqa: BLE001
                    log.exception("Expérience '%s' : libération du modèle en échec", exp.experiment_id)
                # Le relevé mémoire affiché est celui de la configuration du
                # registre, jamais celui du dernier essai.
                keep = baseline_report or before
                if keep is not None:
                    load_report.remember(
                        exp.model_id, keep.report, llama_params=keep.llama_params,
                        speculative=keep.speculative, measured_at=keep.measured_at,
                    )
                else:
                    load_report.forget(exp.model_id)
                if exp.was_loaded and not cancelled:
                    try:
                        await model_manager.ensure_model_loaded(exp.model_id)
                        exp.restored = True
                    except Exception as exc:  # noqa: BLE001
                        exp.restored = False
                        exp.notes.append(
                            "Le modèle n'a pas pu être rechargé après la mesure : "
                            f"{admin_load_error_message(exc)}"
                        )
                if exp.status == "completed":
                    exp.phase = "done"
            exp.finished_at = _now()
            if self._active_id == exp.experiment_id:
                self._active_id = None
            if self.on_finished is not None:
                try:
                    self.on_finished(exp.to_dict())
                except Exception:  # noqa: BLE001
                    log.exception("Expérience '%s' : persistance impossible", exp.experiment_id)

    async def _run_trial(
        self,
        model_manager: Any,
        exp: Experiment,
        trial: Trial,
        token: object,
        replan: report.Replan,
    ) -> None:
        registry: ModelRegistry = model_manager.registry
        model = registry.get(exp.model_id)
        if model is None:
            raise RuntimeError(f"Modèle '{exp.model_id}' retiré du registre pendant la mesure.")
        exp.phase = f"trial:{trial.trial_id}"
        trial.started_at = _now()
        try:
            definition, plan = self._definition(
                registry, exp.model_id, model.vram_gb, trial.patch, replan,
            )
        except (KeyError, ValueError) as exc:
            trial.status, trial.verdict, trial.error = "skipped", "skipped", str(exc)
            trial.finished_at = _now()
            return
        trial.estimated_vram_gb = definition.vram_gb
        if trial.patch and plan is not None and not plan.fits:
            trial.status, trial.verdict = "skipped", "skipped"
            trial.error = (
                f"Ne tient pas en mémoire (calculé : {plan.footprint_gb:.1f} Go pour "
                f"{plan.budget_gb:.1f} Go de budget) : essai non lancé."
            )
            trial.finished_at = _now()
            return

        trial.status = "running"
        trial.phase = "loading"
        server = None
        try:
            t0 = time.monotonic()
            server = await model_manager.load_trial(exp.model_id, token, definition)
            elapsed = round(time.monotonic() - t0, 2)
            trial.cold_start_seconds = getattr(server, "last_load_seconds", None) or elapsed
            server.pin()
            try:
                def on_phase(name: str) -> None:
                    trial.phase = name

                async with self._client() as client:
                    result = await perf_workload.run(client, server, exp.spec, on_phase=on_phase)
            finally:
                server.unpin()
            trial.workload = result.to_dict()
            trial.score = exp.objective.score(result)
            trial.noise_pct = _noise_pct(exp.objective.key, result)
            trial.memory = benchmark.memory_summary(
                exp.model_id, definition.to_dict().get("llama_params"),
            )
            if trial.score is None:
                raise RuntimeError("La mesure n'a pas produit le chiffre de l'objectif.")
            trial.status = "completed"
        except asyncio.CancelledError:
            trial.status = "failed"
            trial.error = "Essai interrompu."
            raise
        except Exception as exc:  # noqa: BLE001 — un essai raté n'arrête pas l'expérience
            trial.status, trial.verdict = "failed", "failed"
            trial.error = admin_load_error_message(exc)
            if server is not None and isinstance(exc, httpx.TransportError):
                crash = await benchmark.crash_explanation(server, during="l'essai")
                if crash:
                    trial.error = crash
            log.warning("Essai '%s' de '%s' échoué : %s", trial.label, exp.model_id, trial.error)
        finally:
            trial.phase = None
            trial.finished_at = _now()
            try:
                await model_manager.end_trial(exp.model_id, token)
            except RuntimeError:
                pass

    async def _autotune(
        self,
        model_manager: Any,
        exp: Experiment,
        token: object,
        replan: report.Replan,
        dims: Sequence[search.Dimension],
        base_params: Mapping[str, Any],
        base_spec: Mapping[str, Any] | None,
    ) -> None:
        baseline = exp.trials[0]
        current = baseline
        current_patch: dict[str, Any] = {}
        measured: list[tuple[dict[str, Any], dict[str, Any] | None]] = [
            search.effective(base_params, base_spec, {})
        ]
        budget = exp.max_trials - 1
        exhausted = False
        # Libellés des options retenues : la recommandation les nomme toutes.
        chosen: list[str] = []
        option_of: dict[str, str] = {}
        for dim in dims:
            best: Trial | None = None
            for option in dim.options:
                if budget <= 0:
                    exhausted = True
                    break
                patch = search.merge(current_patch, option.patch)
                config = search.effective(base_params, base_spec, patch)
                if config in measured:
                    continue
                measured.append(config)
                trial = Trial(
                    f"t{len(exp.trials)}", f"{dim.label} : {option.label}", patch,
                    option.source, dimension=dim.key,
                )
                exp.trials.append(trial)
                option_of[trial.trial_id] = option.label
                await self._run_trial(model_manager, exp, trial, token, replan)
                if trial.status == "skipped":
                    continue
                budget -= 1
                trial.delta_pct, _ = judge(baseline, trial)
                _, trial.verdict = judge(current, trial)
                trial.reference = current.trial_id
                if trial.verdict == "faster" and (best is None or (trial.score or 0) > (best.score or 0)):
                    best = trial
            if best is not None:
                current, current_patch = best, best.patch
                chosen.append(option_of[best.trial_id])
            if exhausted:
                exp.notes.append(
                    f"Budget de {exp.max_trials} essais atteint : dimensions restantes non "
                    "explorées (relancez avec un budget plus grand)."
                )
                break
        self._recommend(exp, current, label=" + ".join(chosen) or None)

    def _recommend_best(self, exp: Experiment) -> None:
        winners = [t for t in exp.trials[1:] if t.verdict == "faster"]
        if winners:
            self._recommend(exp, max(winners, key=lambda t: t.score or 0.0))
        else:
            self._recommend(exp, exp.trials[0])

    @staticmethod
    def _recommend(exp: Experiment, trial: Trial, *, label: str | None = None) -> None:
        baseline = exp.trials[0]
        if trial is baseline or not trial.patch:
            exp.recommendation = None
            if exp.kind != "baseline":
                exp.notes.append(
                    "Aucune variante ne bat la configuration actuelle au-delà du bruit de "
                    "mesure : la configuration actuelle est conservée."
                )
            return
        gain, _ = judge(baseline, trial)
        patch = dict(trial.patch)
        if trial.estimated_vram_gb is not None and exp.trials and baseline.estimated_vram_gb:
            if trial.estimated_vram_gb > baseline.estimated_vram_gb:
                patch["vram_gb"] = trial.estimated_vram_gb
        exp.recommendation = {
            "trial_id": trial.trial_id,
            "label": label or trial.label,
            "patch": patch,
            "gain_pct": gain,
        }


perf_lab = PerfLab()
benchmark.benchmark_runner.exclusive_check = perf_lab.busy_reason
