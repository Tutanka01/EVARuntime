"""
Labo de performance : charge de mesure, espace de recherche, jugement au-delà
du bruit et expériences complètes (A/B, auto-tune) contre un faux llama-server.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

import load_report
import perf_lab
import perf_workload
from advisor import report, search
from advisor.usage import UsageProfile
from model_manager import ModelBusyError
from model_registry import ModelRegistry
from tests.fake_llama import FakeLlama, FakeServerMgr, Rates
from tests.gguf_factory import Spec, vocab
from tuning import detect_hardware_profile

_MIB = 1024 * 1024
MODEL = "lab-8b"


# ── Charge de mesure (perf_workload) ──────────────────────────────────────────

def test_texte_synthetique_deterministe() -> None:
    a = perf_workload.synthetic_text(200)
    assert a == perf_workload.synthetic_text(200)
    assert len(a.split()) == 200
    assert a != perf_workload.synthetic_text(200, seed=7)


def test_tailles_de_prefill_bornees_par_le_contexte_d_un_slot() -> None:
    # 8192 / 4 slots = 2048 par requête : la taille représentative est rognée.
    spec = perf_workload.spec_for(
        [{"ctx_size": 8192, "parallel": 4}], representative_prompt=9000,
    )
    assert spec.prefill_sizes[0] == 512
    assert max(spec.prefill_sizes) <= 2048 - 64
    assert spec.concurrency == 4


def test_charge_commune_au_plus_petit_contexte_et_au_plus_de_slots() -> None:
    spec = perf_workload.spec_for(
        [{"ctx_size": 32768, "parallel": 1}, {"ctx_size": 32768, "parallel": 8}],
        representative_prompt=3000,
    )
    assert spec.prefill_sizes == (512, 3000)
    # 8 slots dans une des variantes : c'est la concurrence mesurée pour toutes.
    assert spec.concurrency == 8


def test_un_seul_slot_ne_mesure_pas_la_concurrence() -> None:
    assert perf_workload.spec_for([{"ctx_size": 4096, "parallel": 1}]).concurrency == 1


def test_statistiques_ignorent_les_valeurs_absentes() -> None:
    s = perf_workload.stat([100.0, None, 90.0, 110.0, 0.0])
    assert s is not None
    assert (s.median, s.min, s.max, s.n) == (100.0, 90.0, 110.0, 3)
    assert s.spread_pct == pytest.approx(20.0)
    assert perf_workload.stat([None, 0.0]) is None


def _usage(requests: int, p95_concurrency: float, prompt: int = 3000) -> UsageProfile:
    return UsageProfile(
        window_hours=168, requests=requests, errors=0, peak_concurrency=4,
        p95_concurrency=p95_concurrency, p50_prompt_tokens=prompt, p95_prompt_tokens=prompt * 2,
        p95_completion_tokens=600, max_total_tokens=9000, generation_share=0.5,
    )


def test_objectif_auto_suit_le_trafic() -> None:
    concurrent = perf_workload.choose_objective("auto", parallel=4, usage=_usage(500, 3.0))
    assert concurrent.key == "throughput"
    solo = perf_workload.choose_objective("auto", parallel=4, usage=_usage(500, 1.0))
    assert (solo.key, solo.prompt_tokens, solo.completion_tokens) == ("latency", 3000, 300)
    # Trafic trop maigre : requête type par défaut.
    rare = perf_workload.choose_objective("auto", parallel=4, usage=_usage(3, 3.0))
    assert (rare.key, rare.prompt_tokens) == ("latency", 1024)
    assert perf_workload.choose_objective("decode", parallel=1).key == "decode"


def test_score_latence_combine_prefill_et_generation() -> None:
    spec = perf_workload.WorkloadSpec()
    result = perf_workload.WorkloadResult(
        spec=spec,
        decode_tps=perf_workload.Stat(50.0, 50.0, 50.0, 3),
        prefill=[{"tokens": 1000, "tps": {"median": 1000.0}}],
    )
    objective = perf_workload.Objective("latency", prompt_tokens=1000, completion_tokens=100)
    # 1000/1000 + 100/50 = 3 s par requête type.
    assert objective.score(result) == pytest.approx(1 / 3)
    assert perf_workload.Objective("decode").score(result) == 50.0


# ── Jugement ─────────────────────────────────────────────────────────────────

def _trial(score: float | None, noise: float = 0.0, status: str = "completed") -> perf_lab.Trial:
    t = perf_lab.Trial("t", "x", {}, "manual", status=status)
    t.score, t.noise_pct = score, noise
    return t


def test_un_gain_dans_le_bruit_n_est_pas_un_gain() -> None:
    ref = _trial(100.0, noise=2.0)
    assert perf_lab.judge(ref, _trial(102.5)) == (2.5, "same")
    # Bruit cumulé 2 + 3 = 5 % : 4 % ne suffit pas, 6 % oui.
    assert perf_lab.judge(ref, _trial(104.0, noise=3.0))[1] == "same"
    assert perf_lab.judge(ref, _trial(106.0, noise=3.0)) == (6.0, "faster")
    assert perf_lab.judge(ref, _trial(90.0)) == (-10.0, "slower")
    assert perf_lab.judge(ref, _trial(None, status="failed")) == (None, "failed")


# ── Espace de recherche ──────────────────────────────────────────────────────

_PARAMS = {
    "ctx_size": 8192, "parallel": 2, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
    "flash_attn": True, "ubatch_size": 512, "batch_size": 2048, "threads": 8,
    "n_gpu_layers": 999, "cpu_moe": False, "n_cpu_moe": None,
}


def _dims(**overrides: Any) -> dict[str, search.Dimension]:
    kwargs: dict[str, Any] = {
        "llama_params": _PARAMS, "speculative": None, "findings": [],
        "objective": "latency", "unified": False, "cpu_cores": 16, "block_count": 36,
    }
    kwargs.update(overrides)
    return {d.key: d for d in search.dimensions(**kwargs)}


def test_recherche_sans_speculative_ni_travail_cpu() -> None:
    dims = _dims()
    assert list(dims) == ["kv_cache", "batch"]
    assert [o.label for o in dims["kv_cache"].options] == ["cache KV f16"]
    assert [o.patch["llama_params"]["ubatch_size"] for o in dims["batch"].options] == [1024, 2048]
    # Le cache V quantisé impose Flash Attention : rien à mesurer.
    assert "flash_attn" not in dims


def test_objectif_decode_ne_mesure_pas_le_batch() -> None:
    assert "batch" not in _dims(objective="decode")


def test_speculative_longueurs_de_draft_et_desactivation() -> None:
    spec = {"type": "draft", "draft_path": "/m/d.gguf", "draft_max": 16, "draft_min": 0}
    dims = _dims(speculative=spec)
    assert list(dims)[0] == "speculative"
    labels = [o.label for o in dims["speculative"].options]
    assert labels == ["draft_max 4", "draft_max 8", "speculative désactivé"]
    assert "speculative" not in _dims(speculative=spec, objective="prefill")


def test_threads_seulement_si_le_cpu_calcule() -> None:
    assert "threads" not in _dims()
    dims = _dims(llama_params={**_PARAMS, "n_cpu_moe": 20})
    assert [o.label for o in dims["threads"].options] == ["16 threads"]
    assert "threads" not in _dims(llama_params={**_PARAMS, "n_cpu_moe": 20}, unified=True)


def test_constats_du_conseiller_qui_ne_tiennent_pas_sont_ecartes() -> None:
    patch = {"llama_params": {"cache_type_k": "f16", "cache_type_v": "f16"}, "vram_gb": 9.0}
    findings = [
        {"id": "memory.kv_quant", "title": "Cache KV pleine précision", "patch": patch,
         "fits_after": True},
        {"id": "throughput.prompt_batch", "title": "Batch", "fits_after": False,
         "patch": {"llama_params": {"ubatch_size": 4096}}},
    ]
    dims = _dims(findings=findings)
    kv = dims["kv_cache"].options
    # Même patch que l'option de recherche : une seule entrée, celle du conseiller,
    # sans la réservation VRAM (que le labo calcule lui-même).
    assert [(o.label, o.source) for o in kv] == [("Cache KV pleine précision", "advisor:memory.kv_quant")]
    assert kv[0].patch == {"llama_params": {"cache_type_k": "f16", "cache_type_v": "f16"}}
    assert all(o.patch["llama_params"]["ubatch_size"] != 4096 for o in dims["batch"].options)


# ── Expériences complètes ────────────────────────────────────────────────────

class LabManager:
    """Le contrat de `LocalModelManager` que le labo utilise, journalisé."""

    def __init__(self, registry: ModelRegistry, *, loaded: bool = True) -> None:
        self.registry = registry
        self.loaded = loaded
        self.events: list[str] = []
        self.current: Any = None
        self.token: object | None = None
        self.servers: list[FakeServerMgr] = []
        self.reserve_error: Exception | None = None
        self.load_hook: Callable[[int], Any] | None = None

    def is_model_loaded(self, model_id: str) -> bool:
        return self.loaded

    def is_reserved(self, model_id: str) -> bool:
        return self.token is not None

    async def reserve(self, model_id: str, token: object, *, force: bool = False) -> bool:
        self.events.append("reserve")
        if self.reserve_error is not None:
            raise self.reserve_error
        self.token = token
        was, self.loaded = self.loaded, False
        return was

    async def load_trial(self, model_id: str, token: object, definition: Any) -> FakeServerMgr:
        assert token is self.token
        self.events.append("load_trial")
        if self.load_hook is not None:
            await self.load_hook(sum(e == "load_trial" for e in self.events))
        self.current = definition
        # Comme ServerManager : le relevé du journal porte la config chargée.
        d = definition.to_dict()
        load_report.remember(
            model_id, {"device_total_mib": 6000.0 + len(self.servers)},
            llama_params=d.get("llama_params"), speculative=d.get("speculative"),
            measured_at=datetime.now(timezone.utc).isoformat(),
        )
        server = FakeServerMgr(definition)
        self.servers.append(server)
        return server

    async def end_trial(self, model_id: str, token: object) -> None:
        self.events.append("end_trial")
        self.current = None

    async def release(self, model_id: str, token: object) -> None:
        self.events.append("release")
        self.token = None

    async def ensure_model_loaded(self, model_id: str) -> None:
        self.events.append("ensure_loaded")
        self.loaded = True


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    allowed = tmp_path / "models"
    target = Spec(name="Lab 8B", tokens=vocab(300), pad_to=64 * _MIB).write(allowed, "lab-8b.gguf")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        f"  - id: \"{MODEL}\"\n"
        f"    path: \"{target}\"\n"
        "    vram_gb: 6.0\n"
        "    enabled: true\n"
        "    capabilities:\n"
        "      - text_generation\n"
        "    llama_params:\n"
        "      ctx_size: 8192\n"
        "      parallel: 2\n"
        "      ubatch_size: 512\n"
        "      batch_size: 2048\n"
        "      cache_type_k: q8_0\n"
        "      cache_type_v: q8_0\n",
        encoding="utf-8",
    )
    load_report.forget(MODEL)
    yield ModelRegistry(config_path=cfg, allowed_model_dirs=[str(allowed)])
    load_report.forget(MODEL)


def _inputs(registry: ModelRegistry, *, budget: float = 20.0) -> report.Inputs:
    model = registry.get(MODEL)
    hw = detect_hardware_profile(total_vram_gb=24.0, budget_net_gb=budget, gpu_measurement=None)
    return report.Inputs(
        model_id=MODEL, path=Path(model.path), vram_gb=model.vram_gb,
        llama_params=asdict(model.llama_params), speculative=None, budget_gb=budget,
        unified=False, hardware=hw.to_dict(), ram_total_gb=64.0, loaded=True,
    )


def _lab(manager: LabManager, rates: Callable[[Any], Rates]) -> tuple[perf_lab.PerfLab, FakeLlama]:
    fake = FakeLlama(rates_for=lambda _request: rates(manager.current.llama_params))
    return perf_lab.PerfLab(client_factory=fake.client), fake


async def _finish(lab: perf_lab.PerfLab) -> None:
    task = lab.active_task
    assert task is not None
    await asyncio.wait({task}, timeout=30)
    assert task.done()


@pytest.mark.anyio
async def test_ab_recommande_la_variante_plus_rapide_sans_toucher_au_registre(
    registry, tmp_path,
) -> None:
    manager = LabManager(registry)
    yaml_before = (tmp_path / "models.yaml").read_bytes()
    lab, fake = _lab(manager, lambda p: Rates(decode_tps=100.0 if p.cache_type_k == "f16" else 80.0))
    finished: list[dict] = []
    lab.on_finished = finished.append
    f16 = {"llama_params": {"cache_type_k": "f16", "cache_type_v": "f16"}}

    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="ab",
        variants=[perf_lab.Variant("Cache KV f16", f16)], objective="decode",
    )
    assert lab.busy_reason() and MODEL in lab.busy_reason()
    await _finish(lab)

    assert exp.status == "completed", exp.error
    base, variant = exp.trials
    assert (base.verdict, base.delta_pct) == ("baseline", 0.0)
    assert (variant.verdict, variant.delta_pct, variant.reference) == ("faster", 25.0, "t0")
    assert exp.recommendation is not None
    assert exp.recommendation["patch"]["llama_params"] == f16["llama_params"]
    assert exp.recommendation["gain_pct"] == 25.0
    # Protocole : réservation, deux essais isolés, libération, rechargement.
    assert manager.events == [
        "reserve", "load_trial", "end_trial", "load_trial", "end_trial", "release", "ensure_loaded",
    ]
    assert exp.was_loaded is True and exp.restored is True
    assert all(s.pins == ["pin", "unpin"] for s in manager.servers)
    # La même charge pour A et B, sans cache de prompt.
    assert all(p.get("cache_prompt") is False for p in fake.chat_payloads)
    # Rien d'écrit : registre et fichier intacts, relevé mémoire de la config du registre.
    assert (tmp_path / "models.yaml").read_bytes() == yaml_before
    assert registry.get(MODEL).llama_params.cache_type_k == "q8_0"
    assert load_report.latest(MODEL).llama_params["cache_type_k"] == "q8_0"
    assert finished and finished[0]["experiment_id"] == exp.experiment_id
    assert lab.busy_reason() is None


@pytest.mark.anyio
async def test_ab_sans_gain_au_dela_du_bruit_garde_la_configuration(registry) -> None:
    manager = LabManager(registry, loaded=False)
    lab, _ = _lab(manager, lambda p: Rates(decode_tps=81.0 if p.cache_type_k == "f16" else 80.0))
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="ab", objective="decode",
        variants=[perf_lab.Variant("f16", {"llama_params": {"cache_type_k": "f16"}})],
    )
    await _finish(lab)
    assert exp.trials[1].verdict == "same"
    assert exp.recommendation is None
    assert any("au-delà du bruit" in n for n in exp.notes)
    # Le modèle ne servait pas : il n'est pas rechargé.
    assert "ensure_loaded" not in manager.events and exp.restored is None


@pytest.mark.anyio
async def test_ngram_mesure_avec_reserve(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    ngram = {"speculative": {"type": "ngram-mod", "ngram_n": 24, "draft_min": 48, "draft_max": 64}}
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="ab", objective="decode",
        variants=[perf_lab.Variant("ngram-mod", ngram)],
    )
    await _finish(lab)
    assert exp.status == "completed", exp.error
    assert any("n-gramme" in n for n in exp.notes)
    # La variante a bien été chargée avec son speculative.
    assert manager.servers[1].model.speculative is not None


@pytest.mark.anyio
async def test_variante_qui_ne_tient_pas_en_memoire_n_est_pas_lancee(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    huge = {"llama_params": {"ctx_size": 131072, "cache_type_k": "f16", "cache_type_v": "f16"}}
    exp = await lab.start(
        manager, MODEL, _inputs(registry, budget=4.0), kind="ab", objective="decode",
        variants=[perf_lab.Variant("Contexte 128k", huge)],
    )
    await _finish(lab)
    assert exp.status == "completed"
    assert exp.trials[1].status == "skipped"
    assert "Ne tient pas en mémoire" in exp.trials[1].error
    assert manager.events.count("load_trial") == 1


@pytest.mark.anyio
async def test_variante_invalide_refusee_avant_toute_reservation(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    with pytest.raises(ValueError):
        await lab.start(
            manager, MODEL, _inputs(registry), kind="ab",
            variants=[perf_lab.Variant("?", {"llama_params": {"not_a_param": 1}})],
        )
    with pytest.raises(ValueError):
        await lab.start(manager, MODEL, _inputs(registry), kind="ab")
    with pytest.raises(RuntimeError):
        await lab.start(manager, MODEL, _inputs(registry), kind="baseline", other_measure="occupé")
    assert manager.events == [] and lab.active_task is None


@pytest.mark.anyio
async def test_autotune_retient_le_meilleur_de_chaque_dimension(registry) -> None:
    manager = LabManager(registry)
    prefill = {512: 1500.0, 1024: 2000.0, 2048: 2400.0}
    lab, _ = _lab(manager, lambda p: Rates(decode_tps=80.0, prefill_tps=prefill[p.ubatch_size]))
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="prefill", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    assert {d["key"] for d in exp.plan} >= {"kv_cache", "batch"}
    by_size = {
        t.patch["llama_params"]["ubatch_size"]: t for t in exp.trials
        if t.dimension == "batch"
    }
    assert by_size[1024].verdict == by_size[2048].verdict == "faster"
    assert exp.recommendation is not None
    assert exp.recommendation["patch"]["llama_params"]["ubatch_size"] == 2048
    assert exp.recommendation["gain_pct"] == 60.0
    # Chaque configuration n'est mesurée qu'une fois.
    configs = [search.effective(_PARAMS, None, t.patch) for t in exp.trials]
    assert len(configs) == len({repr(c) for c in configs})


@pytest.mark.anyio
async def test_autotune_combine_les_gains_de_plusieurs_dimensions(registry) -> None:
    manager = LabManager(registry)

    def rates(p: Any) -> Rates:
        return Rates(
            decode_tps=90.0 if p.cache_type_k == "f16" else 60.0,
            prefill_tps=3000.0 if p.ubatch_size == 2048 else 1500.0,
        )

    lab, _ = _lab(manager, rates)
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="latency", max_trials=8,
    )
    await _finish(lab)
    rec = exp.recommendation
    assert rec is not None, exp.notes
    # Le meilleur de chaque dimension est conservé pour la suivante.
    assert rec["patch"]["llama_params"]["cache_type_k"] == "f16"
    assert rec["patch"]["llama_params"]["ubatch_size"] == 2048
    assert " + " in rec["label"] and "2048" in rec["label"]


@pytest.mark.anyio
async def test_autotune_respecte_son_budget_d_essais(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="prefill", max_trials=2,
    )
    await _finish(lab)
    assert sum(t.status == "completed" for t in exp.trials) == 2
    assert any("Budget de 2 essais" in n for n in exp.notes)


@pytest.mark.anyio
async def test_annulation_rend_le_modele_sans_le_recharger(registry) -> None:
    manager = LabManager(registry)
    blocked = asyncio.Event()

    async def hang_on_second(n: int) -> None:
        if n == 2:
            blocked.set()
            await asyncio.Event().wait()

    manager.load_hook = hang_on_second
    lab, _ = _lab(manager, lambda p: Rates())
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="ab", objective="decode",
        variants=[perf_lab.Variant("f16", {"llama_params": {"cache_type_k": "f16"}})],
    )
    await asyncio.wait_for(blocked.wait(), timeout=10)
    assert lab.cancel(exp.experiment_id)
    await _finish(lab)

    assert (exp.status, exp.phase) == ("failed", "cancelled")
    assert exp.trials[1].status == "failed"
    assert manager.events[-1] == "release" and "ensure_loaded" not in manager.events
    assert manager.token is None
    assert not lab.cancel(exp.experiment_id)


@pytest.mark.anyio
async def test_echec_de_la_reference_libere_et_recharge_le_modele(registry) -> None:
    manager = LabManager(registry)

    async def crash(n: int) -> None:
        raise RuntimeError("llama-server s'est arrêté au chargement")

    manager.load_hook = crash
    lab, _ = _lab(manager, lambda p: Rates())
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="baseline")
    await _finish(lab)
    assert exp.status == "failed"
    assert exp.trials[0].status == "failed"
    assert manager.events[-2:] == ["release", "ensure_loaded"]
    assert exp.restored is True


@pytest.mark.anyio
async def test_reservation_refusee_ne_libere_rien(registry) -> None:
    manager = LabManager(registry)
    manager.reserve_error = ModelBusyError("2 requête(s) encore actives")
    lab, _ = _lab(manager, lambda p: Rates())
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="baseline")
    await _finish(lab)
    assert exp.status == "failed" and "requête" in (exp.error or "")
    assert manager.events == ["reserve"]
    assert exp.trials[0].status == "skipped"
