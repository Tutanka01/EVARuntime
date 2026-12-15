"""
Labo de performance : charge de mesure, espace de recherche, jugement au-delà
du bruit et expériences complètes (A/B, auto-tune) contre un faux llama-server.
"""
from __future__ import annotations

import asyncio
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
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
    # Part du prompt : 1 s sur 3 ; le prefill n'est que prompt, le décodage n'en a pas.
    assert objective.prompt_share(result) == pytest.approx(1 / 3)
    assert perf_workload.Objective("prefill").prompt_share(result) == 1.0
    assert perf_workload.Objective("decode").prompt_share(result) is None


def _profile(**extra: Any) -> SimpleNamespace:
    """Profil de trafic significatif, indépendant des champs de `UsageProfile`."""
    base = {
        "significant": True, "p50_prompt_tokens": 1000, "p95_completion_tokens": 200,
        "p95_concurrency": 1.0, "peak_concurrency": 1,
    }
    return SimpleNamespace(**{**base, **extra})


def test_score_latence_pondere_par_la_part_servie_par_le_cache() -> None:
    result = perf_workload.WorkloadResult(
        spec=perf_workload.WorkloadSpec(),
        decode_tps=perf_workload.Stat(50.0, 50.0, 50.0, 3),
        prefill=[{"tokens": 1000, "tps": {"median": 1000.0}}],
    )
    plain = perf_workload.Objective("latency", 1000, 100)
    assert plain.to_dict()["cache_ratio"] is None and "cache" not in plain.describe()
    # 75 % servis par le cache : 250 tokens traités, 0,25 + 2 = 2,25 s.
    cached = perf_workload.Objective("latency", 1000, 100, cache_ratio=0.75)
    assert cached.score(result) == pytest.approx(1 / 2.25)
    assert cached.to_dict()["cache_ratio"] == 0.75
    assert "75 %" in cached.describe() and "250 traités" in cached.describe()
    # Tout en cache : la part est plafonnée, le prompt garde un poids (5 %).
    full = perf_workload.Objective("latency", 1000, 100, cache_ratio=1.0)
    assert full.score(result) == pytest.approx(1 / 2.05)
    assert "plafonnée" in full.describe()
    # Les autres objectifs ignorent la part.
    assert perf_workload.Objective("decode", cache_ratio=0.75).score(result) == 50.0


def test_objectif_latence_prend_la_part_du_trafic_significatif() -> None:
    latency = perf_workload.choose_objective("auto", parallel=4, usage=_profile(cache_hit_ratio=0.8))
    assert (latency.key, latency.cache_ratio) == ("latency", 0.8)
    assert perf_workload.choose_objective(
        "latency", parallel=1, usage=_profile(cache_hit_ratio=0.8),
    ).cache_ratio == 0.8
    # Autres objectifs, trafic maigre, profil sans l'attribut, valeur invalide : rien.
    assert perf_workload.choose_objective(
        "auto", parallel=4, usage=_profile(cache_hit_ratio=0.8, p95_concurrency=3.0),
    ).cache_ratio is None
    assert perf_workload.choose_objective(
        "decode", parallel=1, usage=_profile(cache_hit_ratio=0.8),
    ).cache_ratio is None
    assert perf_workload.choose_objective(
        "latency", parallel=1, usage=_profile(cache_hit_ratio=0.8, significant=False),
    ).cache_ratio is None
    lacking = perf_workload.choose_objective("latency", parallel=1, usage=_profile())
    assert lacking == perf_workload.Objective("latency", 1000, 100)
    for bad in (None, 1.5, -0.1, math.nan, True, "0.8"):
        assert perf_workload.choose_objective(
            "latency", parallel=1, usage=_profile(cache_hit_ratio=bad),
        ).cache_ratio is None
    assert perf_workload.choose_objective("latency", parallel=1).cache_ratio is None


def test_concurrence_tiree_du_trafic_et_bornee() -> None:
    configs = [{"ctx_size": 32768, "parallel": 4}, {"ctx_size": 32768, "parallel": 8}]
    spec = perf_workload.spec_for(configs, traffic_concurrency=2.3)
    assert (spec.concurrency, spec.concurrency_source) == (3, "traffic")
    # Borné par le plus petit `parallel` comparé, au moins 1, jamais au-delà du maximum.
    assert perf_workload.spec_for(configs, traffic_concurrency=7.2).concurrency == 4
    assert perf_workload.spec_for(configs, traffic_concurrency=0.4).concurrency == 1
    assert perf_workload.spec_for(
        [{"ctx_size": 65536, "parallel": 32}], traffic_concurrency=40.0,
    ).concurrency == perf_workload.MAX_CONCURRENCY
    # Sans trafic (ou valeur inexploitable) : tous les slots, comme avant.
    for value in (None, math.nan, -1.0):
        spec = perf_workload.spec_for(configs, traffic_concurrency=value)
        assert (spec.concurrency, spec.concurrency_source) == (8, "slots")


def test_conversation_dimensionnee_dans_le_plus_petit_contexte() -> None:
    configs = [{"ctx_size": 8192, "parallel": 1}, {"ctx_size": 8192, "parallel": 2}]
    spec = perf_workload.spec_for(configs, representative_prompt=3000, conversation=True)
    assert spec.conversation_turns == perf_workload.CONVERSATION_TURNS
    # Premier message sur le prompt représentatif, 3 tokens par mot au plus.
    assert spec.conversation_words == 1000
    room = 4096 - 96
    assert spec.conversation_words * 3 + (spec.conversation_turns - 1) * 160 <= room
    # Contexte trop petit pour une conversation : pas de scénario.
    assert perf_workload.spec_for([{"ctx_size": 512}], conversation=True).conversation_turns == 0
    # Le benchmark ne la demande pas.
    assert perf_workload.spec_for(configs).conversation_turns == 0


@pytest.mark.anyio
async def test_conversation_mesure_la_part_servie_par_le_cache() -> None:
    server = FakeServerMgr(SimpleNamespace(id="m"))
    spec = perf_workload.spec_for(
        [{"ctx_size": 8192, "parallel": 2}], representative_prompt=2000, conversation=True,
    )
    fake = FakeLlama()
    async with fake.client() as client:
        result = await perf_workload.run(client, server, spec)
    conv = result.to_dict()["conversation"]
    assert conv["turns"] == 4 and conv["warm_ttft_ms"]["n"] == 3
    # L'historique entier est resservi : seuls les ajouts de chaque tour sont traités.
    assert conv["warm_cached_share"] > 0.9
    assert conv["warm_cached_tokens"] + conv["warm_processed_tokens"] > 0
    # Exécutée en dernier, seule à activer le cache, historique croissant.
    flags = [p["cache_prompt"] for p in fake.chat_payloads]
    assert flags[-4:] == [True] * 4 and not any(flags[:-4])
    assert [len(p["messages"]) for p in fake.chat_payloads[-4:]] == [1, 3, 5, 7]

    broken = FakeLlama(rates=Rates(prompt_cache=False))
    async with broken.client() as client:
        result = await perf_workload.run(client, server, spec)
    assert result.conversation["warm_cached_share"] == 0.0
    # Mesures existantes inchangées par le scénario.
    assert result.decode_tps.median == 80.0 and result.concurrency["streams"] == 2


@pytest.mark.anyio
async def test_benchmark_sans_conversation_ni_cache() -> None:
    server = FakeServerMgr(SimpleNamespace(id="m"))
    fake = FakeLlama()
    async with fake.client() as client:
        result = await perf_workload.run(client, server, perf_workload.spec_for([{"ctx_size": 8192}]))
    assert result.conversation is None and result.conversation_error is None
    # Positif : la charge a bien envoyé des requêtes de chat.
    assert fake.chat_payloads
    assert all(p["cache_prompt"] is False for p in fake.chat_payloads)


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
    # Les longueurs de draft ne sont plus une liste fixe : le labo les monte (`draft_step`).
    labels = [o.label for o in dims["speculative"].options]
    assert labels == ["speculative désactivé"]
    assert "speculative" not in _dims(speculative=spec, objective="prefill")


def test_longueur_de_draft_voisine_sur_l_echelle() -> None:
    def step(spec: Any, up: bool, objective: str = "latency") -> Any:
        option = search.draft_step(spec, objective, up=up)
        return option and option.patch["speculative"]

    mtp = {"type": "mtp", "draft_max": 3}
    # Doublement ou division par deux, bornés à 2 et 16.
    assert step(mtp, True) == {"type": "mtp", "draft_max": 6, "draft_min": 0}
    assert step(mtp, False)["draft_max"] == 2
    assert step({"type": "mtp", "draft_max": 12}, True)["draft_max"] == 16
    # Pas qui ne bouge pas dans le sens demandé ; draft_max absent vaut 16 (défaut llama.cpp).
    assert step({"type": "mtp", "draft_max": 16}, True) is None
    assert step({"type": "mtp", "draft_max": 20}, True) is None
    assert step({"type": "mtp", "draft_max": 2}, False) is None
    assert step({"type": "mtp"}, False)["draft_max"] == 8
    # draft_min suit vers le bas pour rester ≤ draft_max.
    assert step({"type": "draft", "draft_path": "/m/d.gguf", "draft_max": 8, "draft_min": 6}, False) == {
        "type": "draft", "draft_path": "/m/d.gguf", "draft_max": 4, "draft_min": 4,
    }
    assert step({"type": "eagle3", "draft_path": "/m/e.gguf", "draft_max": 8}, True)["draft_max"] == 16
    # Sans objet : n-grammes, pas de speculative, objectif prefill.
    assert step({"type": "ngram-mod", "draft_max": 64}, True) is None
    assert step(None, True) is None
    assert step(mtp, True, "prefill") is None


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
    base, variant, control = exp.trials
    assert (base.verdict, base.delta_pct) == ("baseline", 0.0)
    assert (variant.verdict, variant.delta_pct, variant.reference) == ("faster", 25.0, "t0")
    # Contrôle : la configuration du registre remesurée, jamais candidate.
    assert (control.source, control.patch, control.verdict) == ("control", {}, "control")
    assert exp.drift_pct == 0.0
    assert exp.recommendation is not None
    assert exp.recommendation["trial_id"] == variant.trial_id
    assert exp.recommendation["patch"]["llama_params"] == f16["llama_params"]
    assert exp.recommendation["gain_pct"] == 25.0
    # Protocole : réservation, trois essais isolés (A, B, contrôle), libération, rechargement.
    assert manager.events == [
        "reserve", "load_trial", "end_trial", "load_trial", "end_trial",
        "load_trial", "end_trial", "release", "ensure_loaded",
    ]
    assert exp.was_loaded is True and exp.restored is True
    assert all(s.pins == ["pin", "unpin"] for s in manager.servers)
    # La même charge pour A et B, sans cache de prompt, sauf la conversation qui
    # clôt chaque essai : la séquence de chaque essai finit par ses 4 tours.
    turns = perf_workload.CONVERSATION_TURNS
    flags = [p.get("cache_prompt") for p in fake.chat_payloads]
    per_trial = len(flags) // 3
    assert len(flags) == 3 * per_trial
    for k in range(3):
        trial_flags = flags[k * per_trial:(k + 1) * per_trial]
        assert trial_flags == [False] * (per_trial - turns) + [True] * turns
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
    # Chaque configuration n'est mesurée qu'une fois (hors contrôle final).
    assert exp.trials[-1].source == "control"
    configs = [search.effective(_PARAMS, None, t.patch) for t in exp.trials[:-1]]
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
    # Le contrôle final ne compte pas dans le budget.
    assert sum(t.status == "completed" and t.source != "control" for t in exp.trials) == 2
    assert exp.trials[-1].source == "control" and exp.trials[-1].status == "completed"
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


# ── Contrôle de dérive, verdicts serrés, fidélité ────────────────────────────

def test_la_derive_mesuree_releve_le_seuil() -> None:
    ref = _trial(100.0)
    assert perf_lab.judge(ref, _trial(110.0)) == (10.0, "faster")
    assert perf_lab.judge(ref, _trial(110.0), drift_pct=12.5) == (10.0, "same")


def test_deux_passes_reunies_recalculent_mediane_et_dispersion() -> None:
    spec = perf_workload.WorkloadSpec()

    def result(values: list[float], aggregate: float) -> perf_workload.WorkloadResult:
        r = perf_workload.WorkloadResult(spec=spec, decode_tps=perf_workload.stat(values))
        r.stats["decode"] = r.decode_tps
        r.stats["prefill:512"] = perf_workload.stat([1000.0, 1100.0])
        r.prefill = [{"tokens": 512, "requested_tokens": 512, "exact": True, "tps": {}, "ttft_ms": None}]
        r.concurrency = {"aggregate_tps": aggregate, "per_stream_tps": None}
        return r

    both = perf_workload.pooled(result([80.0, 82.0, 84.0], 100.0), result([90.0, 70.0, 81.0], 110.0))
    assert (both.decode_tps.n, both.decode_tps.min, both.decode_tps.max) == (6, 70.0, 90.0)
    assert both.decode_tps.median == pytest.approx(81.5)
    assert both.prefill[0]["tps"]["n"] == 4
    assert both.concurrency["aggregate_tps"] == 105.0
    # Les échantillons bruts ne sortent jamais dans le contrat de la charge.
    assert "values" not in both.to_dict()["decode_tps"] and "stats" not in both.to_dict()


def _by_load(manager: LabManager, decode: dict[int, float], **fake: Any) -> tuple[perf_lab.PerfLab, FakeLlama]:
    """Débit de génération selon le numéro du chargement (1 = t0, dernier = contrôle)."""
    llama = FakeLlama(rates_for=lambda _r: Rates(decode_tps=decode[len(manager.servers)]), **fake)
    return perf_lab.PerfLab(client_factory=llama.client), llama


_F16 = [perf_lab.Variant("f16", {"llama_params": {"cache_type_k": "f16", "cache_type_v": "f16"}})]


@pytest.mark.anyio
async def test_recommandation_retiree_quand_la_derive_couvre_le_gain(registry) -> None:
    manager = LabManager(registry)
    # B gagne 10 %, mais la référence remesurée à la fin a gagné 12,5 % seule.
    lab, _ = _by_load(manager, {1: 80.0, 2: 88.0, 3: 90.0})
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)

    assert exp.status == "completed", exp.error
    variant, control = exp.trials[1], exp.trials[2]
    assert (control.source, control.verdict, control.delta_pct) == ("control", "control", 12.5)
    assert exp.drift_pct == 12.5
    assert (variant.delta_pct, variant.verdict) == (10.0, "same")
    assert exp.recommendation is None
    assert any("Recommandation retirée" in n and "12.5 %" in n for n in exp.notes)


@pytest.mark.anyio
async def test_controle_en_echec_garde_la_recommandation(registry) -> None:
    manager = LabManager(registry)

    async def crash_control(n: int) -> None:
        if n == 3:
            raise RuntimeError("llama-server s'est arrêté au chargement")

    manager.load_hook = crash_control
    lab, _ = _by_load(manager, {1: 80.0, 2: 100.0, 3: 80.0})
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)

    assert exp.status == "completed", exp.error
    assert exp.trials[2].status == "failed" and exp.drift_pct is None
    assert exp.recommendation is not None and exp.recommendation["trial_id"] == "t1"
    assert any("dérive" in n and "pas pu être mesurée" in n for n in exp.notes)
    assert manager.events[-2:] == ["release", "ensure_loaded"]
    # Relevé mémoire restauré : celui de la configuration du registre.
    assert load_report.latest(MODEL).llama_params["cache_type_k"] == "q8_0"


@pytest.mark.anyio
async def test_annulation_pendant_le_controle_rend_le_modele(registry) -> None:
    manager = LabManager(registry)
    blocked = asyncio.Event()

    async def hang_on_control(n: int) -> None:
        if n == 3:
            blocked.set()
            await asyncio.Event().wait()

    manager.load_hook = hang_on_control
    lab, _ = _by_load(manager, {1: 80.0, 2: 100.0, 3: 80.0})
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await asyncio.wait_for(blocked.wait(), timeout=10)
    assert lab.cancel(exp.experiment_id)
    await _finish(lab)

    assert (exp.status, exp.phase) == ("failed", "cancelled")
    assert exp.trials[2].source == "control" and exp.trials[2].status == "failed"
    assert manager.events[-1] == "release" and "ensure_loaded" not in manager.events
    assert manager.token is None


@pytest.mark.anyio
async def test_verdict_serre_prend_une_seconde_passe(registry) -> None:
    manager = LabManager(registry)
    # +4 % pour un seuil de 3 % : zone indécise. Contrôle stable.
    lab, fake = _by_load(manager, {1: 100.0, 2: 104.0, 3: 100.0})
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)

    base, variant, control = exp.trials
    assert variant.resampled is True
    assert variant.workload["decode_tps"]["n"] == 6
    assert variant.workload["prefill"][0]["tps"]["n"] == 4
    assert (variant.delta_pct, variant.verdict) == (4.0, "faster")
    # Référence et contrôle ne sont jamais rééchantillonnés ; une seule seconde passe.
    assert base.resampled is None and control.resampled is None
    assert base.workload["decode_tps"]["n"] == 3
    # Positif : 3 essais × (1 échauffement + 3 passes) + une seconde passe sans échauffement.
    decode_payloads = [p for p in fake.chat_payloads if p.get("max_tokens") == exp.spec.decode_tokens]
    assert len(decode_payloads) == 3 * 3 + 3
    # La seconde passe ne rejoue pas la conversation : une par essai.
    cached = [p for p in fake.chat_payloads if p.get("cache_prompt")]
    assert len(cached) == 3 * perf_workload.CONVERSATION_TURNS
    assert variant.warm_cached_share is not None


@pytest.mark.anyio
async def test_ecart_net_ne_prend_pas_de_seconde_passe(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _by_load(manager, {1: 80.0, 2: 100.0, 3: 80.0})
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)
    assert exp.trials[1].verdict == "faster"
    assert exp.trials[1].resampled is None
    assert exp.trials[1].workload["decode_tps"]["n"] == 3


def _outputs(manager: LabManager, altered: Callable[[Any], bool]) -> Callable[[str, int], list[int]]:
    """Tokens dérivés du prompt ; une configuration `altered` diverge après 4 tokens."""
    def output(prompt: str, n: int) -> list[int]:
        tokens = [(len(prompt) + i) % 997 for i in range(n)]
        if altered(manager.current.llama_params):
            tokens[4:] = [0] * (n - 4)
        return tokens
    return output


@pytest.mark.anyio
async def test_fidelite_plancher_et_reponses_modifiees_en_ab(registry) -> None:
    manager = LabManager(registry)
    llama = FakeLlama(rates_for=lambda _r: Rates(
        decode_tps=100.0 if manager.current.llama_params.cache_type_k == "f16" else 80.0,
    ))
    llama.output_for = _outputs(manager, lambda p: p.cache_type_k == "f16")
    lab = perf_lab.PerfLab(client_factory=llama.client)
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)

    assert exp.status == "completed", exp.error
    base, variant, control = exp.trials
    assert exp.fidelity_floor_pct == 100.0
    assert (base.fidelity_pct, base.alters_output) == (100.0, False)
    # Positif : le contrôle (même configuration) reproduit les réponses de t0.
    assert (control.fidelity_pct, control.alters_output) == (100.0, False)
    assert variant.fidelity_pct == 25.0 and variant.alters_output is True
    # Requêtes de fidélité : gloutonnes, déterministes, sans cache, tokens demandés.
    fidelity = [p for p in llama.completion_payloads if p.get("return_tokens")]
    assert len(fidelity) == perf_lab.FIDELITY_PROMPTS * 4  # t0 deux fois, B, contrôle
    assert all(
        p["temperature"] == 0.0 and p["top_k"] == 1 and p["cache_prompt"] is False
        and p["n_predict"] == perf_lab.FIDELITY_TOKENS for p in fidelity
    )
    # L'opérateur a demandé cette variante : recommandée, avec la réserve.
    rec = exp.recommendation
    assert rec is not None and rec["trial_id"] == "t1"
    assert rec["fidelity_pct"] == 25.0 and rec["alters_output"] is True
    assert "changement mesuré des réponses" in rec["note"]


def test_plancher_de_fidelite_et_prompts_bornes() -> None:
    prompts = perf_lab.fidelity_prompts(300)
    assert len(prompts) == perf_lab.FIDELITY_PROMPTS
    assert prompts == perf_lab.fidelity_prompts(300)
    assert max(len(p.split()) for p in prompts) <= (300 - perf_lab.FIDELITY_TOKENS) // 3
    ref = [([1, 2, 3, 4], "a"), ([5, 6], "b")]
    assert perf_lab.agreement_pct(ref, ref) == 100.0
    # Préfixe commun sur la longueur de référence ; texte quand les ids manquent.
    assert perf_lab.agreement_pct(ref, [([1, 2, 9, 9], "a"), (None, "c")]) == 25.0


@pytest.mark.anyio
async def test_autotune_ecarte_une_option_qui_modifie_les_reponses(registry) -> None:
    manager = LabManager(registry)

    def rates(p: Any) -> Rates:
        prefill = 3000.0 if p.cache_type_k == "f16" else 1500.0
        return Rates(decode_tps=80.0, prefill_tps=prefill * (1.6 if p.ubatch_size == 2048 else 1.0))

    llama = FakeLlama(rates_for=lambda _r: rates(manager.current.llama_params))
    llama.output_for = _outputs(manager, lambda p: p.cache_type_k == "f16")
    lab = perf_lab.PerfLab(client_factory=llama.client)
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="prefill", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    kv = [t for t in exp.trials if t.dimension == "kv_cache"]
    # Positif : l'option est mesurée, plus rapide, et listée avec sa vitesse.
    assert kv and kv[0].verdict == "faster" and kv[0].alters_output is True and kv[0].score
    assert any(kv[0].label in n and "option écartée" in n for n in exp.notes)
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["llama_params"]["ubatch_size"] == 2048
    assert "cache_type_k" not in rec["patch"]["llama_params"]
    assert rec["alters_output"] is False


@pytest.mark.anyio
async def test_echec_de_la_fidelite_n_echoue_pas_l_essai(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _by_load(manager, {1: 80.0, 2: 100.0, 3: 80.0}, refuse_fidelity=True)
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)

    assert exp.status == "completed", exp.error
    assert all(t.status == "completed" for t in exp.trials)
    assert all(t.fidelity_pct is None and t.alters_output is None for t in exp.trials)
    assert exp.fidelity_floor_pct is None
    assert sum("Fidélité des réponses non mesurée" in n for n in exp.notes) == 1
    assert exp.recommendation is not None and exp.recommendation["fidelity_pct"] is None


@pytest.mark.anyio
async def test_mesure_de_reference_seule_sans_controle_ni_fidelite(registry) -> None:
    manager = LabManager(registry)
    lab, fake = _lab(manager, lambda p: Rates())
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="baseline")
    await _finish(lab)
    assert exp.status == "completed", exp.error
    assert [t.source for t in exp.trials] == ["baseline"]
    assert exp.drift_pct is None and exp.fidelity_floor_pct is None
    assert not [p for p in fake.completion_payloads if p.get("return_tokens")]
    # Positif : la charge a bien interrogé /completion (prefill).
    assert fake.completion_payloads


# ── Cache de prompt (conversation) et concurrence du trafic ─────────────────

@pytest.mark.anyio
async def test_variante_qui_casse_le_cache_de_prompt_est_signalee(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates(
        decode_tps=100.0 if p.cache_type_k == "f16" else 80.0,
        prompt_cache=p.cache_type_k != "f16",
    ))
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)

    assert exp.status == "completed", exp.error
    base, variant, control = exp.trials
    # Positif : la référence et le contrôle resservent le cache.
    assert base.warm_cached_share > 0.9 and control.warm_cached_share == base.warm_cached_share
    assert variant.warm_cached_share == 0.0
    assert variant.to_dict()["warm_cached_share"] == 0.0
    notes = [n for n in exp.notes if "cache de prompt" in n]
    assert len(notes) == 1 and "« f16 »" in notes[0]
    # En A/B, la variante demandée reste recommandée : la note suffit.
    assert exp.recommendation is not None and exp.recommendation["trial_id"] == "t1"


@pytest.mark.anyio
async def test_autotune_ecarte_une_option_qui_casse_le_cache_de_prompt(registry) -> None:
    manager = LabManager(registry)

    def rates(p: Any) -> Rates:
        prefill = 3000.0 if p.cache_type_k == "f16" else 1500.0
        return Rates(
            decode_tps=80.0, prefill_tps=prefill * (1.6 if p.ubatch_size == 2048 else 1.0),
            prompt_cache=p.cache_type_k != "f16",
        )

    lab, _ = _lab(manager, rates)
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="prefill", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    kv = [t for t in exp.trials if t.dimension == "kv_cache"]
    # Positif : l'option est mesurée et plus rapide, mais casse le cache.
    assert kv and kv[0].verdict == "faster" and kv[0].warm_cached_share == 0.0
    assert any(kv[0].label in n and "option écartée" in n for n in exp.notes)
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["llama_params"]["ubatch_size"] == 2048
    assert "cache_type_k" not in rec["patch"]["llama_params"]


@pytest.mark.anyio
async def test_echec_de_la_conversation_n_echoue_pas_l_essai(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _by_load(manager, {1: 80.0, 2: 100.0, 3: 80.0}, refuse_conversation=True)
    exp = await lab.start(manager, MODEL, _inputs(registry), kind="ab", variants=_F16, objective="decode")
    await _finish(lab)

    assert exp.status == "completed", exp.error
    assert all(t.status == "completed" and t.score for t in exp.trials)
    assert all(t.warm_cached_share is None for t in exp.trials)
    assert all(t.workload["conversation"] is None for t in exp.trials)
    notes = [n for n in exp.notes if "conversation non mesuré" in n]
    # Une note par essai, qui le nomme.
    assert len(notes) == 3 and "« f16 »" in notes[1]
    assert exp.recommendation is not None and exp.recommendation["trial_id"] == "t1"


@pytest.mark.anyio
async def test_concurrence_du_labo_tiree_du_trafic_significatif(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    inputs = _inputs(registry)
    inputs.usage = _usage(500, 1.2)
    exp = await lab.start(manager, MODEL, inputs, kind="baseline", objective="latency")
    await _finish(lab)
    spec = exp.to_dict()["workload_spec"]
    # p95 de 1,2 arrondi au-dessus : 2 flux (le registre a 2 slots).
    assert (spec["concurrency"], spec["concurrency_source"]) == (2, "traffic")
    assert spec["conversation_turns"] == perf_workload.CONVERSATION_TURNS


@pytest.mark.anyio
async def test_concurrence_du_labo_sans_trafic_significatif_inchangee(registry) -> None:
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates())
    inputs = _inputs(registry)
    inputs.usage = _usage(3, 1.0)
    exp = await lab.start(manager, MODEL, inputs, kind="baseline", objective="latency")
    await _finish(lab)
    spec = exp.to_dict()["workload_spec"]
    assert (spec["concurrency"], spec["concurrency_source"]) == (2, "slots")


# ── Auto-tune : longueur de draft par montée, ordre des dimensions ───────────

_MTP_FINDING = {
    "id": "acceleration.mtp_available", "title": "MTP intégré", "fits_after": True,
    "patch": {"speculative": {"type": "mtp", "draft_max": 3}},
}


def _with_mtp(tmp_path: Path, draft_max: int) -> ModelRegistry:
    """Le registre de la fixture, avec un speculative MTP configuré."""
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + f"    speculative:\n      type: mtp\n      draft_max: {draft_max}\n",
        encoding="utf-8",
    )
    return ModelRegistry(config_path=cfg, allowed_model_dirs=[str(tmp_path / "models")])


def _spec_inputs(registry: ModelRegistry) -> report.Inputs:
    inputs = _inputs(registry)
    spec = registry.get(MODEL).speculative
    inputs.speculative = {k: v for k, v in asdict(spec).items() if v is not None} if spec else None
    return inputs


def _draft_lab(
    manager: LabManager, decode: dict[int | None, float], **rates: Any,
) -> tuple[perf_lab.PerfLab, FakeLlama]:
    """Débit de génération selon la longueur de draft chargée (None : sans speculative)."""
    def rates_for(_request: Any) -> Rates:
        spec = manager.current.speculative
        n = spec.draft_max if spec else None
        return Rates(decode_tps=decode[n], **{k: v(n) for k, v in rates.items()})
    llama = FakeLlama(rates_for=rates_for)
    return perf_lab.PerfLab(client_factory=llama.client), llama


def _spec_trials(exp: perf_lab.Experiment) -> list[str]:
    return [t.label.split(" : ", 1)[1] for t in exp.trials if t.dimension == "speculative"]


@pytest.mark.anyio
async def test_autotune_monte_la_longueur_apres_une_option_du_conseiller(
    registry, monkeypatch,
) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": [_MTP_FINDING]})
    manager = LabManager(registry)
    lab, _ = _draft_lab(manager, {None: 60.0, 3: 80.0, 6: 90.0, 12: 100.0, 16: 95.0})
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="decode", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    # MTP adopté à 3, puis montée tant que le pas gagne ; arrêt au premier pas
    # perdu (16), sans redescendre puisque la montée a gagné.
    assert _spec_trials(exp) == ["MTP intégré", "draft_max 6", "draft_max 12", "draft_max 16"]
    spec_plan = next(d for d in exp.plan if d["key"] == "speculative")
    assert [o["label"] for o in spec_plan["options"]] == _spec_trials(exp)
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["speculative"] == {"type": "mtp", "draft_max": 12, "draft_min": 0}
    # Le libellé nomme les options retenues, pas les pas intermédiaires dépassés.
    assert rec["label"] == "MTP intégré + draft_max 12"
    by_label = {t.label.split(" : ", 1)[-1]: t for t in exp.trials}
    assert by_label["draft_max 12"].reference == by_label["draft_max 6"].trial_id


@pytest.mark.anyio
async def test_autotune_descend_quand_monter_perd_et_desactive_en_dernier(
    registry, tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": []})
    registry = _with_mtp(tmp_path, 8)
    manager = LabManager(registry)
    lab, _ = _draft_lab(manager, {8: 80.0, 16: 70.0, 4: 90.0, 2: 85.0, None: 86.0})
    exp = await lab.start(
        manager, MODEL, _spec_inputs(registry), kind="autotune", objective="decode", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    # 16 perd : on descend ; 4 gagne, 2 perd : arrêt. La désactivation vient
    # en dernier, jugée contre la meilleure longueur (4), pas contre t0.
    assert _spec_trials(exp) == ["draft_max 16", "draft_max 4", "draft_max 2", "speculative désactivé"]
    trials = {t.label.split(" : ", 1)[-1]: t for t in exp.trials}
    off = trials["speculative désactivé"]
    assert off.reference == trials["draft_max 4"].trial_id and off.verdict != "faster"
    # Positif : contre t0 seul, la désactivation aurait gagné (86 contre 80).
    assert off.delta_pct == 7.5
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["speculative"]["draft_max"] == 4 and rec["label"] == "draft_max 4"


@pytest.mark.anyio
async def test_autotune_depuis_mtp_3_atteint_une_longueur_bien_plus_rapide(
    registry, tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": []})
    registry = _with_mtp(tmp_path, 3)
    manager = LabManager(registry)
    lab, _ = _draft_lab(manager, {3: 80.0, 6: 100.0, 12: 115.0, 16: 120.0, 2: 70.0, None: 50.0})
    exp = await lab.start(
        manager, MODEL, _spec_inputs(registry), kind="autotune", objective="decode", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    assert _spec_trials(exp) == ["draft_max 6", "draft_max 12", "draft_max 16", "speculative désactivé"]
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["speculative"]["draft_max"] == 16 and rec["label"] == "draft_max 16"


@pytest.mark.anyio
async def test_autotune_montee_ne_remesure_pas_une_configuration_deja_mesuree(
    registry, tmp_path, monkeypatch,
) -> None:
    registry = _with_mtp(tmp_path, 16)
    inputs = _spec_inputs(registry)
    # Comme le conseiller : la configuration du registre, draft_max divisé par deux.
    low = {
        "id": "acceleration.low_acceptance", "title": "Acceptation basse", "fits_after": True,
        "patch": {"speculative": {**inputs.speculative, "draft_max": 8, "draft_min": 0}},
    }
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": [low]})
    manager = LabManager(registry)
    lab, _ = _draft_lab(manager, {16: 80.0, 8: 90.0, 4: 100.0, 2: 95.0, None: 50.0})
    exp = await lab.start(manager, MODEL, inputs, kind="autotune", objective="decode", max_trials=8)
    await _finish(lab)

    assert exp.status == "completed", exp.error
    # Monter de 8 revient à 16, la configuration de t0 : tenté (dans le plan), pas
    # remesuré, compté comme perdu ; la descente vers 4 a lieu.
    assert _spec_trials(exp) == [
        "Acceptation basse", "draft_max 4", "draft_max 2", "speculative désactivé",
    ]
    spec_plan = next(d for d in exp.plan if d["key"] == "speculative")
    assert "draft_max 16" in [o["label"] for o in spec_plan["options"]]
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["speculative"]["draft_max"] == 4


@pytest.mark.anyio
async def test_autotune_echec_de_chargement_pendant_la_montee(registry, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": []})
    registry = _with_mtp(tmp_path, 2)
    manager = LabManager(registry)

    async def fail_third(n: int) -> None:
        if n == 3:  # t0, draft_max 4, puis draft_max 8
            raise RuntimeError("llama-server a quitté au chargement")
    manager.load_hook = fail_third
    lab, _ = _draft_lab(manager, {2: 80.0, 4: 90.0, 8: 120.0, 16: 130.0, None: 50.0})
    exp = await lab.start(
        manager, MODEL, _spec_inputs(registry), kind="autotune", objective="decode", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    assert _spec_trials(exp) == ["draft_max 4", "draft_max 8", "speculative désactivé"]
    failed = next(t for t in exp.trials if t.label.endswith("draft_max 8"))
    assert failed.status == "failed" and failed.verdict == "failed"
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["speculative"]["draft_max"] == 4


@pytest.mark.anyio
async def test_autotune_desactivation_gagnante_seule_nommee(registry, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": []})
    registry = _with_mtp(tmp_path, 8)
    manager = LabManager(registry)
    lab, _ = _draft_lab(manager, {8: 80.0, 16: 70.0, 4: 90.0, 2: 85.0, None: 120.0})
    exp = await lab.start(
        manager, MODEL, _spec_inputs(registry), kind="autotune", objective="decode", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    # Positif : la longueur 4 a d'abord été retenue, puis la désactivation l'a battue.
    assert _spec_trials(exp) == ["draft_max 16", "draft_max 4", "draft_max 2", "speculative désactivé"]
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["speculative"] is None and rec["label"] == "speculative désactivé"


@pytest.mark.anyio
@pytest.mark.parametrize("flaw", ["alters_output", "breaks_cache"])
async def test_autotune_pas_de_montee_ecarte_termine_la_montee(
    registry, tmp_path, monkeypatch, flaw,
) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": []})
    registry = _with_mtp(tmp_path, 2)
    manager = LabManager(registry)
    decode = {2: 80.0, 4: 90.0, 8: 110.0, 16: 130.0, None: 50.0}
    if flaw == "breaks_cache":
        lab, _ = _draft_lab(manager, decode, prompt_cache=lambda n: n != 8)
    else:
        lab, llama = _draft_lab(manager, decode)

        def output(prompt: str, n: int) -> list[int]:
            tokens = [(len(prompt) + i) % 997 for i in range(n)]
            spec = manager.current.speculative
            if spec is not None and spec.draft_max == 8:
                tokens[4:] = [0] * (n - 4)
            return tokens
        llama.output_for = output
    exp = await lab.start(
        manager, MODEL, _spec_inputs(registry), kind="autotune", objective="decode", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    # 8 est plus rapide mais écarté : la montée s'arrête là, 16 n'est pas mesuré.
    assert _spec_trials(exp) == ["draft_max 4", "draft_max 8", "speculative désactivé"]
    eight = next(t for t in exp.trials if t.label.endswith("draft_max 8"))
    assert eight.verdict == "faster"
    assert any(eight.label in n and "option écartée" in n for n in exp.notes)
    rec = exp.recommendation
    assert rec is not None, exp.notes
    assert rec["patch"]["speculative"]["draft_max"] == 4


@pytest.mark.anyio
async def test_autotune_budget_respecte_pendant_la_montee(registry, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": []})
    registry = _with_mtp(tmp_path, 2)
    manager = LabManager(registry)
    lab, _ = _draft_lab(manager, {2: 60.0, 4: 70.0, 8: 80.0, 16: 90.0, None: 50.0})
    exp = await lab.start(
        manager, MODEL, _spec_inputs(registry), kind="autotune", objective="decode", max_trials=3,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    assert sum(t.status == "completed" and t.source != "control" for t in exp.trials) == 3
    assert _spec_trials(exp) == ["draft_max 4", "draft_max 8"]
    assert any("Budget de 3 essais" in n for n in exp.notes)
    assert exp.recommendation is not None
    assert exp.recommendation["patch"]["speculative"]["draft_max"] == 8


@pytest.mark.anyio
@pytest.mark.parametrize(("prefill_tps", "first"), [(100.0, "batch"), (1500.0, "kv_cache")])
async def test_autotune_batch_en_tete_quand_le_prompt_domine(
    registry, monkeypatch, prefill_tps, first,
) -> None:
    monkeypatch.setattr(report, "build", lambda _inputs: {"findings": []})
    manager = LabManager(registry)
    lab, _ = _lab(manager, lambda p: Rates(decode_tps=80.0, prefill_tps=prefill_tps))
    exp = await lab.start(
        manager, MODEL, _inputs(registry), kind="autotune", objective="latency", max_trials=8,
    )
    await _finish(lab)

    assert exp.status == "completed", exp.error
    # Requête type : 1024 tokens de prompt, 256 générés à 80 t/s (3,2 s). À 100 t/s
    # de prefill, le prompt pèse ~76 % ; à 1500 t/s, ~18 % : ordre inchangé.
    assert exp.prompt_share == pytest.approx(10.24 / 13.44 if first == "batch" else (1024 / 1500) / (1024 / 1500 + 3.2))
    assert [d["key"] for d in exp.plan] == [first, *({"batch", "kv_cache"} - {first})]
    assert next(t for t in exp.trials if t.dimension).dimension == first
