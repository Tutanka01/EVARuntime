"""Conseiller : chaque règle sur un cas qui la déclenche, et des patchs toujours applicables."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from advisor import drafts, report, rules
from advisor.usage import UsageProfile
from model_registry import LlamaParams
from schemas import ModelEntryUpdate
from tests.gguf_factory import Spec, vocab

_MIB = 1024 * 1024


def _params(**changes: Any) -> dict[str, Any]:
    return {**asdict(LlamaParams()), **changes}


def _inputs(tmp_path: Path, spec: Spec | None = None, **kwargs: Any) -> report.Inputs:
    spec = spec or Spec(tokens=vocab(400), pad_to=64 * _MIB)
    path = spec.write(tmp_path, "target.gguf")
    base = dict(
        model_id="m", path=path, vram_gb=4.0, llama_params=_params(), speculative=None,
        budget_gb=8.0, unified=False, hardware={}, header_of=drafts.cached_header,
    )
    base.update(kwargs)
    return report.Inputs(**base)


def _ids(rep: dict) -> dict[str, dict]:
    return {f["id"]: f for f in rep["findings"]}


def _usage(**changes: Any) -> UsageProfile:
    base = dict(
        window_hours=168, requests=500, errors=0, peak_concurrency=1, p95_concurrency=1.0,
        p50_prompt_tokens=800, p95_prompt_tokens=3000, p95_completion_tokens=600,
        max_total_tokens=5000, generation_share=0.3,
    )
    base.update(changes)
    return UsageProfile(**base)


def _apply(rep: dict, patch: dict) -> ModelEntryUpdate:
    """Ce que fait la console : fusion dans la config courante, puis PATCH validé."""
    body: dict[str, Any] = {}
    if "llama_params" in patch:
        body["llama_params"] = {**rep["config"]["llama_params"], **patch["llama_params"]}
    if "speculative" in patch:
        body["speculative"] = patch["speculative"]
    if "vram_gb" in patch:
        body["vram_gb"] = float(patch["vram_gb"])
    return ModelEntryUpdate.model_validate(body)


def test_slots_figes_sans_kv_unified(tmp_path: Path) -> None:
    rep = report.build(_inputs(tmp_path, llama_params=_params(ctx_size=32768, parallel=4)))
    finding = _ids(rep)["context.per_slot_split"]
    assert finding["severity"] == "warning"
    assert "8 192" in finding["title"]
    assert finding["patch"] == {"llama_params": {"kv_unified": True}}
    assert rep["config"]["per_request_ctx"] == 8192
    # Même mémoire de cache : le patch ne coûte (presque) rien.
    assert abs(finding["memory_delta_gb"]) < 0.05


def test_hors_budget_propose_la_correction_la_moins_intrusive(tmp_path: Path) -> None:
    rep = report.build(_inputs(
        tmp_path, llama_params=_params(ctx_size=131072, cache_type_k="f16", cache_type_v="f16",
                                       kv_unified=True),
        budget_gb=12.0, vram_gb=11.0,
    ))
    finding = _ids(rep)["memory.does_not_fit"]
    assert finding["severity"] == "blocker"
    assert rep["findings"][0]["id"] == "memory.does_not_fit", "les bloquants d'abord"
    assert finding["patch"]["llama_params"] == {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}
    assert finding["fits_after"] is True
    assert finding["memory_delta_gb"] < -4


def test_vram_sous_et_sur_declare(tmp_path: Path) -> None:
    rep = report.build(_inputs(tmp_path, vram_gb=1.0))
    under = _ids(rep)["memory.vram_underdeclared"]
    assert under["patch"]["vram_gb"] > rep["memory"]["footprint_gb"]

    rep = report.build(_inputs(tmp_path / "b", vram_gb=7.9))
    assert "memory.vram_overdeclared" in _ids(rep)


def test_cpu_moe_inutile_en_memoire_unifiee(tmp_path: Path) -> None:
    spec = Spec(experts=8, experts_used=2, tokens=vocab(400), pad_to=64 * _MIB)
    rep = report.build(_inputs(tmp_path, spec, unified=True, llama_params=_params(cpu_moe=True)))
    finding = _ids(rep)["memory.cpu_moe_unified"]
    assert finding["patch"] == {"llama_params": {"cpu_moe": False, "n_cpu_moe": None}}


def test_tete_mtp_proposee(tmp_path: Path) -> None:
    rep = report.build(_inputs(tmp_path, Spec(nextn=1, tokens=vocab(400), pad_to=64 * _MIB)))
    ids = _ids(rep)
    assert ids["acceleration.mtp_available"]["patch"] == {"speculative": {"type": "mtp", "draft_max": 3}}
    assert "acceleration.ngram_mod" not in ids, "MTP disponible : pas d'alternative au rabais"


def test_recherche_hub_proposee_hors_table(tmp_path: Path) -> None:
    """Architecture absente de la table : la recherche par éditeur et famille reste proposée."""
    rep = report.build(_inputs(tmp_path, Spec(arch="deepseek2", tokens=vocab(400), pad_to=64 * _MIB)))
    finding = _ids(rep)["acceleration.hub_draft"]
    assert finding["action"] == {"kind": "search_hub_drafts"}
    assert "éditeur et famille" in finding["detail"]


def test_alternatives_sans_telechargement(tmp_path: Path) -> None:
    plain = Spec(tokens=vocab(400)).header(tmp_path, "plain.gguf")
    assert [f.id for f in rules.speculative_alternatives(plain, [])] == ["acceleration.ngram_mod"]
    assert rules.speculative_alternatives(plain, [], "ngram-mod") == [], "déjà en service"
    mtp = Spec(nextn=1, tokens=vocab(400)).header(tmp_path, "mtp.gguf")
    assert [f.id for f in rules.speculative_alternatives(mtp, [])] == ["acceleration.mtp_available"]
    qwen = Spec(name="Qwen3 32B", basename="Qwen3", size_label="32B").header(tmp_path, "q.gguf")
    ids = [f.id for f in rules.speculative_alternatives(qwen, drafts.advanced_options(qwen))]
    assert ids == ["acceleration.eagle3", "acceleration.ngram_mod"]


def test_draft_local_compatible_propose_avec_son_cout(tmp_path: Path) -> None:
    draft = Spec(name="Qwen3 0.6B", blocks=28, tokens=vocab(400), pad_to=4 * _MIB).write(
        tmp_path / "models", "qwen3-0.6b.gguf")
    other = Spec(tokens=vocab(400, prefix="z"), pad_to=4 * _MIB).write(tmp_path / "models", "autre.gguf")
    inputs = _inputs(tmp_path, local_files=[draft, other])
    rep = report.build(inputs)
    finding = _ids(rep)["acceleration.local_draft"]
    spec = finding["patch"]["speculative"]
    assert spec["draft_path"] == str(draft)
    assert spec["draft_cache_type_k"] == "q8_0", "cache du draft aligné sur la cible"
    assert finding["memory_delta_gb"] > 0
    assert [c["label"] for c in rep["drafts"]["local"]] == ["qwen3-0.6b.gguf"]


def test_draft_configure_incompatible_bloquant(tmp_path: Path) -> None:
    bad = Spec(tokens=vocab(400, prefix="z"), pad_to=4 * _MIB).write(tmp_path, "bad.gguf")
    rep = report.build(_inputs(
        tmp_path, speculative={"type": "draft", "draft_path": str(bad), "draft_max": 8, "draft_min": 0},
    ))
    finding = _ids(rep)["acceleration.draft_incompatible"]
    assert finding["severity"] == "blocker"
    assert finding["patch"] == {"speculative": None}


def test_cache_du_draft_en_f16_signale(tmp_path: Path) -> None:
    good = Spec(tokens=vocab(400), pad_to=4 * _MIB).write(tmp_path, "good.gguf")
    spec = {"type": "draft", "draft_path": str(good), "draft_max": 8, "draft_min": 0}
    rep = report.build(_inputs(tmp_path, speculative=spec))
    finding = _ids(rep)["acceleration.draft_kv_f16"]
    assert finding["patch"]["speculative"]["draft_cache_type_v"] == "q8_0"
    assert finding["memory_delta_gb"] < 0
    assert "acceleration.draft_incompatible" not in _ids(rep)


def test_acceptation_mesuree(tmp_path: Path) -> None:
    spec = {"type": "mtp", "draft_max": 8, "draft_min": 6, "draft_p_min": 0.0}
    low = {"speculative_acceptance_ratio": 0.2, "speculative_drafts_total": 400}
    rep = report.build(_inputs(tmp_path, Spec(nextn=1, tokens=vocab(400), pad_to=64 * _MIB),
                               speculative=spec, live=low))
    finding = _ids(rep)["acceleration.low_acceptance"]
    assert finding["confidence"] == "measured"
    assert finding["patch"]["speculative"]["draft_max"] == 4
    assert finding["patch"]["speculative"]["draft_min"] == 4

    high = {"speculative_acceptance_ratio": 0.9, "speculative_drafts_total": 400}
    rep = report.build(_inputs(tmp_path / "h", Spec(nextn=1, tokens=vocab(400), pad_to=64 * _MIB),
                               speculative=spec, live=high))
    assert _ids(rep)["acceleration.high_acceptance"]["patch"]["speculative"]["draft_max"] == 16


def test_slots_dimensionnes_par_le_trafic(tmp_path: Path) -> None:
    rep = report.build(_inputs(
        tmp_path, llama_params=_params(parallel=2, kv_unified=True),
        usage=_usage(peak_concurrency=6, p95_concurrency=4.0),
    ))
    finding = _ids(rep)["throughput.slots"]
    assert finding["severity"] == "warning"
    assert finding["patch"] == {"llama_params": {"parallel": 6}}

    rep = report.build(_inputs(
        tmp_path / "live", llama_params=_params(parallel=2, kv_unified=True),
        live={"requests_deferred": 3},
    ))
    assert _ids(rep)["throughput.slots"]["confidence"] == "measured"


def test_echantillonnage_de_l_editeur(tmp_path: Path) -> None:
    spec = Spec(tokens=vocab(400), pad_to=64 * _MIB, sampling={"temp": 0.6, "top_p": 0.95})
    rep = report.build(_inputs(tmp_path, spec, llama_params=_params(temp=0.8, top_p=0.95)))
    finding = _ids(rep)["quality.sampling_override"]
    assert finding["patch"] == {"llama_params": {"temp": None}}
    assert rep["gguf"]["sampling"]["temp"] == pytest.approx(0.6)


def test_pas_de_mesure_puis_mesure_perimee(tmp_path: Path) -> None:
    # Jamais chargé : la mesure charge puis chronomètre (plus de « charger » muet).
    rep = report.build(_inputs(tmp_path))
    assert _ids(rep)["measurement.none"]["action"] == {"kind": "benchmark"}

    measured = {"target": {}, "draft": None, "llama_params": _params(ctx_size=8192),
                "speculative": None, "measured_at": "2026-12-10T10:00:00+00:00"}
    rep = report.build(_inputs(tmp_path / "b", measured=measured))
    stale = _ids(rep)["measurement.stale"]
    assert stale["evidence"]["changed"] == ["ctx_size"]
    assert stale["action"] == {"kind": "benchmark"}


def test_charge_sans_releve_ne_propose_pas_de_charger(tmp_path: Path) -> None:
    """Défaut terrain : « Charger pour mesurer » sur un modèle déjà chargé ne faisait rien."""
    rep = report.build(_inputs(tmp_path, loaded=True))
    ids = _ids(rep)
    assert "measurement.none" not in ids
    missing = ids["measurement.missing"]
    assert missing["severity"] == "warning"
    # Seule une mesure exclusive recharge le modèle et relit son journal.
    assert missing["action"] == {"kind": "baseline"}
    # Aucun constat ne propose plus l'action « load_model », sans effet si chargé.
    assert all((f["action"] or {}).get("kind") != "load_model" for f in rep["findings"])


def test_constats_de_vitesse_proposent_une_mesure_ab(tmp_path: Path) -> None:
    rep = report.build(_inputs(
        tmp_path,
        llama_params=_params(cache_type_k="f16", cache_type_v="f16", ctx_size=65536),
        usage=_usage(p50_prompt_tokens=6000, generation_share=0.05),
    ))
    ids = _ids(rep)
    assert ids["memory.kv_quant"]["action"] == {"kind": "ab_test"}
    assert ids["throughput.prompt_batch"]["action"] == {"kind": "ab_test"}
    # Positif : chaque constat A/B porte un patch à mesurer.
    ab = [f for f in rep["findings"] if (f["action"] or {}).get("kind") == "ab_test"]
    assert ab and all(f["patch"] for f in ab)


def test_tous_les_patchs_passent_la_validation_admin(tmp_path: Path) -> None:
    """Positif : le scénario déclenche beaucoup de règles, et chaque patch est un PATCH valide."""
    draft = Spec(tokens=vocab(400), pad_to=4 * _MIB).write(tmp_path / "models", "d.gguf")
    spec = Spec(tokens=vocab(400), pad_to=64 * _MIB, sampling={"temp": 0.6})
    rep = report.build(_inputs(
        tmp_path, spec, vram_gb=1.0,
        llama_params=_params(ctx_size=16384, parallel=4, cache_type_k="f16", cache_type_v="f16",
                             temp=1.0, reasoning_format="none"),
        usage=_usage(peak_concurrency=8, p95_concurrency=6.0, p50_prompt_tokens=6000,
                     generation_share=0.05),
        local_files=[draft],
    ))
    patches = [f["patch"] for f in rep["findings"] if f["patch"]]
    assert len(patches) >= 7, [f["id"] for f in rep["findings"]]
    for patch in patches:
        _apply(rep, patch)


def test_une_regle_en_erreur_n_empeche_pas_les_autres(tmp_path: Path) -> None:
    def broken(ctx: rules.Context) -> list[rules.Finding]:
        raise RuntimeError("bug")

    def fine(ctx: rules.Context) -> list[rules.Finding]:
        return [rules.Finding("x", "quality", "info", "t", "d", "heuristic")]

    ctx = rules.Context(
        model_id="m", llama_params=_params(), speculative=None, vram_gb=1.0, unified=False,
        header=None, plan=None, replan=lambda patch: None,
    )
    assert [f.id for f in rules.evaluate(ctx, (broken, fine))] == ["x"]


def test_en_tete_illisible_rapport_sans_constat(tmp_path: Path) -> None:
    path = tmp_path / "broken.gguf"
    path.write_bytes(b"not a gguf")
    rep = report.build(report.Inputs(
        model_id="m", path=path, vram_gb=4.0, llama_params=_params(), speculative=None,
        budget_gb=8.0, unified=False, hardware={},
    ))
    assert rep["header_readable"] is False
    assert rep["findings"] == [] and rep["memory"] is None


def test_draft_en_q8_0_meme_si_la_cible_est_en_f16(tmp_path: Path) -> None:
    draft = Spec(tokens=vocab(400), pad_to=4 * _MIB).write(tmp_path / "models", "d.gguf")
    rep = report.build(_inputs(
        tmp_path, llama_params=_params(cache_type_k="f16", cache_type_v="f16"), local_files=[draft],
    ))
    spec = _ids(rep)["acceleration.local_draft"]["patch"]["speculative"]
    assert (spec["draft_cache_type_k"], spec["draft_cache_type_v"]) == ("q8_0", "q8_0")


def test_un_gain_qui_sort_du_budget_passe_en_info(tmp_path: Path) -> None:
    """Le draft coûte son cache KV au contexte de la cible : ici, plus que la marge."""
    draft = Spec(tokens=vocab(400), pad_to=4 * _MIB).write(tmp_path / "models", "d.gguf")
    rep = report.build(_inputs(
        tmp_path, llama_params=_params(ctx_size=32768, kv_unified=True), budget_gb=4.0, vram_gb=3.6,
        local_files=[draft],
    ))
    finding = _ids(rep)["acceleration.local_draft"]
    assert finding["fits_after"] is False
    assert finding["severity"] == "info"
    assert "Ne tient pas dans le budget actuel" in finding["detail"]
