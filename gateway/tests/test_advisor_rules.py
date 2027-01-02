"""Conseiller : chaque règle sur un cas qui la déclenche, et des patchs toujours applicables."""
from __future__ import annotations

import math
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from advisor import drafts, report, rules
from advisor.speedup import expected_speedup
from advisor import usage as usage_mod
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
    if "idle_timeout_seconds" in patch:
        body["idle_timeout_seconds"] = patch["idle_timeout_seconds"]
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


# ── Prompt cache hôte (--cache-ram) ───────────────────────────────────────────

def _unified(tmp_path: Path, **kwargs: Any) -> dict:
    return report.build(_inputs(tmp_path, unified=True, **kwargs))


def test_prompt_cache_hote_propose_un_plafond_qui_tient_dans_la_marge(tmp_path: Path) -> None:
    rep = _unified(tmp_path, budget_gb=8.0, vram_gb=8.0)
    finding = _ids(rep)["memory.prompt_cache_ram"]
    assert (finding["category"], finding["severity"], finding["confidence"]) == (
        "memory", "warning", "computed",
    )
    mib = finding["patch"]["llama_params"]["cache_ram_mib"]
    headroom = rep["memory"]["headroom_gb"]
    assert finding["patch"] == {"llama_params": {"cache_ram_mib": mib}}
    assert mib % 512 == 0 and mib > 0
    # Le plus grand multiple de 512 Mio qui tient (la marge est arrondie à 0,01 Gio).
    assert mib / 1024 <= headroom + 0.01 and (mib + 512) / 1024 > headroom - 0.01
    assert finding["evidence"]["prompt_cache_mib"] == 8192
    assert "défaut de llama-server" in finding["detail"]
    # Un plafond n'est pas une allocation : le patch ne change pas l'empreinte.
    assert abs(finding["memory_delta_gb"]) < 0.001
    assert finding["fits_after"] is True
    _apply(rep, finding["patch"])


def test_prompt_cache_hote_silencieux_quand_le_plafond_tient(tmp_path: Path) -> None:
    # Contrôle positif : la même configuration, au défaut de 8 Gio, déclenche la règle.
    assert "memory.prompt_cache_ram" in _ids(_unified(tmp_path / "default", budget_gb=8.0, vram_gb=8.0))
    fits = _unified(tmp_path / "fits", budget_gb=8.0, vram_gb=8.0,
                    llama_params=_params(cache_ram_mib=1024))
    assert "memory.prompt_cache_ram" not in _ids(fits)
    disabled = _unified(tmp_path / "off", budget_gb=8.0, vram_gb=8.0,
                        llama_params=_params(cache_ram_mib=0))
    assert "memory.prompt_cache_ram" not in _ids(disabled)


def test_prompt_cache_hote_reserve_a_la_memoire_unifiee(tmp_path: Path) -> None:
    assert "memory.prompt_cache_ram" in _ids(_unified(tmp_path / "u", budget_gb=8.0, vram_gb=8.0))
    discrete = report.build(_inputs(tmp_path / "d", unified=False, budget_gb=8.0, vram_gb=8.0))
    assert "memory.prompt_cache_ram" not in _ids(discrete)


def test_prompt_cache_hote_sans_limite_est_signale(tmp_path: Path) -> None:
    # Budget très large : un plafond de 8 Gio tiendrait, pas l'absence de plafond.
    assert "memory.prompt_cache_ram" not in _ids(_unified(tmp_path / "ok", budget_gb=64.0, vram_gb=8.0))
    rep = _unified(tmp_path / "inf", budget_gb=64.0, vram_gb=8.0,
                   llama_params=_params(cache_ram_mib=-1))
    finding = _ids(rep)["memory.prompt_cache_ram"]
    assert "sans limite" in finding["detail"]
    assert finding["patch"]["llama_params"]["cache_ram_mib"] % 512 == 0


def test_prompt_cache_hote_zero_quand_la_marge_est_trop_mince(tmp_path: Path) -> None:
    footprint = _unified(tmp_path / "probe", budget_gb=64.0, vram_gb=8.0)["memory"]["footprint_gb"]
    rep = _unified(tmp_path / "tight", budget_gb=footprint + 0.2, vram_gb=8.0)
    finding = _ids(rep)["memory.prompt_cache_ram"]
    assert finding["patch"] == {"llama_params": {"cache_ram_mib": 0}}
    assert "désactive" in finding["detail"]
    _apply(rep, finding["patch"])


def test_prompt_cache_hote_laisse_la_place_a_does_not_fit(tmp_path: Path) -> None:
    rep = _unified(tmp_path, budget_gb=0.05, vram_gb=0.05)
    ids = _ids(rep)
    assert "memory.does_not_fit" in ids  # contrôle positif : le plan ne tient pas
    assert "memory.prompt_cache_ram" not in ids


# ── Contexte réellement alloué ────────────────────────────────────────────────

def _measured_ctx(n_ctx: int, **params: Any) -> dict[str, Any]:
    return {"target": {"n_ctx": n_ctx, "n_ctx_seq": n_ctx // 4}, "draft": None,
            "llama_params": _params(ctx_size=32768, **params), "speculative": None,
            "measured_at": "2026-12-10T10:00:00+00:00"}


def test_contexte_reduit_au_chargement(tmp_path: Path) -> None:
    rep = report.build(_inputs(tmp_path, measured=_measured_ctx(16384)))
    finding = _ids(rep)["context.reduced_at_load"]
    assert (finding["category"], finding["severity"], finding["confidence"]) == (
        "context", "warning", "measured",
    )
    assert finding["patch"] is None
    assert finding["evidence"]["ctx_size"] == 32768 and finding["evidence"]["n_ctx"] == 16384
    assert "32 768" in finding["detail"] and "16 384" in finding["detail"]


def test_contexte_reduit_silencieux_sans_cause_comparable(tmp_path: Path) -> None:
    # Contrôle positif : le cas de base déclenche la règle.
    assert "context.reduced_at_load" in _ids(report.build(_inputs(tmp_path / "a", measured=_measured_ctx(16384))))
    for name, measured in {
        "complet": _measured_ctx(32768),
        "agrandi": _measured_ctx(33024),
        "autre_parallel": _measured_ctx(16384, parallel=2),
        "autre_kv_unified": _measured_ctx(16384, kv_unified=True),
        "autre_ctx": {**_measured_ctx(16384), "llama_params": _params(ctx_size=16384)},
        "sans_n_ctx": {**_measured_ctx(16384), "target": {}},
        "sans_mesure": None,
    }.items():
        rep = report.build(_inputs(tmp_path / name, measured=measured))
        assert "context.reduced_at_load" not in _ids(rep), name


# ── Points d'équilibre du draft ───────────────────────────────────────────────

def _draft_spec(tmp_path: Path, draft_mib: int, draft_max: int, spec_type: str = "draft") -> dict:
    draft = Spec(tokens=vocab(400), pad_to=draft_mib * _MIB).write(tmp_path / "models", "d.gguf")
    return {"type": spec_type, "draft_path": str(draft), "draft_max": draft_max, "draft_min": 0,
            "draft_cache_type_k": "q8_0", "draft_cache_type_v": "q8_0"}


def _live(ratio: float) -> dict[str, Any]:
    return {"speculative_acceptance_ratio": ratio, "speculative_drafts_total": 400}


def test_draft_lourd_ralentit_malgre_une_acceptation_correcte(tmp_path: Path) -> None:
    # Draft à 50 % de la cible, 8 tokens par passe : 50 % d'acceptation ne suffit pas.
    rep = report.build(_inputs(tmp_path, speculative=_draft_spec(tmp_path, 32, 8), live=_live(0.5)))
    finding = _ids(rep)["acceleration.low_acceptance"]
    assert finding["evidence"]["estimated_gain"] < 1.0
    assert finding["evidence"]["cost_ratio"] == pytest.approx(0.5, abs=0.02)
    assert "Leviathan" in finding["detail"]
    assert "tailles de fichier" in finding["detail"]
    assert finding["patch"]["speculative"]["draft_max"] == 4
    _apply(rep, finding["patch"])


def test_draft_leger_reste_utile_malgre_une_acceptation_basse(tmp_path: Path) -> None:
    spec = _draft_spec(tmp_path, 4, 2)
    rep = report.build(_inputs(tmp_path, speculative=spec, live=_live(0.3)))
    assert "acceleration.low_acceptance" not in _ids(rep)
    # Contrôle positif : sans coût connu (MTP, mêmes 30 %), le seuil fixe s'applique encore.
    mtp = {"type": "mtp", "draft_max": 8, "draft_min": 0, "draft_p_min": 0.0}
    fixed = report.build(_inputs(tmp_path / "mtp", Spec(nextn=1, tokens=vocab(400), pad_to=64 * _MIB),
                                 speculative=mtp, live=_live(0.3)))
    finding = _ids(fixed)["acceleration.low_acceptance"]
    assert "estimated_gain" not in finding["evidence"]


def test_draft_a_l_equilibre_garde_le_seuil_d_acceptation(tmp_path: Path) -> None:
    # Gain estimé entre 1,0 et 1,05 : le seuil de 35 % reste la règle.
    from advisor.speedup import expected_speedup

    cost, g = 0.0625, 8  # draft 4 Mio pour une cible de 64 Mio
    ratio = next(r / 1000 for r in range(100, 600) if 1.0 <= expected_speedup(r / 1000, g, cost) < 1.05)
    assert ratio < 0.35
    rep = report.build(_inputs(tmp_path, speculative=_draft_spec(tmp_path, 4, g), live=_live(ratio)))
    finding = _ids(rep)["acceleration.low_acceptance"]
    assert 1.0 <= finding["evidence"]["estimated_gain"] < 1.05


def test_ngram_garde_les_seuils_fixes(tmp_path: Path) -> None:
    spec = {"type": "ngram-mod", "ngram_n": 24, "draft_min": 48, "draft_max": 64}
    low = report.build(_inputs(tmp_path / "low", speculative=spec, live=_live(0.2)))
    assert "acceleration.low_acceptance" in _ids(low)
    ok = report.build(_inputs(tmp_path / "ok", speculative=spec, live=_live(0.5)))
    assert "acceleration.low_acceptance" not in _ids(ok)


# ── Têtes EAGLE-3 / DFlash ────────────────────────────────────────────────────

def test_conseil_eagle3_dflash_nomme_le_bon_type() -> None:
    for option in (
        drafts.AdvancedOption("eagle3", "AngelSlim/Qwen3-4B_eagle3", "Qwen3 4B"),
        drafts.AdvancedOption("dflash", "z-lab/Qwen3-4B-DFlash", "Qwen3 4B"),
    ):
        finding = rules._advanced_finding(option)
        assert f"speculative.type='{option.method}'" in finding.detail
        assert "comme draft" not in finding.detail
        assert "non éprouvé" in finding.detail


def test_tete_eagle3_hors_regle_de_vocabulaire_et_ajustee_par_l_acceptation(tmp_path: Path) -> None:
    head = Spec(tokens=vocab(400, prefix="z"), pad_to=4 * _MIB).write(tmp_path / "models", "h.gguf")
    base = {"draft_path": str(head), "draft_max": 8, "draft_min": 0, "draft_p_min": 0.0}
    # Contrôle positif : ce vocabulaire différent bloque un draft séparé…
    rep = report.build(_inputs(tmp_path / "draft", speculative={"type": "draft", **base}))
    assert "acceleration.draft_incompatible" in _ids(rep)
    # …mais pas une tête convertie contre la cible (vocabulaire hérité à la conversion).
    for spec_type in ("eagle3", "dflash"):
        spec = {"type": spec_type, **base}
        rep = report.build(_inputs(tmp_path / spec_type, speculative=spec, live=_live(0.1)))
        ids = _ids(rep)
        assert "acceleration.draft_incompatible" not in ids
        patch = ids["acceleration.low_acceptance"]["patch"]
        assert patch["speculative"]["draft_max"] == 4
        # Pas de gain calculé : la taille de la tête ne dit rien de son coût.
        assert "estimated_gain" not in ids["acceleration.low_acceptance"]["evidence"]
        _apply(rep, patch)


def test_compagnon_mtp_local_propose_type_mtp_sans_doublon_integre(tmp_path: Path) -> None:
    from tests.gguf_factory import tensor

    companion = Spec(
        arch="nemochonk", name="NemoChonk MTP", blocks=41, embd=3072,
        tokens=vocab(400), tensors=[tensor("blk.40.attn_k.weight", [3072, 256])],
        pad_to=4 * _MIB,
    ).write(tmp_path / "models", "nemochonk-mtp-Q8_0.gguf")

    # Cible déclarant nextn=1 sans tenseurs MTP embarqués : seul le compagnon est proposé.
    target_no_embedded = Spec(
        arch="nemochonk", blocks=40, embd=3072, nextn=1,
        tokens=vocab(400), pad_to=64 * _MIB,
    )
    rep = report.build(_inputs(tmp_path / "comp", target_no_embedded, local_files=[companion]))
    ids = _ids(rep)
    assert "acceleration.mtp_available" not in ids
    local_finding = ids["acceleration.local_draft"]
    assert local_finding["patch"]["speculative"] == {
        "type": "mtp",
        "draft_path": str(companion),
        "draft_max": rules.MTP_DRAFT_MAX,
        "draft_cache_type_k": "q8_0",
        "draft_cache_type_v": "q8_0",
    }
    _apply(rep, local_finding["patch"])

    # Contrôle positif : si la cible embarque vraiment des tenseurs `.mtp.`, l'option intégrée reste proposée.
    embedded_tensors = [
        tensor("token_embd.weight", [3072, 400]),
        tensor("blk.0.attn_k.weight", [3072, 256]),
        tensor("blk.0.mtp.proj.weight", [3072, 3072]),
    ]
    target_embedded = Spec(
        arch="nemochonk", blocks=40, embd=3072, nextn=1,
        tokens=vocab(400), tensors=embedded_tensors, pad_to=64 * _MIB,
    )
    rep_emb = report.build(_inputs(tmp_path / "emb", target_embedded, local_files=[companion]))
    assert "acceleration.mtp_available" in _ids(rep_emb)


def test_compagnon_mtp_configure_signale_cache_kv_f16_et_fichier_illisible(tmp_path: Path) -> None:
    companion = Spec(tokens=vocab(400), pad_to=4 * _MIB).write(tmp_path / "models", "mtp-Q4_K.gguf")
    for cache_fields in ({}, {"draft_cache_type_k": "f16", "draft_cache_type_v": "f16"}):
        spec = {"type": "mtp", "draft_path": str(companion), "draft_max": 3, **cache_fields}
        rep = report.build(_inputs(tmp_path / "ok", speculative=spec))
        finding = _ids(rep)["acceleration.draft_kv_f16"]
        assert finding["patch"]["speculative"]["type"] == "mtp"
        assert finding["patch"]["speculative"]["draft_cache_type_k"] == "q8_0"
        assert finding["patch"]["speculative"]["draft_cache_type_v"] == "q8_0"
        assert finding["memory_delta_gb"] < 0
        _apply(rep, finding["patch"])

    broken = tmp_path / "models" / "broken-mtp.gguf"
    broken.write_bytes(b"not-a-gguf")
    rep_broken = report.build(_inputs(
        tmp_path / "broken",
        speculative={"type": "mtp", "draft_path": str(broken), "draft_max": 3},
    ))
    assert "acceleration.draft_unreadable" in _ids(rep_broken)

    # Contrôle positif : MTP intégré (sans draft_path) ne déclenche pas ces constats.
    rep_integrated = report.build(_inputs(
        tmp_path / "int", Spec(nextn=1, tokens=vocab(400), pad_to=64 * _MIB),
        speculative={"type": "mtp", "draft_max": 3},
    ))
    assert "acceleration.draft_kv_f16" not in _ids(rep_integrated)
    assert "acceleration.draft_unreadable" not in _ids(rep_integrated)


# ── Forme des requêtes : attente, cache de prompt, vérification d'un changement ─

def _timed_usage(**changes: Any) -> UsageProfile:
    base = dict(
        timed_requests=300, cache_hit_ratio=0.6, p50_wait_ms=100, p95_wait_ms=300,
        prefill_time_share=0.3, concurrency_from_timings=True,
    )
    base.update(changes)
    return _usage(**base)


def test_slots_pas_de_constat_quand_personne_n_attend(tmp_path: Path) -> None:
    """Un pic reconstruit ne suffit pas si l'attente mesurée est faible (contrôle positif inclus)."""
    params = _params(parallel=2, kv_unified=True)
    peaky = dict(peak_concurrency=6, p95_concurrency=4.0)
    # Contrôle positif : sans chronométrage, le même pic lève le constat.
    rep = report.build(_inputs(tmp_path / "untimed", llama_params=params, usage=_usage(**peaky)))
    assert "throughput.slots" in _ids(rep)
    # Chronométré et sans attente : silence.
    rep = report.build(_inputs(
        tmp_path / "calm", llama_params=params, usage=_timed_usage(**peaky, p95_wait_ms=400),
    ))
    assert "throughput.slots" not in _ids(rep)


def test_slots_attente_mesuree_donne_la_duree_et_la_confiance(tmp_path: Path) -> None:
    # Les intervalles chronométrés ne montrent pas plus de 2 requêtes à la fois ;
    # c'est l'attente (p95 de 8 s) qui prouve le manque de slots.
    rep = report.build(_inputs(
        tmp_path, llama_params=_params(parallel=2, kv_unified=True),
        usage=_timed_usage(peak_concurrency=2, p95_concurrency=2.0, p50_wait_ms=2500, p95_wait_ms=8000),
    ))
    finding = _ids(rep)["throughput.slots"]
    assert finding["confidence"] == "measured"
    assert finding["severity"] == "warning"
    assert "8.0 s" in finding["title"] and "2.5 s" in finding["detail"]
    assert finding["evidence"]["p95_wait_ms"] == 8000
    assert finding["patch"] == {"llama_params": {"parallel": 3}}
    assert finding["action"] == {"kind": "ab_test"}
    _apply(rep, finding["patch"])


def test_slots_requetes_differees_priment_sur_l_attente_calme(tmp_path: Path) -> None:
    rep = report.build(_inputs(
        tmp_path, llama_params=_params(parallel=2, kv_unified=True),
        usage=_timed_usage(peak_concurrency=2, p95_concurrency=2.0, p95_wait_ms=50),
        live={"requests_deferred": 3},
    ))
    finding = _ids(rep)["throughput.slots"]
    assert finding["confidence"] == "measured" and finding["evidence"]["requests_deferred"] == 3


_LONG_RECOMPUTED = dict(
    p50_prompt_tokens=6000, prefill_time_share=0.8, cache_hit_ratio=0.05,
)


def test_cache_de_prompt_faible_explique_avec_les_chiffres(tmp_path: Path) -> None:
    rep = report.build(_inputs(tmp_path, usage=_timed_usage(**_LONG_RECOMPUTED)))
    finding = _ids(rep)["throughput.prompt_cache_low"]
    assert (finding["category"], finding["severity"], finding["confidence"]) == (
        "throughput", "info", "heuristic",
    )
    assert finding["patch"] is None and finding["action"] is None
    assert finding["evidence"]["cache_hit_ratio"] == 0.05
    assert "5 %" in finding["title"] and "80 %" in finding["detail"]
    assert "slot_prompt_similarity" in finding["detail"] and "kv_unified" in finding["detail"]
    assert "cache_reuse" not in finding["detail"] and "cache_reuse" not in str(finding["evidence"])


@pytest.mark.parametrize("change", [
    dict(cache_hit_ratio=0.5),          # le cache sert déjà
    dict(cache_hit_ratio=None),         # pas assez de lignes chronométrées
    dict(p50_prompt_tokens=1500),       # prompts courts
    dict(prefill_time_share=0.3),       # la génération domine
    dict(requests=10),                  # trafic non significatif
])
def test_cache_de_prompt_faible_se_tait_hors_de_ses_conditions(tmp_path: Path, change) -> None:
    triggering = report.build(_inputs(tmp_path / "t", usage=_timed_usage(**_LONG_RECOMPUTED)))
    assert "throughput.prompt_cache_low" in _ids(triggering)           # contrôle positif
    rep = report.build(_inputs(tmp_path / "x", usage=_timed_usage(**{**_LONG_RECOMPUTED, **change})))
    assert "throughput.prompt_cache_low" not in _ids(rep)


def _window(timed: int = 80, decode: float | None = 50.0, prefill: float | None = 800.0,
            wait: int | None = 300, requests: int | None = None, errors: int = 0) -> usage_mod.WindowStats:
    return usage_mod.WindowStats(
        requests=requests if requests is not None else timed, errors=errors,
        timed_requests=timed, decode_tps=decode, prefill_tps=prefill, p95_wait_ms=wait,
    )


def _effect(before: usage_mod.WindowStats, after: usage_mod.WindowStats,
            keys: tuple[str, ...] = ("llama_params",)) -> usage_mod.ConfigEffect:
    return usage_mod.ConfigEffect(
        changed_at="2026-12-09T10:00:00+00:00", changed_keys=keys, before=before, after=after,
    )


def test_verification_regression_de_generation(tmp_path: Path) -> None:
    rep = report.build(_inputs(
        tmp_path, config_effect=_effect(_window(decode=50.0), _window(decode=40.0)),
    ))
    finding = _ids(rep)["measurement.config_change"]
    assert (finding["severity"], finding["confidence"], finding["category"]) == (
        "warning", "measured", "measurement",
    )
    assert "20 % plus lente" in finding["title"]
    assert finding["patch"] is None, "le journal ne garde pas les anciennes valeurs"
    assert finding["evidence"]["before"]["decode_tps"] == 50.0
    assert finding["evidence"]["after"]["decode_tps"] == 40.0
    assert "llama_params" in finding["evidence"]["changed_keys"]


def test_verification_amelioration_et_stabilite_sont_des_infos(tmp_path: Path) -> None:
    faster = _ids(report.build(_inputs(
        tmp_path / "a", config_effect=_effect(_window(decode=50.0), _window(decode=60.0)),
    )))["measurement.config_change"]
    assert faster["severity"] == "info" and "20 % plus rapide" in faster["title"]
    stable = _ids(report.build(_inputs(
        tmp_path / "b", config_effect=_effect(_window(decode=50.0), _window(decode=48.0)),
    )))["measurement.config_change"]
    assert stable["severity"] == "info" and "stable" in stable["title"]


def test_verification_erreurs_serveur_en_hausse(tmp_path: Path) -> None:
    rep = report.build(_inputs(tmp_path, config_effect=_effect(
        _window(requests=100, errors=0), _window(requests=100, errors=12),
    )))
    finding = _ids(rep)["measurement.config_change"]
    assert finding["severity"] == "warning" and "erreurs" in finding["title"]
    # Quelques erreurs isolées ne sont pas une hausse nette.
    rep = report.build(_inputs(tmp_path / "few", config_effect=_effect(
        _window(requests=100, errors=0), _window(requests=100, errors=2),
    )))
    assert _ids(rep)["measurement.config_change"]["severity"] == "info"


def test_verification_silence_sans_assez_de_lignes_ou_hors_relance(tmp_path: Path) -> None:
    ok = report.build(_inputs(tmp_path / "ok", config_effect=_effect(_window(), _window())))
    assert "measurement.config_change" in _ids(ok)                      # contrôle positif
    few_after = _effect(_window(), _window(timed=rules.MIN_REQUESTS - 1))
    few_before = _effect(_window(timed=0), _window())
    description_only = _effect(_window(), _window(decode=10.0), keys=("description", "vram_gb"))
    for n, effect in enumerate((few_after, few_before, description_only, None)):
        rep = report.build(_inputs(tmp_path / f"s{n}", config_effect=effect))
        assert "measurement.config_change" not in _ids(rep)


def test_verification_ne_depend_pas_de_l_en_tete_gguf() -> None:
    """Règle du journal : appliquée même quand le GGUF est illisible."""
    ctx = rules.Context(
        model_id="m", llama_params={}, speculative=None, vram_gb=4.0, unified=False,
        header=None, plan=None, replan=lambda patch: None,
        config_effect=_effect(_window(decode=50.0), _window(decode=30.0)),
    )
    findings = rules.evaluate(ctx, rules.EVENT_RULES)
    assert [f.id for f in findings] == ["measurement.config_change"]


# ── Contexte surdimensionné sous pression mémoire (F3) ────────────────────────

def _evictions(n: int = 3, **extra: Any) -> dict[str, Any]:
    return {"window_hours": 24, "counts": {"evicted": n, "load_ok": n, **extra}, "timeline": []}


def _pressure(tmp_path: Path, *, events: dict | None = None, **kwargs: Any) -> dict:
    base: dict[str, Any] = dict(
        llama_params=_params(ctx_size=65536, parallel=1), budget_gb=64.0, vram_gb=8.0,
        usage=_usage(max_total_tokens=5000), events=_evictions() if events is None else events,
    )
    base.update(kwargs)
    return report.build(_inputs(tmp_path, **base))


def test_contexte_surdimensionne_propose_la_plus_grande_requete_plus_marge(tmp_path: Path) -> None:
    rep = _pressure(tmp_path)
    finding = _ids(rep)["context.oversized_under_pressure"]
    assert (finding["category"], finding["severity"], finding["confidence"]) == (
        "context", "opportunity", "computed",
    )
    # 5 000 × 1,25 = 6 250 → 8 192 (multiple de 4 096) ; un seul slot.
    assert finding["patch"]["llama_params"] == {"ctx_size": 8192}
    assert finding["memory_delta_gb"] < -1.0
    assert finding["fits_after"] is True
    # vram_gb recalculé sur le plan après patch, comme `memory.does_not_fit`.
    assert 0 < finding["patch"]["vram_gb"] < 8.0
    assert finding["evidence"]["freed_gb"] >= 1.0
    assert "refusée" in finding["detail"], "la contrepartie est dite"
    _apply(rep, finding["patch"])


def test_contexte_surdimensionne_multiplie_par_les_slots_sans_kv_unifie(tmp_path: Path) -> None:
    rep = _pressure(tmp_path, llama_params=_params(ctx_size=65536, parallel=4))
    finding = _ids(rep)["context.oversized_under_pressure"]
    assert finding["patch"]["llama_params"] == {"ctx_size": 8192 * 4}
    # Avec kv_unified : le cache est partagé, pas de multiplication.
    shared = _pressure(
        tmp_path / "u", llama_params=_params(ctx_size=65536, parallel=4, kv_unified=True),
    )
    assert _ids(shared)["context.oversized_under_pressure"]["patch"]["llama_params"] == {"ctx_size": 8192}


def test_contexte_surdimensionne_ne_descend_jamais_sous_4096_par_requete(tmp_path: Path) -> None:
    rep = _pressure(tmp_path, usage=_usage(max_total_tokens=300))
    assert _ids(rep)["context.oversized_under_pressure"]["patch"]["llama_params"] == {"ctx_size": 4096}


def test_contexte_surdimensionne_silencieux_hors_conditions(tmp_path: Path) -> None:
    # Contrôle positif : la configuration de base déclenche la règle.
    assert "context.oversized_under_pressure" in _ids(_pressure(tmp_path / "base"))
    cases = {
        "peu d'évictions": dict(events=_evictions(2)),
        "pas de journal": dict(events={"window_hours": 24, "counts": {}, "timeline": []}),
        "trafic non significatif": dict(usage=_usage(requests=10)),
        "contexte déjà ajusté": dict(usage=_usage(max_total_tokens=40000)),
        # 65 536 / 2 slots = 32 768 par requête < 2 × 16 500 : pas le double.
        "moins du double": dict(llama_params=_params(ctx_size=65536, parallel=2),
                                usage=_usage(max_total_tokens=16500)),
        "gain sous 1 Gio": dict(llama_params=_params(ctx_size=16384, parallel=1)),
    }
    for name, kwargs in cases.items():
        rep = _pressure(tmp_path / name.replace(" ", "_").replace("'", ""), **kwargs)
        assert "context.oversized_under_pressure" not in _ids(rep), name


def test_contexte_surdimensionne_et_lru_thrash_ne_se_contredisent_pas(tmp_path: Path) -> None:
    ids = _ids(_pressure(tmp_path))
    assert "context.oversized_under_pressure" in ids
    assert "context.oversized_under_pressure" in ids["stability.lru_thrash"]["detail"]
    # Pas d'invitation à agrandir le contexte alors qu'on propose de le réduire.
    assert "context.room_to_grow" not in ids
    # Contrôle positif : sans pression, la même config invite bien à agrandir.
    calm = _ids(_pressure(tmp_path / "calm", events=_evictions(0), usage=_usage(max_total_tokens=40000),
                          llama_params=_params(ctx_size=16384, parallel=1)))
    assert "context.room_to_grow" in calm
    assert "context.oversized_under_pressure" not in _ids(
        _pressure(tmp_path / "calm2", events=_evictions(0))
    )


# ── Déchargement d'inactivité puis rechargement (F2) ──────────────────────────

_T0 = datetime(2026, 12, 11, 8, 0, 0, tzinfo=timezone.utc)


def _idle_timeline(gaps: list[float], *, load_seconds: float | None = 20.0,
                   cycle: float = 3000.0, idle_seconds: float = 300.0) -> list[dict]:
    """Un cycle par délai : déchargement, puis chargement `gap` s plus tard (+ durée de chargement)."""
    out: list[dict] = []
    for i, gap in enumerate(gaps):
        unloaded = _T0 + timedelta(seconds=i * cycle)
        loaded = unloaded + timedelta(seconds=gap + (load_seconds or 0.0))
        out.append({"kind": "idle_unloaded", "created_at": unloaded.isoformat(), "idle_seconds": idle_seconds})
        item: dict[str, Any] = {"kind": "load_ok", "created_at": loaded.isoformat()}
        if load_seconds is not None:
            item["load_seconds"] = load_seconds
        out.append(item)
    return out


def _idle_events(gaps: list[float], *, evicted: int = 0, **kw: Any) -> dict[str, Any]:
    return {
        "window_hours": 24,
        "counts": {"idle_unloaded": len(gaps), "load_ok": len(gaps), "evicted": evicted},
        "timeline": _idle_timeline(gaps, **kw),
    }


def _idle(tmp_path: Path, events: dict, effective: int | None = 300) -> dict:
    return report.build(_inputs(tmp_path, events=events, idle_timeout_seconds=effective))


def test_idle_thrash_propose_un_delai_qui_couvre_les_retours(tmp_path: Path) -> None:
    rep = _idle(tmp_path, _idle_events([60, 100, 120, 200]))
    finding = _ids(rep)["stability.idle_thrash"]
    assert (finding["category"], finding["severity"], finding["confidence"]) == (
        "stability", "opportunity", "measured",
    )
    # p90 des délais = 200 s ; 300 + 200 = 500 → 540 s (minute supérieure).
    assert finding["patch"] == {"idle_timeout_seconds": 540}
    assert finding["evidence"]["idle_returns"] == 4
    assert finding["evidence"]["median_load_seconds"] == 20.0
    assert "plus longtemps" in finding["detail"] or "de plus" in finding["detail"]
    assert "20.0 s" in finding["detail"], "coût de chargement par retour"
    _apply(rep, finding["patch"])


def test_idle_thrash_ne_remonte_pas_apres_application(tmp_path: Path) -> None:
    """Le patch appliqué, les mêmes retours (sous l'ancien délai) sont couverts : plus de constat."""
    events = _idle_events([60, 100, 120, 200])
    before = _ids(_idle(tmp_path / "avant", events))["stability.idle_thrash"]
    applied = before["patch"]["idle_timeout_seconds"]
    after = _ids(_idle(tmp_path / "apres", events, effective=applied))
    assert "stability.idle_thrash" not in after
    # Contrôle positif : un délai trop court laisse le constat et sa proposition.
    assert _ids(_idle(tmp_path / "court", events, effective=360))["stability.idle_thrash"]["patch"]


def test_idle_thrash_delai_net_de_la_duree_de_chargement(tmp_path: Path) -> None:
    # La requête est arrivée `gap` s après le déchargement ; le chargement est
    # journalisé 20 s plus tard. Sans cette soustraction : 300 + 80 = 380 → 420.
    finding = _ids(_idle(tmp_path, _idle_events([60, 60, 60])))["stability.idle_thrash"]
    assert finding["patch"] == {"idle_timeout_seconds": 360}
    assert finding["evidence"]["median_gap_seconds"] == 60


def test_idle_thrash_plafonne_a_une_heure(tmp_path: Path) -> None:
    finding = _ids(_idle(tmp_path, _idle_events([3500, 3500, 3500]), effective=3000))["stability.idle_thrash"]
    assert finding["patch"] == {"idle_timeout_seconds": 3600}
    capped = _ids(_idle(
        tmp_path / "cap", _idle_events([600, 600, 600], idle_seconds=3600.0), effective=3600,
    ))["stability.idle_thrash"]
    assert capped["patch"] is None and capped["severity"] == "info"


def test_idle_thrash_sans_patch_quand_le_modele_est_aussi_evince(tmp_path: Path) -> None:
    rep = _idle(tmp_path, _idle_events([60, 100, 120], evicted=3))
    finding = _ids(rep)["stability.idle_thrash"]
    assert finding["patch"] is None and finding["severity"] == "info"
    assert "aggraverait la pression" in finding["detail"]
    # Contrôle positif : sans évictions, le même journal produit un patch.
    assert _ids(_idle(tmp_path / "calm", _idle_events([60, 100, 120])))["stability.idle_thrash"]["patch"]


def test_idle_thrash_silencieux_hors_conditions(tmp_path: Path) -> None:
    assert "stability.idle_thrash" in _ids(_idle(tmp_path / "base", _idle_events([60, 100, 120])))
    quiet = {
        "deux retours seulement": (_idle_events([60, 100]), 300),
        "retours lointains (> 1 h)": (_idle_events([4000, 5000, 6000]), 300),
        "jamais déchargé pour inactivité": (_idle_events([60, 100, 120]), 0),
        "sans journal chronologique": ({"window_hours": 24, "counts": {"idle_unloaded": 5}}, 300),
    }
    for name, (events, effective) in quiet.items():
        rep = _idle(tmp_path / name.split()[0], events, effective)
        assert "stability.idle_thrash" not in _ids(rep), name


def test_idle_thrash_ignore_un_dechargement_sans_retour(tmp_path: Path) -> None:
    timeline = _idle_timeline([60, 100, 120])
    timeline.insert(2, {"kind": "idle_unloaded", "created_at": (_T0 + timedelta(seconds=1)).isoformat()})
    timeline.sort(key=lambda e: e["created_at"])
    events = {"window_hours": 24, "counts": {}, "timeline": timeline}
    assert _ids(_idle(tmp_path, events))["stability.idle_thrash"]["evidence"]["idle_returns"] == 3


def test_idle_thrash_sans_delai_connu_ne_propose_pas_de_valeur(tmp_path: Path) -> None:
    finding = _ids(_idle(tmp_path, _idle_events([60, 100, 120]), effective=None))["stability.idle_thrash"]
    assert finding["patch"] is None


def test_aucune_regle_n_est_enregistree_deux_fois():
    # Une règle listée deux fois produirait son constat en double.
    assert len(set(rules.RULES)) == len(rules.RULES)
    assert set(rules.EVENT_RULES) <= set(rules.RULES)


def test_slots_ne_remonte_pas_apres_application(tmp_path: Path) -> None:
    """L'attente vécue avec l'ancien `parallel` ne fait pas proposer `parallel + 1` à nouveau."""
    waiting = _timed_usage(peak_concurrency=2, p95_concurrency=2.0, p50_wait_ms=2500, p95_wait_ms=8000)
    applied = _params(parallel=3, kv_unified=True)
    # Depuis le changement, plus personne n'attend : silence.
    calm = _effect(_window(wait=8000), _window(timed=80, wait=200))
    rep = report.build(_inputs(tmp_path / "calme", llama_params=applied, usage=waiting, config_effect=calm))
    assert "throughput.slots" not in _ids(rep)
    # Trop peu de requêtes depuis le changement pour conclure : silence aussi.
    early = _effect(_window(wait=8000), _window(timed=5, wait=9000))
    rep = report.build(_inputs(tmp_path / "tot", llama_params=applied, usage=waiting, config_effect=early))
    assert "throughput.slots" not in _ids(rep)
    # Contrôle positif : l'attente persiste après le changement → constat, mesuré depuis lui.
    still = _effect(_window(wait=8000), _window(timed=80, wait=6000))
    rep = report.build(_inputs(tmp_path / "encore", llama_params=applied, usage=waiting, config_effect=still))
    finding = _ids(rep)["throughput.slots"]
    assert finding["patch"] == {"llama_params": {"parallel": 4}}
    assert finding["evidence"]["p95_wait_ms"] == 6000 and "depuis le dernier changement" in finding["detail"]


def test_slots_sans_patch_au_plafond(tmp_path: Path) -> None:
    rep = report.build(_inputs(
        tmp_path, llama_params=_params(parallel=16, kv_unified=True),
        usage=_timed_usage(peak_concurrency=16, p95_concurrency=16.0, p50_wait_ms=2500, p95_wait_ms=8000),
    ))
    finding = _ids(rep)["throughput.slots"]
    assert finding["patch"] is None and finding["severity"] == "info"


def test_un_patch_deja_en_vigueur_n_est_pas_propose() -> None:
    """Filet générique : un patch identique à la config courante est retiré du constat."""
    from types import SimpleNamespace

    ctx = SimpleNamespace(
        llama_params={"parallel": 4, "kv_unified": True, "top_k": None},
        speculative={"type": "mtp", "draft_max": 2, "draft_min": 0, "draft_p_min": 0.0},
        vram_gb=8.0, idle_timeout_seconds=600,
    )
    finding = rules.Finding(
        "x", "acceleration", "opportunity", "t", "d", "computed",
        patch={"speculative": {"type": "mtp", "draft_max": 2}},
    )
    stripped = rules._without_noop_patch(ctx, finding)
    assert stripped.patch is None and stripped.severity == "info"
    for noop in ({"llama_params": {"parallel": 4, "top_k": None}}, {"idle_timeout_seconds": 600}):
        assert rules._patch_is_noop(ctx, noop), noop
    # Contrôle positif : le moindre écart garde le patch.
    for real in (
        {"llama_params": {"parallel": 5}},
        {"speculative": {"type": "mtp", "draft_max": 3}},
        {"speculative": None},
        {"vram_gb": 9.0},
    ):
        assert rules._without_noop_patch(ctx, replace_patch(finding, real)).patch == real


def replace_patch(finding, patch):
    from dataclasses import replace

    return replace(finding, patch=patch)


# ── Gain attendu du speculative decoding (Leviathan et al. 2023) ─────────────

def test_formule_de_leviathan() -> None:
    # a = 0,8, g = 4, c = 0,1 : (1 - 0,8^5) / (0,2 × 1,4) = 0,67232 / 0,28.
    assert expected_speedup(0.8, 4, 0.1) == pytest.approx((1 - 0.8 ** 5) / (0.2 * 1.4))


def test_draft_gratuit_donne_le_nombre_attendu_de_tokens() -> None:
    assert expected_speedup(0.5, 3, 0.0) == pytest.approx(1 + 0.5 + 0.25 + 0.125)


def test_acceptation_nulle_ne_fait_que_couter() -> None:
    # Un seul token par itération (celui de la cible), pour g passes de draft en plus.
    assert expected_speedup(0.0, 4, 0.25) == pytest.approx(1 / 2.0)


def test_acceptation_totale_est_la_limite_g_plus_un() -> None:
    assert expected_speedup(1.0, 4, 0.1) == pytest.approx(5 / 1.4)
    # Continuité avec la formule générale au voisinage de 1.
    assert expected_speedup(1 - 1e-6, 4, 0.1) == pytest.approx(expected_speedup(1.0, 4, 0.1), rel=1e-4)


def test_le_point_d_equilibre_depend_du_cout_du_draft() -> None:
    # Même acceptation (50 %), même g : un draft léger accélère, un lourd ralentit.
    assert expected_speedup(0.5, 8, 0.02) > 1.0
    assert expected_speedup(0.5, 8, 0.3) < 1.0
    # L'acceptation fait basculer un même draft de part et d'autre de 1.
    assert expected_speedup(0.3, 8, 0.1) < 1.0 < expected_speedup(0.7, 8, 0.1)


@pytest.mark.parametrize(
    ("acceptance", "draft_tokens", "cost_ratio"),
    [
        (-0.1, 4, 0.1), (1.1, 4, 0.1), (math.nan, 4, 0.1), (math.inf, 4, 0.1),
        (0.5, 0, 0.1), (0.5, -2, 0.1), (0.5, 2.5, 0.1), (0.5, True, 0.1),
        (0.5, 4, -0.1), (0.5, 4, math.nan), (0.5, 4, math.inf),
        ("0.5", 4, 0.1), (0.5, 4, None),
    ],
)
def test_entrees_invalides_rendent_none(acceptance, draft_tokens, cost_ratio) -> None:
    assert expected_speedup(acceptance, draft_tokens, cost_ratio) is None
    # Contrôle positif : les mêmes valeurs valides donnent bien un nombre.
    assert expected_speedup(0.5, 4, 0.1) is not None

