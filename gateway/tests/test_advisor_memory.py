"""Modèle mémoire du conseiller : estimation, puis mesure poste par poste."""
from __future__ import annotations

from pathlib import Path

import pytest

from advisor import memory
from tests.gguf_factory import Spec, tensor

GIB = memory.GIB
_PARAMS = {
    "ctx_size": 32768, "parallel": 1, "ubatch_size": 512, "batch_size": 2048,
    "cache_type_k": "f16", "cache_type_v": "f16", "n_gpu_layers": 999,
    "cpu_moe": False, "n_cpu_moe": None, "kv_unified": True,
}


def _plan(header, params=None, **kwargs) -> memory.MemoryPlan:
    return memory.plan(
        header, params or _PARAMS, budget_gb=kwargs.pop("budget_gb", 48.0),
        unified=kwargs.pop("unified", False), **kwargs,
    )


def test_kv_f16_dense_calcule_depuis_l_en_tete(tmp_path: Path) -> None:
    # 36 couches KV × 8 têtes × 128 × (K + V) × 2 octets = 147 456 o/token.
    header = Spec().header(tmp_path)
    kv = memory.estimate_kv(header, cache_type_k="f16", cache_type_v="f16")
    assert kv is not None
    assert kv.per_token_bytes == 36 * 8 * 128 * 2 * 2
    assert kv.fixed_bytes == 0
    assert kv.source == "computed"


def test_kv_q8_0_coute_un_peu_plus_de_la_moitie(tmp_path: Path) -> None:
    header = Spec().header(tmp_path)
    f16 = memory.estimate_kv(header, cache_type_k="f16", cache_type_v="f16")
    q8 = memory.estimate_kv(header, cache_type_k="q8_0", cache_type_v="q8_0")
    assert f16 and q8
    assert q8.per_token_bytes / f16.per_token_bytes == pytest.approx(34 / 64)


def test_couches_kv_comptees_dans_la_table_pour_un_hybride(tmp_path: Path) -> None:
    tensors = [tensor(f"blk.{i}.attn_k.weight", [64, 64]) for i in (3, 7, 11)]
    tensors += [tensor(f"blk.{i}.ssm_in.weight", [64, 64]) for i in range(12)]
    header = Spec(arch="qwen3next", blocks=12, tensors=tensors).header(tmp_path)
    kv = memory.estimate_kv(header, cache_type_k="f16", cache_type_v="f16")
    assert kv is not None
    assert kv.per_token_bytes == 3 * 8 * 128 * 2 * 2


def test_swa_une_part_fixe_qui_ne_suit_pas_le_contexte(tmp_path: Path) -> None:
    # Gemma 3 : 1 couche globale sur 6, fenêtre de 1024 tokens.
    header = Spec(arch="gemma3", blocks=48, sliding_window=1024).header(tmp_path)
    kv = memory.estimate_kv(header, cache_type_k="f16", cache_type_v="f16", ctx_size=131072)
    assert kv is not None
    per_layer = 8 * 128 * 2 * 2
    assert kv.per_token_bytes == 8 * per_layer          # 48 // 6 couches globales
    assert kv.fixed_bytes == 40 * per_layer * 1536      # 1024 + 512 arrondi à 256
    assert "fenêtre glissante" in (kv.note or "")


def test_cpu_moe_deplace_exactement_les_experts(tmp_path: Path) -> None:
    header = Spec(experts=64, experts_used=8, blocks=4, embd=256).header(tmp_path)
    assert header.tensors and header.tensors.expert_bytes > 0
    plan = _plan(header, {**_PARAMS, "cpu_moe": True})
    weights = plan.components[0]
    assert weights.host_gb * GIB == pytest.approx(header.tensors.expert_bytes)
    assert weights.source == "computed"

    half = _plan(header, {**_PARAMS, "n_cpu_moe": 2})
    assert half.components[0].host_gb * GIB == pytest.approx(header.tensors.expert_bytes / 2)


def test_memoire_unifiee_tout_compte_contre_le_budget(tmp_path: Path) -> None:
    header = Spec(experts=64, experts_used=8, blocks=4, embd=256).header(tmp_path)
    discrete = _plan(header, {**_PARAMS, "cpu_moe": True})
    unified = _plan(header, {**_PARAMS, "cpu_moe": True}, unified=True)
    assert discrete.footprint_gb < unified.footprint_gb
    assert unified.footprint_gb == pytest.approx(unified.device_gb + unified.host_gb)


def test_draft_kv_dimensionne_sur_le_contexte_de_la_cible(tmp_path: Path) -> None:
    target = Spec().header(tmp_path, "t.gguf")
    draft = Spec(name="Draft 0.6B", blocks=28, embd=1024, heads=16, heads_kv=8).header(tmp_path, "d.gguf")
    plan = _plan(
        target, {**_PARAMS, "ctx_size": 65536},
        speculative={"type": "draft", "draft_path": "/m/d.gguf"}, draft_header=draft,
    )
    draft_kv = next(c for c in plan.components if c.key == "draft_kv")
    # f16 par défaut : 28 × 8 × 128 × 4 octets × 65 536 tokens = 7 Gio.
    assert draft_kv.device_gb == pytest.approx(28 * 8 * 128 * 4 * 65536 / GIB)
    assert "f16/f16" in draft_kv.label

    quantized = _plan(
        target, {**_PARAMS, "ctx_size": 65536},
        speculative={"type": "draft", "draft_path": "/m/d.gguf",
                     "draft_cache_type_k": "q8_0", "draft_cache_type_v": "q8_0"},
        draft_header=draft,
    )
    q_kv = next(c for c in quantized.components if c.key == "draft_kv")
    assert q_kv.device_gb < draft_kv.device_gb * 0.6


def _measured(params: dict, **target) -> dict:
    base = {
        "weights_device_mib": 10_000.0, "weights_host_mib": 300.0,
        "compute_device_mib": 400.0, "compute_host_mib": 50.0,
        "kv_bytes_per_token": 100_000.0, "kv_caches": [], "n_ctx": params["ctx_size"],
    }
    base.update(target)
    return {"target": base, "draft": None, "llama_params": params, "speculative": None}


def test_la_mesure_remplace_l_estimation_poste_par_poste(tmp_path: Path) -> None:
    header = Spec().header(tmp_path)
    measured = _measured(_PARAMS)

    same = _plan(header, _PARAMS, measured=measured)
    by_key = {c.key: c for c in same.components}
    assert by_key["weights"].source == "measured"
    assert by_key["weights"].device_gb == pytest.approx(10_000 / 1024)
    assert by_key["kv"].source == "measured"
    assert by_key["kv"].device_gb == pytest.approx(100_000 * 32768 / GIB)
    assert by_key["compute"].source == "measured"

    # Contexte doublé : le coût par token mesuré reste valable, pas les buffers.
    bigger = _plan(header, {**_PARAMS, "ctx_size": 65536}, measured=measured)
    by_key = {c.key: c for c in bigger.components}
    assert by_key["kv"].source == "measured"
    assert by_key["kv"].device_gb == pytest.approx(100_000 * 65536 / GIB)
    assert by_key["compute"].source == "estimated"

    # Autre type de cache : le coût mesuré ne vaut plus, retour au calcul.
    q8 = _plan(header, {**_PARAMS, "cache_type_k": "q8_0", "cache_type_v": "q8_0"}, measured=measured)
    assert {c.key: c for c in q8.components}["kv"].source == "computed"


def test_buffers_de_calcul_mesures_transposes_au_prorata_du_ubatch(tmp_path: Path) -> None:
    header = Spec().header(tmp_path)
    measured = _measured(_PARAMS, compute_device_mib=4000.0)
    ubatch = int(_PARAMS.get("ubatch_size", 512))

    compute = {c.key: c for c in _plan(
        header, {**_PARAMS, "ubatch_size": ubatch * 4, "batch_size": ubatch * 4}, measured=measured,
    ).components}["compute"]
    assert compute.source == "estimated"
    assert compute.device_gb == pytest.approx(4 * 4000 / 1024)

    # Contrôle positif : ubatch inchangé, batch modifié, la mesure vaut telle quelle.
    same = {c.key: c for c in _plan(
        header, {**_PARAMS, "batch_size": ubatch * 8}, measured=measured,
    ).components}["compute"]
    assert same.source == "measured"
    assert same.device_gb == pytest.approx(4000 / 1024)


def test_max_ctx_tient_compte_de_la_part_fixe() -> None:
    kv = memory.KvCost(per_token_bytes=100_000, fixed_bytes=1_000_000_000, source="computed")
    ctx = memory.max_ctx_for(kv, 5 * GIB)
    assert kv.total_bytes(ctx) <= 5 * GIB
    assert kv.total_bytes(ctx + 4096) > 5 * GIB
    assert ctx % 4096 == 0


def test_vram_recommandee_couvre_l_empreinte(tmp_path: Path) -> None:
    plan = _plan(Spec(pad_to=4 * 1024 * 1024).header(tmp_path))
    assert plan.recommended_vram_gb() >= plan.footprint_gb + memory.RUNTIME_OVERHEAD_GB


def test_tetes_eagle3_et_dflash_comptent_comme_un_draft(tmp_path: Path) -> None:
    target = Spec().header(tmp_path, "t.gguf")
    head = Spec(name="Head", blocks=1, embd=1024, heads=16, heads_kv=8,
                pad_to=64 * 1024 * 1024).header(tmp_path, "h.gguf")
    base = _plan(target)
    for spec_type in ("eagle3", "dflash"):
        plan = _plan(target, speculative={"type": spec_type, "draft_path": "/m/h.gguf"},
                     draft_header=head)
        keys = {c.key for c in plan.components}
        assert {"draft_weights", "draft_kv"} <= keys, spec_type
        assert plan.footprint_gb > base.footprint_gb
    # Positif : un type sans fichier draft n'ajoute rien (le test ne passe pas à vide).
    ngram = _plan(target, speculative={"type": "ngram-mod"}, draft_header=head)
    assert not {"draft_weights", "draft_kv"} & {c.key for c in ngram.components}


def test_plafond_du_prompt_cache_par_defaut_puis_configure(tmp_path: Path) -> None:
    header = Spec().header(tmp_path)
    default = _plan(header, unified=True)
    assert default.prompt_cache_mib == memory.PROMPT_CACHE_DEFAULT_MIB == 8192
    assert default.prompt_cache_configured is False
    assert default.prompt_cache_cap_gb == pytest.approx(8.0)

    for value, cap_gb in ((2048, 2.0), (0, 0.0), (-1, None)):
        plan = _plan(header, {**_PARAMS, "cache_ram_mib": value}, unified=True)
        assert plan.prompt_cache_mib == value
        assert plan.prompt_cache_configured is True
        assert plan.prompt_cache_cap_gb == cap_gb
        # Un plafond n'est pas une allocation : ni l'empreinte ni `fits` ne bougent.
        assert plan.footprint_gb == default.footprint_gb
        assert plan.fits == default.fits
        assert all(c.key != "prompt_cache" for c in plan.components)

    # None explicite (clé présente, valeur absente) = défaut de llama-server.
    unset = _plan(header, {**_PARAMS, "cache_ram_mib": None}, unified=True)
    assert unset.prompt_cache_configured is False
    exported = default.to_dict()
    assert exported["prompt_cache_mib"] == 8192 and exported["prompt_cache_configured"] is False
