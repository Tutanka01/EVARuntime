"""Lecture des métriques llama-server : noms du runtime épinglé (b13079)."""
from __future__ import annotations

import llama_metrics

# Extrait conforme à `tools/server/server-task.cpp` au commit épinglé : mêmes
# noms, mêmes types, une série étiquetée par position (ignorée).
_B13079_METRICS = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 3000
# HELP llamacpp:prompt_tokens_cached_total Number of prompt tokens reused from the cache
# TYPE llamacpp:prompt_tokens_cached_total counter
llamacpp:prompt_tokens_cached_total 1000
llamacpp:prompt_seconds_total 2.5
llamacpp:tokens_predicted_total 800
llamacpp:tokens_predicted_seconds_total 10
llamacpp:n_decode_total 400
llamacpp:n_tokens_max 6144
llamacpp:spec_decode_num_draft_tokens_total 600
llamacpp:spec_decode_num_accepted_tokens_total 420
llamacpp:spec_decode_num_drafts_total 100
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 90
llamacpp:prompt_tokens_seconds 1200.5
llamacpp:predicted_tokens_seconds 80.25
llamacpp:requests_processing 1
llamacpp:requests_deferred 2
llamacpp:n_busy_slots_per_decode 1.75
"""


def test_shape_lit_les_noms_du_runtime_epingle() -> None:
    shaped = llama_metrics.shape(llama_metrics.parse_prometheus(_B13079_METRICS))

    assert shaped["predicted_tokens_seconds"] == 80.25
    assert shaped["tokens_per_second"] == 80.25
    assert shaped["prompt_tokens_seconds"] == 1200.5
    assert shaped["requests_processing"] == 1
    assert shaped["requests_deferred"] == 2
    assert shaped["n_tokens_max"] == 6144
    assert shaped["busy_slots_per_decode"] == 1.75
    assert shaped["speculative_acceptance_ratio"] == 0.7
    assert shaped["speculative_drafts_total"] == 100
    assert shaped["speculative_mean_accepted"] == 4.2
    # 1000 tokens repris du cache sur 4000 tokens de prompt au total.
    assert shaped["prompt_cache_hit_ratio"] == 0.25


def test_kv_cache_usage_absent_du_runtime_epingle_vaut_none() -> None:
    shaped = llama_metrics.shape(llama_metrics.parse_prometheus(_B13079_METRICS))
    assert shaped["kv_cache_usage_ratio"] is None
    assert shaped["kv_cache_tokens"] is None


def test_series_etiquetees_ignorees() -> None:
    raw = llama_metrics.parse_prometheus(_B13079_METRICS)
    assert not any("{" in name for name in raw)
    assert "llamacpp:spec_decode_num_accepted_tokens_per_pos_total" not in raw


def test_noms_anciens_lus_en_repli_seulement() -> None:
    legacy = llama_metrics.parse_prometheus(
        "llamacpp:tokens_per_second 12\n"
        "llamacpp:n_tokens_drafted_total 200\n"
        "llamacpp:n_tokens_drafted_accepted_total 150\n"
    )
    shaped = llama_metrics.shape(legacy)
    assert shaped["tokens_per_second"] == 12
    assert shaped["speculative_acceptance_ratio"] == 0.75

    # Le nom courant prime toujours sur l'ancien.
    both = dict(legacy)
    both["llamacpp:predicted_tokens_seconds"] = 40.0
    assert llama_metrics.shape(both)["tokens_per_second"] == 40.0


def test_sans_speculative_ni_trafic_aucun_ratio_invente() -> None:
    shaped = llama_metrics.shape(
        llama_metrics.parse_prometheus("llamacpp:predicted_tokens_seconds 0\n")
    )
    assert shaped["speculative_acceptance_ratio"] is None
    assert shaped["speculative_mean_accepted"] is None
    assert shaped["prompt_cache_hit_ratio"] is None


def test_ligne_illisible_sautee() -> None:
    raw = llama_metrics.parse_prometheus("llamacpp:requests_processing abc\nbroken\n")
    assert raw == {}


def test_parse_prometheus_rejette_nan_et_inf() -> None:
    raw = llama_metrics.parse_prometheus(
        "llamacpp:requests_processing NaN\n"
        "llamacpp:requests_deferred +Inf\n"
        "llamacpp:predicted_tokens_seconds -Inf\n"
        "llamacpp:prompt_tokens_seconds 1e309\n"
        "llamacpp:tokens_predicted_total 42.5\n"
    )
    assert raw == {"llamacpp:tokens_predicted_total": 42.5}


def test_accepted_per_position_notation_scientifique_et_valeurs_invalides() -> None:
    text = (
        '# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total test\n'
        '# llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 999\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 1.5e+06\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 2E+03 1700000000\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 1.5invalide\n'
        'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="3"} 1e500\n'
    )
    assert llama_metrics.accepted_per_position(text) == [1_500_000.0, 2000.0]
