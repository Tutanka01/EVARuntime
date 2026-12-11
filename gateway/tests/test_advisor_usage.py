"""Profil de trafic : concurrence reconstruite et taille des requêtes."""
from __future__ import annotations

from advisor import usage


def _row(end: str, duration_ms: int, prompt: int = 100, completion: int = 50, status: int = 200) -> dict:
    return {
        "timestamp": end, "duration_ms": duration_ms,
        "prompt_tokens": prompt, "completion_tokens": completion, "status_code": status,
    }


def test_concurrence_reconstruite_depuis_fin_et_duree() -> None:
    rows = [
        _row("2026-12-10 10:00:10", 8000),   # 10:00:02 → 10:00:10
        _row("2026-12-10 10:00:09", 5000),   # 10:00:04 → 10:00:09
        _row("2026-12-10 10:00:07", 2000),   # 10:00:05 → 10:00:07
        _row("2026-12-10 11:00:00", 1000),   # isolée
    ]
    prof = usage.profile(rows, window_hours=168)
    assert prof.peak_concurrency == 3
    assert prof.requests == 4
    assert not prof.significant


def test_tailles_et_part_de_generation() -> None:
    rows = [_row("2026-12-10 10:00:00", 100, prompt=p, completion=c)
            for p, c in [(1000, 100)] * 40 + [(8000, 900)]]
    prof = usage.profile(rows, window_hours=24)
    assert prof.significant
    assert prof.p50_prompt_tokens == 1000
    assert prof.max_total_tokens == 8900
    assert 0 < prof.generation_share < 0.2


def test_erreurs_comptees_et_lignes_incompletes_tolerees() -> None:
    rows = [
        _row("2026-12-10 10:00:00", 100, status=503),
        {"timestamp": None, "duration_ms": None, "prompt_tokens": None, "completion_tokens": None,
         "status_code": None},
    ]
    prof = usage.profile(rows, window_hours=24)
    assert prof.errors == 1
    assert prof.requests == 2
    assert prof.peak_concurrency == 1


# ── Lignes chronométrées par llama-server ─────────────────────────────────────

def _timed(end: str, duration_ms: int, prompt_ms: int, predicted_ms: int, *,
           cached: int | None = 0, prompt: int = 100, completion: int = 50, status: int = 200) -> dict:
    return {
        **_row(end, duration_ms, prompt=prompt, completion=completion, status=status),
        "cached_tokens": cached, "prompt_ms": prompt_ms, "predicted_ms": predicted_ms,
        "ttft_ms": None,
    }


def test_sans_chronometrage_les_nouveaux_champs_sont_vides() -> None:
    """Positive control des tests suivants : des lignes non chronométrées ne donnent rien."""
    rows = [_row("2026-12-10 10:00:00", 100) for _ in range(40)]
    prof = usage.profile(rows, window_hours=24)
    assert prof.significant
    assert prof.timed_requests == 0
    assert prof.cache_hit_ratio is None and prof.prefill_time_share is None
    assert prof.p50_wait_ms is None and prof.p95_wait_ms is None
    assert prof.concurrency_from_timings is False


def test_indicateurs_chronometres_sur_assez_de_lignes() -> None:
    rows = [
        _timed("2026-12-10 10:00:00", 1500, 300, 700, cached=75, prompt=100)
        for _ in range(usage.MIN_REQUESTS)
    ]
    prof = usage.profile(rows, window_hours=24)
    assert prof.timed_requests == usage.MIN_REQUESTS
    assert prof.cache_hit_ratio == 0.75                      # 75 tokens sur 100 viennent du cache
    assert prof.prefill_time_share == 0.3                    # 300 ms de prompt sur 1000 ms
    assert prof.p50_wait_ms == prof.p95_wait_ms == 500       # 1500 - 300 - 700
    assert prof.to_dict()["cache_hit_ratio"] == 0.75
    assert prof.to_dict()["timed_requests"] == usage.MIN_REQUESTS


def test_sous_le_seuil_les_indicateurs_restent_vides_mais_les_lignes_sont_comptees() -> None:
    rows = [_timed("2026-12-10 10:00:00", 1500, 300, 700) for _ in range(usage.MIN_REQUESTS - 1)]
    prof = usage.profile(rows, window_hours=24)
    assert prof.timed_requests == usage.MIN_REQUESTS - 1
    assert prof.cache_hit_ratio is None and prof.p95_wait_ms is None
    assert prof.prefill_time_share is None


def test_attente_jamais_negative_et_percentiles() -> None:
    rows = [_timed("2026-12-10 10:00:00", 1000, 600, 600) for _ in range(10)]      # attente 0
    rows += [_timed("2026-12-10 10:00:00", 3000 + i * 100, 500, 500) for i in range(30)]
    prof = usage.profile(rows, window_hours=24)
    assert prof.p50_wait_ms is not None and prof.p95_wait_ms is not None
    assert 0 < prof.p50_wait_ms < prof.p95_wait_ms
    assert min(max(0, r["duration_ms"] - r["prompt_ms"] - r["predicted_ms"]) for r in rows) == 0


def test_cache_au_dela_du_prompt_est_plafonne() -> None:
    rows = [_timed("2026-12-10 10:00:00", 100, 10, 10, cached=500, prompt=100)
            for _ in range(usage.MIN_REQUESTS)]
    assert usage.profile(rows, window_hours=24).cache_hit_ratio == 1.0


def test_valeurs_mal_formees_tolerees() -> None:
    rows = [_timed("2026-12-10 10:00:00", 1000, 300, 300) for _ in range(usage.MIN_REQUESTS)]
    rows += [
        {**_row("2026-12-10 10:00:00", 100), "cached_tokens": -1, "prompt_ms": "x", "predicted_ms": 5},
        {**_row("2026-12-10 10:00:00", 100), "cached_tokens": True, "prompt_ms": 1.5, "predicted_ms": None},
    ]
    prof = usage.profile(rows, window_hours=24)
    assert prof.timed_requests == usage.MIN_REQUESTS
    assert prof.requests == usage.MIN_REQUESTS + 2


def test_concurrence_chronometree_ignore_l_attente_d_un_slot() -> None:
    """Trois requêtes lancées ensemble, servies l'une après l'autre : le GPU n'en voit qu'une."""
    ends = ["2026-12-10 10:00:10", "2026-12-10 10:00:20", "2026-12-10 10:00:30"]
    untimed = [_row(end, 30_000 - i * 10_000 + 10_000) for i, end in enumerate(ends)]
    timed = [_timed(end, 30_000 - i * 10_000 + 10_000, 2000, 6000) for i, end in enumerate(ends)]
    assert usage.profile(untimed, window_hours=24).peak_concurrency == 3
    prof = usage.profile(timed, window_hours=24)
    assert prof.peak_concurrency == 1
    assert prof.concurrency_from_timings is True


def test_concurrence_mixte_dit_d_ou_elle_vient() -> None:
    timed = [_timed("2026-12-10 10:00:10", 5000, 1000, 1000)]
    untimed = [_row("2026-12-10 11:00:10", 5000), _row("2026-12-10 12:00:10", 5000)]
    assert usage.profile(timed + untimed, window_hours=24).concurrency_from_timings is False
    assert usage.profile(timed * 3 + untimed, window_hours=24).concurrency_from_timings is True


# ── Avant / après un changement de configuration ──────────────────────────────

def _side(day: str, n: int, *, decode_ms: int = 1000, errors: int = 0) -> list[dict]:
    rows = [
        _timed(f"{day} 10:00:00", 1500, 200, decode_ms, cached=0, prompt=100, completion=50)
        for _ in range(n - errors)
    ]
    rows += [_row(f"{day} 10:00:00", 50, status=502) for _ in range(errors)]
    return rows


def test_comparaison_avant_apres_separe_au_changement() -> None:
    rows = _side("2026-12-08", 40) + _side("2026-12-10", 35, decode_ms=2000)
    effect = usage.config_effect(
        rows, changed_at="2026-12-09T00:00:00+00:00", changed_keys=["llama_params"],
    )
    assert effect is not None
    assert (effect.before.requests, effect.after.requests) == (40, 35)
    assert effect.before.decode_tps == 50.0                  # 50 tokens en 1 s
    assert effect.after.decode_tps == 25.0
    assert effect.before.prefill_tps == 500.0                # 100 tokens en 200 ms
    assert effect.before.p95_wait_ms == 300
    assert effect.changed_keys == ("llama_params",)


def test_comparaison_borne_l_avant_au_changement_precedent() -> None:
    rows = _side("2026-12-06", 40) + _side("2026-12-08", 40) + _side("2026-12-10", 40)
    effect = usage.config_effect(
        rows, changed_at="2026-12-09T00:00:00+00:00", since="2026-12-07T00:00:00+00:00",
    )
    assert effect is not None and effect.before.requests == 40 and effect.after.requests == 40


def test_comparaison_erreurs_serveur_seulement() -> None:
    rows = _side("2026-12-10", 40, errors=6) + [_row("2026-12-10 10:00:00", 50, status=429)]
    effect = usage.config_effect(rows, changed_at="2026-12-09T00:00:00+00:00")
    assert effect is not None and effect.after.errors == 6   # le 429 client n'en est pas un


def test_comparaison_horodatage_illisible() -> None:
    assert usage.config_effect([], changed_at="pas une date") is None
    assert usage.config_effect([], changed_at="2026-12-09T00:00:00+00:00", since="x") is None
