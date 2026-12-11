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
