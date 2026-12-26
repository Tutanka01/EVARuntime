"""Calculs purs des analyses : percentiles, histogrammes, simultanéité. Attendus calculés à la main."""
from __future__ import annotations

import insights_stats as stats


def test_percentile_is_an_observed_value_at_the_nearest_rank():
    assert stats.percentile([], 50) is None
    assert stats.percentile([7], 10) == stats.percentile([7], 99) == 7
    # Dix valeurs : rang 5 pour p50, 9 pour p90, 10 pour p95 (9,5 arrondi au-dessus).
    ten = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert [stats.percentile(ten, p) for p in (10, 50, 90, 95)] == [10, 50, 90, 100]
    assert stats.percentiles([])["n"] == 0


def test_unmeasured_values_are_dropped_but_zero_is_a_measure():
    assert stats.measured([3, -1, 0, -1, 2]) == [0, 2, 3]
    assert stats.ratio(0, 10) == 0 and stats.ratio(0, 0) is None and stats.ratio(None, 4) == 0


def test_histogram_bounds_are_half_open_and_the_last_bin_is_open():
    bins = stats.histogram([5, 10, 10, 19, 500], (0, 10, 20, 100))
    assert bins == [
        {"from": 0, "to": 10, "count": 1},
        {"from": 10, "to": 20, "count": 3},
        {"from": 20, "to": 100, "count": 0},     # vide, mais au milieu : gardé
        {"from": 100, "to": None, "count": 1},
    ]
    assert stats.histogram([12], (0, 10, 20, 100)) == [{"from": 10, "to": 20, "count": 1}]
    assert stats.histogram([], (0, 10)) == []


def test_linear_edges_are_round_and_ignore_an_outlier():
    speeds = sorted([*range(1, 100), *range(1, 100), 5000])   # p99 = 99
    edges = stats.linear_edges(speeds)
    assert edges[:3] == [0, 5, 10] and edges[-1] == 100
    assert stats.histogram(speeds, edges)[-1] == {"from": 100, "to": None, "count": 1}
    assert stats.linear_edges([]) == [0]
    assert stats.linear_edges([0.4])[:2] == [0, 0.02]


def test_concurrency_sweep():
    #  0────10        [0, 10[
    #     5────15     [5, 15[
    #             20────30
    usage = stats.Concurrency([0, 5, 20], [10, 15, 30], 0, 40)
    assert usage.occupancy_ms() == [15, 20, 5]
    assert usage.peak() == 2 and usage.peak(10, 40) == 1 and usage.peak(15, 20) == 0
    assert usage.average(0, 10) == 1.5        # 5 ms à 1, 5 ms à 2
    assert usage.average(0, 40) == 30 / 40
    assert usage.averages([0, 5, 20], [10, 15, 30]) == [1.5, 1.5, 1.0]
    # Une partie de l'intervalle hors de l'observation ne dilue pas la moyenne.
    assert usage.average(20, 60) == 0.5


def test_back_to_back_and_clipped_intervals_do_not_overlap():
    assert stats.Concurrency([0, 10], [10, 20], 0, 20).occupancy_ms() == [0, 20]
    # Commencé avant la fenêtre, fini après, durée nulle, entièrement dehors.
    clipped = stats.Concurrency([-50, 90, 40, 200], [10, 150, 40, 300], 0, 100)
    assert clipped.occupancy_ms() == [80, 20]
    empty = stats.Concurrency([], [], 0, 100)
    assert (empty.occupancy_ms(), empty.peak(), empty.average(0, 100)) == ([100], 0, 0)


def test_ends_in_the_same_second_are_spread_per_model():
    # Quatre fins du modèle 0 dans la seconde 7, une du modèle 1.
    ends = stats.spread_ends_ms([5, 7, 7, 7, 7, 7, 9], [0, 0, 0, 1, 0, 0, 0])
    assert ends == [5500, 7125, 7375, 7500, 7625, 7875, 9500]
    # Quatre embeddings de 50 ms servis dans la même seconde : jamais simultanés.
    assert stats.Concurrency([e - 50 for e in ends[1:3]], ends[1:3], 0, 10_000).peak() == 1


def test_active_time_p95_and_saturation_ignore_idle_time():
    occupancy = [1_000_000, 94, 1, 5]         # 100 ms d'activité
    assert stats.active_time_p95(occupancy) == 2
    assert stats.saturated_ratio(occupancy, 2) == 0.06
    assert stats.saturated_ratio(occupancy, 9) == 0
    assert stats.saturated_ratio(occupancy, None) is None      # slots inconnus
    assert stats.active_time_p95([500]) == 0 and stats.saturated_ratio([500], 2) is None


def test_local_hours_follow_the_offset_added_to_utc():
    # 2026-03-10 23:30 → 2026-03-11 00:30 UTC (mardi → mercredi).
    lo = 1_773_185_400_000
    utc = list(stats.local_hours(lo, lo + stats.HOUR_MS, 0))
    assert [(w, h) for w, h, _, _ in utc] == [(1, 23), (2, 0)]
    assert [(w, h) for w, h, _, _ in stats.local_hours(lo, lo + stats.HOUR_MS, 60)] == [(2, 0), (2, 1)]
    assert [(w, h) for w, h, _, _ in stats.local_hours(lo, lo + stats.HOUR_MS, -300)] == [(1, 18), (1, 19)]
    # Un fuseau à la demi-heure (Inde, +330) : 05:00 → 06:00, une seule heure locale.
    assert [(w, h) for w, h, _, _ in stats.local_hours(lo, lo + stats.HOUR_MS, 330)] == [(2, 5)]
    # Les heures recouvrent exactement l'intervalle demandé.
    assert utc[0][2] == lo and utc[-1][3] == lo + stats.HOUR_MS and utc[0][3] == utc[1][2]
    assert list(stats.local_hours(lo, lo, 0)) == []


def test_peak_per_minute_is_a_sliding_window():
    # 0, 59 : même fenêtre de 60 s ; 60 : plus celle de 0.
    assert stats.peak_per_minute([60, 0, 59]) == (2, 59)
    assert stats.peak_per_minute([]) == (0, None)


def test_merge_segments():
    assert stats.merge_segments([(120, 180), (0, 60), (60, 90), (150, 200)]) == [(0, 90), (120, 200)]
