"""
Calculs statistiques purs des analyses (`/admin/insights/*`) : percentiles,
histogrammes, simultanéité reconstruite. Aucune E/S.

Valeurs manquantes : les colonnes lues par `insights_data` codent « non
mesuré » par un nombre NÉGATIF (toutes les mesures sont positives ou nulles).
`measured()` les écarte ; rien d'autre ne doit lire ces colonnes brutes.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Sequence
from functools import cached_property
from itertools import accumulate
from operator import itemgetter, mul, sub

HOUR_MS = 3_600_000
MINUTE_MS = 60_000


# ── Percentiles ───────────────────────────────────────────────────────────────

def measured(values: Iterable[float]) -> list[float]:
    """Valeurs mesurées, triées."""
    return sorted([v for v in values if v >= 0])


def pick(column: Sequence, rows: Sequence[int]) -> Sequence:
    """Valeurs d'une colonne pour une liste de lignes."""
    if len(rows) < 2:  # `itemgetter` d'un seul indice ne rend pas un tuple
        return [column[i] for i in rows]
    return itemgetter(*rows)(column)


def percentile(ordered: Sequence[float], p: int) -> float | None:
    """Percentile au rang le plus proche : toujours une valeur réellement observée."""
    if not ordered:
        return None
    return round(ordered[max(1, (p * len(ordered) + 99) // 100) - 1], 2)


def percentiles(ordered: Sequence[float]) -> dict:
    return {f"p{p}": percentile(ordered, p) for p in (10, 50, 90, 95, 99)} | {"n": len(ordered)}


def ratio(part: float | None, whole: float | None) -> float | None:
    """`part / whole`, None quand rien n'a été mesuré."""
    return round((part or 0) / whole, 4) if whole else None


# ── Histogrammes ──────────────────────────────────────────────────────────────

# Bornes fixes : deux périodes se comparent barre à barre.
DURATION_EDGES_MS = (
    0, 50, 100, 200, 300, 500, 750, 1_000, 1_500, 2_000, 3_000, 5_000, 7_500, 10_000,
    15_000, 20_000, 30_000, 45_000, 60_000, 90_000, 120_000, 180_000, 300_000, 600_000,
)
TOKEN_EDGES = (0, *(2**i for i in range(5, 19)))  # 32, 64, … 262 144
PROMPT_EDGES = (0, 256, 1_024, 4_096, 16_384, 65_536)


def counts_between(ordered: Sequence[float], edges: Sequence[float]) -> list[int]:
    """Effectif de chaque intervalle [borne, borne suivante[, le dernier étant ouvert."""
    cuts = [bisect_left(ordered, edge) for edge in edges] + [len(ordered)]
    return [b - a for a, b in zip(cuts, cuts[1:])]


def histogram(ordered: Sequence[float], edges: Sequence[float]) -> list[dict]:
    """Histogramme sans les intervalles vides des deux extrémités (ceux du milieu restent)."""
    counts = counts_between(ordered, edges)
    filled = [i for i, n in enumerate(counts) if n]
    if not filled:
        return []
    return [
        {"from": edges[i], "to": edges[i + 1] if i + 1 < len(edges) else None, "count": counts[i]}
        for i in range(filled[0], filled[-1] + 1)
    ]


def linear_edges(ordered: Sequence[float], max_bins: int = 20) -> list[float]:
    """
    Bornes régulières à pas rond (1, 2 ou 5 × 10^k) couvrant jusqu'au 99e
    percentile : une valeur aberrante tombe dans l'intervalle ouvert au lieu
    d'écraser toutes les autres dans une seule barre.
    """
    top = percentile(ordered, 99)
    if not top:
        return [0]
    raw = top / max_bins
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw * (1 - 1e-9))
    return [round(i * step, 6) for i in range(math.floor(top / step) + 2)]


# ── Simultanéité ──────────────────────────────────────────────────────────────

def spread_ends_ms(end_seconds: Sequence[int], groups: Sequence[int]) -> list[int]:
    """
    Instant de fin en ms, à partir de fins journalisées à la seconde.

    Les k fins d'un même groupe (modèle) dans une même seconde sont réparties
    régulièrement dans cette seconde, dans l'ordre du journal. Les superposer
    toutes inventerait une simultanéité de 20 pour 20 embeddings de 50 ms
    servis l'un après l'autre ; allonger chaque requête d'une seconde ajouterait
    du temps d'activité qui n'a pas existé.

    `end_seconds` est croissant ; l'erreur sur chaque instant reste < 1 s.
    """
    out = [s * 1000 + 500 for s in end_seconds]
    n = len(out)
    i = 0
    while i < n - 1:
        second = end_seconds[i]
        if end_seconds[i + 1] != second:
            i += 1
            continue
        j = bisect_right(end_seconds, second, i + 1, min(n, i + 100_000))
        members: dict[int, list[int]] = {}
        for k in range(i, j):
            members.setdefault(groups[k], []).append(k)
        for rows in members.values():
            for rank, k in enumerate(rows):
                out[k] = second * 1000 + (2 * rank + 1) * 500 // len(rows)
        i = j
    return out


class Concurrency:
    """
    Nombre de requêtes actives au cours du temps, par balayage des débuts et des
    fins (ms) sur [lo, hi]. À instant égal, une fin précède un début : deux
    requêtes qui s'enchaînent ne se chevauchent pas.
    """

    def __init__(self, starts: Iterable[int], ends: Iterable[int], lo: int, hi: int) -> None:
        self.lo, self.hi = lo, max(lo, hi)
        # Un événement = instant × 2, + 1 pour un début : le tri place les fins d'abord.
        opens, closes = [], []
        for start, end in zip(starts, ends):
            if start < lo:
                start = lo
            if end > hi:
                end = hi
            if end > start:
                opens.append(start * 2 + 1)
                closes.append(end * 2)
        # Deux suites déjà presque triées : le tri final n'est qu'une fusion.
        opens.sort()
        closes.sort()
        events = opens + closes
        events.sort()
        self._times = [self.lo, *[e >> 1 for e in events]]
        self._levels = list(accumulate([1 if e & 1 else -1 for e in events], initial=0))

    @cached_property
    def _spans(self) -> list[int]:
        """Durée de chaque palier."""
        return list(map(sub, [*self._times[1:], self.hi], self._times))

    @cached_property
    def _area(self) -> list[int]:
        """Requêtes × ms accumulées avant chaque palier."""
        return list(accumulate(map(mul, self._levels, self._spans), initial=0))

    def _integral(self, t: int) -> int:
        i = bisect_right(self._times, t) - 1
        return self._area[i] + self._levels[i] * (t - self._times[i])

    def integral(self, a: int, b: int) -> int:
        """Requêtes × ms entre a et b."""
        a, b = max(a, self.lo), min(b, self.hi)
        return self._integral(b) - self._integral(a) if b > a else 0

    def average(self, a: int, b: int) -> float:
        """Niveau moyen sur la partie de [a, b] couverte par l'observation."""
        a, b = max(a, self.lo), min(b, self.hi)
        return (self._integral(b) - self._integral(a)) / (b - a) if b > a else 0.0

    def averages(self, starts: Iterable[int], ends: Iterable[int]) -> list[float]:
        """`average` de nombreux intervalles, sans un appel de méthode par requête."""
        times, levels, area, lo, hi = self._times, self._levels, self._area, self.lo, self.hi
        out = []
        for a, b in zip(starts, ends):
            if a < lo:
                a = lo
            if b > hi:
                b = hi
            if b <= a:
                out.append(0.0)
                continue
            i, j = bisect_right(times, a) - 1, bisect_right(times, b) - 1
            out.append(
                (area[j] + levels[j] * (b - times[j]) - area[i] - levels[i] * (a - times[i])) / (b - a)
            )
        return out

    def peak(self, a: int | None = None, b: int | None = None) -> int:
        a = self.lo if a is None else max(a, self.lo)
        b = self.hi if b is None else min(b, self.hi)
        if b <= a:
            return 0
        first = bisect_right(self._times, a) - 1
        return max(self._levels[first:bisect_left(self._times, b)], default=0)

    def occupancy_ms(self) -> list[int]:
        """Temps passé à chaque niveau, de 0 au maximum atteint. Leur somme vaut hi - lo."""
        out = [0] * (max(self._levels) + 1)
        for level, span in zip(self._levels, self._spans):
            out[level] += span
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out


def active_time_p95(occupancy_ms: Sequence[int]) -> int:
    """Niveau sous lequel (inclus) le modèle passe 95 % de son temps d'ACTIVITÉ."""
    active = sum(occupancy_ms[1:])
    if not active:
        return 0
    elapsed = 0
    for level, span in enumerate(occupancy_ms[1:], start=1):
        elapsed += span
        if elapsed * 100 >= active * 95:
            return level
    return len(occupancy_ms) - 1


def saturated_ratio(occupancy_ms: Sequence[int], slots: int | None) -> float | None:
    """Part du temps d'activité où tous les slots étaient pris."""
    if not slots:
        return None
    return ratio(sum(occupancy_ms[slots:]), sum(occupancy_ms[1:]))


def local_hours(lo: int, hi: int, tz_minutes: int) -> Iterator[tuple[int, int, int, int]]:
    """
    Heures locales qui recouvrent [lo, hi[ : (jour de semaine, heure, début, fin),
    lundi = 0, bornes en ms UTC. `tz_minutes` s'AJOUTE à UTC pour obtenir l'heure
    locale (Paris l'hiver : +60).
    """
    shift = tz_minutes * MINUTE_MS
    if hi <= lo:
        return
    for hour in range((lo + shift) // HOUR_MS, -(-(hi + shift) // HOUR_MS)):
        start = hour * HOUR_MS - shift
        # 1970-01-01 était un jeudi (3).
        yield (hour // 24 + 3) % 7, hour % 24, max(lo, start), min(hi, start + HOUR_MS)


def peak_per_minute(arrivals: Iterable[int]) -> tuple[int, int | None]:
    """
    Maximum d'arrivées sur 60 s GLISSANTES (sens du limiteur de débit) et
    seconde où il est atteint.
    """
    ordered = sorted(arrivals)
    best, at, first = 0, None, 0
    for i, t in enumerate(ordered):
        while ordered[first] <= t - 60:
            first += 1
        if i - first + 1 > best:
            best, at = i - first + 1, t
    return best, at


# ── Présence en mémoire ───────────────────────────────────────────────────────

def merge_segments(segments: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Réunion de segments [début, fin] : ceux qui se touchent n'en font qu'un."""
    out: list[tuple[int, int]] = []
    for start, end in sorted(segments):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out
