"""
Profil de trafic d'un modèle, tiré de `usage_log` : ce que le modèle sert vraiment.

Le registre déclare un nombre de slots et un contexte ; le journal d'usage dit
combien de requêtes arrivent EN MÊME TEMPS et quelle taille elles ont. Le
conseiller compare les deux.

La concurrence est reconstruite : chaque ligne donne l'instant de fin (à la
seconde) et la durée. Deux cas :

- ligne CHRONOMÉTRÉE (llama-server a rapporté `prompt_ms` et `predicted_ms`,
  voir `database.get_model_traffic_samples`) : la requête n'occupe le GPU que
  pendant `prompt_ms + predicted_ms` avant sa fin ; l'intervalle est celui-là,
  sans l'attente d'un slot libre ;
- ligne sans chronométrage (erreur, embeddings, runtime ancien, ligne d'avant
  la migration) : l'intervalle [fin - durée, fin] est la vie entière de la
  requête, file d'attente comprise, ce qui surestime la concurrence réelle
  (ADV-006). C'est une estimation, et elle est présentée comme telle ;
  `concurrency_from_timings` dit si l'essentiel des intervalles vient des
  lignes chronométrées.

Les lignes chronométrées donnent en plus, sur au moins `MIN_REQUESTS` lignes :
la part du prompt servie par le cache de prompt (`cache_hit_ratio`), l'attente
réelle d'une requête (`durée - prompt_ms - predicted_ms` : slot libre, file,
réseau) et la part du temps passée à traiter le prompt. `usage.prompt_tokens`
de llama-server COMPTE les tokens servis par le cache : la part cachée est
`cached_tokens / prompt_tokens`, les tokens réellement évalués sont
`prompt_tokens - cached_tokens` (`timings.prompt_n`).

Module pur ; la requête SQL vit dans `database.get_model_traffic_samples`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

# Sous ce volume, aucune recommandation de dimensionnement n'est tirée du trafic.
MIN_REQUESTS = 30


@dataclass(frozen=True)
class UsageProfile:
    window_hours: int
    requests: int
    errors: int
    peak_concurrency: int
    p95_concurrency: float
    p50_prompt_tokens: int
    p95_prompt_tokens: int
    p95_completion_tokens: int
    max_total_tokens: int
    generation_share: float
    # Lignes chronométrées par llama-server (voir le docstring du module). Les
    # indicateurs qui suivent valent None sous `MIN_REQUESTS` lignes chronométrées.
    timed_requests: int = 0
    cache_hit_ratio: float | None = None
    p50_wait_ms: int | None = None
    p95_wait_ms: int | None = None
    prefill_time_share: float | None = None
    concurrency_from_timings: bool = False

    @property
    def significant(self) -> bool:
        return self.requests >= MIN_REQUESTS

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_hours": self.window_hours,
            "requests": self.requests,
            "errors": self.errors,
            "significant": self.significant,
            "peak_concurrency": self.peak_concurrency,
            "p95_concurrency": round(self.p95_concurrency, 2),
            "p50_prompt_tokens": self.p50_prompt_tokens,
            "p95_prompt_tokens": self.p95_prompt_tokens,
            "p95_completion_tokens": self.p95_completion_tokens,
            "max_total_tokens": self.max_total_tokens,
            "generation_share": round(self.generation_share, 3),
            "timed_requests": self.timed_requests,
            "cache_hit_ratio": (
                round(self.cache_hit_ratio, 3) if self.cache_hit_ratio is not None else None
            ),
            "p50_wait_ms": self.p50_wait_ms,
            "p95_wait_ms": self.p95_wait_ms,
            "prefill_time_share": (
                round(self.prefill_time_share, 3) if self.prefill_time_share is not None else None
            ),
            "concurrency_from_timings": self.concurrency_from_timings,
        }


def _percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def _parse_ts(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace(" ", "T"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _count(value: Any) -> int | None:
    """Entier positif ou nul d'une colonne de `usage_log`, None sinon (NULL, texte…)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def profile(rows: Iterable[Mapping[str, Any]], *, window_hours: int) -> UsageProfile:
    """Profil d'un ensemble de lignes `get_model_traffic_samples`."""
    events: list[tuple[datetime, int]] = []
    prompts: list[int] = []
    completions: list[int] = []
    totals: list[int] = []
    waits: list[int] = []
    requests = errors = timed = timed_intervals = 0
    prompt_sum = completion_sum = 0
    cache_prompt_sum = cache_hit_sum = 0
    prompt_ms_sum = predicted_ms_sum = 0
    for row in rows:
        requests += 1
        status = row.get("status_code")
        if isinstance(status, int) and status >= 400:
            errors += 1
        prompt = int(row.get("prompt_tokens") or 0)
        completion = int(row.get("completion_tokens") or 0)
        if prompt or completion:
            prompts.append(prompt)
            completions.append(completion)
            totals.append(prompt + completion)
            prompt_sum += prompt
            completion_sum += completion
        end = _parse_ts(row.get("timestamp"))
        duration = _count(row.get("duration_ms"))
        prompt_ms = _count(row.get("prompt_ms"))
        predicted_ms = _count(row.get("predicted_ms"))
        is_timed = prompt_ms is not None and predicted_ms is not None
        if is_timed:
            timed += 1
            prompt_ms_sum += prompt_ms
            predicted_ms_sum += predicted_ms
            cached = _count(row.get("cached_tokens"))
            if cached is not None and prompt > 0:
                cache_prompt_sum += prompt
                cache_hit_sum += min(cached, prompt)
            if duration is not None:
                waits.append(max(0, duration - prompt_ms - predicted_ms))
        if end is not None and duration is not None:
            # Chronométrée : le GPU n'est occupé que prompt_ms + predicted_ms
            # (plafonné à la durée mesurée par la gateway : les deux horloges
            # diffèrent d'un peu). Sinon : toute la vie de la requête.
            active = min(duration, prompt_ms + predicted_ms) if is_timed else duration
            # Fin arrondie à la seconde : on l'étend d'une seconde pour ne pas
            # sous-estimer les chevauchements.
            start = end - timedelta(milliseconds=active)
            events.append((start, 1))
            events.append((end + timedelta(seconds=1), -1))
            if is_timed:
                timed_intervals += 1

    events.sort(key=lambda e: (e[0], e[1]))
    level = peak = 0
    levels: list[int] = []
    for _, delta in events:
        level += delta
        if delta > 0:
            levels.append(level)
        peak = max(peak, level)
    total_tokens = prompt_sum + completion_sum
    enough = timed >= MIN_REQUESTS
    phase_ms = prompt_ms_sum + predicted_ms_sum
    return UsageProfile(
        window_hours=window_hours,
        requests=requests,
        errors=errors,
        peak_concurrency=peak,
        p95_concurrency=float(_percentile(levels, 0.95)) if levels else 0.0,
        p50_prompt_tokens=_percentile(prompts, 0.50),
        p95_prompt_tokens=_percentile(prompts, 0.95),
        p95_completion_tokens=_percentile(completions, 0.95),
        max_total_tokens=max(totals) if totals else 0,
        generation_share=(completion_sum / total_tokens) if total_tokens else 0.0,
        timed_requests=timed,
        cache_hit_ratio=(cache_hit_sum / cache_prompt_sum) if enough and cache_prompt_sum else None,
        p50_wait_ms=_percentile(waits, 0.50) if enough and waits else None,
        p95_wait_ms=_percentile(waits, 0.95) if enough and waits else None,
        prefill_time_share=(prompt_ms_sum / phase_ms) if enough and phase_ms else None,
        # « Surtout » : plus de la moitié des intervalles reconstruits.
        concurrency_from_timings=bool(events) and timed_intervals * 2 > len(events) // 2,
    )


# ── Avant / après un changement de configuration ──────────────────────────────

@dataclass(frozen=True)
class WindowStats:
    """Ce que les lignes d'UN côté d'un changement disent de la vitesse servie."""
    requests: int
    errors: int                    # statuts >= 500 : la configuration en répond, pas le client
    timed_requests: int
    decode_tps: float | None       # tokens générés par seconde de génération
    prefill_tps: float | None      # tokens de prompt ÉVALUÉS (hors cache) par seconde de prompt
    p95_wait_ms: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "timed_requests": self.timed_requests,
            "decode_tps": round(self.decode_tps, 1) if self.decode_tps is not None else None,
            "prefill_tps": round(self.prefill_tps, 1) if self.prefill_tps is not None else None,
            "p95_wait_ms": self.p95_wait_ms,
        }


@dataclass(frozen=True)
class ConfigEffect:
    """Trafic chronométré de part et d'autre du dernier changement de configuration."""
    changed_at: str
    changed_keys: tuple[str, ...]
    before: WindowStats
    after: WindowStats


def _window_stats(rows: list[Mapping[str, Any]]) -> WindowStats:
    errors = timed = 0
    completion_sum = predicted_ms_sum = 0
    evaluated_sum = prompt_ms_sum = 0
    waits: list[int] = []
    for row in rows:
        status = row.get("status_code")
        if isinstance(status, int) and status >= 500:
            errors += 1
        prompt_ms = _count(row.get("prompt_ms"))
        predicted_ms = _count(row.get("predicted_ms"))
        if prompt_ms is None or predicted_ms is None:
            continue
        timed += 1
        completion = _count(row.get("completion_tokens")) or 0
        if completion >= 2 and predicted_ms > 0:
            completion_sum += completion
            predicted_ms_sum += predicted_ms
        prompt = _count(row.get("prompt_tokens")) or 0
        cached = _count(row.get("cached_tokens"))
        if cached is not None and prompt > cached and prompt_ms > 0:
            evaluated_sum += prompt - cached
            prompt_ms_sum += prompt_ms
        duration = _count(row.get("duration_ms"))
        if duration is not None:
            waits.append(max(0, duration - prompt_ms - predicted_ms))
    return WindowStats(
        requests=len(rows),
        errors=errors,
        timed_requests=timed,
        decode_tps=(completion_sum / (predicted_ms_sum / 1000)) if predicted_ms_sum else None,
        prefill_tps=(evaluated_sum / (prompt_ms_sum / 1000)) if prompt_ms_sum else None,
        p95_wait_ms=_percentile(waits, 0.95) if waits else None,
    )


def config_effect(
    rows: Iterable[Mapping[str, Any]],
    *,
    changed_at: str,
    since: str | None = None,
    changed_keys: Iterable[str] = (),
) -> ConfigEffect | None:
    """
    Sépare les lignes avant et après `changed_at` (horodatage du dernier
    changement de configuration). `since` (changement précédent) borne le côté
    « avant » : au-delà, les lignes relèvent d'une autre configuration. None
    si un horodatage est illisible. Sans suffisamment de lignes d'un côté, la
    décision revient à la règle (`MIN_REQUESTS`).
    """
    boundary = _parse_ts(changed_at)
    floor = _parse_ts(since) if since else None
    if boundary is None or (since and floor is None):
        return None
    before: list[Mapping[str, Any]] = []
    after: list[Mapping[str, Any]] = []
    for row in rows:
        end = _parse_ts(row.get("timestamp"))
        if end is None:
            continue
        if end >= boundary:
            after.append(row)
        elif floor is None or end >= floor:
            before.append(row)
    return ConfigEffect(
        changed_at=changed_at,
        changed_keys=tuple(changed_keys),
        before=_window_stats(before),
        after=_window_stats(after),
    )
