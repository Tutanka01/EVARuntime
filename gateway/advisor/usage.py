"""
Profil de trafic d'un modèle, tiré de `usage_log` : ce que le modèle sert vraiment.

Le registre déclare un nombre de slots et un contexte ; le journal d'usage dit
combien de requêtes arrivent EN MÊME TEMPS et quelle taille elles ont. Le
conseiller compare les deux.

La concurrence est reconstruite : chaque ligne donne l'instant de fin (à la
seconde) et la durée ; l'intervalle [fin - durée, fin] est la vie de la
requête, file d'attente comprise. C'est une estimation, et elle est présentée
comme telle.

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


def profile(rows: Iterable[Mapping[str, Any]], *, window_hours: int) -> UsageProfile:
    """Profil d'un ensemble de lignes `get_model_traffic_samples`."""
    events: list[tuple[datetime, int]] = []
    prompts: list[int] = []
    completions: list[int] = []
    totals: list[int] = []
    requests = errors = 0
    prompt_sum = completion_sum = 0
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
        duration = row.get("duration_ms")
        if end is not None and isinstance(duration, int) and duration >= 0:
            # Fin arrondie à la seconde : on l'étend d'une seconde pour ne pas
            # sous-estimer les chevauchements.
            start = end - timedelta(milliseconds=duration)
            events.append((start, 1))
            events.append((end + timedelta(seconds=1), -1))

    events.sort(key=lambda e: (e[0], e[1]))
    level = peak = 0
    levels: list[int] = []
    for _, delta in events:
        level += delta
        if delta > 0:
            levels.append(level)
        peak = max(peak, level)
    total_tokens = prompt_sum + completion_sum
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
    )
