"""
Lecture des métriques Prometheus de llama-server, partagée gateway / node agent.

Les noms ci-dessous sont ceux que publie le `llama-server` épinglé
(`bootstrap/runtime_pins.py`, b13468, `tools/server/server-task.cpp`). Les
versions antérieures de ce code lisaient `llamacpp:kv_cache_usage_ratio`,
`llamacpp:tokens_per_second` ou `llamacpp:n_tokens_drafted_total` : ces séries
n'existent plus dans le runtime épinglé, et la console affichait « — » pour le
débit en cluster, pour l'occupation du cache KV et pour le taux d'acceptation
du speculative decoding, sans le moindre message.

Les anciens noms restent lus en repli, pour un runtime plus ancien déclaré par
un opérateur ; ils ne priment jamais sur les noms courants.

Module pur : aucun I/O, aucun import de configuration.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

# ── Séries publiées par llama-server b13468 (`/metrics`, préfixe llamacpp:) ──
PROMPT_TOKENS_TOTAL = "llamacpp:prompt_tokens_total"
PROMPT_TOKENS_CACHED_TOTAL = "llamacpp:prompt_tokens_cached_total"
TOKENS_PREDICTED_TOTAL = "llamacpp:tokens_predicted_total"
N_TOKENS_MAX = "llamacpp:n_tokens_max"
SPEC_DRAFT_TOKENS_TOTAL = "llamacpp:spec_decode_num_draft_tokens_total"
SPEC_ACCEPTED_TOKENS_TOTAL = "llamacpp:spec_decode_num_accepted_tokens_total"
SPEC_DRAFTS_TOTAL = "llamacpp:spec_decode_num_drafts_total"
PROMPT_TOKENS_SECONDS = "llamacpp:prompt_tokens_seconds"
PREDICTED_TOKENS_SECONDS = "llamacpp:predicted_tokens_seconds"
REQUESTS_PROCESSING = "llamacpp:requests_processing"
REQUESTS_DEFERRED = "llamacpp:requests_deferred"
BUSY_SLOTS_PER_DECODE = "llamacpp:n_busy_slots_per_decode"
N_DECODE_TOTAL = "llamacpp:n_decode_total"
# Série étiquetée : `…{position="0"} 90`, une par position du draft.
SPEC_ACCEPTED_PER_POSITION = "llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
MAX_DRAFT_POSITIONS = 64
_POSITION_RE = re.compile(
    r"^\s*"
    + re.escape(SPEC_ACCEPTED_PER_POSITION)
    + r'\{position="(\d{1,3})"\}\s+(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?=\s|$)',
    re.MULTILINE,
)

# Noms d'anciens runtimes, lus seulement quand le nom courant manque.
_LEGACY = {
    PREDICTED_TOKENS_SECONDS: ("llamacpp:tokens_per_second",),
    SPEC_DRAFT_TOKENS_TOTAL: (
        "llamacpp:n_tokens_drafted_total",
        "llamacpp:speculative_draft_tokens_total",
    ),
    SPEC_ACCEPTED_TOKENS_TOTAL: (
        "llamacpp:n_tokens_drafted_accepted_total",
        "llamacpp:speculative_accepted_tokens_total",
    ),
}


def parse_prometheus(text: str) -> dict[str, float]:
    """
    Parse minimaliste du format texte Prometheus : séries scalaires sans label.

    Les séries étiquetées (`…_per_pos_total{position="3"}`) et les histogrammes
    sont ignorés ; une ligne illisible est sautée, jamais fatale.
    """
    result: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "{" in line:
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                val = float(parts[1])
            except ValueError:
                continue
            if math.isfinite(val):
                result[parts[0]] = val
    return result


def accepted_per_position(text: str) -> list[float]:
    """
    Tokens acceptés par position du draft, 0 = premier proposé (cumul).

    Une position absente vaut zéro : llama-server publie toutes celles jusqu'à
    la plus lointaine qu'il ait vue.
    """
    found: dict[int, float] = {}
    for p, v in _POSITION_RE.findall(text):
        val = float(v)
        if math.isfinite(val):
            found[int(p)] = val
    width = min(MAX_DRAFT_POSITIONS, max(found, default=-1) + 1)
    return [found.get(position, 0.0) for position in range(width)]


def value(raw: Mapping[str, float], name: str) -> float | None:
    """Valeur d'une série au nom courant, ou à défaut sous un ancien nom."""
    return _get(raw, name)


def _get(raw: Mapping[str, float], name: str) -> float | None:
    value = raw.get(name)
    if value is not None:
        return value
    for legacy in _LEGACY.get(name, ()):
        value = raw.get(legacy)
        if value is not None:
            return value
    return None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator or denominator <= 0:
        return None
    return round(min(1.0, max(0.0, numerator / denominator)), 3)


def speculative_acceptance(raw: dict[str, float]) -> float | None:
    """Part des tokens draftés acceptés par le modèle cible (0–1), None sans draft."""
    return _ratio(_get(raw, SPEC_ACCEPTED_TOKENS_TOTAL), _get(raw, SPEC_DRAFT_TOKENS_TOTAL))


def shape(raw: dict[str, float]) -> dict[str, Any]:
    """
    Projette les séries brutes sur les clés JSON stables de l'API admin.

    `kv_cache_usage_ratio` et `kv_cache_tokens` restent dans la réponse pour les
    clients existants ; le runtime épinglé ne les publie plus, ils valent donc
    None sauf runtime ancien. Les signaux qui les remplacent pour le
    dimensionnement : `busy_slots_per_decode` (concurrence réellement servie),
    `n_tokens_max` (plus longue séquence vue) et `requests_deferred`.

    `decode_tokens_per_second` (débit TOTAL), `prefill_tokens_per_second` et
    `slots_total` demandent deux relevés et `/slots` : `llama_telemetry` les
    remplit, une lecture isolée de `/metrics` les laisse à None.
    """
    predicted_tps = _get(raw, PREDICTED_TOKENS_SECONDS)
    prompt_total = _get(raw, PROMPT_TOKENS_TOTAL)
    prompt_cached = _get(raw, PROMPT_TOKENS_CACHED_TOTAL)
    drafts = _get(raw, SPEC_DRAFTS_TOTAL)
    accepted = _get(raw, SPEC_ACCEPTED_TOKENS_TOTAL)
    cache_hit = None
    if prompt_cached is not None and prompt_total is not None:
        cache_hit = _ratio(prompt_cached, prompt_cached + prompt_total)
    return {
        "kv_cache_usage_ratio": raw.get("llamacpp:kv_cache_usage_ratio"),
        "kv_cache_tokens": raw.get("llamacpp:kv_cache_tokens"),
        "requests_processing": _get(raw, REQUESTS_PROCESSING),
        "requests_deferred": _get(raw, REQUESTS_DEFERRED),
        "tokens_per_second": predicted_tps,
        "predicted_tokens_seconds": predicted_tps,
        "prompt_tokens_seconds": _get(raw, PROMPT_TOKENS_SECONDS),
        "prompt_tokens_total": prompt_total,
        "prompt_tokens_cached_total": prompt_cached,
        "prompt_cache_hit_ratio": cache_hit,
        "tokens_predicted_total": _get(raw, TOKENS_PREDICTED_TOTAL),
        "n_tokens_max": _get(raw, N_TOKENS_MAX),
        "busy_slots_per_decode": _get(raw, BUSY_SLOTS_PER_DECODE),
        "speculative_acceptance_ratio": speculative_acceptance(raw),
        "speculative_drafts_total": drafts,
        # Longueur moyenne acceptée par vérification : le gain réel du draft.
        "speculative_mean_accepted": (
            round(accepted / drafts, 2) if accepted is not None and drafts else None
        ),
        "decode_tokens_per_second": None,
        "prefill_tokens_per_second": None,
        "slots_busy": _get(raw, REQUESTS_PROCESSING),
        "slots_total": None,
    }
