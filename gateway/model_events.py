"""
Journal des événements de cycle de vie d'un modèle (chargé, échec, crash,
éviction, déchargement d'inactivité, configuration modifiée).

Avant ce journal, la cause d'un incident ne vivait que le temps de
l'incident : le diagnostic d'un échec de chargement n'atteignait la console
que dans un toast de 5 s, et celui d'un crash restait sur l'instance
`ServerManager`, détruite aussitôt après. Ici, chaque événement est :

- compté (compteurs Prometheus `eva_model_*_total`, durée de vie du processus) ;
- résumé en mémoire par modèle (incidents non acquittés), pour le statut que
  la console interroge en boucle sans toucher à SQLite ;
- transmis à un `sink` que la gateway branche au démarrage (`events_api.py`)
  pour la persistance en SQLite. Sans sink (node agent, tests), rien n'est
  écrit.

Module sans E/S, comme `load_report` : `model_manager.py` et
`cluster_manager.py` l'appellent sans rien savoir de la base. Un sink en échec
est journalisé et ignoré : enregistrer un événement ne casse ni ne retarde
jamais un chargement ou une requête.

Données personnelles : un événement ne porte que l'identifiant du modèle,
l'identifiant technique de requête (`request_context`) et des faits techniques
(code de sortie, durée, clés de configuration modifiées). Jamais un nom
d'utilisateur, une adresse, des notes ni le contenu d'un prompt. `detail`
reçoit des textes déjà assainis (`load_failure_diagnostic`,
`build_spawn_failure`) ; il est de nouveau borné et débarrassé des chemins
et URL ici, par précaution.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from request_context import get_request_id

log = logging.getLogger(__name__)

# ── Vocabulaire ───────────────────────────────────────────────────────────────

LOAD_OK = "load_ok"
LOAD_FAILED = "load_failed"
CRASHED = "crashed"
EVICTED = "evicted"
IDLE_UNLOADED = "idle_unloaded"
CONFIG_CHANGED = "config_changed"

KINDS: tuple[str, ...] = (
    LOAD_OK, LOAD_FAILED, CRASHED, EVICTED, IDLE_UNLOADED, CONFIG_CHANGED,
)
# Événements qui demandent l'attention de l'opérateur jusqu'à acquittement.
INCIDENT_KINDS: frozenset[str] = frozenset({LOAD_FAILED, CRASHED})

# Origine d'un chargement : route admin, requête /v1, benchmark, labo,
# watchdog (crash constaté hors requête). `unknown` reste admis.
SOURCES: tuple[str, ...] = ("admin", "v1", "benchmark", "lab", "watchdog", "unknown")

DETAIL_MAX_CHARS = 500
_STR_MAX_CHARS = 200
_LIST_MAX_ITEMS = 32

# Clés admises dans `data` : faits techniques seulement. Toute autre clé est
# ignorée, pour qu'un appel futur n'y glisse pas une donnée personnelle.
DATA_KEYS: frozenset[str] = frozenset({
    "returncode", "exit", "exit_hint", "load_seconds", "evicted_for",
    "request_id", "changed_keys", "idle_seconds", "node", "reason",
})

_URL_RE = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)
_PATH_RE = re.compile(r"(?<![\w.:-])/[^\s'\"]+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_text(text: str | None, limit: int = DETAIL_MAX_CHARS) -> str | None:
    """Borne un texte et masque chemins, URL et caractères de contrôle."""
    if not text:
        return None
    text = _CONTROL_RE.sub(" ", str(text))
    text = _URL_RE.sub("<url>", text)
    text = _PATH_RE.sub("<chemin>", text)
    text = " ".join(text.split())
    return text[:limit] or None


def _clean_value(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(str(v) for v in value) if isinstance(value, (set, frozenset)) else value
        return [clean_text(str(v), _STR_MAX_CHARS) for v in list(items)[:_LIST_MAX_ITEMS]]
    return clean_text(str(value), _STR_MAX_CHARS)


def clean_data(data: Mapping[str, Any] | None) -> dict[str, Any]:
    """Ne garde que les clés autorisées, aux valeurs bornées."""
    if not data:
        return {}
    return {k: _clean_value(v) for k, v in data.items() if k in DATA_KEYS}


# ── Origine du chargement ─────────────────────────────────────────────────────
#
# Portée par un ContextVar : la route admin, le proxy /v1, le benchmark et le
# labo la posent avant `ensure_model_loaded`, sans changer de signature. Une
# tâche asyncio hérite de la valeur du contexte qui l'a créée.

_load_source: ContextVar[str] = ContextVar("eva_load_source", default="unknown")


def set_load_source(source: str) -> None:
    """Fixe l'origine des chargements du contexte courant (requête, tâche)."""
    _load_source.set(source if source in SOURCES else "unknown")


@contextmanager
def load_source(source: str) -> Iterator[None]:
    """Variante bornée de `set_load_source`, rétablie en sortie."""
    token = _load_source.set(source if source in SOURCES else "unknown")
    try:
        yield
    finally:
        _load_source.reset(token)


def current_source() -> str:
    return _load_source.get()


# ── Événement ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelEvent:
    model_id: str
    kind: str
    source: str
    created_at: str
    detail: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def is_incident(self) -> bool:
        return self.kind in INCIDENT_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "kind": self.kind,
            "source": self.source,
            "created_at": self.created_at,
            "detail": self.detail,
            "data": dict(self.data),
        }


Sink = Callable[[ModelEvent], None]
_sink: Sink | None = None


def set_sink(sink: Sink | None) -> None:
    """Branche (ou débranche) la persistance des événements."""
    global _sink
    _sink = sink


# ── Compteurs Prometheus (durée de vie du processus) ──────────────────────────
#
# Cardinalité bornée : les identifiants viennent du registre, et au-delà de
# `MAX_COUNTER_MODELS` modèles distincts les nouveaux tombent dans une série
# de débordement. `metrics.py` n'expose que les modèles du registre.

MAX_COUNTER_MODELS = 512
_OVERFLOW = "__overflow__"
COUNTED_KINDS: tuple[str, ...] = (LOAD_FAILED, CRASHED, EVICTED)
_counters: dict[str, dict[str, int]] = {kind: {} for kind in COUNTED_KINDS}


def _count(kind: str, model_id: str) -> None:
    bucket = _counters.get(kind)
    if bucket is None:
        return
    if model_id not in bucket and len(bucket) >= MAX_COUNTER_MODELS:
        model_id = _OVERFLOW
    bucket[model_id] = bucket.get(model_id, 0) + 1


def counter(kind: str, model_id: str) -> int:
    return _counters.get(kind, {}).get(model_id, 0)


# ── Résumé des incidents non acquittés (lu par le statut) ─────────────────────

_unacked: dict[str, dict[str, Any]] = {}


def _note_incident(event: ModelEvent) -> None:
    current = _unacked.get(event.model_id)
    count = (current or {}).get("count", 0) + 1
    _unacked[event.model_id] = {
        "count": count,
        "kind": event.kind,
        "created_at": event.created_at,
    }


def incident_summary(model_id: str) -> dict[str, Any]:
    """Champs additifs du statut d'un modèle (`ModelStatusResponse`)."""
    current = _unacked.get(model_id)
    if not current:
        return {"unacked_incidents": 0, "last_incident": None}
    return {
        "unacked_incidents": current["count"],
        "last_incident": {"kind": current["kind"], "created_at": current["created_at"]},
    }


def restore_summary(model_id: str, count: int, kind: str, created_at: str) -> None:
    """Réhydrate le résumé d'un modèle depuis la base (démarrage)."""
    if count <= 0 or kind not in INCIDENT_KINDS:
        return
    _unacked[model_id] = {"count": int(count), "kind": kind, "created_at": created_at}


def acknowledge(model_id: str) -> None:
    _unacked.pop(model_id, None)


def reset() -> None:
    """Remise à zéro complète (tests)."""
    _unacked.clear()
    for bucket in _counters.values():
        bucket.clear()


# ── Enregistrement ────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(
    model_id: str,
    kind: str,
    *,
    source: str | None = None,
    detail: str | None = None,
    data: Mapping[str, Any] | None = None,
    with_request_id: bool = True,
) -> ModelEvent | None:
    """
    Enregistre un événement. Ne lève jamais : un journal en panne ne doit
    rien changer au cycle de vie du modèle.
    """
    try:
        if kind not in KINDS:
            raise ValueError(f"type d'événement inconnu : {kind!r}")
        src = source or current_source()
        payload = clean_data(data)
        request_id = get_request_id() if with_request_id else ""
        if request_id and "request_id" not in payload:
            payload["request_id"] = clean_text(request_id, 64)
        event = ModelEvent(
            model_id=str(model_id),
            kind=kind,
            source=src if src in SOURCES else "unknown",
            created_at=_now(),
            detail=clean_text(detail),
            data=payload,
        )
        _count(kind, event.model_id)
        if event.is_incident:
            _note_incident(event)
    except Exception:  # noqa: BLE001 — un journal ne casse jamais un chargement
        log.exception("Événement '%s' du modèle '%s' : enregistrement impossible", kind, model_id)
        return None
    if _sink is not None:
        try:
            _sink(event)
        except Exception:  # noqa: BLE001
            log.exception("Événement '%s' du modèle '%s' : persistance impossible", kind, model_id)
    return event


def exit_data(returncode: int | None) -> dict[str, Any]:
    """Code de sortie, sa description et la cause probable d'un arrêt par signal."""
    # Import local : ce module reste importable sans server_manager (et ses
    # dépendances), par exemple depuis les tests des règles du conseiller.
    from server_manager import describe_exit, exit_signal_hint

    out: dict[str, Any] = {"returncode": returncode, "exit": describe_exit(returncode)}
    hint = exit_signal_hint(returncode)
    if hint:
        out["exit_hint"] = hint
    return out
