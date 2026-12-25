"""
Mémoire réellement allouée par llama-server, lue dans son journal de chargement.

Avant le premier chargement, EVARuntime ne peut qu'ESTIMER la mémoire d'un
modèle (en-tête GGUF, `tuning.py`). Pendant le chargement, llama-server
journalise ce qu'il alloue vraiment, buffer par buffer et périphérique par
périphérique. Ce module transforme ces lignes en un relevé chiffré :

- poids par périphérique (GPU d'un côté, RAM hôte de l'autre) ;
- cache KV : taille, nombre de cellules, couches et types K/V, d'où le coût
  exact d'un token de contexte pour CE modèle et CE runtime — y compris les
  architectures à fenêtre glissante (SWA), hybrides ou à KV partagé, que
  l'estimation ne sait pas modéliser ;
- états récurrents (architectures hybrides) et buffers de calcul ;
- couches déchargées sur le GPU ;
- même chose, séparément, pour le modèle draft du speculative decoding.

Formats lus : ceux du llama-server épinglé (`bootstrap/runtime_pins.py`) —
`src/llama-model.cpp`, `src/llama-kv-cache.cpp`, `src/llama-context.cpp`,
`src/llama-memory-recurrent.cpp`, `common/speculative.cpp`. Les passes à blanc
de `--fit` journalisent au niveau debug : seules les allocations réelles
apparaissent ici.

Module pur, sans I/O : il ne retient que des nombres et des noms de
périphériques (`CUDA0`, `CPU_Mapped`…), jamais un chemin ni un texte libre.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

_MIB = 1024 * 1024

# Une ligne peut porter un préfixe (horodatage, niveau) : recherche, pas match.
_OFFLOADED_RE = re.compile(r"load_tensors: offloaded (\d+)/(\d+) layers to GPU")
_MODEL_BUF_RE = re.compile(r"load_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB")
_KV_BUF_RE = re.compile(r"llama_kv_cache\w*:\s+(\S+) KV buffer size =\s+([\d.]+) MiB")
_KV_SUMMARY_RE = re.compile(
    r"llama_kv_cache\w*: size =\s+([\d.]+) MiB \(\s*(\d+) cells,\s+(\d+) layers,\s+(\d+)/(\d+) seqs\), "
    r"K \((\w+)\):\s+([\d.]+) MiB(?:, V \((\w+)\):\s+([\d.]+) MiB)?"
)
_RS_BUF_RE = re.compile(r"llama_memory_recurrent\w*:\s+(\S+) RS buffer size =\s+([\d.]+) MiB")
_COMPUTE_BUF_RE = re.compile(r"\w+:\s+(\S+) compute buffer size =\s+([\d.]+) MiB")
_N_CTX_RE = re.compile(r"llama_context: n_ctx\s+= (\d+)")
_N_CTX_SEQ_RE = re.compile(r"llama_context: n_ctx_seq\s+= (\d+)")
_DRAFT_RE = re.compile(r"loading draft model")
# `SRV_INF("model loaded")` de tools/server/server.cpp : dernière ligne du
# chargement, écrite avant que /health ne réponde « ok ». Le drainage lisant
# le pipe dans l'ordre, toutes les allocations ont été vues quand elle arrive.
_LOADED_RE = re.compile(r"(?:^|\s)model loaded\s*$")
# Garde-fou : au-delà, le marqueur de fin n'arrivera plus (runtime différent).
MAX_LINES = 20_000
_DEVICE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")

# Buffers résidant en RAM hôte : CPU, CPU_Mapped, CPU_REPACK, CUDA_Host…
_HOST_MARKERS = ("CPU", "Host")


def is_host_buffer(name: str) -> bool:
    return any(marker in name for marker in _HOST_MARKERS)


@dataclass
class KvCacheReport:
    """
    Une instance de cache KV (une seule, ou base + SWA pour les modèles iSWA).

    `cells` est la taille d'UN flux (`n_ctx_seq`, `src/llama-kv-cache.cpp`) ;
    `streams` vaut 1 en KV unifié, `parallel` sinon. La taille journalisée
    couvre tous les flux.
    """
    size_mib: float
    cells: int
    layers: int
    seqs: int
    streams: int
    type_k: str
    type_v: str

    @property
    def bytes_per_cell(self) -> float:
        total_cells = self.cells * max(1, self.streams)
        return self.size_mib * _MIB / total_cells if total_cells else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "size_mib": round(self.size_mib, 2),
            "cells": self.cells,
            "layers": self.layers,
            "seqs": self.seqs,
            "streams": self.streams,
            "type_k": self.type_k,
            "type_v": self.type_v,
            "bytes_per_cell": round(self.bytes_per_cell, 1),
        }


@dataclass
class ModelMemory:
    """Allocations d'UN modèle (cible ou draft) au sein d'un même llama-server."""
    weights_mib: dict[str, float] = field(default_factory=dict)
    kv_mib: dict[str, float] = field(default_factory=dict)
    recurrent_mib: dict[str, float] = field(default_factory=dict)
    compute_mib: dict[str, float] = field(default_factory=dict)
    kv_caches: list[KvCacheReport] = field(default_factory=list)
    layers_offloaded: int | None = None
    layers_total: int | None = None
    n_ctx: int | None = None
    n_ctx_seq: int | None = None

    @staticmethod
    def _split(values: dict[str, float]) -> tuple[float, float]:
        device = sum(v for k, v in values.items() if not is_host_buffer(k))
        host = sum(v for k, v in values.items() if is_host_buffer(k))
        return device, host

    @property
    def empty(self) -> bool:
        return not (self.weights_mib or self.kv_mib or self.compute_mib or self.recurrent_mib)

    def totals(self) -> dict[str, float]:
        w_dev, w_host = self._split(self.weights_mib)
        kv_dev, kv_host = self._split(self.kv_mib)
        rs_dev, rs_host = self._split(self.recurrent_mib)
        c_dev, c_host = self._split(self.compute_mib)
        return {
            "weights_device_mib": round(w_dev, 2),
            "weights_host_mib": round(w_host, 2),
            "kv_device_mib": round(kv_dev, 2),
            "kv_host_mib": round(kv_host, 2),
            "recurrent_device_mib": round(rs_dev, 2),
            "recurrent_host_mib": round(rs_host, 2),
            "compute_device_mib": round(c_dev, 2),
            "compute_host_mib": round(c_host, 2),
            "device_total_mib": round(w_dev + kv_dev + rs_dev + c_dev, 2),
            "host_total_mib": round(w_host + kv_host + rs_host + c_host, 2),
        }

    def kv_bytes_per_token(self) -> float | None:
        """
        Coût mémoire d'un token de contexte supplémentaire, toutes séquences.

        Seuls les caches dont la taille suit le contexte comptent : un cache SWA
        a une taille fixe (fenêtre + ubatch) dès qu'il est plus petit que le
        contexte, et n'augmente pas quand on agrandit `ctx_size`.
        """
        if not self.kv_caches or not self.n_ctx:
            return None
        per_stream = self.n_ctx_seq or self.n_ctx
        growing = [
            kv for kv in self.kv_caches
            if kv.cells >= per_stream or kv.cells * max(1, kv.streams) >= self.n_ctx
        ]
        if not growing:
            return None
        return sum(kv.bytes_per_cell for kv in growing)

    def to_dict(self) -> dict[str, Any]:
        per_token = self.kv_bytes_per_token()
        return {
            **self.totals(),
            "weights_by_buffer_mib": {k: round(v, 2) for k, v in sorted(self.weights_mib.items())},
            "kv_caches": [kv.to_dict() for kv in self.kv_caches],
            "kv_bytes_per_token": round(per_token, 1) if per_token is not None else None,
            "layers_offloaded": self.layers_offloaded,
            "layers_total": self.layers_total,
            "n_ctx": self.n_ctx,
            "n_ctx_seq": self.n_ctx_seq,
        }


class LoadReportParser:
    """
    Accumule les lignes d'un démarrage de llama-server.

    Tout ce qui précède « loading draft model » appartient au modèle cible ;
    la suite, au draft. Un contexte MTP (même modèle, second contexte) est
    rattaché à la cible : ses buffers font partie de son empreinte.
    """

    def __init__(self) -> None:
        self.target = ModelMemory()
        self.draft = ModelMemory()
        self._current = self.target
        self.lines_seen = 0
        self.complete = False

    @property
    def exhausted(self) -> bool:
        """Plus rien à lire : fin de chargement vue, ou plafond de lignes atteint."""
        return self.complete or self.lines_seen >= MAX_LINES

    def feed(self, line: str) -> None:
        self.lines_seen += 1
        if "MiB" not in line and "load" not in line and "n_ctx" not in line:
            return
        if _LOADED_RE.search(line):
            self.complete = True
            return
        if _DRAFT_RE.search(line):
            self._current = self.draft
            return
        cur = self._current
        if m := _MODEL_BUF_RE.search(line):
            _add(cur.weights_mib, m.group(1), m.group(2))
        elif m := _KV_SUMMARY_RE.search(line):
            cur.kv_caches.append(KvCacheReport(
                size_mib=float(m.group(1)),
                cells=int(m.group(2)),
                layers=int(m.group(3)),
                seqs=int(m.group(4)),
                streams=int(m.group(5)),
                type_k=m.group(6)[:16],
                type_v=(m.group(8) or "none")[:16],
            ))
        elif m := _KV_BUF_RE.search(line):
            _add(cur.kv_mib, m.group(1), m.group(2))
        elif m := _RS_BUF_RE.search(line):
            _add(cur.recurrent_mib, m.group(1), m.group(2))
        elif m := _COMPUTE_BUF_RE.search(line):
            _add(cur.compute_mib, m.group(1), m.group(2))
        elif m := _OFFLOADED_RE.search(line):
            cur.layers_offloaded = int(m.group(1))
            cur.layers_total = int(m.group(2))
        elif (m := _N_CTX_RE.search(line)) and cur.n_ctx is None:
            cur.n_ctx = int(m.group(1))
        elif (m := _N_CTX_SEQ_RE.search(line)) and cur.n_ctx_seq is None:
            cur.n_ctx_seq = int(m.group(1))

    def report(self) -> dict[str, Any] | None:
        """Relevé JSON, ou None si aucune allocation n'a été vue."""
        if self.target.empty:
            return None
        out: dict[str, Any] = {"target": self.target.to_dict(), "draft": None}
        if not self.draft.empty:
            out["draft"] = self.draft.to_dict()
        target_totals = self.target.totals()
        draft_totals = self.draft.totals() if not self.draft.empty else {}
        out["device_total_mib"] = round(
            target_totals["device_total_mib"] + draft_totals.get("device_total_mib", 0.0), 2
        )
        out["host_total_mib"] = round(
            target_totals["host_total_mib"] + draft_totals.get("host_total_mib", 0.0), 2
        )
        return out


def _add(bucket: dict[str, float], name: str, value: str) -> None:
    # Un nom de périphérique hors format n'entre jamais dans le relevé.
    if not _DEVICE_NAME_RE.match(name):
        name = "other"
    try:
        bucket[name] = bucket.get(name, 0.0) + float(value)
    except ValueError:
        pass


# ── Derniers relevés, par modèle ──────────────────────────────────────────────
# Le ServerManager d'un modèle est détruit à chaque déchargement ; le relevé,
# lui, reste utile au conseiller quand le modèle n'est plus en mémoire. Il est
# conservé avec la configuration qui l'a produit : un relevé pris avec un
# autre contexte ou d'autres types de cache se lit comme tel, jamais comme
# l'état courant.
#
# Persistance (ADV-002) : la gateway branche un `sink` (main.py) qui écrit
# chaque relevé en SQLite, et réhydrate le store au démarrage (`restore`). Sans
# sink (node agent, tests), le store reste en mémoire seulement.

_STORE_MAX = 256


@dataclass(frozen=True)
class StoredReport:
    report: dict[str, Any]
    llama_params: dict[str, Any] | None
    speculative: dict[str, Any] | None
    measured_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.report,
            "llama_params": self.llama_params,
            "speculative": self.speculative,
            "measured_at": self.measured_at,
        }

    def to_payload(self) -> dict[str, Any]:
        """Forme persistée : le relevé et sa configuration, séparés."""
        return {
            "report": self.report,
            "llama_params": self.llama_params,
            "speculative": self.speculative,
            "measured_at": self.measured_at,
        }


Sink = Callable[[str, "StoredReport | None"], None]

_store: dict[str, StoredReport] = {}
_sink: Sink | None = None


def set_sink(sink: Sink | None) -> None:
    """Branche (ou débranche) la persistance des relevés."""
    global _sink
    _sink = sink


def _emit(model_id: str, stored: StoredReport | None) -> None:
    if _sink is None:
        return
    try:
        _sink(model_id, stored)
    except Exception:  # noqa: BLE001 — la persistance ne casse jamais un chargement
        log.exception("Relevé mémoire de '%s' : persistance impossible", model_id)


def _put(model_id: str, stored: StoredReport) -> None:
    _store.pop(model_id, None)
    _store[model_id] = stored
    while len(_store) > _STORE_MAX:
        _store.pop(next(iter(_store)))


def remember(
    model_id: str,
    report: dict[str, Any],
    *,
    llama_params: dict[str, Any] | None,
    speculative: dict[str, Any] | None,
    measured_at: str,
) -> None:
    stored = StoredReport(report, llama_params, speculative, measured_at)
    _put(model_id, stored)
    _emit(model_id, stored)


def restore(model_id: str, payload: dict[str, Any]) -> bool:
    """Réhydrate un relevé persisté (démarrage), sans le réécrire. False si illisible."""
    report = payload.get("report")
    measured_at = payload.get("measured_at")
    if not isinstance(report, dict) or not isinstance(measured_at, str):
        return False
    llama_params = payload.get("llama_params")
    speculative = payload.get("speculative")
    _put(model_id, StoredReport(
        report,
        llama_params if isinstance(llama_params, dict) else None,
        speculative if isinstance(speculative, dict) else None,
        measured_at,
    ))
    return True


def latest(model_id: str) -> StoredReport | None:
    return _store.get(model_id)


def forget(model_id: str) -> None:
    if _store.pop(model_id, None) is not None:
        _emit(model_id, None)
