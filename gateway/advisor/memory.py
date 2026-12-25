"""
Mémoire d'une configuration llama-server : poste par poste, avec sa source.

Chaque poste (poids, cache KV, buffers de calcul, draft, projecteur) porte la
provenance de son chiffre :

- ``measured``  : lu dans le journal du dernier chargement (`load_report`), avec
  des paramètres identiques pour ce poste ;
- ``computed``  : déduit d'un fait exact de l'en-tête GGUF (taille des experts,
  dimensions du cache KV) ;
- ``estimated`` : ordre de grandeur, quand ni l'un ni l'autre n'existe.

La mesure remplace l'estimation poste par poste, pas en bloc : changer
`ctx_size` invalide la taille du cache KV mesurée, pas son coût par token.

Module pur.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from bootstrap.gguf_meta import GgufHeader
from model_registry import DRAFT_MODEL_SPEC_TYPES

GIB = 1024 ** 3
MIB = 1024 ** 2

Source = Literal["measured", "computed", "estimated"]

# Octets par élément de cache KV, types admis par llama-server b13079
# (`--cache-type-k`). Arrondis vers le haut, comme `gguf_meta`.
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "iq4_nl": 18 / 32,
    "q4_0": 18 / 32,
}
# Type de cache du draft quand la configuration ne le fixe pas (README b13079).
DRAFT_CACHE_DEFAULT = "f16"

# Motif SWA par défaut des architectures dont le GGUF ne le déclare pas
# (`load_swa_pattern(ml, N)` dans `src/models/*.cpp`, runtime épinglé) : une
# couche globale toutes les N, les autres à fenêtre glissante.
_SWA_DEFAULT_PATTERN: dict[str, int] = {
    "gemma2": 2,
    "gemma3": 6,
    "gemma3n": 5,
    "gpt-oss": 2,
    "cohere2": 4,
    "exaone4": 4,
    "olmo2": 4,
    "llama4": 4,
}
# Hybrides sans table des tenseurs (en-tête distant tronqué) : part des couches
# porteuses de KV, à défaut de pouvoir les compter.
_HYBRID_KV_SHARE: dict[str, float] = {
    "qwen35": 0.25,
    "qwen35moe": 0.25,
    "qwen3next": 0.25,
    "nemochonk": 0.2,
}
# Plafond du prompt cache hôte quand `cache_ram_mib` n'est pas réglé : le défaut
# de `--cache-ram` est 8192 Mio, -1 = sans limite, 0 = désactivé (README de
# llama-server, tag b13079). Chaque instance chargée peut donc occuper jusqu'à
# 8 Gio de RAM hôte, sans que le registre ni `vram_gb` n'en disent rien.
PROMPT_CACHE_DEFAULT_MIB = 8192

# Marge du contexte CUDA/Metal et des allocations du driver, absente du journal.
RUNTIME_OVERHEAD_GB = 0.5


@dataclass(frozen=True)
class Component:
    key: str
    label: str
    device_gb: float
    host_gb: float
    source: Source
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "device_gb": round(self.device_gb, 2),
            "host_gb": round(self.host_gb, 2),
            "source": self.source,
            "note": self.note,
        }


@dataclass(frozen=True)
class KvCost:
    """Coût du cache KV : une part proportionnelle au contexte, une part fixe (SWA)."""
    per_token_bytes: float
    fixed_bytes: float
    source: Source
    note: str | None = None

    def total_bytes(self, ctx: int) -> float:
        return self.per_token_bytes * ctx + self.fixed_bytes


@dataclass(frozen=True)
class MemoryPlan:
    components: list[Component]
    unified: bool
    budget_gb: float
    ram_total_gb: float | None
    kv: KvCost | None
    draft_kv: KvCost | None
    ctx_size: int
    notes: list[str] = field(default_factory=list)
    # Plafond effectif du prompt cache hôte, en Mio (-1 = sans limite). Un
    # PLAFOND rempli au fil des requêtes, pas une allocation faite au chargement :
    # il n'entre ni dans `footprint_gb` ni dans `fits`.
    prompt_cache_mib: int = PROMPT_CACHE_DEFAULT_MIB
    # Vrai si `cache_ram_mib` est réglé dans le registre, faux si c'est le défaut.
    prompt_cache_configured: bool = False

    @property
    def prompt_cache_cap_gb(self) -> float | None:
        """Plafond du prompt cache en Gio ; None quand il est sans limite."""
        if self.prompt_cache_mib < 0:
            return None
        return self.prompt_cache_mib * MIB / GIB

    @property
    def device_gb(self) -> float:
        return sum(c.device_gb for c in self.components)

    @property
    def host_gb(self) -> float:
        return sum(c.host_gb for c in self.components)

    @property
    def footprint_gb(self) -> float:
        """Ce qui compte contre le budget : tout, en mémoire unifiée ; le GPU sinon."""
        return self.device_gb + self.host_gb if self.unified else self.device_gb

    @property
    def fits(self) -> bool:
        return self.footprint_gb <= self.budget_gb

    @property
    def headroom_gb(self) -> float:
        return self.budget_gb - self.footprint_gb

    @property
    def measured_share(self) -> float:
        total = sum(c.device_gb + c.host_gb for c in self.components) or 1.0
        measured = sum(c.device_gb + c.host_gb for c in self.components if c.source == "measured")
        return measured / total

    def recommended_vram_gb(self) -> float:
        """Valeur `vram_gb` d'admission : empreinte + contexte du runtime + 5 %."""
        raw = (self.footprint_gb + RUNTIME_OVERHEAD_GB) * 1.05
        return math.ceil(raw * 10) / 10

    def to_dict(self) -> dict[str, Any]:
        return {
            "components": [c.to_dict() for c in self.components],
            "device_gb": round(self.device_gb, 2),
            "host_gb": round(self.host_gb, 2),
            "footprint_gb": round(self.footprint_gb, 2),
            "budget_gb": round(self.budget_gb, 2),
            "headroom_gb": round(self.headroom_gb, 2),
            "fits": self.fits,
            "unified": self.unified,
            "ram_total_gb": round(self.ram_total_gb, 1) if self.ram_total_gb else None,
            "recommended_vram_gb": self.recommended_vram_gb(),
            "kv_bytes_per_token": round(self.kv.per_token_bytes, 1) if self.kv else None,
            "kv_source": self.kv.source if self.kv else None,
            "draft_kv_bytes_per_token": (
                round(self.draft_kv.per_token_bytes, 1) if self.draft_kv else None
            ),
            "measured_share": round(self.measured_share, 2),
            "prompt_cache_mib": self.prompt_cache_mib,
            "prompt_cache_configured": self.prompt_cache_configured,
            "ctx_size": self.ctx_size,
            "notes": list(self.notes),
        }


# ── Cache KV ──────────────────────────────────────────────────────────────────

def _kv_bytes(cache_type: str) -> float:
    return KV_BYTES_PER_ELEMENT.get(cache_type, 2.0)


def kv_layers(header: GgufHeader) -> tuple[int | None, Source]:
    """
    Couches porteuses d'un cache KV : tableau `head_count_kv` en priorité
    (certains hybrides SSM nomment aussi `blk.N.attn_k.weight` sur les couches
    récurrentes), sinon table des tenseurs, sinon heuristique ou `block_count`.
    """
    if header.kv_layer_count_meta is not None:
        return header.kv_layer_count_meta, "computed"
    if (
        header.tensors
        and header.tensors.kv_layer_count
        and not (header.split_count and header.split_count > 1)
    ):
        return header.tensors.kv_layer_count, "computed"
    if not header.block_count:
        return None, "estimated"
    share = _HYBRID_KV_SHARE.get((header.architecture or "").lower())
    if share:
        return max(1, int(header.block_count * share)), "estimated"
    return header.block_count, "computed"


def swa_layers(header: GgufHeader, n_kv_layers: int) -> int:
    """Couches à fenêtre glissante parmi les couches KV (0 sans SWA connue)."""
    if not header.sliding_window:
        return 0
    if header.swa_layer_count is not None:
        return min(header.swa_layer_count, n_kv_layers)
    pattern = header.sliding_window_pattern or _SWA_DEFAULT_PATTERN.get(
        (header.architecture or "").lower()
    )
    if not pattern or pattern < 2:
        return 0
    # `set_swa_pattern(n)` : une couche globale toutes les n, les autres SWA.
    return n_kv_layers - n_kv_layers // pattern


def estimate_kv(
    header: GgufHeader,
    *,
    cache_type_k: str,
    cache_type_v: str,
    parallel: int = 1,
    ubatch: int = 512,
    kv_unified: bool = True,
    ctx_size: int | None = None,
) -> KvCost | None:
    """Coût du cache KV déduit de l'en-tête (`computed`), None si l'en-tête est muet."""
    n_layers, layers_source = kv_layers(header)
    key_len = header.head_dim
    if not (n_layers and key_len):
        return None
    use_heads_total = (
        header.kv_heads_total is not None
        and header.kv_layer_count_meta == n_layers
    )
    if use_heads_total:
        if header.kv_heads_total <= 0:
            return None
        avg_heads = header.kv_heads_total / n_layers
    else:
        heads = header.kv_head_count
        if not heads:
            return None
        avg_heads = float(heads)
    value_len = header.value_length or key_len
    bk = _kv_bytes(cache_type_k)
    bv = _kv_bytes(cache_type_v)
    per_head = key_len * bk + value_len * bv
    indexer_per_layer = (
        header.indexer_key_length * bk
        if header.indexer_key_length and header.indexer_key_length > 0
        else 0.0
    )
    per_layer = avg_heads * per_head + indexer_per_layer
    n_swa = swa_layers(header, n_layers)
    n_growing = n_layers - n_swa
    if n_swa == 0 and use_heads_total and header.kv_heads_total is not None:
        growing = header.kv_heads_total * per_head + n_layers * indexer_per_layer
    else:
        growing = n_growing * per_layer
    fixed = 0.0
    note = None
    if n_swa and header.sliding_window:
        cells = header.sliding_window * max(1, parallel) + ubatch * (1 if kv_unified else max(1, parallel))
        cells = int(math.ceil(cells / 256) * 256)
        if ctx_size is not None:
            cells = min(cells, ctx_size)
        fixed = n_swa * per_layer * cells
        note = (
            f"{n_swa} couches à fenêtre glissante ({header.sliding_window} tokens) : "
            "leur cache ne grandit pas avec le contexte"
        )
    arch = (header.architecture or "").lower()
    if arch.startswith("deepseek2") or arch in ("kimi-k2", "glm-dsa"):
        note = "attention latente (MLA) : l'estimation surestime ce cache, la mesure le corrigera"
    source: Source = "computed" if layers_source == "computed" else "estimated"
    return KvCost(per_token_bytes=growing, fixed_bytes=fixed, source=source, note=note)


def max_ctx_for(kv: KvCost, available_bytes: float, *, step: int = 4096, cap: int | None = None) -> int:
    """Plus grand contexte (multiple de `step`) dont le cache KV tient dans `available_bytes`."""
    if kv.per_token_bytes <= 0:
        return cap or 0
    tokens = int((available_bytes - kv.fixed_bytes) / kv.per_token_bytes)
    tokens = max(0, tokens // step * step)
    return min(tokens, cap) if cap else tokens


# ── Plan complet ──────────────────────────────────────────────────────────────

def _same(a: Mapping[str, Any] | None, b: Mapping[str, Any], keys: tuple[str, ...]) -> bool:
    if not a:
        return False
    return all(a.get(k) == b.get(k) for k in keys)


def _weights(header: GgufHeader, params: Mapping[str, Any]) -> tuple[float, float, Source, str | None]:
    size = float(header.file_size)
    layers = header.block_count or 0
    expert = float(header.tensors.expert_bytes) if header.tensors and header.tensors.expert_bytes else None
    ngl = int(params.get("n_gpu_layers", 999))
    if params.get("cpu_moe") and header.is_moe:
        if expert is None:
            note = "taille des experts inconnue (en-tête sans table des tenseurs)"
            return size * 0.22, size * 0.78, "estimated", note
        return size - expert, expert, "computed", None
    n_cpu_moe = params.get("n_cpu_moe")
    if n_cpu_moe and header.is_moe and layers:
        share = min(1.0, int(n_cpu_moe) / layers)
        if expert is None:
            host = size * 0.78 * share
            return size - host, host, "estimated", None
        return size - expert * share, expert * share, "computed", None
    if layers and ngl < layers:
        share = max(0.0, ngl / layers)
        return size * share, size * (1 - share), "estimated", None
    return size, 0.0, "computed", None


def _compute_estimate(header: GgufHeader, params: Mapping[str, Any]) -> float:
    """Buffers de calcul : logits du ubatch et activations, ordre de grandeur."""
    ubatch = int(params.get("ubatch_size", 512))
    vocab = header.vocab_size or 152_000
    embd = header.embedding_length or 4096
    return ubatch * (vocab * 4 + embd * 4 * 12)


def prompt_cache_cap_mib(params: Mapping[str, Any]) -> tuple[int, bool]:
    """Plafond effectif du prompt cache hôte (Mio, -1 = sans limite) et s'il est configuré."""
    configured = params.get("cache_ram_mib")
    if configured is None:
        return PROMPT_CACHE_DEFAULT_MIB, False
    return int(configured), True


def plan(
    header: GgufHeader,
    params: Mapping[str, Any],
    *,
    budget_gb: float,
    unified: bool,
    ram_total_gb: float | None = None,
    speculative: Mapping[str, Any] | None = None,
    draft_header: GgufHeader | None = None,
    mmproj_bytes: int | None = None,
    measured: Mapping[str, Any] | None = None,
) -> MemoryPlan:
    """
    Empreinte d'une configuration. `measured` : `load_report.StoredReport.to_dict()`
    du dernier chargement de CE modèle, utilisé poste par poste quand les
    paramètres dont dépend le poste n'ont pas changé.
    """
    ctx = int(params.get("ctx_size", 32768))
    parallel = int(params.get("parallel", 1))
    ubatch = int(params.get("ubatch_size", 512))
    ctk = str(params.get("cache_type_k", "f16"))
    ctv = str(params.get("cache_type_v", "f16"))
    kv_unified = bool(params.get("kv_unified", True))
    components: list[Component] = []
    notes: list[str] = []

    m_params = (measured or {}).get("llama_params") or {}
    m_target = (measured or {}).get("target") or {}
    m_draft = (measured or {}).get("draft") or {}
    m_spec = (measured or {}).get("speculative") or {}

    # Poids
    if m_target and _same(m_params, params, ("n_gpu_layers", "cpu_moe", "n_cpu_moe")):
        components.append(Component(
            "weights", "Poids du modèle",
            m_target.get("weights_device_mib", 0.0) * MIB / GIB,
            m_target.get("weights_host_mib", 0.0) * MIB / GIB,
            "measured",
        ))
    else:
        dev, host, src, note = _weights(header, params)
        components.append(Component("weights", "Poids du modèle", dev / GIB, host / GIB, src, note))

    # Cache KV
    kv: KvCost | None = None
    measured_per_token = m_target.get("kv_bytes_per_token") if m_target else None
    if measured_per_token and _same(m_params, params, ("cache_type_k", "cache_type_v")):
        fixed = 0.0
        if _same(m_params, params, ("parallel", "ubatch_size", "kv_unified")):
            n_ctx = m_target.get("n_ctx") or 0
            fixed = sum(
                kv_entry["size_mib"] * MIB for kv_entry in m_target.get("kv_caches", [])
                if kv_entry.get("cells", 0) * max(1, kv_entry.get("streams", 1)) < n_ctx
            )
        kv = KvCost(float(measured_per_token), fixed, "measured")
    else:
        kv = estimate_kv(
            header, cache_type_k=ctk, cache_type_v=ctv, parallel=parallel,
            ubatch=ubatch, kv_unified=kv_unified, ctx_size=ctx,
        )
    if kv is not None:
        components.append(Component(
            "kv", f"Cache KV ({f'{ctx:,}'.replace(',', ' ')} tokens, {ctk}/{ctv})",
            kv.total_bytes(ctx) / GIB, 0.0, kv.source, kv.note,
        ))
    else:
        notes.append("Dimensions d'attention absentes de l'en-tête : cache KV non chiffré.")

    # Tête MTP intégrée : un second contexte, une couche de KV par tête prédictive.
    spec_type = (speculative or {}).get("type")
    has_external_draft = spec_type in DRAFT_MODEL_SPEC_TYPES or (
        spec_type == "mtp" and bool((speculative or {}).get("draft_path"))
    )
    if spec_type == "mtp" and not has_external_draft and header.nextn_predict_layers and kv is not None:
        layers, _ = kv_layers(header)
        if layers:
            per_layer = kv.per_token_bytes / max(1, layers - swa_layers(header, layers))
            components.append(Component(
                "mtp_kv", "Cache KV de la tête MTP",
                per_layer * header.nextn_predict_layers * ctx / GIB, 0.0, "estimated",
            ))

    # Buffers de calcul. llama.cpp dimensionne le graphe sur n_ubatch tokens :
    # à contexte et slots égaux, la mesure se transpose au prorata du ubatch.
    # L'estimation grossière ignore l'attention sur n_ctx et le second contexte
    # MTP : sur un gros contexte elle sous-chiffre de plusieurs Go (OOM en essai).
    if m_target and m_target.get("compute_device_mib") is not None and _same(
        m_params, params, ("parallel", "ctx_size")
    ):
        scale = ubatch / int(m_params.get("ubatch_size", 512))
        components.append(Component(
            "compute", "Buffers de calcul",
            m_target.get("compute_device_mib", 0.0) * scale * MIB / GIB,
            m_target.get("compute_host_mib", 0.0) * scale * MIB / GIB,
            "measured" if scale == 1 else "estimated",
        ))
    else:
        components.append(Component(
            "compute", "Buffers de calcul", _compute_estimate(header, params) / GIB, 0.0, "estimated",
        ))

    if m_target and (m_target.get("recurrent_device_mib") or m_target.get("recurrent_host_mib")):
        components.append(Component(
            "recurrent", "États récurrents",
            m_target.get("recurrent_device_mib", 0.0) * MIB / GIB,
            m_target.get("recurrent_host_mib", 0.0) * MIB / GIB,
            "measured",
        ))

    # Modèle draft (draft, eagle3, dflash, dflash2, ou mtp compagnon : un GGUF
    # chargé à part) : poids + cache KV dimensionné sur le contexte de la cible.
    draft_kv: KvCost | None = None
    if has_external_draft:
        draft_ctk = str((speculative or {}).get("draft_cache_type_k") or DRAFT_CACHE_DEFAULT)
        draft_ctv = str((speculative or {}).get("draft_cache_type_v") or DRAFT_CACHE_DEFAULT)
        same_draft = m_draft and m_spec.get("draft_path") == (speculative or {}).get("draft_path")
        if same_draft:
            components.append(Component(
                "draft_weights", "Poids du draft",
                m_draft.get("weights_device_mib", 0.0) * MIB / GIB,
                m_draft.get("weights_host_mib", 0.0) * MIB / GIB,
                "measured",
            ))
        elif draft_header is not None:
            components.append(Component(
                "draft_weights", "Poids du draft", draft_header.file_size / GIB, 0.0, "computed",
            ))
        same_draft_cache = same_draft and (
            (m_spec.get("draft_cache_type_k") or DRAFT_CACHE_DEFAULT) == draft_ctk
            and (m_spec.get("draft_cache_type_v") or DRAFT_CACHE_DEFAULT) == draft_ctv
        )
        if same_draft_cache and m_draft.get("kv_bytes_per_token"):
            draft_kv = KvCost(float(m_draft["kv_bytes_per_token"]), 0.0, "measured")
        elif draft_header is not None:
            draft_kv = estimate_kv(
                draft_header, cache_type_k=draft_ctk, cache_type_v=draft_ctv,
                parallel=parallel, ubatch=ubatch, kv_unified=kv_unified, ctx_size=ctx,
            )
        if draft_kv is not None:
            components.append(Component(
                "draft_kv", f"Cache KV du draft ({draft_ctk}/{draft_ctv})",
                draft_kv.total_bytes(ctx) / GIB, 0.0, draft_kv.source,
                "le draft garde autant de contexte que la cible",
            ))

    if mmproj_bytes:
        components.append(Component("mmproj", "Projecteur vision", mmproj_bytes / GIB, 0.0, "computed"))

    cache_mib, cache_configured = prompt_cache_cap_mib(params)
    return MemoryPlan(
        components=components,
        unified=unified,
        budget_gb=budget_gb,
        ram_total_gb=ram_total_gb,
        kv=kv,
        draft_kv=draft_kv,
        ctx_size=ctx,
        notes=notes,
        prompt_cache_mib=cache_mib,
        prompt_cache_configured=cache_configured,
    )
