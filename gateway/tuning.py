"""
Moteur de recommandation de réglages llama.cpp (presets matériels).

Module pur (aucun I/O réseau ni sous-processus) : à partir d'un en-tête GGUF
(`bootstrap.gguf_meta.GgufHeader`) et des capacités matérielles de l'hôte, il
calcule trois profils exploitables immédiatement dans l'interface admin :

- ``balanced``    : compromis débit / contexte / concurrence pour usage quotidien.
- ``max_speed``   : latence minimale et vitesse tok/s maximale (1–2 slots,
                    speculative decoding, prompt cache agressif, idéal agents
                    et DGX Spark / GB10).
- ``max_quality`` : précision KV cache maximale (f16) et contexte étendu.

Toutes les valeurs produites sont strictement compatibles avec ``LlamaParams``
et ``SpeculativeParams`` ; les estimations VRAM restent explicitement marquées
comme estimations à confirmer par le benchmark / calibration 1-clic.
"""
from __future__ import annotations

import math
import os
import platform
from dataclasses import dataclass
from typing import Any

from bootstrap.gguf_meta import GgufHeader

_GIB = 1024 ** 3

# Familles connues pour émettre des balises <think>…</think> ou un format de
# raisonnement structuré compatible avec --reasoning-format.
_REASONING_ARCH_HINTS = ("deepseek", "qwen3", "qwen35", "qwen38", "gpt-oss", "glm")


@dataclass(frozen=True)
class HardwareProfile:
    """Résumé matériel pertinent pour le choix des presets llama.cpp."""
    budget_net_gb: float
    total_vram_gb: float
    unified_memory: bool
    cpu_cores: int
    gpu_name: str = ""
    platform_system: str = ""
    ram_total_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_net_gb": round(self.budget_net_gb, 2),
            "total_vram_gb": round(self.total_vram_gb, 2),
            "unified_memory": self.unified_memory,
            "cpu_cores": self.cpu_cores,
            "gpu_name": self.gpu_name,
            "platform_system": self.platform_system,
            "ram_total_gb": round(self.ram_total_gb, 1) if self.ram_total_gb else None,
        }


def host_ram_total_gb() -> float | None:
    """RAM physique de l'hôte (Linux, macOS), None si le système ne la donne pas."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return pages * page_size / _GIB


def detect_hardware_profile(
    *,
    total_vram_gb: float,
    budget_net_gb: float,
    gpu_measurement: dict[str, Any] | None = None,
) -> HardwareProfile:
    """Dérive le profil matériel courant depuis la config et la dernière sonde GPU."""
    sys_name = platform.system().lower()
    cpu_cores = max(1, os.cpu_count() or 4)
    gpu_name = ""
    unified = sys_name == "darwin"

    if gpu_measurement and isinstance(gpu_measurement, dict):
        devices = gpu_measurement.get("devices") or []
        visible = [d for d in devices if d.get("visible", True)]
        if visible:
            gpu_name = str(visible[0].get("name") or "")
            # NVIDIA GB10 / DGX Spark / Jetson : memory_total_mb absent ou nom GB10/Orin
            lower_name = gpu_name.lower()
            if (
                visible[0].get("memory_total_mb") is None
                or "gb10" in lower_name
                or "orin" in lower_name
                or "thor" in lower_name
            ):
                unified = True

    return HardwareProfile(
        budget_net_gb=max(1.0, float(budget_net_gb)),
        total_vram_gb=max(1.0, float(total_vram_gb)),
        unified_memory=unified,
        cpu_cores=cpu_cores,
        gpu_name=gpu_name,
        platform_system=sys_name,
        ram_total_gb=host_ram_total_gb(),
    )


def _kv_bytes_per_token(header: GgufHeader, cache_type_k: str, cache_type_v: str) -> float:
    """Estime les octets de KV cache par token (modèle unifié total ctx_size)."""
    if not (header.block_count and header.kv_head_count and header.head_dim):
        # Fallback prudent type 8B GQA
        return 131_072.0
    bpp = {"f16": 2.0, "bf16": 2.0, "q8_0": 1.0, "q5_0": 0.625, "q4_0": 0.5}
    bk = bpp.get(cache_type_k, 1.0)
    bv = bpp.get(cache_type_v, 1.0)
    v_dim = header.value_length or header.head_dim
    # Architectures hybrides (ex. qwen35 / DeltaNet) : ~1/4 des couches portent du KV
    arch = (header.architecture or "").lower()
    kv_layers = (
        max(1, header.block_count // 4)
        if arch in ("qwen35", "qwen35moe", "qwen3next")
        else header.block_count
    )
    return float(kv_layers * header.kv_head_count * (header.head_dim * bk + v_dim * bv))


def _estimate_vram_gb(
    header: GgufHeader,
    *,
    ctx_size: int,
    cache_type_k: str,
    cache_type_v: str,
    cpu_moe: bool = False,
    n_cpu_moe: int | None = None,
) -> float:
    """Estimation prudente de la VRAM totale (poids + KV unifié + runtime + 15% marge)."""
    weights_gb = header.file_size / _GIB
    if cpu_moe:
        # Attention + embeddings + norme : ~18 % du GGUF MoE (minorant prudent min 4 Go)
        weights_gb = max(3.5, weights_gb * 0.22)
    elif n_cpu_moe is not None and header.block_count and header.block_count > 0:
        offload_ratio = min(1.0, n_cpu_moe / header.block_count)
        weights_gb = weights_gb * (1.0 - 0.72 * offload_ratio)

    kv_gb = (ctx_size * _kv_bytes_per_token(header, cache_type_k, cache_type_v)) / _GIB
    # Overhead runtime + logits + scratch buffers
    runtime_gb = 1.0 if weights_gb >= 2.0 else 0.5
    raw_gb = (weights_gb + kv_gb + runtime_gb) * 1.15
    return round(max(1.0, math.ceil(raw_gb * 10) / 10), 1)


def _pick_ctx_size(
    header: GgufHeader,
    *,
    budget_gb: float,
    desired_ctx: int,
    cache_type_k: str,
    cache_type_v: str,
    cpu_moe: bool = False,
    n_cpu_moe: int | None = None,
) -> int:
    """Choisit le plus grand palier de contexte ≤ min(natif, desired_ctx) qui tient."""
    native_max = header.context_length or 32768
    cap = min(native_max, desired_ctx)
    candidates = [c for c in (131072, 65536, 32768, 16384, 8192, 4096) if c <= cap]
    if not candidates:
        candidates = [max(2048, min(cap, 4096))]
    for ctx in candidates:
        est = _estimate_vram_gb(
            header,
            ctx_size=ctx,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            cpu_moe=cpu_moe,
            n_cpu_moe=n_cpu_moe,
        )
        if est <= budget_gb:
            return ctx
    return candidates[-1]


def _default_reasoning_format(header: GgufHeader) -> str | None:
    arch = (header.architecture or "").lower()
    name = (header.model_name or "").lower()
    if any(h in arch or h in name for h in _REASONING_ARCH_HINTS):
        return "auto"
    return None


def _compute_moe_offload(
    header: GgufHeader, budget_gb: float
) -> tuple[bool, int | None, list[str]]:
    """Détermine si un MoE nécessite --n-cpu-moe ou --cpu-moe pour tenir dans le budget."""
    warnings: list[str] = []
    if not header.is_moe:
        return False, None, warnings

    full_est = _estimate_vram_gb(
        header, ctx_size=16384, cache_type_k="q8_0", cache_type_v="q8_0"
    )
    if full_est <= budget_gb:
        return False, None, warnings

    # Tenter un offload partiel granulaire (--n-cpu-moe) avant le tout-CPU
    if header.block_count and header.block_count >= 4:
        for step in range(1, header.block_count):
            est = _estimate_vram_gb(
                header,
                ctx_size=16384,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                n_cpu_moe=step,
            )
            if est <= budget_gb * 0.92:
                warnings.append(
                    f"MoE dépassant la VRAM complète ({full_est:.1f} Go) : "
                    f"offload partiel proposé (n_cpu_moe={step}/{header.block_count})."
                )
                return False, step, warnings

    warnings.append(
        f"MoE massif ({header.file_size / _GIB:.1f} Go) : activation de cpu_moe=true "
        "(experts sur RAM hôte, attention sur GPU)."
    )
    return True, None, warnings


def build_tuning_presets(
    header: GgufHeader,
    hw: HardwareProfile,
) -> list[dict[str, Any]]:
    """Construit les 3 profils de tuning recommandés pour un GGUF et un hôte."""
    threads_compute = max(2, min(16, hw.cpu_cores // 2))
    threads_moe = max(4, min(24, int(hw.cpu_cores * 0.75)))
    threads_http = max(2, min(4, hw.cpu_cores // 4 or 2))

    cpu_moe, n_cpu_moe, moe_warnings = _compute_moe_offload(header, hw.budget_net_gb)
    reasoning_fmt = _default_reasoning_format(header)
    base_threads = threads_moe if (cpu_moe or n_cpu_moe) else threads_compute

    # Nombre de slots par défaut selon la taille du modèle et la présence d'offload CPU
    weights_gb = header.file_size / _GIB
    if cpu_moe:
        bal_parallel = 1
    elif weights_gb <= 10.0:
        bal_parallel = 4
    elif weights_gb <= 30.0:
        bal_parallel = 2
    else:
        bal_parallel = 2 if hw.budget_net_gb >= 64.0 else 1

    # ── Preset 1 : Équilibré (recommandé par défaut) ──────────────────────────
    bal_ctx = _pick_ctx_size(
        header,
        budget_gb=hw.budget_net_gb,
        desired_ctx=65536 if hw.budget_net_gb >= 64.0 else 32768,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
    )
    bal_vram = _estimate_vram_gb(
        header,
        ctx_size=bal_ctx,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
    )
    bal_spec = {"type": "mtp", "draft_max": 12, "draft_min": 0, "draft_p_min": 0.0} if header.has_mtp else None
    bal_warnings = list(moe_warnings)
    if bal_vram > hw.budget_net_gb:
        bal_warnings.append(
            f"Estimation VRAM ({bal_vram:.1f} Go) supérieure au budget net ({hw.budget_net_gb:.1f} Go)."
        )
    if hw.unified_memory and not header.has_mtp and weights_gb >= 12.0:
        bal_warnings.append(
            "Mémoire unifiée détectée (ex. DGX Spark / Apple Silicon) : associer un modèle "
            "draft dans le panneau Speculative peut accélérer le décodage ; le gain réel dépend du "
            "taux d'acceptation, à mesurer par un test A/B du laboratoire de performance."
        )

    balanced = {
        "id": "balanced",
        "label": "Équilibré (Recommandé)",
        "summary": (
            f"KV unifié q8_0 ({bal_ctx:,} tok partagés sur {bal_parallel} slot(s)), "
            "Flash Attention, Jinja actif" + (" + MTP natif." if header.has_mtp else ".")
        ),
        "estimated_vram_gb": bal_vram,
        "fits_budget": bal_vram <= hw.budget_net_gb,
        "warnings": bal_warnings,
        "llama_params": {
            "n_gpu_layers": 999,
            "ctx_size": bal_ctx,
            "parallel": bal_parallel,
            "batch_size": 4096 if not cpu_moe else 2048,
            "ubatch_size": 512,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": True,
            "kv_unified": True,
            "jinja": True,
            "reasoning_format": reasoning_fmt,
            "slot_prompt_similarity": 0.5,
            "threads": base_threads,
            "threads_http": threads_http,
            "cpu_moe": cpu_moe,
            "n_cpu_moe": n_cpu_moe,
            "no_mmap": False,
        },
        "speculative": bal_spec,
    }

    # ── Preset 2 : Vitesse Max / Agents ───────────────────────────────────────
    spd_ctx = _pick_ctx_size(
        header,
        budget_gb=hw.budget_net_gb,
        desired_ctx=32768,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
    )
    spd_vram = _estimate_vram_gb(
        header,
        ctx_size=spd_ctx,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
    )
    if header.has_mtp:
        spd_spec: dict[str, Any] | None = {
            "type": "mtp",
            "draft_max": 16,
            "draft_min": 0,
            "draft_p_min": 0.0,
        }
        spd_spec_label = "MTP intégré (draft_max=16)"
    else:
        # Configuration de référence de llama.cpp (--spec-default) : ngram-mod,
        # lookup de 24 tokens, drafts de 48 à 64 tokens.
        spd_spec = {
            "type": "ngram-mod",
            "draft_max": 64,
            "draft_min": 48,
            "draft_p_min": 0.0,
            "ngram_n": 24,
        }
        spd_spec_label = "Speculative ngram-mod (0 VRAM, idéal code/agents)"
    spd_warnings = list(moe_warnings)
    if hw.unified_memory and not header.has_mtp and weights_gb >= 12.0:
        spd_warnings.append(
            "Astuce DGX Spark / GB10 : remplacez ngram-mod par un petit modèle Draft "
            "de la même famille pour un gain maximal sur génération libre."
        )
    if spd_vram > hw.budget_net_gb:
        spd_warnings.append(
            f"Estimation VRAM ({spd_vram:.1f} Go) supérieure au budget net ({hw.budget_net_gb:.1f} Go)."
        )

    max_speed = {
        "id": "max_speed",
        "label": "Vitesse Max & Agents",
        "summary": (
            f"1 slot dédié ({spd_ctx:,} tok), ubatch 1024, prompt-cache 0.4, {spd_spec_label}."
        ),
        "estimated_vram_gb": spd_vram,
        "fits_budget": spd_vram <= hw.budget_net_gb,
        "warnings": spd_warnings,
        "llama_params": {
            "n_gpu_layers": 999,
            "ctx_size": spd_ctx,
            "parallel": 1,
            "batch_size": 4096,
            "ubatch_size": 1024 if not cpu_moe else 512,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": True,
            "kv_unified": True,
            "jinja": True,
            "reasoning_format": reasoning_fmt,
            "slot_prompt_similarity": 0.4,
            "threads": base_threads,
            "threads_http": threads_http,
            "cpu_moe": cpu_moe,
            "n_cpu_moe": n_cpu_moe,
            "no_mmap": False,
        },
        "speculative": spd_spec,
    }

    # ── Preset 3 : Qualité & Long Contexte ────────────────────────────────────
    qual_ctx = _pick_ctx_size(
        header,
        budget_gb=hw.budget_net_gb,
        desired_ctx=131072 if hw.budget_net_gb >= 80.0 else 65536,
        cache_type_k="f16",
        cache_type_v="f16",
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
    )
    qual_vram = _estimate_vram_gb(
        header,
        ctx_size=qual_ctx,
        cache_type_k="f16",
        cache_type_v="f16",
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
    )
    qual_warnings = list(moe_warnings)
    if qual_vram > hw.budget_net_gb:
        qual_warnings.append(
            f"KV f16 trop exigeant ({qual_vram:.1f} Go > {hw.budget_net_gb:.1f} Go) : "
            "passez sur q8_0 ou réduisez ctx_size."
        )

    max_quality = {
        "id": "max_quality",
        "label": "Qualité & Long Contexte",
        "summary": (
            f"KV cache f16 pleine précision, contexte étendu ({qual_ctx:,} tok unifiés), "
            "1–2 slots, Jinja + Flash Attention."
        ),
        "estimated_vram_gb": qual_vram,
        "fits_budget": qual_vram <= hw.budget_net_gb,
        "warnings": qual_warnings,
        "llama_params": {
            "n_gpu_layers": 999,
            "ctx_size": qual_ctx,
            "parallel": 2 if hw.budget_net_gb >= 64.0 and not cpu_moe else 1,
            "batch_size": 4096 if not cpu_moe else 2048,
            "ubatch_size": 512,
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "flash_attn": True,
            "kv_unified": True,
            "jinja": True,
            "reasoning_format": reasoning_fmt,
            "slot_prompt_similarity": 0.5,
            "threads": base_threads,
            "threads_http": threads_http,
            "cpu_moe": cpu_moe,
            "n_cpu_moe": n_cpu_moe,
            "no_mmap": False,
        },
        "speculative": bal_spec,
    }

    return [balanced, max_speed, max_quality]
