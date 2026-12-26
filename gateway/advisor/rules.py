"""
Règles du conseiller : de l'état d'un modèle à des constats chiffrés et applicables.

Chaque règle lit un `Context` (en-tête GGUF, plan mémoire, mesures du dernier
chargement, métriques live, profil de trafic, drafts trouvés) et rend zéro ou
plusieurs `Finding`. Un constat dit :

- ce qui se passe, avec les chiffres qui le prouvent (`detail`, `evidence`) ;
- d'où viennent ces chiffres (`confidence`) : `measured` (logs ou métriques de
  llama-server), `computed` (déduit exactement de l'en-tête et de la règle de
  llama.cpp), `heuristic` (bonne pratique, à valider par une mesure) ;
- comment le corriger : un `patch` du registre, prêt à appliquer, ou une
  `action` (charger, chercher un draft, convertir une tête EAGLE-3).

Le coût mémoire d'un patch n'est pas affirmé par la règle : `evaluate` le
recalcule avec le même modèle mémoire (`memory_delta_gb`, `fits_after`).

Module pur : aucune E/S. `report.py` assemble le contexte.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, Mapping, Sequence

from bootstrap.gguf_meta import GgufHeader
from model_registry import DRAFT_CAPABLE_SPEC_TYPES

from . import compat
from .drafts import MAX_USEFUL_RATIO, AdvancedOption, DraftCandidate, families_for
from .memory import GIB, MemoryPlan, max_ctx_for
from .speedup import expected_speedup
from .usage import MIN_REQUESTS, ConfigEffect, UsageProfile, _parse_ts

log = logging.getLogger(__name__)

Severity = Literal["blocker", "warning", "opportunity", "info"]
Confidence = Literal["measured", "computed", "heuristic"]
Category = Literal[
    "memory", "context", "throughput", "acceleration", "quality", "measurement", "stability",
]

SEVERITY_ORDER: dict[str, int] = {"blocker": 0, "warning": 1, "opportunity": 2, "info": 3}

# Réglages dont dépend chaque mesure : s'ils ont changé, la mesure est périmée.
_MEASURE_KEYS = (
    "ctx_size", "parallel", "cache_type_k", "cache_type_v", "n_gpu_layers",
    "cpu_moe", "n_cpu_moe", "kv_unified", "ubatch_size", "batch_size",
)
_FULL_PRECISION = ("f32", "f16", "bf16")
_SAMPLING_KEYS = ("temp", "top_p", "top_k", "min_p")

# Taux d'acceptation sous lequel un draft coûte plus qu'il ne rapporte (la
# cible vérifie des tokens rejetés) ; au-dessus du second, il peut proposer plus.
_ACCEPT_LOW = 0.35
_ACCEPT_HIGH = 0.75
_MIN_DRAFTS = 50
# Quand le coût du draft est connu (rapport des tailles de fichier), le gain
# estimé tranche à la place du seuil fixe : en dessous de 1, le draft ralentit ;
# au-dessus de 1,05, il accélère ; entre les deux, le seuil d'acceptation reste
# la règle (l'estimation est trop proche du neutre pour contredire la mesure).
_GAIN_BREAK_EVEN = 1.0
_GAIN_CLEAR = 1.05
# Types dont draft_max règle le nombre de tokens proposés par passe.
_DRAFTING_TYPES = ("draft", "mtp", "eagle3", "dflash", "dflash2")

# Point de départ pour un draft séparé : assez pour profiter d'une bonne
# acceptation, borné pour ne pas gaspiller la cible quand elle chute.
_DRAFT_MAX_START = 8
MTP_DRAFT_MAX = 3             # défaut llama.cpp (--spec-draft-n-max)
_NGRAM_MOD = {"type": "ngram-mod", "ngram_n": 24, "draft_min": 48, "draft_max": 64}

DOCS_SPECULATIVE = "https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md"
DOCS_SERVER = "https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md"


@dataclass(frozen=True)
class Finding:
    id: str
    category: Category
    severity: Severity
    title: str
    detail: str
    confidence: Confidence
    patch: dict[str, Any] | None = None
    action: dict[str, Any] | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    docs: str | None = None
    memory_delta_gb: float | None = None
    fits_after: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "confidence": self.confidence,
            "patch": self.patch,
            "action": self.action,
            "evidence": self.evidence,
            "docs": self.docs,
            "memory_delta_gb": (
                round(self.memory_delta_gb, 2) if self.memory_delta_gb is not None else None
            ),
            "fits_after": self.fits_after,
        }


Replan = Callable[[Mapping[str, Any]], "MemoryPlan | None"]


@dataclass
class Context:
    model_id: str
    llama_params: dict[str, Any]
    speculative: dict[str, Any] | None
    vram_gb: float
    unified: bool
    header: GgufHeader | None
    plan: MemoryPlan | None
    replan: Replan
    draft_header: GgufHeader | None = None
    measured: dict[str, Any] | None = None
    live: dict[str, Any] | None = None
    usage: UsageProfile | None = None
    local_drafts: Sequence[DraftCandidate] = ()
    advanced: Sequence[AdvancedOption] = ()
    ram_total_gb: float | None = None
    # llama-server tourne pour ce modèle : « charger » ne relirait aucun journal.
    loaded: bool = False
    # Résumé du journal des événements sur une fenêtre récente
    # (`events_api.summarize`) : comptes par type, dernier crash, dernier échec.
    events: dict[str, Any] | None = None
    # Trafic chronométré avant/après le dernier changement de configuration.
    config_effect: ConfigEffect | None = None
    # Inactivité avant déchargement effective (réglage du modèle, sinon global ;
    # 0 = jamais déchargé pour inactivité). None : inconnue.
    idle_timeout_seconds: int | None = None

    def p(self, key: str, default: Any = None) -> Any:
        return self.llama_params.get(key, default)

    @property
    def per_seq_ctx(self) -> int:
        """Contexte maximal d'UNE requête (`n_ctx_seq` de llama.cpp)."""
        ctx = int(self.p("ctx_size", 0))
        parallel = max(1, int(self.p("parallel", 1)))
        if self.p("kv_unified") or parallel == 1:
            return ctx
        return int(math.ceil(ctx / parallel / 256) * 256)

    @property
    def spec_type(self) -> str | None:
        return (self.speculative or {}).get("type")


def _gb(value: float) -> str:
    return f"{value:.2f} Go" if abs(value) < 1 else f"{value:.1f} Go"


def _tokens(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _pct(value: float) -> str:
    return f"{value * 100:.0f} %"


def _draft_cache(ctx: Context) -> tuple[str, str]:
    """
    Cache KV conseillé pour un draft : celui de la cible s'il est quantisé, q8_0 sinon.

    Le draft ne fait que proposer : la cible vérifie chaque token, une erreur de
    son cache ne coûte qu'un peu d'acceptation, jamais la justesse de la sortie.
    """
    ctk, ctv = ctx.p("cache_type_k"), ctx.p("cache_type_v")
    return (
        ctk if ctk not in _FULL_PRECISION else "q8_0",
        ctv if ctv not in _FULL_PRECISION else "q8_0",
    )


def _llama(**changes: Any) -> dict[str, Any]:
    return {"llama_params": changes}


# ── Mesures ───────────────────────────────────────────────────────────────────

# Actions de mesure, exécutées par la console :
# - `benchmark` : charge le modèle s'il ne l'est pas (relevé mémoire), puis
#   chronomètre génération, prompt et concurrence (`benchmark.py`) ;
# - `baseline` : mesure de référence exclusive (`perf_lab.py`) : le modèle est
#   rechargé avec sa configuration, le journal relu, la vitesse mesurée ;
# - `ab_test` : la configuration courante contre le patch du constat, mesurées
#   l'une après l'autre dans les mêmes conditions.
_MEASURE = {"kind": "benchmark"}
_BASELINE = {"kind": "baseline"}
_AB_TEST = {"kind": "ab_test"}


def rule_measurement(ctx: Context) -> list[Finding]:
    if ctx.measured is None:
        if ctx.loaded:
            return [Finding(
                "measurement.missing", "measurement", "warning",
                "Modèle chargé, mais aucun relevé mémoire",
                "llama-server sert ce modèle, mais son journal de chargement n'a livré aucune "
                "allocation : la mémoire reste calculée depuis l'en-tête GGUF. Causes probables : "
                "runtime différent du llama-server épinglé (format du journal), ou relevé perdu. "
                "Une mesure de référence recharge le modèle, relit le journal et chronomètre "
                "la configuration.",
                "computed",
                action=dict(_BASELINE),
            )]
        return [Finding(
            "measurement.none", "measurement", "info",
            "Pas encore de mesure réelle",
            "Aucun chargement relevé pour ce modèle : la mémoire est calculée depuis l'en-tête "
            "GGUF et aucune vitesse n'est connue. La mesure charge le modèle (llama-server publie "
            "alors chaque buffer, par appareil), puis chronomètre la génération, le traitement "
            "du prompt et la concurrence sur des requêtes synthétiques.",
            "computed",
            action=dict(_MEASURE),
        )]
    measured_params = ctx.measured.get("llama_params") or {}
    changed = [
        k for k in _MEASURE_KEYS if measured_params.get(k) != ctx.llama_params.get(k)
    ]
    measured_draft = (ctx.measured.get("speculative") or {}).get("draft_path")
    if measured_draft != (ctx.speculative or {}).get("draft_path"):
        changed.append("speculative.draft_path")
    if not changed:
        return []
    return [Finding(
        "measurement.stale", "measurement", "info",
        "Mesures prises avec une autre configuration",
        f"Le dernier chargement ({ctx.measured.get('measured_at', '?')}) utilisait d'autres "
        f"valeurs pour : {', '.join(changed)}. Les postes concernés sont recalculés ; "
        "une nouvelle mesure les relève avec la configuration actuelle.",
        "measured",
        action=dict(_BASELINE if ctx.loaded else _MEASURE),
        evidence={"changed": changed},
    )]


# ── Mémoire ───────────────────────────────────────────────────────────────────

def _moe_layers_on_host(ctx: Context, extra_gb: float) -> int | None:
    """Plus petit `n_cpu_moe` qui libère `extra_gb` sur le GPU (experts connus)."""
    header = ctx.header
    if not (header and header.is_moe and header.block_count and header.tensors):
        return None
    if not header.tensors.expert_bytes:
        return None
    per_layer_gb = header.tensors.expert_bytes / header.block_count / GIB
    if per_layer_gb <= 0:
        return None
    layers = math.ceil(extra_gb * 1.05 / per_layer_gb)
    return layers if layers <= header.block_count else None


def rule_fit(ctx: Context) -> list[Finding]:
    plan = ctx.plan
    if plan is None or plan.fits:
        return []
    overflow = plan.footprint_gb - plan.budget_gb
    pool = "la mémoire unifiée (CPU et GPU confondus)" if plan.unified else "la VRAM"
    detail = (
        f"Empreinte {_gb(plan.footprint_gb)} pour un budget de {_gb(plan.budget_gb)} dans {pool} : "
        f"il manque {_gb(overflow)}. llama-server échouera au chargement ou réduira lui-même "
        "le contexte (`--fit`)."
    )
    candidates: list[tuple[str, dict[str, Any]]] = []
    ctk, ctv = ctx.p("cache_type_k"), ctx.p("cache_type_v")
    if ctk in _FULL_PRECISION or ctv in _FULL_PRECISION:
        candidates.append(("cache KV en q8_0", {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}))
    if not plan.unified and not ctx.p("cpu_moe"):
        layers = _moe_layers_on_host(ctx, overflow)
        if layers:
            candidates.append((
                f"experts de {layers} couches en RAM (n_cpu_moe)",
                {"n_cpu_moe": layers, "cpu_moe": False},
            ))
    if plan.kv and plan.kv.per_token_bytes > 0:
        kv_now = plan.kv.total_bytes(plan.ctx_size)
        room = kv_now - overflow * GIB * 1.05
        new_ctx = max_ctx_for(plan.kv, room, cap=plan.ctx_size)
        if new_ctx >= 4096:
            candidates.append((f"contexte ramené à {_tokens(new_ctx)} tokens", {"ctx_size": new_ctx}))

    chosen: tuple[str, dict[str, Any], MemoryPlan] | None = None
    combined: dict[str, Any] = {}
    labels: list[str] = []
    for label, change in candidates:
        after = ctx.replan(_llama(**change))
        if after is not None and after.fits:
            chosen = (label, change, after)
            break
        combined.update(change)
        labels.append(label)
    if chosen is None and combined:
        after = ctx.replan(_llama(**combined))
        if after is not None and after.fits:
            chosen = (" + ".join(labels), combined, after)

    patch = None
    if chosen is not None:
        label, change, after = chosen
        patch = {"llama_params": change, "vram_gb": after.recommended_vram_gb()}
        detail += f" Correction la moins intrusive qui tient : {label}."
    else:
        detail += " Aucune combinaison simple ne suffit : choisissez une quantisation plus petite."
    return [Finding(
        "memory.does_not_fit", "memory", "blocker",
        "La configuration dépasse le budget mémoire",
        detail,
        "measured" if plan.measured_share >= 0.5 else "computed",
        patch=patch,
        evidence={"footprint_gb": round(plan.footprint_gb, 2), "budget_gb": round(plan.budget_gb, 2)},
    )]


def rule_vram_declared(ctx: Context) -> list[Finding]:
    plan = ctx.plan
    if plan is None or not plan.fits:
        return []
    recommended = plan.recommended_vram_gb()
    declared = float(ctx.vram_gb)
    confidence: Confidence = "measured" if plan.measured_share >= 0.5 else "computed"
    evidence = {"declared_gb": declared, "footprint_gb": round(plan.footprint_gb, 2),
                "recommended_gb": recommended}
    if declared + 0.2 < plan.footprint_gb:
        return [Finding(
            "memory.vram_underdeclared", "memory", "warning",
            f"vram_gb sous-déclaré ({_gb(declared)} pour {_gb(plan.footprint_gb)} réels)",
            "L'ordonnanceur admet les modèles sur la base de vram_gb. Sous-déclaré, il peut "
            "en charger un autre à côté et provoquer un manque de mémoire au chargement "
            "suivant, ou une éviction en pleine charge.",
            confidence,
            patch={"vram_gb": recommended},
            evidence=evidence,
        )]
    if declared > recommended * 1.2 and declared - recommended >= 1.0:
        return [Finding(
            "memory.vram_overdeclared", "memory",
            "opportunity" if confidence == "measured" else "info",
            f"vram_gb sur-déclaré : {_gb(declared - recommended)} réservés pour rien",
            f"Empreinte {_gb(plan.footprint_gb)}, vram_gb {_gb(declared)}. Ramené à "
            f"{_gb(recommended)} (empreinte + contexte runtime + 5 %), le budget libéré "
            "permet de garder un autre modèle chargé.",
            confidence,
            patch={"vram_gb": recommended},
            evidence=evidence,
        )]
    return []


def rule_kv_quant(ctx: Context) -> list[Finding]:
    if ctx.plan is None or ctx.plan.kv is None:
        return []
    ctk, ctv = ctx.p("cache_type_k"), ctx.p("cache_type_v")
    if ctk not in _FULL_PRECISION and ctv not in _FULL_PRECISION:
        return []
    patch = _llama(cache_type_k="q8_0", cache_type_v="q8_0")
    after = ctx.replan(patch)
    if after is None:
        return []
    saved = ctx.plan.footprint_gb - after.footprint_gb
    if saved < 0.25:
        return []
    return [Finding(
        "memory.kv_quant", "memory", "opportunity",
        f"Cache KV en q8_0 : {_gb(saved)} libérés",
        f"Le cache KV est en {ctk}/{ctv}. En q8_0, il occupe deux fois moins de place pour une "
        "perte de qualité négligeable ; llama-server active seul Flash Attention, requise "
        "pour un cache V quantisé. La place libérée peut servir à un contexte plus long.",
        "computed",
        patch=patch,
        action=dict(_AB_TEST),
        docs=DOCS_SERVER,
    )]


def rule_moe_unified(ctx: Context) -> list[Finding]:
    if not ctx.unified or not (ctx.p("cpu_moe") or ctx.p("n_cpu_moe")):
        return []
    return [Finding(
        "memory.cpu_moe_unified", "memory", "warning",
        "cpu_moe n'économise rien en mémoire unifiée",
        "CPU et GPU partagent la même mémoire physique : déplacer les experts vers le CPU ne "
        "libère rien, et ces couches sont alors calculées par le CPU, plus lentement. "
        "Réservez cpu_moe / n_cpu_moe aux GPU à VRAM dédiée.",
        "computed",
        patch=_llama(cpu_moe=False, n_cpu_moe=None),
    )]


def rule_prompt_cache_ram(ctx: Context) -> list[Finding]:
    """Mémoire unifiée : le prompt cache hôte, plafonné mais non compté, peut déborder du budget."""
    plan = ctx.plan
    if not ctx.unified or plan is None or not plan.fits:
        return []
    cap_gb = plan.prompt_cache_cap_gb  # None : sans limite
    if cap_gb is not None and plan.footprint_gb + cap_gb <= plan.budget_gb:
        return []
    # Plus grand multiple de 512 Mio qui tient dans la marge (0 : cache désactivé).
    fits_mib = max(0, int(plan.headroom_gb * 1024 // 512) * 512)
    if cap_gb is None:
        cap_text = "sans limite (cache_ram_mib=-1)"
    elif plan.prompt_cache_configured:
        cap_text = f"plafonné à {_gb(cap_gb)} (cache_ram_mib={plan.prompt_cache_mib})"
    else:
        cap_text = (
            f"plafonné à {_gb(cap_gb)} (défaut de llama-server, cache_ram_mib non réglé)"
        )
    detail = (
        f"Sur mémoire unifiée, le prompt cache de llama-server (`--cache-ram`) puise dans le même "
        f"pool que le modèle : il est {cap_text}. Il se remplit au fil des requêtes (ce n'est pas "
        f"une allocation au chargement, donc absent de l'empreinte de {_gb(plan.footprint_gb)}), "
        f"mais le budget n'en garde que {_gb(plan.headroom_gb)} de marge : plein, il le dépasse, "
        "et l'hôte risque l'OOM killer. "
    )
    if fits_mib:
        detail += (
            f"Plafonné à {fits_mib} Mio, il tient dans la marge ; le cache ne conserve alors que "
            "moins de prompts passés pour les réutiliser."
        )
    else:
        detail += (
            "La marge ne laisse aucune place : 0 désactive ce cache (les prompts sortis des slots "
            "ne sont plus réutilisables)."
        )
    return [Finding(
        "memory.prompt_cache_ram", "memory", "warning",
        "Le prompt cache hôte peut dépasser le budget mémoire",
        detail,
        "computed",
        patch=_llama(cache_ram_mib=fits_mib),
        evidence={
            "footprint_gb": round(plan.footprint_gb, 2),
            "budget_gb": round(plan.budget_gb, 2),
            "headroom_gb": round(plan.headroom_gb, 2),
            "prompt_cache_mib": plan.prompt_cache_mib,
            "prompt_cache_configured": plan.prompt_cache_configured,
        },
        docs=DOCS_SERVER,
    )]


def rule_moe_bring_back(ctx: Context) -> list[Finding]:
    """Experts en RAM alors que la VRAM a de la place : en remonter une partie."""
    header, plan = ctx.header, ctx.plan
    if ctx.unified or plan is None or not plan.fits or header is None:
        return []
    if not (ctx.p("cpu_moe") or ctx.p("n_cpu_moe")):
        return []
    if not (header.is_moe and header.block_count and header.tensors and header.tensors.expert_bytes):
        return []
    on_host = header.block_count if ctx.p("cpu_moe") else int(ctx.p("n_cpu_moe"))
    per_layer_gb = header.tensors.expert_bytes / header.block_count / GIB
    back = min(on_host, int(plan.headroom_gb * 0.9 / per_layer_gb)) if per_layer_gb > 0 else 0
    if back < 1:
        return []
    remaining = on_host - back
    change = {"cpu_moe": False, "n_cpu_moe": remaining or None}
    return [Finding(
        "memory.moe_bring_back", "throughput", "opportunity",
        f"Remonter les experts de {back} couches sur le GPU",
        f"{on_host} couches d'experts sont en RAM, et le budget GPU garde {_gb(plan.headroom_gb)} "
        f"de marge ({_gb(per_layer_gb)} par couche). Chaque couche remontée est calculée par le "
        "GPU au lieu du CPU : la génération accélère d'autant.",
        "computed",
        patch=_llama(**change),
        action=dict(_AB_TEST),
    )]


# ── Contexte ──────────────────────────────────────────────────────────────────

def rule_context_trained(ctx: Context) -> list[Finding]:
    header = ctx.header
    if header is None or not header.context_length:
        return []
    per_seq = ctx.per_seq_ctx
    if per_seq <= header.context_length:
        return []
    target = header.context_length * (
        1 if ctx.p("kv_unified") or int(ctx.p("parallel", 1)) == 1 else int(ctx.p("parallel"))
    )
    return [Finding(
        "context.beyond_training", "context", "warning",
        f"Contexte par requête au-delà de l'entraînement ({_tokens(header.context_length)})",
        f"Une requête peut atteindre {_tokens(per_seq)} tokens alors que le modèle a été "
        f"entraîné sur {_tokens(header.context_length)}. Au-delà, la qualité chute et le cache "
        "KV est payé pour rien.",
        "computed",
        patch=_llama(ctx_size=target),
    )]


def rule_per_slot(ctx: Context) -> list[Finding]:
    parallel = int(ctx.p("parallel", 1))
    if parallel <= 1 or ctx.p("kv_unified"):
        return []
    ctx_size = int(ctx.p("ctx_size", 0))
    per_seq = ctx.per_seq_ctx
    evidence: dict[str, Any] = {"per_request_tokens": per_seq, "slots": parallel}
    severity: Severity = "warning" if per_seq < 16384 else "info"
    detail = (
        f"Sans kv_unified, llama-server découpe les {_tokens(ctx_size)} tokens de contexte en "
        f"{parallel} slots fixes : une requête ne peut pas dépasser {_tokens(per_seq)} tokens, "
        "même seule. Avec kv_unified, les slots partagent un seul cache : la mémoire est la "
        "même, et une requête longue peut prendre toute la place libre."
    )
    usage = ctx.usage
    if usage is not None and usage.significant:
        evidence["max_request_tokens"] = usage.max_total_tokens
        if usage.max_total_tokens >= 0.8 * per_seq:
            severity = "warning"
            detail += (
                f" Votre trafic a déjà atteint {_tokens(usage.max_total_tokens)} tokens dans une "
                "requête : la limite est touchée."
            )
    return [Finding(
        "context.per_slot_split", "context", severity,
        f"Chaque requête est limitée à {_tokens(per_seq)} tokens",
        detail,
        "computed",
        patch=_llama(kv_unified=True),
        evidence=evidence,
        docs=DOCS_SERVER,
    )]


def rule_context_reduced(ctx: Context) -> list[Finding]:
    """Le dernier chargement a alloué moins de contexte que `ctx_size` (même configuration)."""
    measured = ctx.measured
    if not measured:
        return []
    m_params = measured.get("llama_params") or {}
    if any(m_params.get(k) != ctx.llama_params.get(k) for k in ("ctx_size", "parallel", "kv_unified")):
        return []
    n_ctx = (measured.get("target") or {}).get("n_ctx")
    configured = ctx.p("ctx_size")
    if (
        isinstance(n_ctx, bool) or not isinstance(n_ctx, int)
        or isinstance(configured, bool) or not isinstance(configured, int)
        or n_ctx >= configured
    ):
        return []
    return [Finding(
        "context.reduced_at_load", "context", "warning",
        f"Contexte réduit au chargement : {_tokens(n_ctx)} tokens au lieu de {_tokens(configured)}",
        f"Le registre demande ctx_size={_tokens(configured)}, mais le dernier chargement "
        f"({measured.get('measured_at', '?')}, mêmes ctx_size, parallel et kv_unified) a alloué "
        f"n_ctx={_tokens(n_ctx)}. llama-server a ramené le contexte de lui-même, en général "
        "faute de mémoire libre (`--fit`) : les requêtes sont limitées à ce contexte réel, pas à "
        "celui du registre. Libérez de la mémoire, ou déclarez le contexte réellement servi.",
        "measured",
        evidence={
            "ctx_size": configured,
            "n_ctx": n_ctx,
            "n_ctx_seq": (measured.get("target") or {}).get("n_ctx_seq"),
        },
    )]


def rule_context_room(ctx: Context) -> list[Finding]:
    header, plan = ctx.header, ctx.plan
    if header is None or plan is None or plan.kv is None or not plan.fits:
        return []
    # Un modèle évincé en boucle pour un contexte surdimensionné : agrandir le
    # contexte contredirait `context.oversized_under_pressure`.
    if _oversized_context(ctx) is not None:
        return []
    if not header.context_length or plan.headroom_gb < 1.0:
        return []
    ctx_size = int(ctx.p("ctx_size", 0))
    slots = 1 if ctx.p("kv_unified") else max(1, int(ctx.p("parallel", 1)))
    cap = header.context_length * slots
    if ctx_size >= cap:
        return []
    room = plan.kv.total_bytes(ctx_size) + plan.headroom_gb * 0.85 * GIB
    best = max_ctx_for(plan.kv, room, cap=cap)
    if best < ctx_size * 1.5:
        return []
    severity: Severity = "info"
    detail = (
        f"Le budget garde {_gb(plan.headroom_gb)} de marge : le cache KV permettrait "
        f"{_tokens(best)} tokens de contexte au lieu de {_tokens(ctx_size)}."
    )
    usage = ctx.usage
    if usage is not None and usage.significant and usage.max_total_tokens >= 0.8 * ctx.per_seq_ctx:
        severity = "opportunity"
        detail += " Votre trafic approche déjà la limite actuelle."
    return [Finding(
        "context.room_to_grow", "context", severity,
        f"Place pour {_tokens(best)} tokens de contexte",
        detail,
        "measured" if plan.kv.source == "measured" else "computed",
        patch=_llama(ctx_size=best),
    )]


# Marge ajoutée à la plus grande requête vue, et pas d'arrondi du contexte par requête.
_CTX_MARGIN = 1.25
_CTX_STEP = 4096
# Mémoire libérée en dessous de laquelle réduire le contexte ne vaut pas le détour.
_OVERSIZED_MIN_FREED_GB = 1.0


def _kv_slots(ctx: Context) -> int:
    """Nombre de découpes du contexte : 1 avec kv_unified ou un seul slot."""
    return 1 if ctx.p("kv_unified") else max(1, int(ctx.p("parallel", 1)))


def _oversized_context(ctx: Context) -> tuple[dict[str, Any], MemoryPlan, MemoryPlan] | None:
    """
    Réduction de `ctx_size` justifiée par le trafic, quand le modèle est évincé en boucle.

    Rend `(patch, plan avant, plan après)` ou None. Conditions : évictions LRU
    répétées (même seuil que `rule_lru_thrash`), trafic significatif, contexte
    d'UNE requête au moins double de la plus grande requête vue, et au moins
    1 Go libéré par le plan mémoire. Partagé par la règle, `rule_lru_thrash` et
    `rule_context_room` : trois règles, un seul avis.
    """
    usage, plan = ctx.usage, ctx.plan
    if usage is None or not usage.significant or plan is None:
        return None
    if int(_event_counts(ctx).get("evicted", 0)) < _EVICTIONS_THRASH:
        return None
    largest = usage.max_total_tokens
    if largest <= 0 or ctx.per_seq_ctx < 2 * largest:
        return None
    per_request = max(_CTX_STEP, math.ceil(largest * _CTX_MARGIN / _CTX_STEP) * _CTX_STEP)
    target = per_request * _kv_slots(ctx)
    if target >= int(ctx.p("ctx_size", 0)):
        return None
    patch_llama = _llama(ctx_size=target)
    after = ctx.replan(patch_llama)
    if after is None or plan.footprint_gb - after.footprint_gb < _OVERSIZED_MIN_FREED_GB:
        return None
    return {**patch_llama, "vram_gb": after.recommended_vram_gb()}, plan, after


def rule_context_oversized(ctx: Context) -> list[Finding]:
    found = _oversized_context(ctx)
    if found is None:
        return []
    patch, before, after = found
    usage = ctx.usage
    if usage is None:  # déjà exclu par `_oversized_context`
        return []
    evictions = int(_event_counts(ctx).get("evicted", 0))
    window = int((ctx.events or {}).get("window_hours", 24))
    target = patch["llama_params"]["ctx_size"]
    per_seq = ctx.per_seq_ctx
    per_request = target // _kv_slots(ctx)
    freed = before.footprint_gb - after.footprint_gb
    return [Finding(
        "context.oversized_under_pressure", "context", "opportunity",
        f"Contexte de {_tokens(per_seq)} tokens par requête pour un trafic qui n'en demande "
        f"que {_tokens(usage.max_total_tokens)} au plus",
        f"Ce modèle a été évincé {evictions} fois en {window} h faute de mémoire. Chaque requête "
        f"peut aller jusqu'à {_tokens(per_seq)} tokens, alors que la plus grande vue sur "
        f"{usage.window_hours} h en fait {_tokens(usage.max_total_tokens)}. Ramener ctx_size à "
        f"{_tokens(target)} ({_tokens(per_request)} tokens par requête : la plus grande + "
        f"25 %, arrondie à {_tokens(_CTX_STEP)}) libère environ {_gb(freed)} de cache KV, "
        "donc de la place pour garder les autres modèles chargés. Contrepartie : une requête "
        f"plus longue que {_tokens(per_request)} tokens serait refusée.",
        "computed",
        patch=patch,
        evidence={
            "evictions": evictions,
            "window_hours": window,
            "per_request_tokens": per_seq,
            "max_request_tokens": usage.max_total_tokens,
            "ctx_size": int(ctx.p("ctx_size", 0)),
            "proposed_ctx_size": target,
            "freed_gb": round(freed, 2),
        },
    )]


# ── Débit ─────────────────────────────────────────────────────────────────────

# Attente (p95) à partir de laquelle des requêtes « attendent vraiment » : une
# seconde. En dessous, l'écart `durée - prompt_ms - predicted_ms` est du bruit
# (analyse de la requête, réseau, vidage du flux) et non un slot occupé.
_WAIT_SIGNIFICANT_MS = 1000


def _seconds(ms: int) -> str:
    return f"{ms / 1000:.1f} s"


def rule_parallel(ctx: Context) -> list[Finding]:
    usage = ctx.usage
    parallel = int(ctx.p("parallel", 1))
    deferred = (ctx.live or {}).get("requests_deferred")
    evidence: dict[str, Any] = {"slots": parallel}
    peak = 0
    confidence: Confidence = "heuristic"
    p95_wait: int | None = None
    if usage is not None and usage.significant:
        peak = usage.peak_concurrency
        evidence.update(peak_concurrency=peak, p95_concurrency=usage.p95_concurrency)
        confidence = "computed"
        p95_wait = usage.p95_wait_ms
        if p95_wait is not None:
            evidence.update(
                timed_requests=usage.timed_requests,
                p50_wait_ms=usage.p50_wait_ms,
                p95_wait_ms=p95_wait,
            )
    timed = usage.timed_requests if usage is not None else 0
    p50_wait = usage.p50_wait_ms if usage is not None else None
    effect = ctx.config_effect
    if p95_wait is not None and effect is not None and _LAUNCH_KEYS & set(effect.changed_keys):
        # Attente mesurée depuis le dernier changement de lancement seulement :
        # sur toute la fenêtre, l'attente vécue avec l'ancien `parallel` ferait
        # proposer `parallel + 1` après chaque application (4 → 5 → 6…).
        after = effect.after
        enough = after.timed_requests >= MIN_REQUESTS
        p95_wait = after.p95_wait_ms if enough else None
        timed, p50_wait = after.timed_requests, None
        evidence.update(timed_requests=timed, p95_wait_ms=p95_wait, since_change=effect.changed_at)
        evidence.pop("p50_wait_ms", None)
    waiting = p95_wait is not None and p95_wait >= _WAIT_SIGNIFICANT_MS
    if isinstance(deferred, (int, float)) and deferred > 0:
        evidence["requests_deferred"] = deferred
        confidence = "measured"
        peak = max(peak, parallel + int(deferred))
    elif waiting:
        # L'attente mesurée prime sur la concurrence reconstruite : des requêtes
        # attendent, donc il en faut plus que de slots, même si les intervalles
        # chronométrés (temps GPU seul) n'en montrent pas davantage.
        confidence = "measured"
        peak = max(peak, parallel + 1)
    elif p95_wait is not None:
        # Les requêtes ne patientent pas : un pic reconstruit ne suffit pas.
        return []
    if peak <= parallel:
        return []
    target = min(peak, 16)
    change: dict[str, Any] = {}
    if target > parallel:
        change["parallel"] = target
    if not ctx.p("kv_unified"):
        change["kv_unified"] = True
    severity: Severity = (
        "warning"
        if waiting or deferred or (usage and usage.p95_concurrency > parallel)
        else "opportunity"
    )
    if waiting:
        title = f"Des requêtes attendent un slot : {_seconds(p95_wait)} au p95"
        head = (
            f"Sur {timed} requêtes chronométrées par llama-server"
            + (" depuis le dernier changement de configuration" if p50_wait is None else "")
            + ", "
            + (f"la moitié attend {_seconds(p50_wait)} ou plus avant de démarrer, et " if p50_wait is not None else "")
            + f"1 sur 20 {_seconds(p95_wait)} ou plus ({parallel} slots)."
        )
    else:
        title = f"{peak} requêtes simultanées pour {parallel} slots"
        head = f"Au-delà de {parallel} requêtes en cours, les suivantes attendent un slot libre."
    if not change:
        # Déjà 16 slots partagés : plafond atteint, aucun patch sans effet à proposer.
        return [Finding(
            "throughput.slots", "throughput", "info",
            title,
            f"{head} Le plafond de 16 slots partagés est atteint : au-delà, répartir la charge "
            "sur un second modèle ou un autre nœud.",
            confidence,
            evidence=evidence,
        )]
    return [Finding(
        "throughput.slots", "throughput", severity,
        title,
        f"{head} Avec {max(target, parallel)} slots et un cache KV partagé (kv_unified), elles "
        "démarrent sans attendre, mais se partagent le calcul : chacune avance moins vite, et le "
        "débit total peut n'augmenter que de peu. La mémoire du cache ne change pas, seuls les "
        "buffers de calcul grossissent un peu.",
        confidence,
        patch=_llama(**change),
        action=dict(_AB_TEST),
        evidence=evidence,
    )]


# Cache de prompt (`throughput.prompt_cache_low`) : seuils d'un trafic qui
# recalcule l'essentiel de ses prompts alors que ceux-ci sont longs et que le
# traitement du prompt domine le temps passé.
_CACHE_MIN_PROMPT_TOKENS = 2048
_CACHE_MIN_PREFILL_SHARE = 0.5
_CACHE_LOW_RATIO = 0.2


def rule_prompt_cache_low(ctx: Context) -> list[Finding]:
    usage = ctx.usage
    if usage is None or not usage.significant:
        return []
    ratio, share = usage.cache_hit_ratio, usage.prefill_time_share
    if (
        ratio is None or share is None
        or usage.p50_prompt_tokens < _CACHE_MIN_PROMPT_TOKENS
        or share < _CACHE_MIN_PREFILL_SHARE
        or ratio >= _CACHE_LOW_RATIO
    ):
        return []
    return [Finding(
        "throughput.prompt_cache_low", "throughput", "info",
        f"Prompts presque entièrement recalculés ({_pct(ratio)} servis par le cache)",
        f"Sur {usage.timed_requests} requêtes chronométrées, le prompt médian fait "
        f"{_tokens(usage.p50_prompt_tokens)} tokens, le traitement du prompt prend "
        f"{_pct(share)} du temps de calcul, et seulement {_pct(ratio)} des tokens de prompt "
        "viennent du cache : presque tout est recalculé à chaque requête. Le cache ne "
        "réutilise que le DÉBUT commun entre une requête et le prompt déjà en mémoire d'un "
        "slot : côté client, gardez un préfixe stable (même prompt système, mêmes outils, "
        "historique dans le même ordre, sans date ni identifiant variable en tête) et "
        "ajoutez les nouveaux messages à la fin. Côté modèle, `slot_prompt_similarity` règle "
        "la ressemblance minimale pour reprendre un slot qui porte déjà le début du prompt, "
        "et `kv_unified` partage le cache entre les slots. Constat à confirmer côté client : "
        "le registre ne le corrige pas seul.",
        "heuristic",
        evidence={
            "timed_requests": usage.timed_requests,
            "cache_hit_ratio": round(ratio, 3),
            "prefill_time_share": round(share, 3),
            "p50_prompt_tokens": usage.p50_prompt_tokens,
        },
        docs=DOCS_SERVER,
    )]


def rule_prompt_heavy(ctx: Context) -> list[Finding]:
    usage = ctx.usage
    if usage is None or not usage.significant:
        return []
    ubatch = int(ctx.p("ubatch_size", 512))
    if ubatch > 512 or usage.p50_prompt_tokens < 4096 or usage.generation_share > 0.15:
        return []
    batch = max(int(ctx.p("batch_size", 2048)), 2048)
    return [Finding(
        "throughput.prompt_batch", "throughput", "info",
        "Trafic dominé par de longs prompts",
        f"Prompt médian {_tokens(usage.p50_prompt_tokens)} tokens, génération "
        f"{_pct(usage.generation_share)} des tokens. Un ubatch de 2048 accélère le "
        "traitement des prompts sur la plupart des GPU, au prix de buffers de calcul plus "
        "gros. À confirmer par un benchmark.",
        "heuristic",
        patch=_llama(ubatch_size=2048, batch_size=batch),
        action=dict(_AB_TEST),
    )]


# ── Speculative decoding ──────────────────────────────────────────────────────

_LOCAL_HEAD_LABELS = {
    "mtp": "Tête MTP compagnon",
    "eagle3": "Tête EAGLE-3",
    "dflash": "Tête DFlash",
    "dflash2": "Tête DFlash 2",
}


def rule_draft_configured(ctx: Context) -> list[Finding]:
    spec = ctx.speculative or {}
    has_external_draft = bool(spec.get("draft_path")) and ctx.spec_type in DRAFT_CAPABLE_SPEC_TYPES
    if not has_external_draft:
        return []
    target, draft = ctx.header, ctx.draft_header
    if target is None:
        return []
    if draft is None:
        return [Finding(
            "acceleration.draft_unreadable", "acceleration", "warning",
            "En-tête du draft illisible",
            "Le fichier draft configuré n'a pas pu être lu : sa compatibilité et son coût mémoire "
            "ne sont pas vérifiés.",
            "computed",
        )]
    out: list[Finding] = []
    if ctx.spec_type == "draft":
        verdict = compat.check(target.tokenizer, draft.tokenizer)
        if verdict.status == "incompatible":
            out.append(Finding(
                "acceleration.draft_incompatible", "acceleration", "blocker",
                "Le draft n'a pas le vocabulaire de la cible",
                "llama-server refusera de démarrer avec ce draft : " + " ; ".join(verdict.reasons),
                "computed",
                patch={"speculative": None},
                evidence=verdict.to_dict(),
                docs=DOCS_SPECULATIVE,
            ))
            return out
        if verdict.status == "unknown":
            out.append(Finding(
                "acceleration.draft_unverified", "acceleration", "warning",
                "Compatibilité du draft non vérifiable",
                " ; ".join(verdict.reasons) or "Vocabulaire absent d'un des en-têtes.",
                "computed",
                evidence=verdict.to_dict(),
            ))
        ratio = draft.file_size / target.file_size if target.file_size else 0.0
        if ratio > MAX_USEFUL_RATIO:
            out.append(Finding(
                "acceleration.draft_too_big", "acceleration", "warning",
                f"Draft trop gros ({_pct(ratio)} de la cible)",
                "Chaque token proposé coûte une passe du draft : au-delà d'environ un quart de la "
                "taille de la cible, le gain disparaît. Un draft 10 à 20 fois plus petit est la règle.",
                "computed",
                evidence={"size_ratio": round(ratio, 3)},
            ))
    dk_cur, dv_cur = spec.get("draft_cache_type_k"), spec.get("draft_cache_type_v")
    if (
        (dk_cur is None or dk_cur in _FULL_PRECISION)
        and (dv_cur is None or dv_cur in _FULL_PRECISION)
        and (ctx.plan is None or ctx.plan.draft_kv is not None)
    ):
        dk, dv = _draft_cache(ctx)
        patch = {"speculative": {**spec, "draft_cache_type_k": dk, "draft_cache_type_v": dv}}
        cur_label = f"{dk_cur or 'f16'}/{dv_cur or 'f16'}"
        title = (
            "Le cache KV du draft est en f16"
            if cur_label == "f16/f16"
            else f"Le cache KV du draft est en {cur_label}"
        )
        out.append(Finding(
            "acceleration.draft_kv_f16", "acceleration", "opportunity",
            title,
            f"llama.cpp donne au draft autant de contexte que la cible ({_tokens(int(ctx.p('ctx_size', 0)))} "
            f"tokens) mais garde son cache en {cur_label}, quel que soit celui de la cible. En "
            f"{dk}/{dv}, il occupe deux fois moins ; la cible vérifiant chaque token proposé, "
            "la sortie ne change pas.",
            "computed",
            patch=patch,
            docs=DOCS_SPECULATIVE,
        ))
    return out


def rule_speculative_live(ctx: Context) -> list[Finding]:
    live = ctx.live or {}
    ratio = live.get("speculative_acceptance_ratio")
    drafts_total = live.get("speculative_drafts_total") or 0
    spec = ctx.speculative or {}
    if ctx.spec_type is None or ratio is None or drafts_total < _MIN_DRAFTS:
        return []
    evidence = {"acceptance_ratio": round(ratio, 3), "drafts": drafts_total,
                "mean_accepted": live.get("speculative_mean_accepted")}
    draft_max = int(spec.get("draft_max", 16))

    # Draft séparé dont les deux tailles sont connues : le point d'équilibre dépend
    # du coût du draft, pas d'un seuil fixe (Leviathan et al. 2023, `speedup`).
    gain: float | None = None
    target, draft = ctx.header, ctx.draft_header
    if ctx.spec_type == "draft" and target and draft and target.file_size and draft.file_size:
        cost = draft.file_size / target.file_size
        gain = expected_speedup(ratio, draft_max, cost)
        if gain is not None:
            evidence["estimated_gain"] = round(gain, 2)
            evidence["cost_ratio"] = round(cost, 3)
    if gain is not None and gain < _GAIN_BREAK_EVEN:
        warn = True
    elif gain is not None and gain >= _GAIN_CLEAR:
        warn = False
    else:
        warn = ratio < _ACCEPT_LOW

    if warn:
        if ctx.spec_type in _DRAFTING_TYPES:
            new_max = max(2, draft_max // 2)
            patch: dict[str, Any] | None = {"speculative": {
                **spec, "draft_max": new_max, "draft_min": min(int(spec.get("draft_min", 0)), new_max),
            }}
            hint = "Réduire draft_max limite le travail perdu ; si le taux reste bas, retirez le draft."
        else:
            patch = {"speculative": None}
            hint = "Les n-grammes ne trouvent pas de répétitions dans ce trafic : désactivez-les."
        if gain is not None and gain < _GAIN_BREAK_EVEN:
            title = f"Acceptation de {_pct(ratio)} : gain estimé ×{gain:.2f}, le draft ralentit"
            detail = (
                f"Sur {_tokens(drafts_total)} propositions, {_pct(ratio)} des tokens proposés sont "
                f"acceptés. Avec draft_max={draft_max} et un draft qui coûte {_pct(evidence['cost_ratio'])} "
                f"d'une passe de la cible, le gain attendu est de ×{gain:.2f} (formule de Leviathan "
                "et al. 2023) : inférieur à 1, le draft coûte plus qu'il ne rapporte. "
                "Estimation : le rapport des tailles de fichier approche le coût d'une passe du "
                "draft, et le taux accepté/proposé observé approche l'acceptation par token. "
                f"{hint}"
            )
        else:
            title = f"Acceptation de {_pct(ratio)} : le speculative decoding ralentit"
            detail = (
                f"Sur {_tokens(drafts_total)} propositions, la cible rejette la plupart des tokens "
                f"proposés et les recalcule. {hint}"
            )
        return [Finding(
            "acceleration.low_acceptance", "acceleration", "warning",
            title,
            detail,
            "measured",
            patch=patch,
            evidence=evidence,
            action=dict(_AB_TEST),
            docs=DOCS_SPECULATIVE,
        )]
    if ratio > _ACCEPT_HIGH and ctx.spec_type in _DRAFTING_TYPES and draft_max < 16:
        return [Finding(
            "acceleration.high_acceptance", "acceleration", "opportunity",
            f"Acceptation de {_pct(ratio)} : le draft peut proposer plus",
            f"Le draft voit juste dans {_pct(ratio)} des cas avec draft_max={draft_max}. "
            "Proposer plus de tokens par passe augmente le gain tant que l'acceptation tient.",
            "measured",
            patch={"speculative": {**spec, "draft_max": min(16, draft_max * 2)}},
            evidence=evidence,
            action=dict(_AB_TEST),
        )]
    return []


def _mtp_finding(header: GgufHeader) -> Finding:
    return Finding(
        "acceleration.mtp_available", "acceleration", "opportunity",
        "Le GGUF embarque une tête MTP",
        f"Ce modèle a été entraîné avec {header.nextn_predict_layers or 1} couche(s) de "
        "prédiction multi-tokens, incluse(s) dans le fichier. Activée, elle propose les "
        "tokens suivants sans second modèle ni téléchargement ; seul un petit cache KV "
        "s'ajoute.",
        "computed",
        patch={"speculative": {"type": "mtp", "draft_max": MTP_DRAFT_MAX}},
        docs=DOCS_SPECULATIVE,
        action=dict(_AB_TEST),
    )


def _advanced_finding(option: AdvancedOption) -> Finding:
    return Finding(
        f"acceleration.{option.method}", "acceleration", "info",
        f"{'EAGLE-3' if option.method == 'eagle3' else 'DFlash'} publié pour {option.target_hint}",
        "Une tête entraînée pour ce modèle précis atteint en général une meilleure "
        "acceptation qu'un petit modèle généraliste. Elle n'est pas publiée en GGUF : "
        "convertissez-la contre la cible avec llama.cpp (--target-model-dir), puis déclarez-la "
        f"avec speculative.type='{option.method}' et le GGUF obtenu en draft_path. Lancement "
        "décrit par la documentation du runtime épinglé, non éprouvé ici sur une tête réelle.",
        "heuristic",
        action={"kind": "convert", **option.to_dict()},
        docs=DOCS_SPECULATIVE,
    )


def _ngram_finding() -> Finding:
    return Finding(
        "acceleration.ngram_mod", "acceleration", "info",
        "ngram-mod : accélération sans mémoire pour code et RAG",
        "Propose la suite d'un passage déjà présent dans le contexte (code modifié, "
        "citations de documents, reformulations). Aucun modèle supplémentaire ; sans "
        "effet sur une conversation libre.",
        "heuristic",
        patch={"speculative": dict(_NGRAM_MOD)},
        docs=DOCS_SPECULATIVE,
        action=dict(_AB_TEST),
    )


def speculative_alternatives(
    header: GgufHeader, advanced: Sequence[AdvancedOption], current_type: str | None = None,
) -> list[Finding]:
    """
    Les accélérations qui ne demandent aucun draft à télécharger : tête MTP du
    fichier, têtes EAGLE-3/DFlash publiées pour cette cible (à convertir),
    ngram-mod. Mêmes constats que `rule_speculative_options` ; la recherche de
    drafts sur Hugging Face les rend quand elle ne trouve rien d'utilisable.
    """
    out: list[Finding] = []
    if header.has_mtp and current_type != "mtp":
        out.append(_mtp_finding(header))
    out += [_advanced_finding(option) for option in advanced]
    if not header.has_mtp and current_type != "ngram-mod":
        out.append(_ngram_finding())
    return out


def rule_speculative_options(ctx: Context) -> list[Finding]:
    """Aucun speculative decoding configuré : ce qui est disponible pour ce modèle."""
    if ctx.speculative is not None or ctx.header is None:
        return []
    header = ctx.header
    out: list[Finding] = []
    dk, dv = _draft_cache(ctx)
    useful = [d for d in ctx.local_drafts if d.useful]
    # Si la cible déclare `nextn_predict_layers` sans embarquer de tenseurs MTP et
    # qu'un fichier MTP compagnon est déjà sur disque (ex. NemoChonk), proposer le
    # compagnon plutôt qu'un bloc `mtp` sans `draft_path`.
    has_embedded_mtp = bool(header.tensors and header.tensors.mtp_tensor_count > 0)
    has_companion_mtp = any(d.spec_type == "mtp" for d in useful)
    if header.has_mtp and (has_embedded_mtp or not has_companion_mtp):
        out.append(_mtp_finding(header))
    if useful:
        best = useful[0]
        checked = "vérifié" if best.compat.confidence == "verified" else "vérifié en partie"
        head_label = _LOCAL_HEAD_LABELS.get(best.spec_type)
        title = (
            f"{head_label} déjà sur disque : {best.label}"
            if head_label
            else f"Draft compatible déjà sur disque : {best.label}"
        )
        draft_max = MTP_DRAFT_MAX if best.spec_type == "mtp" else _DRAFT_MAX_START
        out.append(Finding(
            "acceleration.local_draft", "acceleration", "opportunity",
            title,
            f"{_gb(best.size_bytes / GIB)}, {_pct(best.size_ratio)} de la cible ; vocabulaire "
            f"{checked}. Le draft propose plusieurs tokens que la cible valide en une passe : "
            "le gain dépend du taux d'acceptation, mesuré ensuite.",
            "computed",
            patch={"speculative": {
                "type": best.spec_type, "draft_path": best.path, "draft_max": draft_max,
                "draft_cache_type_k": dk, "draft_cache_type_v": dv,
            }},
            evidence={"candidates": [d.to_dict() for d in useful[:3]]},
            action=dict(_AB_TEST),
            docs=DOCS_SPECULATIVE,
        ))
    elif families_for(header) or header.tokenizer is not None:
        families = families_for(header)
        bases = ", ".join(b for f in families for b in f.bases)
        where = (
            f"Candidats de la même famille : {bases}, complétés par une recherche par éditeur "
            "et famille sur le Hub."
            if families else
            "Aucune famille de la table pour ce modèle : la recherche interroge le Hub par "
            "éditeur et famille (d'après l'en-tête GGUF) pour trouver de plus petits modèles."
        )
        out.append(Finding(
            "acceleration.hub_draft", "acceleration", "opportunity",
            "Chercher un draft compatible sur Hugging Face",
            f"Aucun draft utilisable sur disque. {where} Chaque candidat est vérifié sur son "
            "en-tête distant (vocabulaire, taille) avant d'être proposé au téléchargement.",
            "heuristic",
            action={"kind": "search_hub_drafts"},
            docs=DOCS_SPECULATIVE,
        ))
    out += [_advanced_finding(option) for option in ctx.advanced]
    if not header.has_mtp:
        out.append(_ngram_finding())
    return out


# ── Qualité ───────────────────────────────────────────────────────────────────

def rule_sampling(ctx: Context) -> list[Finding]:
    header = ctx.header
    if header is None or not header.sampling:
        return []
    overrides = []
    for key in _SAMPLING_KEYS:
        mine = ctx.p(key)
        publisher = header.sampling.get(key)
        if mine is None or publisher is None:
            continue
        if not math.isclose(float(mine), float(publisher), rel_tol=1e-3, abs_tol=1e-4):
            overrides.append((key, mine, publisher))
    if not overrides:
        return []
    listed = ", ".join(f"{k} {mine} (éditeur {pub})" for k, mine, pub in overrides)
    return [Finding(
        "quality.sampling_override", "quality", "info",
        "Échantillonnage différent de celui recommandé par l'éditeur",
        f"Le GGUF déclare des paramètres d'échantillonnage, que llama-server applique par "
        f"défaut. Vos réglages les remplacent : {listed}. Retirer ces valeurs rend la main "
        "au fichier ; une requête peut toujours fixer les siennes.",
        "computed",
        patch=_llama(**{k: None for k, _, _ in overrides}),
        evidence={"publisher": dict(header.sampling)},
    )]


def rule_reasoning(ctx: Context) -> list[Finding]:
    header = ctx.header
    if header is None or header.template is None or not header.template.thinking:
        return []
    if ctx.p("reasoning_format") != "none":
        return []
    return [Finding(
        "quality.reasoning_in_content", "quality", "info",
        "Le raisonnement du modèle restera dans content",
        "Le template de ce modèle produit un raisonnement (<think>). Avec reasoning_format=none, "
        "il n'est pas séparé dans reasoning_content : les clients OpenAI l'affichent comme "
        "réponse. Le format automatique de llama-server le sépare.",
        "computed",
        patch=_llama(reasoning_format=None),
    )]


# ── Stabilité (journal des événements) ────────────────────────────────────────

_CRASH_WARN = 2
_LOAD_FAIL_WARN = 2
_EVICTIONS_THRASH = 3

# Signal → cause probable et correction, pour un code asyncio (-N) ou shell (128+N).
# Numéros POSIX communs à Linux et macOS ; les autres signaux (SIGSYS…) passent
# par `exit_hint`, calculé côté gateway avec les numéros de l'hôte.
_SIGNAL_ADVICE: dict[int, tuple[str, str]] = {
    9: (
        "SIGKILL",
        "Tué par SIGKILL : le plus souvent l'OOM killer du noyau ou la limite mémoire de "
        "l'unité systemd (MemoryMax), donc la mémoire hôte. Réduisez l'empreinte : "
        "ctx_size, parallel, n_gpu_layers (moins de couches en RAM unifiée), cache KV "
        "quantisé, le prompt cache hôte (cache_ram_mib, jusqu'à 8 Gio par instance par "
        "défaut), ou un vram_gb plus juste pour que la gateway évince avant.",
    ),
    6: (
        "SIGABRT",
        "Arrêt sur assertion (SIGABRT) : souvent une allocation CUDA refusée en cours de "
        "génération (contexte ou batch trop grands pour la VRAM réelle). Réduisez ctx_size, "
        "ubatch_size ou parallel, ou passez le cache KV en q8_0.",
    ),
    11: (
        "SIGSEGV",
        "Erreur de segmentation (SIGSEGV) : défaut du runtime ou combinaison d'options non "
        "prise en charge pour ce modèle. Vérifiez la version de llama.cpp et retirez les "
        "options récentes (speculative, MTP) une à une.",
    ),
}


def _signal_of(returncode: Any) -> int | None:
    if not isinstance(returncode, int) or isinstance(returncode, bool):
        return None
    if returncode < 0:
        return -returncode
    if returncode > 128:
        return returncode - 128
    return None


def _event_counts(ctx: Context) -> dict[str, int]:
    return (ctx.events or {}).get("counts") or {}


def rule_repeated_crashes(ctx: Context) -> list[Finding]:
    counts = _event_counts(ctx)
    crashes = int(counts.get("crashed", 0))
    if crashes <= 0:
        return []
    window = int((ctx.events or {}).get("window_hours", 24))
    last = (ctx.events or {}).get("last_crash") or {}
    data = last.get("data") or {}
    returncode = data.get("returncode")
    sig = _signal_of(returncode)
    advice = _SIGNAL_ADVICE.get(sig) if sig is not None else None
    parts = [
        f"llama-server s'est arrêté {crashes} fois en {window} h alors qu'il servait "
        f"(dernier arrêt : {data.get('exit') or f'code {returncode}'}, {last.get('created_at', '?')})."
    ]
    if advice:
        parts.append(advice[1])
    elif data.get("exit_hint"):
        parts.append(f"Cause probable : {data['exit_hint']}.")
    if last.get("detail"):
        parts.append(f"Dernières erreurs : {last['detail']}")
    severity: Severity = "warning" if crashes >= _CRASH_WARN else "info"
    return [Finding(
        "stability.crashes", "stability", severity,
        f"{crashes} crash{'s' if crashes > 1 else ''} en {window} h",
        " ".join(parts),
        "measured",
        evidence={
            "crashes": crashes, "window_hours": window, "returncode": returncode,
            "signal": advice[0] if advice else None,
        },
    )]


def rule_repeated_load_failures(ctx: Context) -> list[Finding]:
    counts = _event_counts(ctx)
    failures = int(counts.get("load_failed", 0))
    if failures <= 0:
        return []
    window = int((ctx.events or {}).get("window_hours", 24))
    last = (ctx.events or {}).get("last_load_failure") or {}
    detail = (
        f"{failures} échec{'s' if failures > 1 else ''} de chargement en {window} h "
        f"(dernier : {last.get('created_at', '?')}, origine {last.get('source') or 'inconnue'})."
    )
    if last.get("detail"):
        detail += f" Diagnostic : {last['detail']}"
    severity: Severity = "warning" if failures >= _LOAD_FAIL_WARN else "info"
    return [Finding(
        "stability.load_failures", "stability", severity,
        "Chargements en échec" if failures > 1 else "Dernier chargement en échec",
        detail,
        "measured",
        evidence={"load_failures": failures, "window_hours": window},
    )]


def rule_lru_thrash(ctx: Context) -> list[Finding]:
    counts = _event_counts(ctx)
    evictions = int(counts.get("evicted", 0))
    if evictions < _EVICTIONS_THRASH:
        return []
    window = int((ctx.events or {}).get("window_hours", 24))
    loads = int(counts.get("load_ok", 0))
    detail = (
        f"Ce modèle a été déchargé {evictions} fois pour faire place à un autre, et rechargé "
        f"{loads} fois : chaque retour coûte un démarrage à froid aux requêtes qui l'attendent. "
        "Les modèles servis ensemble ne tiennent pas dans le budget VRAM : réduisez leur "
        "empreinte (contexte, cache KV quantisé), ajustez leur vram_gb à la mesure, ou "
        "regroupez les usages sur moins de modèles."
    )
    if _oversized_context(ctx) is not None:
        detail += (
            " Pour ce modèle, le contexte alloué dépasse largement le trafic observé : "
            "la réduction chiffrée est dans « context.oversized_under_pressure »."
        )
    return [Finding(
        "stability.lru_thrash", "stability", "info",
        f"Évincé {evictions} fois en {window} h",
        detail,
        "measured",
        evidence={"evictions": evictions, "loads": loads, "window_hours": window},
    )]


# Déchargements d'inactivité suivis d'un retour, au moins ce nombre de fois.
_IDLE_RETURNS_MIN = 3
# Au-delà de ce délai entre le déchargement et la requête suivante, ce n'est plus
# un « retour rapide » (et c'est aussi le plafond de la valeur proposée).
_IDLE_RETURN_MAX_SECONDS = 3600
# Percentile des délais que la valeur proposée doit couvrir.
_IDLE_GAP_QUANTILE = 0.9


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _quantile(values: Sequence[float], q: float) -> float:
    """Rang le plus proche (même convention que `usage._percentile`)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def _idle_returns(ctx: Context) -> list[tuple[float, float | None, float | None]]:
    """
    Retours après un déchargement d'inactivité : `(délai, durée du chargement,
    inactivité au déchargement)`.

    Le délai court du déchargement à la requête qui a relancé le modèle : le
    chargement est journalisé à SA FIN, on retire donc sa durée (`load_seconds`).
    Un déchargement sans chargement derrière (ou au-delà d'une heure) n'est pas
    un retour. `idle_seconds` est le délai d'inactivité alors en vigueur (à
    l'intervalle de vérification près) : il dit quel délai aurait évité ce retour.
    """
    returns: list[tuple[float, float | None, float | None]] = []
    unloaded_at: datetime | None = None
    idle_at_unload: float | None = None
    for item in (ctx.events or {}).get("timeline") or []:
        kind, at = item.get("kind"), _parse_ts(item.get("created_at"))
        if at is None:
            continue
        if kind == "idle_unloaded":
            unloaded_at = at
            idle_at_unload = _number(item.get("idle_seconds"))
        elif kind == "load_ok" and unloaded_at is not None:
            load = _number(item.get("load_seconds"))
            gap = max(0.0, (at - unloaded_at).total_seconds() - (load or 0.0))
            unloaded_at = None
            if gap <= _IDLE_RETURN_MAX_SECONDS:
                returns.append((gap, load, idle_at_unload))
        elif kind == "evicted":
            unloaded_at = None
    return returns


def rule_idle_thrash(ctx: Context) -> list[Finding]:
    effective = ctx.idle_timeout_seconds
    if effective == 0:  # jamais déchargé pour inactivité : rien à corriger
        return []
    # Délai qui aurait évité chaque retour : inactivité au déchargement + délai
    # de retour. Un retour que le délai ACTUEL couvre déjà ne compte plus : sans
    # ce filtre, appliquer la proposition (300 → 600 s) la faisait renaître
    # aussitôt, plus haute (600 → 900 s…), à partir des mêmes événements.
    returns = []
    for gap, load, idle in _idle_returns(ctx):
        needed = (idle if idle is not None else (effective or 0)) + gap
        if effective is not None and needed <= effective:
            continue
        returns.append((gap, load, needed))
    if len(returns) < _IDLE_RETURNS_MIN:
        return []
    window = int((ctx.events or {}).get("window_hours", 24))
    gaps = [gap for gap, _, _ in returns]
    loads = [load for _, load, _ in returns if load is not None]
    typical = _quantile(gaps, 0.5)
    evictions = int(_event_counts(ctx).get("evicted", 0))

    detail = (
        f"Ce modèle a été déchargé pour inactivité puis rechargé {len(returns)} fois en "
        f"{window} h : la requête suivante est arrivée {_seconds(round(typical * 1000))} "
        "après le déchargement en médiane"
    )
    if loads:
        detail += (
            f", et chaque retour a coûté {_seconds(round(_quantile(loads, 0.5) * 1000))} "
            f"de chargement en médiane ({_seconds(round(max(loads) * 1000))} au plus)"
        )
    detail += "."

    evidence: dict[str, Any] = {
        "idle_returns": len(returns),
        "window_hours": window,
        "median_gap_seconds": round(typical),
        "idle_timeout_seconds": effective,
    }
    if loads:
        evidence["median_load_seconds"] = round(_quantile(loads, 0.5), 1)

    patch: dict[str, Any] | None = None
    if effective is not None:
        wanted = _quantile([needed for _, _, needed in returns], _IDLE_GAP_QUANTILE)
        proposed = min(_IDLE_RETURN_MAX_SECONDS, math.ceil(wanted / 60) * 60)
        evidence["proposed_idle_timeout_seconds"] = proposed
        if evictions >= _EVICTIONS_THRASH:
            detail += (
                f" Le modèle est aussi évincé {evictions} fois pour faire de la place : le garder "
                "plus longtemps aggraverait la pression sur la mémoire, aucune valeur n'est "
                "proposée (voir « stability.lru_thrash »)."
            )
        elif proposed > effective:
            patch = {"idle_timeout_seconds": proposed}
            detail += (
                f" Porter idle_timeout_seconds de {effective} s à {proposed} s couvre "
                f"{_pct(_IDLE_GAP_QUANTILE)} des retours observés sans rechargement. "
                "Contrepartie : le modèle garde sa mémoire "
                f"{_seconds((proposed - effective) * 1000)} de plus après sa dernière requête, "
                "au détriment des autres modèles. Pris en compte au prochain chargement."
            )
        else:
            detail += (
                f" Le plafond de {_IDLE_RETURN_MAX_SECONDS // 60} minutes est atteint : "
                "augmenter encore le délai n'est pas proposé."
            )
    return [Finding(
        "stability.idle_thrash", "stability", "opportunity" if patch else "info",
        f"Déchargé pour inactivité puis rechargé {len(returns)} fois en {window} h",
        detail,
        "measured",
        patch=patch,
        evidence=evidence,
    )]


# ── Vérification après un changement de configuration ────────────────────────

# Changements qui relancent llama-server (`admin.update_model`) : seuls ceux-là
# changent la vitesse servie ; une description ou un `vram_gb` n'en disent rien.
_LAUNCH_KEYS = frozenset({"llama_params", "speculative", "mmproj_path"})
# Baisse de vitesse de génération au-delà de laquelle le changement est un recul.
_DECODE_DROP_WARN = 0.10
# Hausse d'erreurs serveur (5xx) jugée nette : points de pourcentage ET volume.
_ERROR_RISE_WARN = 0.05
_ERROR_RISE_MIN = 3


def _change(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or before <= 0:
        return None
    return after / before - 1


def _signed_pct(change: float) -> str:
    return f"{change * 100:+.0f} %"


def rule_config_verification(ctx: Context) -> list[Finding]:
    effect = ctx.config_effect
    if effect is None or not (_LAUNCH_KEYS & set(effect.changed_keys)):
        return []
    before, after = effect.before, effect.after
    if min(before.timed_requests, after.timed_requests) < MIN_REQUESTS:
        return []
    decode = _change(before.decode_tps, after.decode_tps)
    prefill = _change(before.prefill_tps, after.prefill_tps)
    error_before = before.errors / before.requests if before.requests else 0.0
    error_after = after.errors / after.requests if after.requests else 0.0
    error_rise = error_after - error_before
    errors_up = error_rise >= _ERROR_RISE_WARN and after.errors >= _ERROR_RISE_MIN
    slower = decode is not None and decode < -_DECODE_DROP_WARN

    parts: list[str] = []
    if decode is not None:
        parts.append(
            f"génération {before.decode_tps:.1f} → {after.decode_tps:.1f} tokens/s "
            f"({_signed_pct(decode)})"
        )
    if prefill is not None:
        parts.append(
            f"prompt {before.prefill_tps:.0f} → {after.prefill_tps:.0f} tokens/s "
            f"({_signed_pct(prefill)})"
        )
    if before.p95_wait_ms is not None and after.p95_wait_ms is not None:
        parts.append(f"attente p95 {_seconds(before.p95_wait_ms)} → {_seconds(after.p95_wait_ms)}")
    parts.append(f"erreurs serveur {_pct(error_before)} → {_pct(error_after)}")
    keys = ", ".join(effect.changed_keys)
    detail = (
        f"Changement de configuration du {effect.changed_at} ({keys}). Trafic chronométré par "
        f"llama-server avant ({before.timed_requests} requêtes) et après ({after.timed_requests}) : "
        + " ; ".join(parts) + ". Mesure sur le trafic réel, donc sensible à la nature des "
        "requêtes de chaque période ; un A/B (labo de performance) tranche à charge égale."
    )
    evidence = {
        "changed_at": effect.changed_at,
        "changed_keys": list(effect.changed_keys),
        "before": before.to_dict(),
        "after": after.to_dict(),
    }
    if slower or errors_up:
        if slower and errors_up:
            title = "Après le changement : génération plus lente et plus d'erreurs"
        elif slower:
            title = f"Après le changement : génération {abs(decode) * 100:.0f} % plus lente"
        else:
            title = "Après le changement : les erreurs serveur ont nettement augmenté"
        severity: Severity = "warning"
    else:
        if decode is None:
            title = "Après le changement : aucune dégradation mesurée"
        elif decode > _DECODE_DROP_WARN:
            title = f"Après le changement : génération {decode * 100:.0f} % plus rapide"
        else:
            title = "Après le changement : vitesse de génération stable"
        severity = "info"
    return [Finding(
        "measurement.config_change", "measurement", severity,
        title, detail, "measured", evidence=evidence,
    )]


# Règles qui ne lisent que le journal : appliquées même sans en-tête GGUF lisible.
EVENT_RULES: tuple[Callable[[Context], list[Finding]], ...] = (
    rule_repeated_crashes,
    rule_repeated_load_failures,
    rule_lru_thrash,
    rule_idle_thrash,
    rule_config_verification,
)


RULES: tuple[Callable[[Context], list[Finding]], ...] = (
    *EVENT_RULES,
    rule_fit,
    rule_draft_configured,
    rule_moe_unified,
    rule_context_trained,
    rule_per_slot,
    rule_context_reduced,
    rule_vram_declared,
    rule_prompt_cache_ram,
    rule_speculative_live,
    rule_parallel,
    rule_kv_quant,
    rule_moe_bring_back,
    rule_speculative_options,
    rule_context_room,
    rule_context_oversized,
    rule_prompt_heavy,
    rule_prompt_cache_low,
    rule_sampling,
    rule_reasoning,
    rule_measurement,
)


def _with_impact(ctx: Context, finding: Finding) -> Finding:
    patch = finding.patch
    if ctx.plan is None or not patch or not ({"llama_params", "speculative"} & patch.keys()):
        return finding
    after = ctx.replan(patch)
    if after is None:
        return finding
    return replace(
        finding,
        memory_delta_gb=after.footprint_gb - ctx.plan.footprint_gb,
        fits_after=after.fits,
    )


def _demote_if_too_big(finding: Finding) -> Finding:
    """Un gain qui ferait sortir du budget n'en est pas un : il passe en « à savoir »."""
    if finding.severity != "opportunity" or finding.fits_after is not False:
        return finding
    return replace(
        finding,
        severity="info",
        detail=finding.detail + (
            f" Ne tient pas dans le budget actuel ({_gb(finding.memory_delta_gb or 0.0)} de plus) : "
            "libérez d'abord de la mémoire, par exemple avec un cache KV en q8_0 ou un contexte plus court."
        ),
    )


# Défauts de SpeculativeParams (model_registry) : un patch les omet, le registre
# les renvoie remplis.
_SPEC_DEFAULTS: dict[str, Any] = {"draft_max": 16, "draft_min": 0, "draft_p_min": 0.0}


def _spec_normalized(spec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not spec:
        return None
    out = dict(_SPEC_DEFAULTS)
    out.update({k: v for k, v in spec.items() if v is not None})
    if out.get("draft_path") is not None:
        out["draft_path"] = str(out["draft_path"])
    return out


def _patch_is_noop(ctx: Context, patch: Mapping[str, Any]) -> bool:
    """Le patch ne changerait rien à la configuration courante (clé inconnue : non)."""
    for key, value in patch.items():
        if key == "llama_params":
            if any(ctx.llama_params.get(k) != v for k, v in value.items()):
                return False
        elif key == "speculative":
            if _spec_normalized(value) != _spec_normalized(ctx.speculative):
                return False
        elif key == "vram_gb":
            if value != ctx.vram_gb:
                return False
        elif key == "idle_timeout_seconds":
            if value != ctx.idle_timeout_seconds:
                return False
        else:
            return False
    return True


def _without_noop_patch(ctx: Context, finding: Finding) -> Finding:
    """
    Un patch déjà en vigueur n'est pas un correctif : « Appliquer » rechargerait
    le modèle pour rien et le constat reviendrait à l'identique. Le constat reste
    (le symptôme est réel), sans patch ; un simple « gain possible » devient « à savoir ».
    """
    if not finding.patch or not _patch_is_noop(ctx, finding.patch):
        return finding
    return replace(
        finding,
        patch=None,
        severity="info" if finding.severity == "opportunity" else finding.severity,
    )


def evaluate(ctx: Context, rules: Sequence[Callable[[Context], list[Finding]]] = RULES) -> list[Finding]:
    """Tous les constats, les plus graves d'abord ; une règle en erreur est ignorée."""
    findings: list[Finding] = []
    for rule in rules:
        try:
            produced = rule(ctx)
        except Exception:  # noqa: BLE001 — une règle cassée ne doit pas priver des autres
            log.exception("Conseiller : la règle %s a échoué pour '%s'", rule.__name__, ctx.model_id)
            continue
        findings.extend(
            _demote_if_too_big(_with_impact(ctx, _without_noop_patch(ctx, f))) for f in produced
        )
    findings.sort(key=lambda f: SEVERITY_ORDER[f.severity])
    return findings
