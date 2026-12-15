"""
Charge de mesure déterministe contre un llama-server : le cœur du benchmark
(`benchmark.py`) et du labo de performance (`perf_lab.py`).

Deux mesures ne se comparent que si elles sont prises dans les mêmes
conditions. Ce module les fixe :

- prompts synthétiques, tirés par un générateur à graine fixe dans un
  vocabulaire technique : aucune donnée utilisateur, et aucune répétition
  artificielle (une répétition gonflerait l'acceptation des n-grammes) ;
- longueur de génération imposée (`ignore_eos`) : un modèle qui s'arrête tôt
  ne fausse plus le débit ;
- prompt de taille exacte au token près pour le prefill (`/tokenize`, puis
  `/completion` sur la liste de tokens), avec repli sur un prompt texte si le
  runtime ne l'accepte pas ;
- cache de prompt désactivé, échantillonnage glouton à graine fixe ; seul le
  scénario de conversation du labo (`conversation_pass`), exécuté en dernier,
  l'active, pour vérifier qu'une configuration le garde utilisable ;
- une requête d'échauffement, puis plusieurs répétitions : médiane et
  dispersion, pour qu'un écart de 2 % ne soit jamais présenté comme un gain ;
- les `timings` de llama-server priment sur l'horloge du client ;
- l'acceptation du speculative decoding est celle de CETTE mesure (timings
  par requête, sinon écart des compteurs `/metrics`), jamais le cumul du trafic.

La charge ne touche ni au registre ni au cycle de vie : l'appelant charge le
modèle, l'épingle, et passe son `ServerManager`.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

import llama_metrics

# Graine unique : la même charge d'un run à l'autre, d'une variante à l'autre.
SEED = 1729
# Marge laissée sous le contexte d'un slot pour les tokens générés.
_CTX_MARGIN = 96
_PREFILL_FLOOR = 128
_DEFAULT_REPRESENTATIVE_PROMPT = 4096
_MAX_REPRESENTATIVE_PROMPT = 16384
MAX_CONCURRENCY = 16
# Scénario de conversation : tours, mots ajoutés par tour (réponse synthétique,
# puis nouveau message), tokens générés par tour. 3 tokens par mot au plus : un
# tour ajoute donc au plus 120 tokens, 160 avec le gabarit de chat.
CONVERSATION_TURNS = 4
_REPLY_WORDS = 24
_FOLLOWUP_WORDS = 16
_CONVERSATION_STEP_TOKENS = 160
_CONVERSATION_TOKENS = 16
_TOKENS_PER_WORD_MAX = 3
# Part du prompt servie par le cache retenue au plus par l'objectif « latence » :
# au-delà, le traitement du prompt ne pèserait plus rien dans le score.
MAX_CACHE_RATIO = 0.95

_WORDS = (
    "latency", "throughput", "kernel", "tensor", "matrix", "scheduler", "register",
    "bandwidth", "cache", "prefetch", "pipeline", "warp", "thread", "block", "shared",
    "memory", "allocator", "fragment", "quantization", "precision", "gradient", "batch",
    "sequence", "attention", "head", "projection", "embedding", "vocabulary", "token",
    "decoder", "encoder", "residual", "normalization", "activation", "softmax", "logit",
    "sampler", "temperature", "nucleus", "beam", "draft", "verification", "acceptance",
    "speculative", "context", "window", "sliding", "rotary", "position", "frequency",
    "compiler", "graph", "fusion", "operator", "buffer", "stream", "event", "barrier",
    "synchronization", "contention", "queue", "dispatch", "occupancy", "utilization",
    "power", "thermal", "clock", "voltage", "interconnect", "fabric", "switch", "link",
    "replica", "shard", "partition", "consensus", "checkpoint", "snapshot", "journal",
    "index", "page", "segment", "extent", "volume", "filesystem", "network", "packet",
    "router", "gateway", "proxy", "tenant", "quota", "budget", "policy", "audit",
    "evaluation", "benchmark", "regression", "baseline", "variance", "median",
    "percentile", "distribution", "estimate", "measurement", "calibration", "profile",
    "operator", "runtime", "server", "client", "request", "response", "payload",
    "header", "schema", "contract", "version", "migration", "rollback", "deployment",
)
_JOINERS = ("the", "a", "of", "for", "with", "across", "under", "between", "and", "while")

_DECODE_PROMPT = (
    "Write a long, detailed technical essay on how a GPU inference server schedules "
    "concurrent requests, manages its key-value cache, and balances latency against "
    "throughput. Use several sections and concrete numbers."
)
_WARMUP_PROMPT = "Count from one to five."


def synthetic_text(words: int, seed: int = SEED) -> str:
    """Texte technique pseudo-aléatoire, reproductible, sans donnée utilisateur."""
    rng = random.Random(seed)
    out: list[str] = []
    sentence: list[str] = []
    for _ in range(max(1, words)):
        pool = _JOINERS if sentence and rng.random() < 0.3 else _WORDS
        sentence.append(rng.choice(pool))
        if len(sentence) >= rng.randint(9, 17):
            out.append(" ".join(sentence).capitalize() + ".")
            sentence = []
    if sentence:
        out.append(" ".join(sentence).capitalize() + ".")
    return " ".join(out)


def per_slot_context(llama_params: Mapping[str, Any]) -> int:
    """Contexte maximal d'une requête (`n_ctx_seq` de llama.cpp)."""
    ctx = int(llama_params.get("ctx_size") or 0)
    parallel = max(1, int(llama_params.get("parallel") or 1))
    if llama_params.get("kv_unified") or parallel == 1:
        return ctx
    return int(math.ceil(ctx / parallel / 256) * 256)


# ── Spécification de la charge ────────────────────────────────────────────────

@dataclass(frozen=True)
class WorkloadSpec:
    decode_tokens: int = 256
    decode_repeats: int = 3
    prefill_sizes: tuple[int, ...] = (512,)
    prefill_repeats: int = 2
    concurrency: int = 1
    concurrency_tokens: int = 128
    warmup: bool = True
    # « traffic » : niveau tiré de la concurrence observée ; « slots » : tous les slots.
    concurrency_source: str = "slots"
    # Scénario de conversation (cache de prompt actif) : 0 = non exécuté.
    conversation_turns: int = 0
    conversation_words: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "decode_tokens": self.decode_tokens,
            "decode_repeats": self.decode_repeats,
            "prefill_sizes": list(self.prefill_sizes),
            "prefill_repeats": self.prefill_repeats,
            "concurrency": self.concurrency,
            "concurrency_tokens": self.concurrency_tokens,
            "warmup": self.warmup,
            "concurrency_source": self.concurrency_source,
            "conversation_turns": self.conversation_turns,
            "conversation_words": self.conversation_words,
        }


def spec_for(
    configs: Sequence[Mapping[str, Any]],
    *,
    representative_prompt: int | None = None,
    quick: bool = False,
    traffic_concurrency: float | None = None,
    conversation: bool = False,
) -> WorkloadSpec:
    """
    Charge commune à toutes les configurations comparées.

    Les tailles de prompt tiennent dans le plus petit contexte par requête ;
    la concurrence suit le plus grand nombre de slots (une configuration à
    moins de slots fait alors attendre des requêtes : c'est ce qu'on mesure).
    `representative_prompt` vient du trafic réel (médiane des prompts).

    `traffic_concurrency` (p95 de la concurrence d'un trafic significatif)
    remplace « tous les slots » : arrondi au-dessus, borné entre 1 et le plus
    petit `parallel` comparé. `conversation` ajoute le scénario multi-tours,
    son premier message dimensionné sur le prompt représentatif et la
    conversation entière tenant dans le plus petit contexte par requête.
    """
    if not configs:
        raise ValueError("Au moins une configuration est nécessaire.")
    room = min(per_slot_context(c) for c in configs) - _CTX_MARGIN
    slots = [max(1, int(c.get("parallel") or 1)) for c in configs]
    parallel = max(slots)

    target = representative_prompt or _DEFAULT_REPRESENTATIVE_PROMPT
    target = max(1024, min(int(target), _MAX_REPRESENTATIVE_PROMPT))
    sizes: list[int] = []
    for size in (512, target):
        size = min(size, room)
        if size >= _PREFILL_FLOOR and size not in sizes:
            sizes.append(size)
    if not sizes:
        sizes = [max(16, room // 2)]

    concurrency = min(parallel, MAX_CONCURRENCY) if parallel >= 2 else 1
    source = "slots"
    if (
        isinstance(traffic_concurrency, (int, float)) and not isinstance(traffic_concurrency, bool)
        and math.isfinite(traffic_concurrency) and traffic_concurrency >= 0
    ):
        concurrency = max(1, min(math.ceil(traffic_concurrency), min(slots), MAX_CONCURRENCY))
        source = "traffic"

    turns = words = 0
    if conversation:
        first = min(target, room - (CONVERSATION_TURNS - 1) * _CONVERSATION_STEP_TOKENS)
        if first >= _PREFILL_FLOOR:
            turns, words = CONVERSATION_TURNS, first // _TOKENS_PER_WORD_MAX
    common = {
        "concurrency": concurrency, "concurrency_source": source,
        "conversation_turns": turns, "conversation_words": words,
    }
    if quick:
        return WorkloadSpec(
            decode_tokens=128, decode_repeats=2, prefill_sizes=tuple(sizes[-1:]),
            prefill_repeats=1, concurrency_tokens=64, **common,
        )
    return WorkloadSpec(prefill_sizes=tuple(sizes), **common)


# ── Statistiques ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Stat:
    median: float
    min: float
    max: float
    n: int
    # Échantillons bruts, jamais sérialisés : de quoi réunir deux passes (`pooled`).
    values: tuple[float, ...] = field(default=(), compare=False, repr=False)

    @property
    def spread_pct(self) -> float:
        """Étendue relative à la médiane : le bruit de la mesure, en %."""
        return (self.max - self.min) / self.median * 100.0 if self.median else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "median": round(self.median, 2),
            "min": round(self.min, 2),
            "max": round(self.max, 2),
            "n": self.n,
            "spread_pct": round(self.spread_pct, 1),
        }


def stat(values: Sequence[float | None]) -> Stat | None:
    clean = [float(v) for v in values if v is not None and v > 0 and math.isfinite(v)]
    if not clean:
        return None
    return Stat(statistics.median(clean), min(clean), max(clean), len(clean), tuple(clean))


# ── Une requête ───────────────────────────────────────────────────────────────

@dataclass
class PassResult:
    ttft_ms: float
    wall_s: float
    decode_tps: float | None
    prefill_tps: float | None
    prompt_tokens: int | None
    completion_tokens: int
    draft_n: int | None = None
    draft_accepted: int | None = None
    # Timings bruts de llama-server : tokens resservis par le cache, tokens traités.
    cache_n: int | None = None
    prompt_n: int | None = None


def _positive(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value > 0 and math.isfinite(value) else None


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


class LlamaHTTPError(RuntimeError):
    """Réponse non-200 de llama-server pendant une mesure."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"llama-server a renvoyé HTTP {status} pendant la mesure : {body}")
        self.status = status


async def chat_pass(
    client: httpx.AsyncClient,
    server_mgr: Any,
    prompt: str,
    max_tokens: int,
    *,
    ignore_eos: bool = True,
    messages: list[dict[str, str]] | None = None,
    cache_prompt: bool = False,
) -> PassResult:
    """
    Une requête chat en streaming : TTFT côté client, débits côté llama-server.

    `messages` remplace le message unique `prompt` (scénario de conversation) ;
    `cache_prompt` n'est activé que par ce scénario.
    """
    payload = {
        "model": server_mgr.model.id,
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": SEED,
        "stream": True,
        "stream_options": {"include_usage": True},
        # Prompts identiques d'un run à l'autre : sans ceci, le cache de prompt
        # resservirait tout le préfixe et le prefill/TTFT n'auraient plus de sens.
        "cache_prompt": cache_prompt,
        # Longueur imposée : un arrêt précoce (EOS) ne fausse plus le débit.
        "ignore_eos": ignore_eos,
    }
    headers = {**server_mgr.auth_headers(), "Content-Type": "application/json"}
    t0 = time.monotonic()
    first_token_at: float | None = None
    chunks = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    timings: dict[str, Any] = {}

    async with client.stream(
        "POST", server_mgr.llama_url("/v1/chat/completions"), json=payload, headers=headers,
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode(errors="replace")[:300]
            raise LlamaHTTPError(resp.status_code, body)
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            usage = obj.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = _count(usage.get("prompt_tokens")) or prompt_tokens
                completion_tokens = _count(usage.get("completion_tokens")) or completion_tokens
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                    chunks += 1

    wall = max(0.001, time.monotonic() - t0)
    ttft = (first_token_at - t0) if first_token_at is not None else wall
    generated = completion_tokens if completion_tokens is not None else chunks
    decode = _positive(timings.get("predicted_per_second"))
    if decode is None and generated > 1:
        decode = (generated - 1) / max(0.001, wall - ttft)
    prefill = _positive(timings.get("prompt_per_second"))
    if prefill is None and prompt_tokens:
        prefill = prompt_tokens / max(0.001, ttft)
    return PassResult(
        ttft_ms=round(ttft * 1000.0, 1),
        wall_s=wall,
        decode_tps=decode,
        prefill_tps=prefill,
        prompt_tokens=_count(timings.get("prompt_n")) or prompt_tokens,
        completion_tokens=generated,
        draft_n=_count(timings.get("draft_n")),
        draft_accepted=_count(timings.get("draft_n_accepted")),
        cache_n=_count(timings.get("cache_n")),
        prompt_n=_count(timings.get("prompt_n")),
    )


async def tokens_for(client: httpx.AsyncClient, server_mgr: Any, size: int) -> list[int] | None:
    """Exactement `size` tokens de texte synthétique, ou None si `/tokenize` manque."""
    words = max(64, int(size * 1.1))
    for _ in range(4):
        try:
            resp = await client.post(
                server_mgr.llama_url("/tokenize"),
                json={"content": synthetic_text(words), "add_special": False},
                headers=server_mgr.auth_headers(),
            )
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            return None
        try:
            tokens = resp.json().get("tokens")
        except ValueError:
            return None
        if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
            return None
        if len(tokens) >= size:
            return tokens[:size]
        words = int(words * (size / max(1, len(tokens))) * 1.2) + 32
    return None


async def prefill_pass(
    client: httpx.AsyncClient, server_mgr: Any, tokens: list[int],
) -> PassResult:
    """Traitement d'un prompt de taille exacte (`/completion`, liste de tokens)."""
    payload = {
        "prompt": tokens,
        "n_predict": 1,
        "temperature": 0.0,
        "seed": SEED,
        "cache_prompt": False,
        "stream": False,
    }
    t0 = time.monotonic()
    resp = await client.post(
        server_mgr.llama_url("/completion"), json=payload,
        headers={**server_mgr.auth_headers(), "Content-Type": "application/json"},
    )
    wall = max(0.001, time.monotonic() - t0)
    if resp.status_code != 200:
        raise LlamaHTTPError(resp.status_code, resp.text[:300])
    try:
        timings = resp.json().get("timings") or {}
    except ValueError:
        timings = {}
    prompt_ms = _positive(timings.get("prompt_ms"))
    prefill = _positive(timings.get("prompt_per_second"))
    if prefill is None:
        prefill = len(tokens) / (prompt_ms / 1000.0 if prompt_ms else wall)
    return PassResult(
        ttft_ms=round(prompt_ms if prompt_ms else wall * 1000.0, 1),
        wall_s=wall,
        decode_tps=None,
        prefill_tps=prefill,
        prompt_tokens=_count(timings.get("prompt_n")) or len(tokens),
        completion_tokens=0,
    )


async def read_metrics(client: httpx.AsyncClient, server_mgr: Any) -> dict[str, float] | None:
    try:
        resp = await client.get(server_mgr.llama_url("/metrics"), headers=server_mgr.auth_headers())
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    return llama_metrics.parse_prometheus(resp.text)


# ── La charge complète ────────────────────────────────────────────────────────

@dataclass
class WorkloadResult:
    spec: WorkloadSpec
    decode_tps: Stat | None = None
    ttft_ms: Stat | None = None
    prefill: list[dict[str, Any]] = field(default_factory=list)
    concurrency: dict[str, Any] | None = None
    speculative: dict[str, Any] | None = None
    conversation: dict[str, Any] | None = None
    # Échec du scénario de conversation : il n'invalide pas la mesure, l'appelant le signale.
    conversation_error: str | None = field(default=None, repr=False)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    foreign_requests: int = 0
    notes: list[str] = field(default_factory=list)
    # Statistiques par mesure (`decode`, `prefill:<taille>`…), non sérialisées.
    stats: dict[str, Stat] = field(default_factory=dict, repr=False)

    @property
    def disturbed(self) -> bool:
        return self.foreign_requests > 0

    @property
    def largest_prefill(self) -> dict[str, Any] | None:
        return self.prefill[-1] if self.prefill else None

    def prefill_tps_at(self, tokens: int) -> float | None:
        """Débit de prefill au point mesuré le plus proche de `tokens`."""
        points = [p for p in self.prefill if p.get("tps")]
        if not points:
            return None
        best = min(points, key=lambda p: abs(p["tokens"] - tokens))
        return best["tps"]["median"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "decode_tps": self.decode_tps.to_dict() if self.decode_tps else None,
            "ttft_ms": self.ttft_ms.to_dict() if self.ttft_ms else None,
            "prefill": self.prefill,
            "concurrency": self.concurrency,
            "speculative": self.speculative,
            "conversation": self.conversation,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "foreign_requests": self.foreign_requests,
            "disturbed": self.disturbed,
            "notes": list(self.notes),
        }


def _speculative_from_metrics(
    before: Mapping[str, float] | None, after: Mapping[str, float] | None,
) -> dict[str, Any] | None:
    if not before or not after:
        return None
    def delta(name: str) -> float:
        return (llama_metrics.value(after, name) or 0.0) - (llama_metrics.value(before, name) or 0.0)

    drafted = delta(llama_metrics.SPEC_DRAFT_TOKENS_TOTAL)
    accepted = delta(llama_metrics.SPEC_ACCEPTED_TOKENS_TOTAL)
    if drafted <= 0:
        return None
    return {
        "drafted": int(drafted),
        "accepted": int(max(0.0, accepted)),
        "acceptance": round(min(1.0, max(0.0, accepted / drafted)), 3),
        "source": "metrics",
    }


async def run(
    client: httpx.AsyncClient,
    server_mgr: Any,
    spec: WorkloadSpec,
    *,
    on_phase: Callable[[str], None] | None = None,
    own_pins: int = 1,
) -> WorkloadResult:
    """
    Exécute la charge. Le modèle doit être chargé et épinglé par l'appelant.

    `own_pins` : épingles posées par l'appelant, à ne pas compter comme trafic
    extérieur. Une requête d'un client pendant la mesure la perturbe : elle est
    comptée (`foreign_requests`) pour que le résultat le dise.
    """
    result = WorkloadResult(spec=spec)

    def phase(name: str) -> None:
        sample()
        if on_phase is not None:
            on_phase(name)

    def sample() -> None:
        active = getattr(server_mgr, "active_requests", 0)
        if isinstance(active, int):
            result.foreign_requests = max(result.foreign_requests, active - own_pins)

    metrics_before = await read_metrics(client, server_mgr)

    if spec.warmup:
        phase("warmup")
        await chat_pass(client, server_mgr, _WARMUP_PROMPT, 8, ignore_eos=False)

    # Génération sur un seul flux : même prompt, même sortie (glouton, graine fixe).
    phase("decode")
    decode_runs: list[PassResult] = []
    for _ in range(max(1, spec.decode_repeats)):
        decode_runs.append(await chat_pass(client, server_mgr, _DECODE_PROMPT, spec.decode_tokens))
        sample()
    result.decode_tps = stat([r.decode_tps for r in decode_runs])
    result.ttft_ms = stat([r.ttft_ms for r in decode_runs])
    _keep(result, decode=result.decode_tps, ttft=result.ttft_ms)
    result.completion_tokens += sum(r.completion_tokens for r in decode_runs)
    result.prompt_tokens += sum(r.prompt_tokens or 0 for r in decode_runs)
    drafted = [r.draft_n for r in decode_runs if r.draft_n is not None]
    accepted = [r.draft_accepted for r in decode_runs if r.draft_accepted is not None]
    if drafted and sum(drafted) > 0 and len(accepted) == len(drafted):
        result.speculative = {
            "drafted": sum(drafted),
            "accepted": sum(accepted),
            "acceptance": round(min(1.0, sum(accepted) / sum(drafted)), 3),
            "source": "timings",
        }
    if result.speculative is None:
        result.speculative = _speculative_from_metrics(
            metrics_before, await read_metrics(client, server_mgr),
        )

    # Prefill à taille exacte.
    phase("prefill")
    for size in spec.prefill_sizes:
        runs: list[PassResult] = []
        exact = True
        tokens = await tokens_for(client, server_mgr, size)
        for _ in range(max(1, spec.prefill_repeats)):
            if tokens is not None:
                try:
                    runs.append(await prefill_pass(client, server_mgr, tokens))
                    continue
                except LlamaHTTPError:
                    tokens = None
            # Runtime sans `/tokenize` ni prompt en tokens : prompt texte, taille
            # approchée (le nombre réel de tokens est rapporté).
            exact = False
            runs.append(await chat_pass(
                client, server_mgr, synthetic_text(int(size * 0.75)), 8, ignore_eos=False,
            ))
        sample()
        tps = stat([r.prefill_tps for r in runs])
        ttft = stat([r.ttft_ms for r in runs])
        _keep(result, **{f"prefill:{size}": tps, f"prefill_ttft:{size}": ttft})
        measured_tokens = [r.prompt_tokens for r in runs if r.prompt_tokens]
        result.prompt_tokens += sum(measured_tokens)
        result.prefill.append({
            "tokens": int(statistics.median(measured_tokens)) if measured_tokens else size,
            "requested_tokens": size,
            "exact": exact,
            "tps": tps.to_dict() if tps else None,
            "ttft_ms": ttft.to_dict() if ttft else None,
        })
        if not exact:
            result.notes.append(
                "Prompt de prefill en texte : ce runtime ne prend pas de prompt en tokens."
            )

    # Concurrence : autant de flux que de slots, prompts distincts.
    if spec.concurrency >= 2:
        phase("concurrency")
        prompts = [
            f"{_DECODE_PROMPT} Focus on aspect {i + 1}: {synthetic_text(12, seed=SEED + i)}"
            for i in range(spec.concurrency)
        ]
        t0 = time.monotonic()
        streams = await asyncio.gather(*(
            chat_pass(client, server_mgr, prompt, spec.concurrency_tokens) for prompt in prompts
        ))
        wall = max(0.001, time.monotonic() - t0)
        sample()
        generated = sum(s.completion_tokens for s in streams)
        per_stream = stat([s.decode_tps for s in streams])
        stream_ttft = stat([s.ttft_ms for s in streams])
        _keep(result, per_stream=per_stream, stream_ttft=stream_ttft)
        result.completion_tokens += generated
        result.prompt_tokens += sum(s.prompt_tokens or 0 for s in streams)
        result.concurrency = {
            "streams": spec.concurrency,
            "aggregate_tps": round(generated / wall, 1),
            "per_stream_tps": per_stream.to_dict() if per_stream else None,
            "ttft_ms": stream_ttft.to_dict() if stream_ttft else None,
            "wall_s": round(wall, 2),
        }

    # Conversation en dernier : seul scénario à cache de prompt actif, il ne
    # précède aucune autre mesure de cette passe ; les passes suivantes (seconde
    # passe, fidélité) désactivent le cache et ne profitent donc pas de ce qu'il
    # laisse dans un slot.
    if spec.conversation_turns >= 2:
        phase("conversation")
        try:
            result.conversation = await conversation_pass(client, server_mgr, spec)
        except LlamaHTTPError as exc:
            # Seul un refus HTTP du runtime est toléré. Une erreur de transport
            # (llama-server tombé, délai dépassé) remonte : une variante qui fait
            # tomber le serveur sur une conversation en cache doit échouer.
            result.conversation_error = str(exc) or type(exc).__name__
        sample()

    phase("done")
    if result.disturbed:
        result.notes.append(
            f"{result.foreign_requests} requête(s) de clients servie(s) pendant la mesure : "
            "les débits sont sous-estimés. Le labo de performance mesure en exclusivité."
        )
    return result


async def conversation_pass(
    client: httpx.AsyncClient, server_mgr: Any, spec: WorkloadSpec,
) -> dict[str, Any]:
    """
    Conversation synthétique à cache de prompt actif : chaque tour renvoie tout
    l'historique, plus une réponse synthétique et un nouveau message. Sur les
    tours « chauds » (tous sauf le premier), llama-server rapporte les tokens
    resservis par le cache (`cache_n`) et ceux traités (`prompt_n`) : leur part
    dit si la configuration garde le cache de prompt utilisable.
    """
    base = SEED + 500  # graines propres : aucun préfixe commun avec les autres passes
    messages: list[dict[str, str]] = [
        {"role": "user", "content": synthetic_text(spec.conversation_words, seed=base)},
    ]
    cached = processed = 0
    reported = True
    ttfts: list[float] = []
    for turn in range(spec.conversation_turns):
        if turn:
            messages.append({
                "role": "assistant",
                "content": synthetic_text(_REPLY_WORDS, seed=base + 2 * turn - 1),
            })
            messages.append({
                "role": "user", "content": synthetic_text(_FOLLOWUP_WORDS, seed=base + 2 * turn),
            })
        answer = await chat_pass(
            client, server_mgr, "", _CONVERSATION_TOKENS, messages=list(messages), cache_prompt=True,
        )
        if not turn:
            continue
        ttfts.append(answer.ttft_ms)
        if answer.cache_n is None or answer.prompt_n is None:
            reported = False
        else:
            cached += answer.cache_n
            processed += answer.prompt_n
    warm_ttft = stat(ttfts)
    total = cached + processed
    return {
        "turns": spec.conversation_turns,
        # None : le runtime ne rapporte pas `cache_n`.
        "warm_cached_share": round(cached / total, 3) if reported and total else None,
        "warm_cached_tokens": cached if reported else None,
        "warm_processed_tokens": processed if reported else None,
        "warm_ttft_ms": warm_ttft.to_dict() if warm_ttft else None,
    }


def _keep(result: WorkloadResult, **stats: Stat | None) -> None:
    result.stats.update({key: s for key, s in stats.items() if s is not None})


def pooled(first: WorkloadResult, extra: WorkloadResult) -> WorkloadResult:
    """
    Réunit deux passes de la même charge sur la même instance : médianes et
    dispersions recalculées sur tous les échantillons, débit agrégé moyenné.
    Le speculative, la conversation et les tailles de prompt restent ceux de la
    première passe.
    """
    merged = {
        key: s for key in {*first.stats, *extra.stats}
        if (s := stat([
            *(first.stats[key].values if key in first.stats else ()),
            *(extra.stats[key].values if key in extra.stats else ()),
        ])) is not None
    }

    def as_dict(key: str) -> dict[str, Any] | None:
        return merged[key].to_dict() if key in merged else None

    out = WorkloadResult(
        spec=first.spec,
        decode_tps=merged.get("decode"),
        ttft_ms=merged.get("ttft"),
        speculative=first.speculative,
        conversation=first.conversation,
        conversation_error=first.conversation_error,
        prompt_tokens=first.prompt_tokens + extra.prompt_tokens,
        completion_tokens=first.completion_tokens + extra.completion_tokens,
        foreign_requests=max(first.foreign_requests, extra.foreign_requests),
        notes=list(dict.fromkeys(first.notes + extra.notes)),
        stats=merged,
    )
    for point in first.prefill:
        size = point["requested_tokens"]
        out.prefill.append({
            **point, "tps": as_dict(f"prefill:{size}"), "ttft_ms": as_dict(f"prefill_ttft:{size}"),
        })
    if first.concurrency and extra.concurrency:
        out.concurrency = {
            **first.concurrency,
            "aggregate_tps": round(
                (first.concurrency["aggregate_tps"] + extra.concurrency["aggregate_tps"]) / 2, 1,
            ),
            "per_stream_tps": as_dict("per_stream"),
            "ttft_ms": as_dict("stream_ttft"),
        }
    else:
        # Une seule passe a mesuré la concurrence : la garder telle quelle, pour
        # que l'objectif « débit » ne change pas de mesure en cours de route.
        out.concurrency = first.concurrency or extra.concurrency
    return out


# ── Objectifs ─────────────────────────────────────────────────────────────────

OBJECTIVES = ("latency", "decode", "prefill", "throughput")


@dataclass(frozen=True)
class Objective:
    """Ce qu'« aller plus vite » veut dire pour CE modèle, et comment le chiffrer."""
    key: str
    prompt_tokens: int = 1024
    completion_tokens: int = 256
    # « latency » seulement : part des tokens de prompt servie par le cache de
    # prompt dans le trafic observé (0..1). None : prompt entièrement traité.
    cache_ratio: float | None = None

    @property
    def processed_prompt_tokens(self) -> float:
        """Tokens de prompt réellement traités par la requête type."""
        if self.cache_ratio is None:
            return float(self.prompt_tokens)
        return max(1.0, self.prompt_tokens * (1.0 - min(self.cache_ratio, MAX_CACHE_RATIO)))

    def describe(self) -> str:
        if self.key == "latency":
            if self.cache_ratio is None:
                return (
                    f"temps de réponse d'une requête type ({self.prompt_tokens} tokens de prompt, "
                    f"{self.completion_tokens} générés)"
                )
            capped = (
                f", part plafonnée à {round(MAX_CACHE_RATIO * 100)} % pour que le prompt garde un poids"
                if self.cache_ratio > MAX_CACHE_RATIO else ""
            )
            return (
                f"temps de réponse d'une requête type ({self.prompt_tokens} tokens de prompt dont "
                f"{round(self.cache_ratio * 100)} % servis par le cache de prompt dans le trafic observé, "
                f"soit {round(self.processed_prompt_tokens)} traités{capped} ; "
                f"{self.completion_tokens} générés)"
            )
        return {
            "decode": "vitesse de génération d'un flux (tokens/s)",
            "prefill": "vitesse de traitement du prompt (tokens/s)",
            "throughput": "débit agrégé de tous les slots (tokens/s)",
        }[self.key]

    def score(self, result: WorkloadResult) -> float | None:
        """Plus haut = meilleur. None si la charge n'a pas mesuré ce qu'il faut."""
        decode = result.decode_tps.median if result.decode_tps else None
        if self.key == "decode":
            return decode
        if self.key == "prefill":
            largest = result.largest_prefill
            return (largest or {}).get("tps", {}).get("median") if largest else None
        if self.key == "throughput":
            if result.concurrency:
                return result.concurrency.get("aggregate_tps")
            return decode
        parts = self._latency_parts(result)
        seconds = sum(parts) if parts else 0.0
        return 1.0 / seconds if seconds > 0 else None

    def prompt_share(self, result: WorkloadResult) -> float | None:
        """Part du traitement du prompt dans la requête type (0..1) ; None hors latence/prefill."""
        if self.key == "prefill":
            return 1.0
        parts = self._latency_parts(result) if self.key == "latency" else None
        if not parts or sum(parts) <= 0:
            return None
        return parts[0] / sum(parts)

    def _latency_parts(self, result: WorkloadResult) -> tuple[float, float] | None:
        """Secondes de prompt et de génération de la requête type ; None si non mesurées."""
        decode = result.decode_tps.median if result.decode_tps else None
        prefill = result.prefill_tps_at(self.prompt_tokens)
        if not decode or not prefill:
            return None
        # Seule la part du prompt hors cache est traitée ; au débit de prefill
        # mesuré à la taille du prompt entier (le contexte déjà en cache pèse
        # sur l'attention des tokens traités).
        return self.processed_prompt_tokens / prefill, self.completion_tokens / decode

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_ratio": self.cache_ratio,
            "description": self.describe(),
        }


def choose_objective(
    requested: str,
    *,
    parallel: int,
    usage: Any | None = None,
) -> Objective:
    """
    Objectif explicite, ou `auto` : débit agrégé si le trafic est réellement
    concurrent, sinon temps de réponse d'une requête type tirée du trafic.
    Un trafic significatif qui rapporte la part de prompt servie par le cache
    (`cache_hit_ratio`) pondère l'objectif « latence » ; les autres n'en
    tiennent pas compte.
    """
    significant = bool(usage is not None and getattr(usage, "significant", False))
    prompt = int(getattr(usage, "p50_prompt_tokens", 0) or 0) if significant else 0
    completion = int(getattr(usage, "p95_completion_tokens", 0) or 0) if significant else 0
    prompt = max(256, min(prompt or 1024, _MAX_REPRESENTATIVE_PROMPT))
    completion = max(64, min(completion // 2 if completion else 256, 1024))
    ratio = getattr(usage, "cache_hit_ratio", None) if significant else None
    if (
        isinstance(ratio, (int, float)) and not isinstance(ratio, bool)
        and math.isfinite(ratio) and 0.0 <= ratio <= 1.0
    ):
        ratio = round(float(ratio), 3)
    else:
        ratio = None
    if requested in OBJECTIVES:
        key = requested
    elif significant and parallel >= 2 and float(getattr(usage, "p95_concurrency", 0)) >= 2:
        key = "throughput"
    else:
        key = "latency"
    return Objective(key, prompt, completion, ratio if key == "latency" else None)
