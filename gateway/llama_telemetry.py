"""
Vrai débit d'un llama-server, déduit de `/metrics` et `/slots`.

`/metrics` seul ne le donne pas (`tools/server/server-context.cpp`, b13468) :

- `tokens_predicted_total` n'augmente qu'à la FIN d'une requête, quand le slot
  est relâché. Dériver ce compteur donne zéro puis un pic.
- `prompt_tokens_total` n'augmente qu'à la prochaine passe qui produit une
  sortie : un long prompt évalué seul n'y apparaît qu'une fois terminé.
- `predicted_tokens_seconds` est une vitesse PAR REQUÊTE, remise à zéro à
  chaque lecture de `/metrics`.

`/slots` montre au contraire l'avancement des requêtes en cours, mais oublie
une requête dès qu'elle finit. `ThroughputTracker` combine les deux.

Confidentialité : `/slots` porte aussi `params`, et `prompt`/`generated` quand
llama-server est en débogage. Seuls les nombres de `project_slots` en sortent.

Partagé avec le node-agent : aucun import de configuration.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

import llama_metrics

MAX_SLOTS = 256
# Borne défensive sur `/slots` (peut embarquer prompt/generated en mode debug).
MAX_SLOTS_RESPONSE_BYTES = 2 * 1024 * 1024
_OFFLOAD_SLOTS_JSON_BYTES = 64 * 1024
# Au-delà, deux relevés n'ont plus rien d'instantané : on repart d'une base.
MAX_GAP_SECONDS = 180.0
# Fenêtre des ratios et vitesses par requête, mis à jour en fin de requête.
RECENT_WINDOW_SECONDS = 120.0


@dataclass(frozen=True)
class SlotSample:
    id: int
    processing: bool
    task: int | None
    n_ctx: int | None
    context_tokens: int | None
    prompt_processed: int | None
    prompt_cached: int | None
    decoded: int | None

    @property
    def phase(self) -> str:
        if not self.processing:
            return "idle"
        return "generation" if self.decoded else "prompt"


def _count(value: object) -> int | None:
    """Entier positif ou nul ; tout autre type (texte compris) est refusé."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return int(value)


def project_slots(payload: object) -> list[SlotSample]:
    """Liste blanche de nombres : rien d'autre de `/slots` ne franchit cette fonction."""
    if not isinstance(payload, list):
        raise ValueError("/slots n'est pas une liste")
    slots: list[SlotSample] = []
    for entry in payload[:MAX_SLOTS]:
        if not isinstance(entry, dict):
            continue
        slot_id = _count(entry.get("id"))
        if slot_id is None:
            continue
        following = entry.get("next_token")
        if isinstance(following, list):
            following = following[0] if following else None
        decoded = _count(following.get("n_decoded")) if isinstance(following, dict) else None
        slots.append(SlotSample(
            id=slot_id,
            processing=entry.get("is_processing") is True,
            task=_count(entry.get("id_task")),
            n_ctx=_count(entry.get("n_ctx")),
            context_tokens=_count(entry.get("n_prompt_tokens")),
            prompt_processed=_count(entry.get("n_prompt_tokens_processed")),
            prompt_cached=_count(entry.get("n_prompt_tokens_cache")),
            decoded=decoded,
        ))
    return slots


@dataclass
class _Recent:
    """Ce qui s'est ajouté aux compteurs entre deux relevés."""

    at: float
    predicted: float = 0.0
    predicted_seconds: float = 0.0
    prompt: float = 0.0
    prompt_seconds: float = 0.0
    evaluated: float = 0.0
    cached: float = 0.0
    drafted: float = 0.0
    accepted: float = 0.0
    drafts: float = 0.0
    positions: tuple[float, ...] = ()


@dataclass
class _Point:
    at: float
    counters: dict[str, float]
    positions: list[float]
    slots: dict[int, SlotSample] | None
    generated: float
    prompted: float


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(min(1.0, numerator / denominator), 4) if denominator > 0 else None


@dataclass
class ThroughputTracker:
    """
    Suit UN processus llama-server ; un nouveau processus a un nouveau suivi.

    Cumul réel de tokens générés, noté G. `/metrics` est lu AVANT `/slots` ;
    une requête qui finit entre les deux n'est alors dans aucun, jamais dans les
    deux. Deux minorants de G en découlent :

    - compteur + tokens des slots en cours ;
    - G du relevé précédent + avancement constaté slot par slot.

    Le plus grand des deux est retenu : il ne recule jamais, ne compte rien deux
    fois, et ce qu'il manque (la fin d'une requête) se rattrape au relevé
    suivant. Il en va de même du prompt, sauf que son compteur inclut déjà une
    partie des requêtes en cours : le premier minorant est le compteur seul.
    """

    _previous: _Point | None = None
    _recent: deque[_Recent] = field(default_factory=deque)
    # slot → (tâche, instant de sa première observation)
    _since: dict[int, tuple[int | None, float]] = field(default_factory=dict)

    def update(
        self,
        at: float,
        counters: dict[str, float],
        positions: list[float],
        slots: list[SlotSample] | None,
    ) -> dict[str, Any]:
        """Intègre un relevé et rend les mesures dérivées (None si indéterminées)."""
        predicted = llama_metrics.value(counters, llama_metrics.TOKENS_PREDICTED_TOTAL)
        prompted = llama_metrics.value(counters, llama_metrics.PROMPT_TOKENS_TOTAL)
        current = {slot.id: slot for slot in slots} if slots is not None else None
        busy = [slot for slot in slots or () if slot.processing]
        point = _Point(
            at=at, counters=counters, positions=positions, slots=current,
            generated=(predicted or 0.0) + sum(slot.decoded or 0 for slot in busy),
            prompted=prompted or 0.0,
        )

        previous = self._previous
        if previous is not None and (
            not 0 < at - previous.at <= MAX_GAP_SECONDS or self._restarted(previous, counters)
        ):
            previous = None
            self._recent.clear()
            self._since.clear()

        decode = prefill = per_decode = None
        speeds: dict[int, float] = {}
        if previous is not None:
            elapsed = at - previous.at
            if current is not None and previous.slots is not None:
                decoded_step, prompt_step = self._progress(previous.slots, busy)
                if predicted is not None:
                    point.generated = max(point.generated, previous.generated + decoded_step)
                    generated = point.generated - previous.generated
                    decode = round(generated / elapsed, 2)
                    passes = self._delta(previous, counters, llama_metrics.N_DECODE_TOTAL)
                    if passes and generated:
                        per_decode = round(generated / passes, 2)
                if prompted is not None:
                    # Plus aucun prompt en cours depuis deux relevés : le
                    # compteur est à jour, et corrige une éventuelle avance
                    # (requête n > 1, dont les slots recopient les compteurs).
                    settled = not prompt_step and not any(
                        slot.phase == "prompt" for slot in (*busy, *previous.slots.values())
                    )
                    if not settled:
                        point.prompted = max(point.prompted, previous.prompted + prompt_step)
                    prefill = round(max(0.0, point.prompted - previous.prompted) / elapsed, 2)
                speeds = self._slot_speeds(previous.slots, busy, elapsed)
            self._remember(previous, point)
        self._previous = point

        return {
            "decode_tps": decode,
            "prefill_tps": prefill,
            "tokens_per_decode": per_decode,
            **self._recent_ratios(at),
            "slots": self._describe(at, slots or [], speeds),
        }

    @staticmethod
    def _restarted(previous: _Point, counters: dict[str, float]) -> bool:
        return any(
            counters.get(name, 0.0) < previous.counters.get(name, 0.0)
            for name in (
                llama_metrics.TOKENS_PREDICTED_TOTAL,
                llama_metrics.PROMPT_TOKENS_TOTAL,
                llama_metrics.N_DECODE_TOTAL,
            )
        )

    @staticmethod
    def _progress(before: dict[int, SlotSample], busy: list[SlotSample]) -> tuple[int, int]:
        """Tokens (générés, évalués) constatés dans les slots depuis le dernier relevé."""
        decoded = prompt = 0
        for slot in busy:
            old = before.get(slot.id)
            if old is None or not old.processing or old.task != slot.task:
                # Tâche nouvelle : tout son avancement date de cet intervalle.
                decoded += slot.decoded or 0
                prompt += slot.prompt_processed or 0
            else:
                decoded += max(0, (slot.decoded or 0) - (old.decoded or 0))
                prompt += max(0, (slot.prompt_processed or 0) - (old.prompt_processed or 0))
        return decoded, prompt

    @staticmethod
    def _slot_speeds(
        before: dict[int, SlotSample], busy: list[SlotSample], elapsed: float
    ) -> dict[int, float]:
        """Seulement si la tâche générait déjà : sinon une partie de l'intervalle est du prompt."""
        speeds: dict[int, float] = {}
        for slot in busy:
            old = before.get(slot.id)
            if (
                old is not None and old.task == slot.task
                and old.phase == slot.phase == "generation"
            ):
                gained = (slot.decoded or 0) - (old.decoded or 0)
                if gained >= 0:
                    speeds[slot.id] = round(gained / elapsed, 2)
        return speeds

    @staticmethod
    def _delta(previous: _Point, counters: dict[str, float], name: str) -> float:
        now = llama_metrics.value(counters, name)
        old = llama_metrics.value(previous.counters, name)
        return max(0.0, now - old) if now is not None and old is not None else 0.0

    def _remember(self, previous: _Point, point: _Point) -> None:
        def delta(name: str) -> float:
            return self._delta(previous, point.counters, name)

        def seconds(tokens: float, gauge: str) -> float:
            # `*_seconds_total` n'a que six chiffres significatifs : après
            # quelques heures il avance par seconde entière. La jauge, elle,
            # est exacte et couvre justement l'intervalle depuis la dernière lecture.
            speed = llama_metrics.value(point.counters, gauge)
            return tokens / speed if tokens and speed else 0.0

        predicted = delta(llama_metrics.TOKENS_PREDICTED_TOTAL)
        prompt = delta(llama_metrics.PROMPT_TOKENS_TOTAL)
        self._recent.append(_Recent(
            at=point.at,
            predicted=predicted,
            predicted_seconds=seconds(predicted, llama_metrics.PREDICTED_TOKENS_SECONDS),
            prompt=prompt,
            prompt_seconds=seconds(prompt, llama_metrics.PROMPT_TOKENS_SECONDS),
            evaluated=max(0.0, point.prompted - previous.prompted),
            cached=delta(llama_metrics.PROMPT_TOKENS_CACHED_TOTAL),
            drafted=delta(llama_metrics.SPEC_DRAFT_TOKENS_TOTAL),
            accepted=delta(llama_metrics.SPEC_ACCEPTED_TOKENS_TOTAL),
            drafts=delta(llama_metrics.SPEC_DRAFTS_TOTAL),
            positions=tuple(
                max(0.0, value - (previous.positions[i] if i < len(previous.positions) else 0.0))
                for i, value in enumerate(point.positions)
            ),
        ))

    def _recent_ratios(self, at: float) -> dict[str, Any]:
        while self._recent and at - self._recent[0].at > RECENT_WINDOW_SECONDS:
            self._recent.popleft()
        recent = self._recent

        def total(name: str) -> float:
            return sum(getattr(item, name) for item in recent)

        def speed(tokens: str, seconds: str) -> float | None:
            # Un intervalle dont un autre lecteur a consommé la jauge ne compte pas.
            timed = [item for item in recent if getattr(item, seconds) > 0]
            spent = sum(getattr(item, seconds) for item in timed)
            return round(sum(getattr(i, tokens) for i in timed) / spent, 2) if spent else None

        drafts = total("drafts")
        width = max((len(item.positions) for item in recent), default=0)
        cached = total("cached")
        return {
            "per_request_tps": speed("predicted", "predicted_seconds"),
            "prompt_per_request_tps": speed("prompt", "prompt_seconds"),
            "cache_hit_ratio": _ratio(cached, cached + total("evaluated")),
            "acceptance_ratio": _ratio(total("accepted"), total("drafted")),
            "acceptance_by_position": [
                _ratio(sum(i.positions[p] for i in recent if p < len(i.positions)), drafts) or 0.0
                for p in range(width)
            ] if drafts else [],
        }

    def _describe(
        self, at: float, slots: list[SlotSample], speeds: dict[int, float]
    ) -> list[dict[str, Any]]:
        described = []
        since: dict[int, tuple[int | None, float]] = {}
        for slot in slots:
            if slot.processing:
                known = self._since.get(slot.id)
                since[slot.id] = known if known and known[0] == slot.task else (slot.task, at)
            described.append({
                "id": slot.id,
                "phase": slot.phase,
                "n_ctx": slot.n_ctx,
                "context_tokens": slot.context_tokens,
                # Un slot libre garde son cache, mais plus aucune requête à décrire.
                "prompt_processed": slot.prompt_processed if slot.processing else None,
                "prompt_cached": slot.prompt_cached if slot.processing else None,
                "decoded": slot.decoded if slot.processing else None,
                "tokens_per_second": speeds.get(slot.id),
                "busy_seconds": round(at - since[slot.id][1], 1) if slot.processing else None,
            })
        self._since = since
        return described


class LlamaProbeError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _parse_and_project_slots(raw: bytes) -> list[SlotSample]:
    return project_slots(json.loads(raw))


class LlamaProbe:
    """Sonde d'un llama-server : `sample()` rend mesures du modèle et métriques brutes."""

    def __init__(
        self,
        manager: Any,
        client: httpx.AsyncClient,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._manager = manager
        self._client = client
        self._clock = clock
        self._tracker = ThroughputTracker()

    async def _get(self, path: str) -> httpx.Response:
        try:
            return await self._client.get(
                self._manager.llama_url(path), headers=self._manager.auth_headers()
            )
        except httpx.TimeoutException as exc:
            raise LlamaProbeError("timeout") from exc
        except httpx.RequestError as exc:
            raise LlamaProbeError("unreachable") from exc

    async def _get_slots(self) -> list[SlotSample] | None:
        """Lit `/slots` en bornant la taille reçue avant tout décodage JSON."""
        try:
            async with self._client.stream(
                "GET",
                self._manager.llama_url("/slots"),
                headers=self._manager.auth_headers(),
            ) as response:
                if response.status_code != 200:
                    return None
                declared = response.headers.get("content-length")
                if declared is not None:
                    try:
                        if int(declared) > MAX_SLOTS_RESPONSE_BYTES:
                            return None
                    except ValueError:
                        pass
                chunks = bytearray()
                async for chunk in response.aiter_bytes():
                    chunks.extend(chunk)
                    if len(chunks) > MAX_SLOTS_RESPONSE_BYTES:
                        return None
        except httpx.TimeoutException as exc:
            raise LlamaProbeError("timeout") from exc
        except httpx.RequestError as exc:
            raise LlamaProbeError("unreachable") from exc
        raw = bytes(chunks)
        try:
            if len(raw) > _OFFLOAD_SLOTS_JSON_BYTES:
                return await asyncio.to_thread(_parse_and_project_slots, raw)
            return _parse_and_project_slots(raw)
        except (ValueError, UnicodeDecodeError):
            return None

    async def sample(self) -> dict[str, Any]:
        # Ordre imposé : voir ThroughputTracker.
        response = await self._get("/metrics")
        if response.status_code != 200:
            raise LlamaProbeError("metrics_unavailable")
        counters = llama_metrics.parse_prometheus(response.text)
        positions = llama_metrics.accepted_per_position(response.text)
        slots = await self._get_slots()
        return build_measures(
            counters, slots, self._tracker.update(self._clock(), counters, positions, slots),
            getattr(self._manager.model, "llama_params", None),
        )


def build_measures(
    counters: dict[str, float],
    slots: list[SlotSample] | None,
    derived: dict[str, Any],
    params: Any,
) -> dict[str, Any]:
    """`model` : champs de LiveModel ; `llama` : clés de `/admin/metrics/llama`."""
    busy = [slot for slot in slots or () if slot.processing]
    shaped = llama_metrics.shape(counters)
    processing = _count(shaped["requests_processing"])
    longest = _count(shaped["n_tokens_max"])
    prompt_speed = derived.pop("prompt_per_request_tps")
    model = {
        **derived,
        "slots_busy": len(busy) if slots is not None else processing,
        "slots_total": len(slots) if slots else _count(getattr(params, "parallel", None)),
        "requests_deferred": _count(shaped["requests_deferred"]),
        # Les slots libres gardent un cache réutilisable, mais évinçable : seul
        # le contexte des requêtes en cours limite une nouvelle requête.
        "context_used_tokens": (
            sum(slot.context_tokens or 0 for slot in busy) if slots is not None else None
        ),
        "context_total_tokens": _count(getattr(params, "ctx_size", None)),
        "longest_sequence": longest,
        "ctx_per_request": slots[0].n_ctx if slots else None,
    }
    shaped.update({
        "decode_tokens_per_second": model["decode_tps"],
        "prefill_tokens_per_second": model["prefill_tps"],
        "slots_busy": model["slots_busy"],
        "slots_total": model["slots_total"],
    })
    # Le collecteur lit `/metrics` toutes les quelques secondes, ce qui remet
    # ces jauges à zéro presque à chaque fois : la valeur lissée est la même
    # grandeur (vitesse par requête), sans clignoter.
    if model["per_request_tps"] is not None:
        shaped["tokens_per_second"] = shaped["predicted_tokens_seconds"] = model["per_request_tps"]
    if prompt_speed is not None:
        shaped["prompt_tokens_seconds"] = prompt_speed
    return {"model": model, "llama": shaped}
