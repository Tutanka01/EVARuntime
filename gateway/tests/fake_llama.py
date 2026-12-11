"""
Faux llama-server pour les tests de mesure (benchmark, labo de performance).

Parle les routes que `perf_workload` utilise, avec les formes de réponse du
llama-server épinglé : `/v1/chat/completions` en SSE (timings dans le dernier
chunk), `/tokenize`, `/completion` sur une liste de tokens et `/metrics`.
Les débits renvoyés sont réglables, éventuellement par configuration chargée
(`rates_for`), pour vérifier qu'une variante plus rapide gagne bien.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class Rates:
    decode_tps: float = 80.0
    prefill_tps: float = 1500.0
    draft_n: int | None = None
    draft_accepted: int | None = None


@dataclass
class FakeLlama:
    rates: Rates = field(default_factory=Rates)
    tokenize: bool = True
    token_prompts: bool = True
    # Débits selon la requête (ex. lus dans un état partagé par le test).
    rates_for: Callable[[httpx.Request], Rates] | None = None
    chat_payloads: list[dict[str, Any]] = field(default_factory=list)
    completion_payloads: list[dict[str, Any]] = field(default_factory=list)
    metrics_calls: int = 0
    drafted_total: int = 0
    accepted_total: int = 0

    def _rates(self, request: httpx.Request) -> Rates:
        return self.rates_for(request) if self.rates_for is not None else self.rates

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/metrics":
            self.metrics_calls += 1
            return httpx.Response(200, text=(
                f"llamacpp:spec_decode_num_draft_tokens_total {self.drafted_total}\n"
                f"llamacpp:spec_decode_num_accepted_tokens_total {self.accepted_total}\n"
            ))
        if path == "/tokenize":
            if not self.tokenize:
                return httpx.Response(404, json={"error": "not found"})
            content = json.loads(request.content)["content"]
            # Deux tokens par mot : assez pour toute taille demandée.
            return httpx.Response(200, json={"tokens": list(range(len(content.split()) * 2))})
        if path == "/completion":
            payload = json.loads(request.content)
            self.completion_payloads.append(payload)
            if not self.token_prompts:
                return httpx.Response(400, json={"error": "prompt must be a string"})
            rates = self._rates(request)
            n = len(payload["prompt"])
            return httpx.Response(200, json={
                "content": "x",
                "timings": {
                    "prompt_n": n,
                    "prompt_ms": n / rates.prefill_tps * 1000.0,
                    "prompt_per_second": rates.prefill_tps,
                    "predicted_n": 1,
                    "predicted_per_second": rates.decode_tps,
                },
            })
        if path == "/v1/chat/completions":
            payload = json.loads(request.content)
            self.chat_payloads.append(payload)
            rates = self._rates(request)
            completion = int(payload.get("max_tokens") or 16)
            timings: dict[str, Any] = {
                "prompt_n": 40,
                "prompt_per_second": rates.prefill_tps,
                "predicted_n": completion,
                "predicted_per_second": rates.decode_tps,
            }
            if rates.draft_n is not None:
                timings["draft_n"] = rates.draft_n
                timings["draft_n_accepted"] = rates.draft_accepted
                self.drafted_total += rates.draft_n
                self.accepted_total += rates.draft_accepted or 0
            chunks = [
                {"choices": [{"delta": {"content": "Hello "}}]},
                {"choices": [{"delta": {"content": "world"}}]},
                {
                    "choices": [{"delta": {}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": completion},
                    "timings": timings,
                },
            ]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, content=body.encode(),
            )
        return httpx.Response(404)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


class FakeServerMgr:
    """Le strict nécessaire d'un ServerManager pour `perf_workload.run`."""

    def __init__(self, model: Any, port: int = 8081, active_requests: int = 1) -> None:
        self.model = model
        self.port = port
        self.active_requests = active_requests
        self.last_load_seconds = 1.25
        self.pins: list[str] = []

    def pin(self) -> None:
        self.pins.append("pin")

    def unpin(self) -> None:
        self.pins.append("unpin")

    def llama_url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer internal"}
