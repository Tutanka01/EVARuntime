"""
Modèles de réponse de `/admin/telemetry/*` et du relevé d'un node-agent.

Miroir de `frontend/src/types/insights.ts` : None = non mesuré, jamais zéro.
`NodeTelemetryPayload` sert aussi de liste blanche à ce qu'un agent renvoie : un
champ inconnu est ignoré, une valeur non finie ou d'un autre type refuse le tout.
"""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

HistoryWindow = Literal["15m", "1h", "6h", "24h", "7d", "30d"]


class _Model(BaseModel):
    # `model_id` est un nom du contrat ; pydantic réserve ce préfixe par défaut.
    model_config = ConfigDict(
        allow_inf_nan=False, extra="ignore", protected_namespaces=()
    )


class LiveSlot(_Model):
    id: int
    phase: Literal["idle", "prompt", "generation"]
    n_ctx: int | None = None
    context_tokens: int | None = None
    prompt_processed: int | None = None
    prompt_cached: int | None = None
    decoded: int | None = None
    tokens_per_second: float | None = None
    busy_seconds: float | None = None


class LiveModel(_Model):
    id: str = Field(max_length=256)
    node: str = Field(default="local", max_length=128)
    state: str = Field(max_length=32)
    decode_tps: float | None = None
    prefill_tps: float | None = None
    per_request_tps: float | None = None
    slots_busy: int | None = None
    slots_total: int | None = None
    requests_deferred: int | None = None
    context_used_tokens: int | None = None
    context_total_tokens: int | None = None
    longest_sequence: int | None = None
    ctx_per_request: int | None = None
    cache_hit_ratio: float | None = None
    acceptance_ratio: float | None = None
    acceptance_by_position: list[float] = Field(default_factory=list, max_length=64)
    tokens_per_decode: float | None = None
    uptime_seconds: float | None = None
    idle_seconds: float | None = None
    idle_timeout_seconds: float | None = None
    rss_bytes: int | None = None
    cpu_pct: float | None = None
    gpu_memory_mb: float | None = None
    slots: list[LiveSlot] = Field(default_factory=list, max_length=256)


class LiveGpuProcess(_Model):
    pid: int
    name: str = Field(max_length=64)
    memory_mb: float | None = None
    model_id: str | None = Field(default=None, max_length=256)


class LiveGpu(_Model):
    node: str = Field(default="local", max_length=128)
    index: int | None = None
    uuid: str = Field(max_length=160)
    name: str = Field(max_length=160)
    visible: bool
    utilization_pct: float | None = None
    memory_utilization_pct: float | None = None
    temperature_c: float | None = None
    temperature_limit_c: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    clock_sm_mhz: float | None = None
    clock_sm_max_mhz: float | None = None
    clock_mem_mhz: float | None = None
    fan_pct: float | None = None
    pstate: str | None = Field(default=None, max_length=8)
    throttle_reasons: list[str] = Field(default_factory=list, max_length=16)
    memory_used_mb: float | None = None
    memory_total_mb: float | None = None
    pcie_gen: int | None = None
    pcie_width: int | None = None
    ecc_uncorrected: int | None = None
    processes: list[LiveGpuProcess] = Field(default_factory=list, max_length=256)


class LiveDisk(_Model):
    role: str = Field(max_length=32)
    total_bytes: int
    free_bytes: int


class LiveHost(_Model):
    node: str = Field(default="local", max_length=128)
    cpu_pct: float | None = None
    cores: int | None = None
    load_1m: float | None = None
    load_5m: float | None = None
    load_15m: float | None = None
    memory_total_bytes: int | None = None
    memory_available_bytes: int | None = None
    swap_total_bytes: int | None = None
    swap_used_bytes: int | None = None
    network_rx_bps: float | None = None
    network_tx_bps: float | None = None
    disk_read_bps: float | None = None
    disk_write_bps: float | None = None
    unified_memory: bool = False
    disks: list[LiveDisk] = Field(default_factory=list, max_length=64)


class LiveGateway(_Model):
    uptime_seconds: float
    in_flight: int
    streaming: int
    requests_per_minute: float
    refusals_per_minute: float
    active_users_5m: int
    reserved_tokens: int
    queue_enabled: bool
    queue_waiters: int
    queue_max: int
    event_loop_lag_ms: float | None = None
    rss_bytes: int | None = None
    cpu_pct: float | None = None


class LiveTotals(_Model):
    decode_tps: float | None = None
    prefill_tps: float | None = None
    slots_busy: int | None = None
    slots_total: int | None = None
    requests_deferred: int | None = None


class LiveSnapshot(_Model):
    enabled: bool
    ts: int | None = None
    interval_seconds: float
    stale: bool
    unavailable: dict[str, str]
    gateway: LiveGateway
    totals: LiveTotals
    models: list[LiveModel]
    gpus: list[LiveGpu]
    hosts: list[LiveHost]


MetricColumns = dict[str, list[float | None]]


class HistoryMarker(_Model):
    t: int
    kind: str
    model_id: str


class ModelHistory(_Model):
    id: str
    node: str
    metrics: MetricColumns


class GpuHistory(_Model):
    node: str
    uuid: str
    index: int | None = None
    name: str
    metrics: MetricColumns


class HostHistory(_Model):
    node: str
    metrics: MetricColumns


class TelemetryHistory(_Model):
    window: HistoryWindow
    step_seconds: int
    ts: list[int]
    gateway: MetricColumns
    models: list[ModelHistory]
    gpus: list[GpuHistory]
    hosts: list[HostHistory]
    markers: list[HistoryMarker]


def _whole(value: int | float | None) -> int | None:
    return int(value) if value is not None else None


class NodeTelemetryPayload(_Model):
    """`GET /agent/telemetry`. `node` y est ignoré : la gateway pose le sien."""

    gpus: list[LiveGpu] = Field(default_factory=list, max_length=128)
    host: LiveHost
    models: list[LiveModel] = Field(default_factory=list, max_length=256)
    # Clés de `/admin/metrics/llama` par modèle : nombres ou null seulement.
    llama: dict[str, dict[str, int | float | None]] = Field(default_factory=dict)
    unavailable: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_metrics(cls, metrics: dict[str, Any]) -> NodeTelemetryPayload:
        """
        Relevé minimal tiré des `/agent/metrics` d'un agent antérieur. Le débit
        total et l'état des slots y sont inconnus : ils restent None.
        """
        llama = {
            model_id: {
                key: value for key, value in values.items()
                if value is None or (
                    isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value)
                )
            }
            for model_id, values in metrics.items() if isinstance(values, dict)
        }
        return cls(
            host=LiveHost(),
            llama=llama,
            models=[
                LiveModel(
                    id=model_id, state="ready",
                    slots_busy=_whole(values.get("requests_processing")),
                    requests_deferred=_whole(values.get("requests_deferred")),
                    longest_sequence=_whole(values.get("n_tokens_max")),
                )
                for model_id, values in llama.items()
            ],
            unavailable={"telemetry": "agent_outdated"},
        )

    def for_node(self, node: str) -> dict[str, Any]:
        """Relevé au format de `NodeTelemetry.sample`, étiqueté par la gateway."""
        payload = self.model_dump()
        for entry in (*payload["gpus"], *payload["models"], payload["host"]):
            entry["node"] = node
        return {**payload, "node": node, "process": {}}
