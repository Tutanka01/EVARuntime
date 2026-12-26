"""
Réponses de `/admin/insights/*` (contrat : `frontend/src/types/insights.ts`).

`null` = non mesuré. Instants en ms epoch UTC, ratios entre 0 et 1, durées en ms
sauf suffixe `_seconds`, débits en tokens/s.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Num = Optional[float]


class _From(BaseModel):
    """`from` est un mot réservé en Python : le champ s'appelle `from_`, le JSON garde `from`."""
    model_config = ConfigDict(populate_by_name=True)

    from_: int = Field(..., alias="from")


class InsightWindow(_From):
    period: Literal["24h", "7d", "30d"]
    to: int
    bucket_seconds: int


class InsightPercentiles(BaseModel):
    p10: Num
    p50: Num
    p90: Num
    p95: Num
    p99: Num
    n: int = Field(..., description="Requêtes qui portent la mesure")


class InsightHistogramBin(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_: float = Field(..., alias="from")
    to: Num
    count: int


class InsightPhases(BaseModel):
    """Décomposition moyenne d'une requête réussie et chronométrée."""
    admission_ms: Num
    slot_wait_ms: Num
    prompt_ms: Num
    generation_ms: Num


class InsightMarker(BaseModel):
    t: int
    kind: str
    model_id: str


# ── Vue d'ensemble ────────────────────────────────────────────────────────────

class InsightKpi(BaseModel):
    value: Num
    previous: Num
    spark: list[Num]


class OverviewKpis(BaseModel):
    requests: InsightKpi
    tokens: InsightKpi
    prompt_tokens: InsightKpi
    completion_tokens: InsightKpi
    active_users: InsightKpi
    availability: InsightKpi
    refused: InsightKpi
    ttft_p50_ms: InsightKpi
    ttft_p95_ms: InsightKpi
    decode_tps_p50: InsightKpi
    wait_p95_ms: InsightKpi
    cache_hit_ratio: InsightKpi


class AttentionItem(BaseModel):
    code: str
    severity: Literal["critical", "warning", "info"]
    title: str
    detail: str
    href: Optional[str]


class OverviewInsights(_From):
    to: int
    kpis: OverviewKpis
    attention: list[AttentionItem]


# ── Performance ───────────────────────────────────────────────────────────────

class PerformancePoint(BaseModel):
    t: int
    requests: int
    ttft_p50: Num
    ttft_p95: Num
    ttft_p99: Num
    duration_p50: Num
    duration_p95: Num
    wait_p50: Num
    wait_p95: Num
    decode_tps_p50: Num
    decode_tps_p10: Num
    decode_tps_p90: Num
    prefill_tps_p50: Num
    cache_hit_ratio: Num
    acceptance_ratio: Num
    phases: InsightPhases


class PerformanceSummary(BaseModel):
    requests: int
    timed: int
    streamed: int
    ttft_ms: InsightPercentiles
    duration_ms: InsightPercentiles
    wait_ms: InsightPercentiles
    decode_tps: InsightPercentiles
    prefill_tps: InsightPercentiles
    cache_hit_ratio: Num
    acceptance_ratio: Num
    phases: InsightPhases


class PerformanceHistograms(BaseModel):
    ttft_ms: list[InsightHistogramBin]
    duration_ms: list[InsightHistogramBin]
    decode_tps: list[InsightHistogramBin]


class TtftByPrompt(_From):
    to: Optional[int]
    requests: int
    ttft_p50: Num
    ttft_p95: Num


class PerformanceInsights(InsightWindow):
    model: Optional[str]
    models: list[str]
    summary: PerformanceSummary
    previous: Optional[PerformanceSummary]
    series: list[PerformancePoint]
    histograms: PerformanceHistograms
    ttft_by_prompt: list[TtftByPrompt]
    markers: list[InsightMarker]


# ── Capacité ──────────────────────────────────────────────────────────────────

class CapacityPoint(BaseModel):
    t: int
    concurrency_avg: float
    concurrency_peak: int
    wait_p95: Num
    refused: int = Field(..., description="Refus faute de capacité seulement")


class OccupancyLevel(BaseModel):
    level: int
    seconds: float


class ConcurrencySpeed(BaseModel):
    level: int
    requests: int
    decode_tps_p50: Num
    decode_tps_p10: Num
    decode_tps_p90: Num
    total_tps: Num
    wait_p95: Num


class CapacityHeatCell(BaseModel):
    weekday: int = Field(..., description="0 = lundi … 6 = dimanche, heure locale (`tz`)")
    hour: int
    concurrency_avg: float
    concurrency_peak: int


class CapacityModel(BaseModel):
    model: str
    slots: Optional[int]
    concurrency_p95: int
    concurrency_peak: int
    saturated_ratio: Num
    wait_p95: Num
    ctx_per_request: Optional[int]
    tokens_p95: Num
    tokens_max: Num


class CapacityLoads(BaseModel):
    count: int
    seconds_p50: Num
    seconds_total: float
    affected_requests: int = Field(..., description="Requêtes arrivées pendant un chargement de leur modèle")
    admission_p95_ms: Num = Field(..., description="Attente avant le modèle de ces requêtes")


class CapacityInsights(InsightWindow):
    model: Optional[str]
    models: list[str]
    slots: Optional[int]
    series: list[CapacityPoint]
    occupancy: list[OccupancyLevel]
    speed_by_concurrency: list[ConcurrencySpeed]
    heatmap: list[CapacityHeatCell]
    per_model: list[CapacityModel]
    request_sizes: list[InsightHistogramBin]
    loads: CapacityLoads


# ── Fiabilité ─────────────────────────────────────────────────────────────────

class OutcomeCounts(BaseModel):
    ok: int
    client_error: int
    server_error: int
    aborted: int
    refused: int


class OutcomePoint(OutcomeCounts):
    t: int


class StatusCodeCount(BaseModel):
    status: int
    source: Literal["model", "gateway"]
    count: int


class UserRefusals(BaseModel):
    reason: str
    status: int
    count: int
    last_at: int


class RefusalBreakdown(UserRefusals):
    users: int


class RefusalPoint(BaseModel):
    t: int
    by_reason: dict[str, int]


class FinishReasonCount(BaseModel):
    reason: str
    count: int


class ReliabilityModel(BaseModel):
    model: str
    totals: OutcomeCounts
    truncated_ratio: Num
    crashes: int
    load_failures: int
    evictions: int


class ModelResidency(BaseModel):
    model: str
    segments: list[tuple[int, int]]


class FleetEvent(BaseModel):
    id: int
    created_at: str
    model_id: str
    kind: str
    source: str
    detail: Optional[str]
    data: dict[str, Any]
    acknowledged_at: Optional[str]


class ReliabilityInsights(InsightWindow):
    model: Optional[str]
    models: list[str]
    totals: OutcomeCounts
    previous: Optional[OutcomeCounts]
    availability: Num
    previous_availability: Num
    series: list[OutcomePoint]
    status_codes: list[StatusCodeCount]
    refusals: list[RefusalBreakdown]
    refusal_series: list[RefusalPoint]
    finish_reasons: list[FinishReasonCount]
    per_model: list[ReliabilityModel]
    residency: list[ModelResidency]
    events: list[FleetEvent]


class FleetEvents(BaseModel):
    items: list[FleetEvent]
    next_before: Optional[int]


# ── Trafic ────────────────────────────────────────────────────────────────────

class TrafficPrevious(BaseModel):
    requests: int
    prompt_tokens: int
    completion_tokens: int
    active_users: int


class TrafficTotals(TrafficPrevious):
    cached_tokens: int
    peak_rpm: int
    peak_rpm_at: Optional[int]


class TrafficPoint(BaseModel):
    t: int
    requests: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    by_model: dict[str, int] = Field(..., description="Tokens par modèle")


class TrafficModel(BaseModel):
    model: str
    requests: int
    tokens: int


class TrafficHeatCell(BaseModel):
    weekday: int = Field(..., description="0 = lundi … 6 = dimanche, heure locale (`tz`)")
    hour: int
    requests: int
    tokens: int


class EndpointCount(BaseModel):
    endpoint: str
    requests: int


class RequestFeatures(BaseModel):
    measured: int
    streamed: int
    with_tools: int
    with_images: int


class TopUser(BaseModel):
    username: str
    requests: int
    tokens: int
    last_request: int


class TrafficInsights(InsightWindow):
    totals: TrafficTotals
    previous: Optional[TrafficPrevious]
    series: list[TrafficPoint]
    models: list[TrafficModel]
    heatmap: list[TrafficHeatCell]
    endpoints: list[EndpointCount]
    features: RequestFeatures
    prompt_sizes: list[InsightHistogramBin]
    completion_sizes: list[InsightHistogramBin]
    top_users: list[TopUser]


# ── Comparaison des modèles ───────────────────────────────────────────────────

class ModelComparisonRow(BaseModel):
    model: str
    state: str = Field(..., description="État courant ; « removed » si le modèle a quitté le registre")
    requests: int
    tokens: int
    error_ratio: Num
    truncated_ratio: Num
    ttft_p50: Num
    ttft_p95: Num
    decode_tps_p50: Num
    prefill_tps_p50: Num
    wait_p95: Num
    cache_hit_ratio: Num
    acceptance_ratio: Num
    concurrency_peak: int
    slots: Optional[int]
    ctx_per_request: Optional[int]
    tokens_p95: Num
    loads: int
    load_seconds_p50: Num
    crashes: int
    evictions: int
    last_request: Optional[int]
    trend: list[int]


class ModelsInsights(InsightWindow):
    models: list[ModelComparisonRow]


# ── Requêtes ──────────────────────────────────────────────────────────────────

class RequestRow(BaseModel):
    id: int
    request_id: Optional[str]
    started_at: int = Field(..., description="Arrivée estimée : fin - durée - admission")
    ended_at: int
    username: str
    key_prefix: Optional[str]
    model: str
    node: Optional[str]
    endpoint: Optional[str]
    stream: Optional[bool]
    status: Optional[int]
    finish_reason: Optional[str]
    prompt_tokens: int
    cached_tokens: Optional[int]
    completion_tokens: int
    admission_ms: Optional[int]
    slot_wait_ms: Optional[int]
    prompt_ms: Optional[int]
    generation_ms: Optional[int]
    ttft_ms: Optional[int]
    duration_ms: Optional[int]
    decode_tps: Num
    prefill_tps: Num
    draft_tokens: Optional[int]
    draft_accepted: Optional[int]
    has_tools: Optional[bool]
    has_images: Optional[bool]


class RequestList(BaseModel):
    items: list[RequestRow]
    total: int
    offset: int
    limit: int


class ConcurrentRequest(BaseModel):
    """Une requête simultanée, sans identité."""
    id: int
    started_at: int
    ended_at: int


class TypicalRequest(BaseModel):
    ttft_ms: Num
    duration_ms: Num
    decode_tps: Num
    wait_ms: Num
    prompt_tokens: Num


class RequestDetail(BaseModel):
    request: RequestRow
    concurrent: list[ConcurrentRequest]
    typical: TypicalRequest


# ── État de la gateway ────────────────────────────────────────────────────────

class PostureGateway(BaseModel):
    version: str
    started_at: int
    uptime_seconds: int
    mode: str
    schema_version: int


class PostureTable(BaseModel):
    name: str
    rows: int


class PostureStorage(BaseModel):
    database_bytes: Optional[int]
    wal_bytes: Optional[int]
    tables: list[PostureTable]
    oldest_usage: Optional[int]
    usage_retention_days: int
    telemetry_retention_days: int


class KeyAttention(BaseModel):
    username: str
    key_prefix: str
    reason: Literal["expired", "expires_soon", "never_used", "dormant"]
    expires_at: Optional[str]
    last_used: Optional[str]
    created_at: str


class PostureKeys(BaseModel):
    active: int
    expired: int
    expires_soon: int
    never_used: int
    dormant: int
    attention: list[KeyAttention]


class PostureQuota(BaseModel):
    username: str
    used: int
    limit: int
    ratio: float
    projected_ratio: Num


class PostureIntegrity(BaseModel):
    model: str
    enabled: bool
    sha256: Literal["configured", "missing"]


class PostureInsights(BaseModel):
    gateway: PostureGateway
    storage: PostureStorage
    keys: PostureKeys
    quotas: list[PostureQuota]
    integrity: list[PostureIntegrity]


# ── Fiche d'un utilisateur (`/admin/users/{username}/usage`, clé `insights`) ──

class UserInsightPoint(BaseModel):
    bucket: str
    ttft_p50: Num
    ttft_p95: Num
    decode_tps_p50: Num
    wait_p95: Num
    refused: int
    cache_hit_ratio: Num


class FleetReference(BaseModel):
    ttft_p50: Num
    decode_tps_p50: Num
    wait_p95: Num
    cache_hit_ratio: Num


class UserInsights(BaseModel):
    wait_ms: InsightPercentiles
    decode_tps: InsightPercentiles
    prefill_tps_p50: Num
    phases: InsightPhases
    series: list[UserInsightPoint]
    refusals: list[UserRefusals]
    finish_reasons: list[FinishReasonCount]
    endpoints: list[EndpointCount]
    features: RequestFeatures
    prompt_sizes: list[InsightHistogramBin]
    completion_sizes: list[InsightHistogramBin]
    fleet: FleetReference
