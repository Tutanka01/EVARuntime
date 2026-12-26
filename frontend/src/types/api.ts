import type { UserInsights } from "./insights";

export type ModelCapability =
  | "text_generation"
  | "streaming"
  | "tool_calls"
  | "vision"
  | "embeddings";

export const ALL_CAPABILITIES: readonly ModelCapability[] = [
  "text_generation",
  "streaming",
  "tool_calls",
  "vision",
  "embeddings",
] as const;

export type KvCacheType = "f16" | "bf16" | "q8_0" | "q5_0" | "q4_0";
export const KV_CACHE_TYPES: readonly KvCacheType[] = [
  "f16",
  "bf16",
  "q8_0",
  "q5_0",
  "q4_0",
] as const;

export type ReasoningFormat = "auto" | "deepseek" | "none";

export interface LlamaParams {
  n_gpu_layers: number;
  ctx_size: number;
  parallel: number;
  batch_size: number;
  ubatch_size: number;
  cache_type_k: KvCacheType;
  cache_type_v: KvCacheType;
  flash_attn: boolean;
  threads: number;
  threads_http: number;
  cpu_moe: boolean;
  n_cpu_moe: number | null;
  kv_unified: boolean;
  jinja: boolean;
  reasoning_format: ReasoningFormat | null;
  slot_prompt_similarity: number | null;
  /** Plafond du prompt cache en RAM hôte (Mio) : null = défaut llama-server, 0 = désactivé, -1 = sans limite. */
  cache_ram_mib: number | null;
  no_mmap: boolean;
  temp: number | null;
  top_p: number | null;
  top_k: number | null;
  min_p: number | null;
  presence_penalty: number | null;
}

export type SpeculativeType =
  | "mtp"
  | "draft"
  | "eagle3"
  | "dflash"
  | "dflash2"
  | "ngram-simple"
  | "ngram-cache"
  | "ngram-mod";

export interface SpeculativeParams {
  type: SpeculativeType;
  draft_max: number;
  draft_min: number;
  draft_p_min: number;
  draft_path?: string | null;
  draft_sha256?: string | null;
  draft_gpu_layers?: number | null;
  draft_cache_type_k?: KvCacheType | null;
  draft_cache_type_v?: KvCacheType | null;
  ngram_n?: number | null;
  ngram_m?: number | null;
}

export interface ModelStatus {
  id: string;
  description: string;
  enabled: boolean;
  vram_gb: number;
  capabilities: ModelCapability[];
  state: string; // "unloaded" | "loading" | "ready" | "unloading" | "unload_uncertain"
  path: string;
  pid: number | null;
  port: number | null;
  uptime_seconds: number | null;
  idle_seconds: number | null;
  last_load_seconds?: number | null;
  llama_params: Partial<LlamaParams> | null;
  speculative?: Partial<SpeculativeParams> | null;
  mmproj_path?: string | null;
  load_timeout_seconds?: number | null;
  idle_timeout_seconds?: number | null;
  sha256_configured?: boolean | null;
  /** Cluster : nœud imposé par le registre (null = placement automatique). */
  pin_to_node?: string | null;
  node?: string | null;
  active_requests?: number | null;
  /** Réservé par une expérience du labo de performance (clients refusés en 503). */
  reserved_by_lab?: boolean | null;
  /** Incidents (échec de chargement, crash) non encore acquittés. */
  unacked_incidents?: number | null;
  last_incident?: ModelIncidentSummary | null;
}

// ── Journal des événements (GET /admin/models/{id}/events) ────────────────────

export type ModelEventKind =
  | "load_ok"
  | "load_failed"
  | "crashed"
  | "evicted"
  | "idle_unloaded"
  | "config_changed";

export type ModelEventSource =
  | "admin"
  | "v1"
  | "benchmark"
  | "lab"
  | "watchdog"
  | "unknown";

export interface ModelIncidentSummary {
  kind: "load_failed" | "crashed";
  created_at: string;
}

export interface ModelEvent {
  id: number;
  created_at: string;
  model_id: string;
  kind: ModelEventKind;
  source: ModelEventSource | string;
  detail: string | null;
  data: {
    returncode?: number | null;
    exit?: string | null;
    exit_hint?: string | null;
    load_seconds?: number | null;
    evicted_for?: string | null;
    request_id?: string | null;
    changed_keys?: string[] | null;
    idle_seconds?: number | null;
    node?: string | null;
    /** `idle_unloaded` : "drained" = copie déchargée parce que son nœud est en drain. */
    reason?: string | null;
  };
  acknowledged_at: string | null;
}

export interface ModelEventsAckResponse {
  model_id: string;
  acknowledged: number;
}

export interface GpuVramSample {
  index?: number | null;
  uuid: string;
  name: string;
  memory_used_mb?: number | null;
  memory_total_mb?: number | null;
  memory_used_bytes?: number | null;
  memory_total_bytes?: number | null;
  driver_version: string;
  compute_capability: string;
  mig_mode_current: string;
  visible: boolean;
}

export interface GpuVramMeasurement {
  status: "measured" | "unavailable";
  reason: string;
  measured_at?: string | null;
  cuda_visible_devices?: string | null;
  visible_uuids: string[];
  devices: GpuVramSample[];
  visible_used_mb?: number | null;
  visible_total_mb?: number | null;
  detail?: string | null;
}

export interface VramBudget {
  total_gb: number;
  overhead_gb?: number | null;
  safety_margin?: number | null;
  used_gb: number;
  available_gb: number;
  budget_net_gb?: number | null;
  nodes?: number | null;
  nodes_online?: number | null;
  gpu_used_mb_measured?: number | null;
  vram_drift_mb?: number | null;
  gpu_measurement?: GpuVramMeasurement | null;
}

export interface CapacityQueueStatus {
  enabled: boolean;
  waiters: number;
  max_waiters: number;
  timeout_seconds: number;
}

export interface BootstrapTransition {
  model_id: string;
  phase: "active" | "rolling_back";
  lease_expired: boolean;
  rollback_attempts: number;
}

export interface GatewayStatus {
  status: string;
  vram_budget: VramBudget;
  models: ModelStatus[];
  capacity_queue?: CapacityQueueStatus | null;
  bootstrap_transitions: BootstrapTransition[];
}

export interface ModelEntryCreatePayload {
  id: string;
  path: string;
  description: string;
  vram_gb: number;
  enabled: boolean;
  capabilities: ModelCapability[];
  llama_params: LlamaParams;
  mmproj_path?: string | null;
  mmproj_sha256?: string | null;
  load_timeout_seconds?: number | null;
  idle_timeout_seconds?: number | null;
  speculative?: SpeculativeParams | null;
  sha256?: string | null;
}

export interface ModelEntryUpdatePayload {
  enabled?: boolean;
  vram_gb?: number;
  description?: string;
  capabilities?: ModelCapability[];
  llama_params?: LlamaParams;
  speculative?: SpeculativeParams | null;
  mmproj_path?: string | null;
  mmproj_sha256?: string | null;
  load_timeout_seconds?: number | null;
  idle_timeout_seconds?: number | null;
  /** Cluster : id d'un nœud, null = placement automatique. Ignoré en local. */
  pin_to_node?: string | null;
  sha256?: string | null;
}

// ── Inspection GGUF, Presets & Benchmarks ────────────────────────────────────

export interface ModelFileEntry {
  path: string;
  name: string;
  size_gb: number;
  is_mmproj: boolean;
}

export interface ModelFilesResponse {
  allowed_dirs: string[];
  files: ModelFileEntry[];
}

export interface GgufSummary {
  path: string;
  file_size_gb: number;
  architecture?: string | null;
  model_name?: string | null;
  block_count?: number | null;
  context_length?: number | null;
  is_moe: boolean;
  expert_count?: number | null;
  expert_used_count?: number | null;
  has_mtp: boolean;
  nextn_predict_layers?: number | null;
  quantization_types: string[];
}

export interface HardwareProfile {
  budget_net_gb: number;
  total_vram_gb: number;
  unified_memory: boolean;
  cpu_cores: number;
  gpu_name: string;
  platform_system: string;
  ram_total_gb?: number | null;
}

export interface TuningPreset {
  id: "balanced" | "max_speed" | "max_quality";
  label: string;
  summary: string;
  estimated_vram_gb: number;
  fits_budget: boolean;
  warnings: string[];
  llama_params: Partial<LlamaParams>;
  speculative?: Partial<SpeculativeParams> | null;
}

export interface ModelInspectResponse {
  gguf: GgufSummary;
  hardware: HardwareProfile;
  presets: TuningPreset[];
}

export interface BenchmarkJob {
  job_id: string;
  model_id: string;
  status: "pending" | "running" | "completed" | "failed";
  phase: string;
  started_at: string;
  finished_at?: string | null;
  error?: string | null;
  cold_start_seconds?: number | null;
  short_ttft_ms?: number | null;
  decode_tokens_per_second?: number | null;
  prefill_tokens_per_second?: number | null;
  long_ttft_ms?: number | null;
  prompt_tokens_measured?: number | null;
  completion_tokens_measured?: number | null;
  vram_peak_gb?: number | null;
  recommended_vram_gb?: number | null;
  speculative_acceptance_ratio?: number | null;
  decode_spread_pct?: number | null;
  aggregate_tokens_per_second?: number | null;
  concurrency_streams?: number | null;
  foreign_requests?: number;
  workload?: WorkloadResult | null;
  memory?: MeasuredMemory | null;
  notes?: string[];
  delta_decode_pct?: number | null;
  delta_ttft_pct?: number | null;
  llama_params?: Partial<LlamaParams> | null;
  speculative?: Partial<SpeculativeParams> | null;
}

// ── Mesure de performance (perf_workload / labo) ─────────────────────────────

export interface WorkloadStat {
  median: number;
  min: number;
  max: number;
  n: number;
  spread_pct: number;
}

export interface WorkloadSpec {
  decode_tokens: number;
  decode_repeats: number;
  prefill_sizes: number[];
  prefill_repeats: number;
  concurrency: number;
  concurrency_tokens: number;
  warmup: boolean;
  concurrency_source?: "traffic" | "slots" | null;
  conversation_turns?: number | null;
  conversation_words?: number | null;
}

export interface WorkloadPrefillPoint {
  tokens: number;
  requested_tokens: number;
  exact: boolean;
  tps: WorkloadStat | null;
  ttft_ms: WorkloadStat | null;
}

export interface WorkloadResult {
  spec: WorkloadSpec;
  decode_tps: WorkloadStat | null;
  ttft_ms: WorkloadStat | null;
  prefill: WorkloadPrefillPoint[];
  concurrency: {
    streams: number;
    aggregate_tps: number;
    per_stream_tps: WorkloadStat | null;
    ttft_ms: WorkloadStat | null;
    wall_s: number;
  } | null;
  speculative: {
    drafted: number;
    accepted: number;
    acceptance: number;
    source: "timings" | "metrics";
  } | null;
  conversation?: {
    turns: number;
    warm_cached_share: number | null;
    warm_cached_tokens: number | null;
    warm_processed_tokens: number | null;
    warm_ttft_ms: WorkloadStat | null;
  } | null;
  prompt_tokens: number;
  completion_tokens: number;
  foreign_requests: number;
  disturbed: boolean;
  notes: string[];
}

export interface MeasuredMemory {
  device_total_mib: number | null;
  host_total_mib: number | null;
  kv_bytes_per_token: number | null;
  layers_offloaded: number | null;
  layers_total: number | null;
  measured_at: string | null;
}

export type ExperimentKind = "baseline" | "ab" | "autotune";
export type ExperimentObjectiveKey = "latency" | "decode" | "prefill" | "throughput";
export type TrialVerdict = "baseline" | "control" | "faster" | "slower" | "same" | "failed" | "skipped";

export interface ExperimentTrial {
  trial_id: string;
  label: string;
  patch: AdvicePatch;
  source: string;
  dimension: string | null;
  status: "pending" | "running" | "completed" | "failed" | "skipped";
  phase: string | null;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
  cold_start_seconds: number | null;
  estimated_vram_gb: number | null;
  memory: MeasuredMemory | null;
  workload: WorkloadResult | null;
  score: number | null;
  noise_pct: number | null;
  delta_pct: number | null;
  verdict: TrialVerdict | null;
  reference: string | null;
  resampled?: boolean | null;
  fidelity_pct?: number | null;
  alters_output?: boolean | null;
  warm_cached_share?: number | null;
}

export interface Experiment {
  experiment_id: string;
  model_id: string;
  kind: ExperimentKind;
  objective: {
    key: ExperimentObjectiveKey;
    prompt_tokens: number;
    completion_tokens: number;
    cache_ratio?: number | null;
    description: string;
  };
  workload_spec: WorkloadSpec;
  max_trials: number;
  status: "pending" | "running" | "completed" | "failed";
  phase: string;
  started_at: string;
  finished_at: string | null;
  error: string | null;
  trials: ExperimentTrial[];
  plan: { key: string; label: string; options: { label: string; patch: AdvicePatch; source: string }[] }[];
  recommendation: {
    trial_id: string;
    label: string;
    patch: AdvicePatch;
    gain_pct: number | null;
    fidelity_pct?: number | null;
    alters_output?: boolean | null;
    note?: string | null;
  } | null;
  was_loaded: boolean | null;
  restored: boolean | null;
  notes: string[];
  llama_params: Partial<LlamaParams> | null;
  speculative: Partial<SpeculativeParams> | null;
  drift_pct?: number | null;
  fidelity_floor_pct?: number | null;
}

export interface ExperimentRequest {
  kind: ExperimentKind;
  variants?: { label: string; patch: AdvicePatch }[];
  objective?: "auto" | ExperimentObjectiveKey;
  max_trials?: number;
  force?: boolean;
}

/** Fiche de configuration mesurée : transmise telle quelle, jamais interprétée par la console. */
export type ConfigCard = Record<string, unknown>;

export interface SystemHardwareResponse {
  hardware: HardwareProfile;
  cluster_mode: string;
  llama_build?: number | null;
  llama_version_raw?: string | null;
  vram_budget: VramBudget;
}

// ── Metrics ──────────────────────────────────────────────────────────────────

export interface MetricsOverview {
  requests_today: number;
  tokens_today: number;
  prompt_tokens_today: number;
  completion_tokens_today: number;
  requests_yesterday: number;
  tokens_yesterday: number;
  requests_24h: number;
  tokens_24h: number;
  errors_24h: number;
  error_rate_24h: number;
  avg_latency_24h_ms: number | null;
  active_users_7d: number;
  total_users: number;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  latency_p99_ms: number | null;
  models: {
    vram_budget: VramBudget;
    models: ModelStatus[];
    capacity_queue?: CapacityQueueStatus | null;
  };
}

export interface TimeseriesBucket {
  bucket: string;
  request_count: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  error_count: number;
  avg_latency_ms: number | null;
}

export interface StatusCodeStat {
  status_code: string;
  count: number;
}

export interface LlamaModelMetrics {
  /** Plus publié par llama-server : toujours null sur le runtime épinglé. */
  kv_cache_usage_ratio: number | null;
  kv_cache_tokens: number | null;
  requests_processing: number | null;
  requests_deferred: number | null;
  tokens_per_second: number | null;
  predicted_tokens_seconds: number | null;
  prompt_tokens_seconds: number | null;
  /** Débit TOTAL du modèle entre deux relevés ; `predicted_tokens_seconds` est par requête. */
  decode_tokens_per_second?: number | null;
  prefill_tokens_per_second?: number | null;
  slots_busy?: number | null;
  slots_total?: number | null;
  prompt_tokens_total: number | null;
  prompt_tokens_cached_total?: number | null;
  prompt_cache_hit_ratio?: number | null;
  tokens_predicted_total: number | null;
  n_tokens_max?: number | null;
  busy_slots_per_decode?: number | null;
  speculative_acceptance_ratio: number | null;
  speculative_drafts_total?: number | null;
  speculative_mean_accepted?: number | null;
  node?: string;
}

export type LlamaMetricsMap = Record<string, LlamaModelMetrics>;

export interface UserPeriodMetric {
  username: string;
  is_active: number | boolean;
  rpm_limit: number;
  monthly_token_limit: number;
  request_count: number;
  total_tokens: number;
  prompt_tokens: number;
  completion_tokens: number;
  error_count: number;
  avg_latency_ms: number | null;
  last_request: string | null;
  tokens_30d: number;
  quota_used_pct: number | null;
}

// ── Users & API Keys ─────────────────────────────────────────────────────────

export interface UserRecord {
  id: number;
  username: string;
  email: string | null;
  created_at: string;
  is_active: boolean;
  rpm_limit: number;
  monthly_token_limit: number;
  notes: string | null;
  anonymized_at?: string | null;
}

export interface UserCreatePayload {
  username: string;
  email?: string | null;
  rpm_limit?: number | null;
  monthly_token_limit?: number | null;
  notes?: string | null;
}

export interface UserUpdatePayload {
  email?: string | null;
  is_active?: boolean;
  rpm_limit?: number | null;
  monthly_token_limit?: number | null;
  notes?: string | null;
}

export interface UserAnonymizeResponse {
  status: "anonymized" | "already_anonymized";
  message: string;
  user_id: number;
  anonymized_username: string;
  anonymized_at: string;
  keys_revoked: number;
  keys_total: number;
  erased_fields: string[];
  retained: string[];
}

export interface KeyRecord {
  id: number;
  key_prefix: string;
  name: string | null;
  created_at: string;
  last_used: string | null;
  is_active: boolean;
  expires_at: string | null;
}

export interface KeyCreatePayload {
  name?: string | null;
  expires_at?: string | null;
}

export interface KeyCreateResponse {
  api_key: string;
  key_prefix: string;
  name: string | null;
  created_at: string;
  expires_at: string | null;
}

// ── Usage ────────────────────────────────────────────────────────────────────

export interface UsageEntry {
  id: number;
  timestamp: string;
  username: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  duration_ms: number | null;
  status_code: number | null;
  request_id: string | null;
}

export interface UsageSummaryEntry {
  username: string;
  request_count: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_tokens: number;
  avg_duration_ms: number | null;
  first_request: string | null;
  last_request: string | null;
}

/** Une ligne par jour UTC et par modèle (`GET /admin/usage/daily`). */
export interface UsageDailyEntry {
  day: string;
  model: string;
  request_count: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  error_count: number;
}

export interface UsageCounters {
  request_count: number;
  error_count: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface UsagePercentiles {
  p50: number | null;
  p95: number | null;
  p99: number | null;
}

export interface UserUsagePoint extends UsageCounters {
  /** « YYYY-MM-DD » ou « YYYY-MM-DD HH:00 » (UTC), selon `bucket`. */
  bucket: string;
  peak_rpm: number;
}

export interface UserUsageModel extends UsageCounters {
  model: string;
  avg_duration_ms: number | null;
  tokens_per_second: number | null;
  last_request: string | null;
}

export interface UserUsageKey extends UsageCounters {
  key_prefix: string | null;
  name: string | null;
  is_active: boolean | null;
  expires_at: string | null;
  last_request: string | null;
}

export interface UserUsageStatus {
  status_code: number | null;
  request_count: number;
  last_request: string | null;
}

export interface UserUsageHeatCell {
  /** 0 = lundi … 6 = dimanche (UTC). */
  weekday: number;
  hour: number;
  request_count: number;
  total_tokens: number;
}

/** Statistiques d'un utilisateur (`GET /admin/users/{username}/usage`). */
export interface UserUsage {
  from_date: string | null;
  to_date: string;
  bucket: "hour" | "day";
  totals: UsageCounters & {
    active_days: number;
    first_request: string | null;
    last_request: string | null;
    tokens_per_second: number | null;
    cache_hit_ratio: number | null;
  };
  previous: (UsageCounters & { from_time: string; to_time: string }) | null;
  duration_ms: UsagePercentiles;
  ttft_ms: UsagePercentiles;
  rate: {
    rpm_limit: number;
    current_rpm: number;
    peak_rpm: number;
    peak_rpm_at: string | null;
  };
  quota: {
    monthly_token_limit: number;
    used_30d: number;
    used_7d: number;
    in_flight_tokens: number;
  };
  series: UserUsagePoint[];
  by_model: UserUsageModel[];
  by_key: UserUsageKey[];
  status_codes: UserUsageStatus[];
  heatmap: UserUsageHeatCell[];
  insights: UserInsights;
}

// ── Readiness & Cluster ──────────────────────────────────────────────────────

export interface ReadinessCheckDetail {
  name: string;
  status: "pass" | "fail" | "warn" | "skip";
  code: string;
  message: string;
  critical: boolean;
}

export interface ReadinessResponse {
  status: "ready" | "not_ready";
  level: "none" | "structural" | "serving";
  levels: {
    liveness: boolean;
    structural: boolean;
    serving: boolean;
  };
  mode: string;
  models_ready: string[];
  vram_available_gb: number;
  nodes_online?: number;
  reason?: string;
  checks: Record<string, "pass" | "fail" | "warn" | "skip">;
  details?: ReadinessCheckDetail[];
}

export interface ClusterLoadedModel {
  model_id: string;
  llama_url: string;
  vram_gb: number;
  state: string;
  deployment_digest: string;
  generation_id: string;
  operation_id: string | null;
  progress: number;
  idle_seconds: number;
  active_requests: number;
}

export interface ClusterNodeStatus {
  node_id: string;
  base_url: string;
  online: boolean;
  /** En drain : plus de placement ni de nouvelle requête, copies déchargées une fois libres. */
  draining: boolean;
  /** Requêtes en vol, toutes copies du nœud confondues. */
  active_requests: number;
  /** Version et protocole annoncés par le node-agent : absents si la gateway ne les expose pas. */
  agent_version?: string | null;
  protocol_version?: number | null;
  compatible?: boolean;
  consecutive_failures: number;
  total_vram_gb: number | null;
  used_vram_gb: number | null;
  available_vram_gb: number | null;
  free_ports: number | null;
  gpu_measurement: GpuVramMeasurement | null;
  loaded_models: ClusterLoadedModel[];
}

export interface ClusterResponse {
  cluster_mode: string;
  nodes: ClusterNodeStatus[];
  info?: string;
}

/** Auto-tune planifié (`GET /admin/autotune/schedule`), lecture seule. */
export interface AutotuneSchedule {
  enabled: boolean;
  running: boolean;
  /** Pourquoi l'ordonnanceur ne tourne pas. */
  reason: string | null;
  last_decision_at: string | null;
  last_decision: string | null;
  next_model: string | null;
  /** Heures UTC calmes, déduites du trafic. */
  quiet_hours_utc: number[] | null;
  backoff_until: string | null;
  current_experiment_id: string | null;
  models: {
    model_id: string;
    last_autotune_at: string | null;
    last_experiment_id: string | null;
    last_origin: "manual" | "scheduled" | null;
    config_changed: boolean | null;
    due: boolean | null;
    last_scheduled_status: string | null;
    last_scheduled_experiment_id: string | null;
  }[];
}

// ── Runtime llama.cpp (/admin/runtime*) ─────────────────────────────────────

export interface RuntimeRelease {
  name: string;
  tag: string;
  build: number;
  backend: string;
  local: boolean;
}

export interface RuntimeJob {
  action: "update" | "rollback";
  state: "running" | "succeeded" | "failed";
  started_at: string | null;
  finished_at: string | null;
  message: string;
  steps: string[];
}

export interface RuntimeStatus {
  current: RuntimeRelease | null;
  previous: RuntimeRelease | null;
  llama_build: number | null;
  pinned_tag: string;
  console_updates: boolean;
  pending: boolean;
  job: RuntimeJob | null;
  command: string;
}

export interface RuntimeLatest {
  tag: string;
  build: number;
  published_at: string;
  backends: string[];
  newer: boolean;
}

export interface RuntimeActionResponse {
  action: "update" | "rollback";
  requested_at: string;
}

// ── Hugging Face depuis la console (/admin/hub/*) ───────────────────────────

export interface HubLicenseRef {
  id: string;
  url?: string | null;
  repo_id?: string | null;
  permissive: boolean;
}

export interface HubLicense {
  base_model: HubLicenseRef;
  fine_tune: HubLicenseRef;
  permissive: boolean;
  acceptance_required: boolean;
  usage_terms?: string | null;
  notes?: string | null;
}

export interface HubVariant {
  label: string;
  file_count: number;
  size_bytes: number;
  estimated_gb: number;
  fits: boolean;
  max_ctx_size: number | null;
  degraded: boolean;
  unquantized: boolean;
  catalogued: boolean;
  model_id: string;
  registered: boolean;
}

/** Projecteur multimodal (mmproj) publié dans le dépôt, vérifié sur son en-tête distant. */
export interface HubProjector {
  label: string;
  file_name: string;
  size_bytes: number;
  /** La dimension produite par le projecteur doit être celle du modèle texte (règle de llama.cpp). */
  compat: "compatible" | "incompatible" | "unknown";
  detail: string;
  has_audio?: boolean | null;
}

export interface HubVision {
  /** Un projecteur utilisable existe, et l'entrée n'est pas fixée par le catalogue. */
  available: boolean;
  default_enabled: boolean;
  recommended?: string | null;
  task?: string | null;
  projectors: HubProjector[];
}

export interface HubResolveResponse {
  requested_repo_id: string;
  repo_id: string;
  repo_url: string;
  revision: string;
  converted: boolean;
  architecture?: string | null;
  is_moe: boolean;
  context_length?: number | null;
  estimation_basis: "gguf_header" | "file_size";
  kv_bytes_per_token?: number | null;
  runtime_overhead_bytes: number;
  safety_margin: number;
  budget_gb: number;
  ctx_size: number;
  default_variant: string;
  recommended?: string | null;
  variants: HubVariant[];
  license: HubLicense;
  download_dir?: string | null;
  download_problem?: string | null;
  /** Proxy HTTP par lequel la gateway joint Hugging Face ; null : connexion directe. */
  outbound_proxy?: string | null;
  /** La vision proposée : projecteurs du dépôt et leur compatibilité. */
  vision: HubVision;
}

export interface HubPullPayload {
  reference: string;
  revision: string;
  ctx_size: number;
  accept_license: boolean;
  /** draft : téléchargé sans inscription au registre (modèle draft d'un autre). */
  purpose?: "model" | "draft";
  /** Télécharge aussi le projecteur multimodal et inscrit la capability vision. */
  vision?: boolean;
  /** Libellé du projecteur ; défaut : celui que l'estimation recommande. */
  projector?: string | null;
}

export interface HubPullJob {
  job_id: string;
  purpose?: "model" | "draft";
  artifact_path?: string | null;
  status: "pending" | "running" | "completed" | "failed" | "cancelled";
  phase: "queued" | "license" | "downloading" | "registering" | "done";
  reference: string;
  repo_id: string;
  revision: string;
  variant: string;
  vision?: boolean;
  projector?: string | null;
  model_id: string;
  ctx_size: number;
  total_bytes: number;
  downloaded_bytes: number;
  estimated_gb: number;
  estimation_basis: string;
  vram_gb?: number | null;
  download_dir: string;
  cancel_requested: boolean;
  started_at: string;
  finished_at?: string | null;
  error?: string | null;
}

// ── Conseiller (GET /admin/models/{id}/advice) ────────────────────────────────

export type AdviceSeverity = "blocker" | "warning" | "opportunity" | "info";
export type AdviceConfidence = "measured" | "computed" | "heuristic";
export type AdviceCategory =
  | "memory"
  | "context"
  | "throughput"
  | "acceleration"
  | "quality"
  | "measurement"
  | "stability";

export interface AdvicePatch {
  llama_params?: Partial<LlamaParams>;
  speculative?: Partial<SpeculativeParams> | null;
  vram_gb?: number;
  /** Inactivité avant déchargement (s) ; 0 : jamais déchargé pour inactivité. */
  idle_timeout_seconds?: number;
}

export type AdviceAction =
  | { kind: "benchmark" }
  | { kind: "baseline" }
  | { kind: "ab_test" }
  | { kind: "search_hub_drafts" }
  | {
      kind: "convert";
      method: "eagle3" | "dflash";
      repo_id: string;
      target_hint: string;
      spec_type: string;
      convert_command: string;
    };

export interface AdviceFinding {
  id: string;
  category: AdviceCategory;
  severity: AdviceSeverity;
  title: string;
  detail: string;
  confidence: AdviceConfidence;
  patch: AdvicePatch | null;
  action: AdviceAction | null;
  evidence: Record<string, unknown>;
  docs: string | null;
  memory_delta_gb: number | null;
  fits_after: boolean | null;
}

export type MemorySource = "measured" | "computed" | "estimated";

export interface MemoryComponent {
  key: string;
  label: string;
  device_gb: number;
  host_gb: number;
  source: MemorySource;
  note: string | null;
}

export interface MemoryPlan {
  components: MemoryComponent[];
  device_gb: number;
  host_gb: number;
  footprint_gb: number;
  budget_gb: number;
  headroom_gb: number;
  fits: boolean;
  unified: boolean;
  ram_total_gb: number | null;
  recommended_vram_gb: number;
  kv_bytes_per_token: number | null;
  kv_source: MemorySource | null;
  draft_kv_bytes_per_token: number | null;
  measured_share: number;
  ctx_size: number;
  /** Plafond du prompt cache hôte en Mio (-1 = sans limite) ; hors empreinte. */
  prompt_cache_mib?: number | null;
  prompt_cache_configured?: boolean | null;
  notes: string[];
}

export interface DraftCompat {
  status: "compatible" | "incompatible" | "unknown";
  confidence: "verified" | "partial" | "none";
  reasons: string[];
}

export interface DraftCandidate {
  origin: "local" | "hub";
  label: string;
  size_bytes: number;
  size_gb: number;
  size_ratio: number;
  useful: boolean;
  compat: DraftCompat;
  path: string | null;
  reference: string | null;
  repo_id: string | null;
  revision: string | null;
  quant: string | null;
  license: string | null;
  family: string | null;
  /** Hugging Face : table revue, dépôt saisi, ou recherche par éditeur et famille. */
  provenance: "curated" | "operator" | "discovered" | null;
  /** Type de speculative decoding attendu par ce fichier. */
  spec_type?: "draft" | "mtp" | "eagle3" | "dflash" | "dflash2";
}

export interface AdvancedDraftOption {
  method: "eagle3" | "dflash";
  repo_id: string;
  target_hint: string;
  spec_type: string;
  convert_command: string;
}

export interface TokenizerFacts {
  model: string | null;
  pre: string | null;
  n_tokens: number | null;
  bos_id: number | null;
  eos_id: number | null;
  add_bos: boolean | null;
  add_eos: boolean | null;
  fingerprint: string | null;
}

export interface AdviceGguf {
  architecture: string | null;
  model_name: string | null;
  basename: string | null;
  size_label: string | null;
  file_size_gb: number;
  block_count: number | null;
  context_length: number | null;
  embedding_length: number | null;
  head_count: number | null;
  head_count_kv: number | null;
  vocab_size: number | null;
  is_moe: boolean;
  expert_count: number | null;
  expert_used_count: number | null;
  expert_gb: number | null;
  has_mtp: boolean;
  nextn_predict_layers: number | null;
  sliding_window: number | null;
  swa_layer_count: number | null;
  quantization_types: string[];
  tokenizer: TokenizerFacts | null;
  template: { thinking: boolean; reasoning_effort: boolean; tools: boolean } | null;
  sampling: Record<string, number | string>;
}

export interface UsageProfile {
  window_hours: number;
  requests: number;
  errors: number;
  significant: boolean;
  peak_concurrency: number;
  p95_concurrency: number;
  p50_prompt_tokens: number;
  p95_prompt_tokens: number;
  p95_completion_tokens: number;
  max_total_tokens: number;
  generation_share: number;
  /** Requêtes chronométrées par llama-server ; les champs suivants sont null sous 30 lignes. */
  timed_requests: number;
  cache_hit_ratio: number | null;
  p50_wait_ms: number | null;
  p95_wait_ms: number | null;
  prefill_time_share: number | null;
  concurrency_from_timings: boolean;
}

export interface MeasuredKvCache {
  size_mib: number;
  cells: number;
  layers: number;
  seqs: number;
  streams: number;
  type_k: string;
  type_v: string;
}

export interface MeasuredModelMemory {
  weights_device_mib: number;
  weights_host_mib: number;
  kv_device_mib: number;
  kv_host_mib: number;
  compute_device_mib: number;
  compute_host_mib: number;
  device_total_mib: number;
  host_total_mib: number;
  weights_by_buffer_mib: Record<string, number>;
  kv_caches: MeasuredKvCache[];
  kv_bytes_per_token: number | null;
  layers_offloaded: number | null;
  layers_total: number | null;
  n_ctx: number | null;
  n_ctx_seq: number | null;
}

export interface MeasuredLoad {
  target: MeasuredModelMemory;
  draft: MeasuredModelMemory | null;
  device_total_mib: number;
  host_total_mib: number;
  measured_at: string;
}

export interface ModelAdvice {
  model_id: string;
  generated_at: string;
  header_readable: boolean;
  gguf: AdviceGguf | null;
  draft_gguf: AdviceGguf | null;
  hardware: Partial<HardwareProfile>;
  config: {
    vram_gb: number;
    llama_params: LlamaParams;
    speculative: Partial<SpeculativeParams> | null;
    per_request_ctx: number;
    /** Inactivité avant déchargement effective (réglage du modèle, sinon global) ; 0 : jamais. */
    idle_timeout_seconds?: number | null;
  };
  memory: MemoryPlan | null;
  measured: MeasuredLoad | null;
  live: LlamaModelMetrics | null;
  usage: UsageProfile | null;
  /** Journal des 24 dernières heures (comptes par type, dernier crash, dernier échec). */
  events?: Record<string, unknown> | null;
  drafts: {
    local: DraftCandidate[];
    advanced: AdvancedDraftOption[];
    hub_families: { key: string; bases: string[] }[];
  };
  findings: AdviceFinding[];
  summary: Record<AdviceSeverity, number>;
}

export interface DraftSearchResponse {
  candidates: DraftCandidate[];
  problems: string[];
  /** Recherches Hub faites au-delà de la table (« éditeur · famille »). */
  searched: string[];
  /** Pourquoi aucun candidat n'est utilisable ; null s'il y en a un. */
  explanation: string | null;
  /** Accélérations sans draft à télécharger, rendues quand rien n'est utilisable. */
  alternatives: AdviceFinding[];
}
