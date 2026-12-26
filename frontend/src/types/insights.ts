/**
 * Contrat JSON de `/admin/telemetry/*` et `/admin/insights/*`.
 *
 * Conventions : `null` = non mesuré (jamais 0) ; `t`/`ts` = millisecondes epoch
 * UTC ; ratios entre 0 et 1 ; durées en ms sauf suffixe `_seconds` ; débits en
 * tokens/s. Les séries sont complètes : un intervalle sans donnée est présent.
 */

export type Num = number | null;

// ── /admin/telemetry/live ────────────────────────────────────────────────────

export interface LiveSlot {
  id: number;
  phase: "idle" | "prompt" | "generation";
  n_ctx: Num;
  /** Tokens présents dans le contexte du slot (prompt + génération). */
  context_tokens: Num;
  prompt_processed: Num;
  prompt_cached: Num;
  decoded: Num;
  /** Vitesse de génération de ce slot entre les deux derniers relevés. */
  tokens_per_second: Num;
  /** Depuis quand cette tâche est observée. */
  busy_seconds: Num;
}

export interface LiveModel {
  id: string;
  node: string;
  state: string;
  /** Débit TOTAL du modèle, toutes requêtes confondues. */
  decode_tps: Num;
  prefill_tps: Num;
  /** Vitesse moyenne vue par UNE requête (dernières requêtes terminées). */
  per_request_tps: Num;
  slots_busy: Num;
  slots_total: Num;
  requests_deferred: Num;
  context_used_tokens: Num;
  context_total_tokens: Num;
  longest_sequence: Num;
  ctx_per_request: Num;
  cache_hit_ratio: Num;
  acceptance_ratio: Num;
  /** Acceptation par position du draft, 0 = premier token proposé. */
  acceptance_by_position: number[];
  /** Tokens générés par passe de décodage (gain du batching et du draft). */
  tokens_per_decode: Num;
  uptime_seconds: Num;
  idle_seconds: Num;
  idle_timeout_seconds: Num;
  rss_bytes: Num;
  cpu_pct: Num;
  gpu_memory_mb: Num;
  slots: LiveSlot[];
}

export interface LiveGpuProcess {
  pid: number;
  /** Nom court du binaire, sans chemin. */
  name: string;
  memory_mb: Num;
  /** Modèle servi par ce processus ; null = processus étranger à EVARuntime. */
  model_id: string | null;
}

export interface LiveGpu {
  node: string;
  index: Num;
  uuid: string;
  name: string;
  visible: boolean;
  utilization_pct: Num;
  memory_utilization_pct: Num;
  temperature_c: Num;
  temperature_limit_c: Num;
  power_w: Num;
  power_limit_w: Num;
  clock_sm_mhz: Num;
  clock_sm_max_mhz: Num;
  clock_mem_mhz: Num;
  fan_pct: Num;
  pstate: string | null;
  /** Codes stables : "thermal", "power_cap", "hw_slowdown", "sync_boost"… (repos exclu). */
  throttle_reasons: string[];
  memory_used_mb: Num;
  memory_total_mb: Num;
  pcie_gen: Num;
  pcie_width: Num;
  ecc_uncorrected: Num;
  processes: LiveGpuProcess[];
}

export interface LiveDisk {
  /** Rôle, jamais un chemin : "models", "models-2", "database", "logs". */
  role: string;
  total_bytes: number;
  free_bytes: number;
}

export interface LiveHost {
  node: string;
  cpu_pct: Num;
  cores: Num;
  load_1m: Num;
  load_5m: Num;
  load_15m: Num;
  memory_total_bytes: Num;
  memory_available_bytes: Num;
  swap_total_bytes: Num;
  swap_used_bytes: Num;
  network_rx_bps: Num;
  network_tx_bps: Num;
  disk_read_bps: Num;
  disk_write_bps: Num;
  unified_memory: boolean;
  disks: LiveDisk[];
}

export interface LiveGateway {
  uptime_seconds: number;
  in_flight: number;
  streaming: number;
  requests_per_minute: number;
  refusals_per_minute: number;
  active_users_5m: number;
  /** Tokens réservés par les requêtes en vol des comptes à quota. */
  reserved_tokens: number;
  queue_enabled: boolean;
  queue_waiters: number;
  queue_max: number;
  /** Retard de la boucle asyncio : au-delà de ~50 ms, la gateway elle-même freine. */
  event_loop_lag_ms: Num;
  rss_bytes: Num;
  cpu_pct: Num;
}

export interface LiveTotals {
  decode_tps: Num;
  prefill_tps: Num;
  slots_busy: Num;
  slots_total: Num;
  requests_deferred: Num;
}

export interface LiveSnapshot {
  enabled: boolean;
  ts: Num;
  interval_seconds: number;
  /** Aucun relevé depuis plus de trois intervalles. */
  stale: boolean;
  /** Sondes en échec, code stable par source ("gpu": "nvidia_smi_unavailable"…). */
  unavailable: Record<string, string>;
  gateway: LiveGateway;
  totals: LiveTotals;
  models: LiveModel[];
  gpus: LiveGpu[];
  hosts: LiveHost[];
}

// ── /admin/telemetry/history?window= ─────────────────────────────────────────

export type HistoryWindow = "15m" | "1h" | "6h" | "24h" | "7d" | "30d";

/**
 * Colonnes alignées sur `ts`. `<métrique>` = moyenne de l'intervalle,
 * `<métrique>_max` = maximum (fenêtres ≥ 6h). Mêmes noms de métriques que LiveSnapshot.
 */
export type MetricColumns = Record<string, Num[]>;

export interface HistoryMarker {
  t: number;
  kind: string;
  model_id: string;
}

export interface TelemetryHistory {
  window: HistoryWindow;
  step_seconds: number;
  ts: number[];
  /** Métriques de LiveGateway (numériques) et de LiveTotals réunies. */
  gateway: MetricColumns;
  models: { id: string; node: string; metrics: MetricColumns }[];
  gpus: { node: string; uuid: string; index: Num; name: string; metrics: MetricColumns }[];
  hosts: { node: string; metrics: MetricColumns }[];
  /** Chargements, crashs, évictions… à superposer aux courbes. */
  markers: HistoryMarker[];
}

// ── Communs à /admin/insights/* ──────────────────────────────────────────────

export type InsightPeriod = "24h" | "7d" | "30d";

export interface WindowMeta {
  period: InsightPeriod;
  from: number;
  to: number;
  bucket_seconds: number;
}

export interface Percentiles {
  p10: Num;
  p50: Num;
  p90: Num;
  p95: Num;
  p99: Num;
  /** Requêtes qui portent la mesure. */
  n: number;
}

export interface HistogramBin {
  from: number;
  /** null = dernier intervalle, ouvert. */
  to: Num;
  count: number;
}

/** Décomposition moyenne d'une requête réussie et chronométrée, en ms. */
export interface PhaseBreakdown {
  /** File de capacité + chargement du modèle. */
  admission_ms: Num;
  /** Attente d'un slot libre dans llama-server (et transport local). */
  slot_wait_ms: Num;
  prompt_ms: Num;
  generation_ms: Num;
}

// ── /admin/insights/overview ─────────────────────────────────────────────────

export interface KpiValue {
  value: Num;
  /** Même mesure sur les 24 h précédentes ; null si incomparable. */
  previous: Num;
  /** 24 points horaires, le plus ancien d'abord. */
  spark: Num[];
}

export type AttentionSeverity = "critical" | "warning" | "info";

export interface AttentionItem {
  code: string;
  severity: AttentionSeverity;
  title: string;
  detail: string;
  /** Ancre de la console, ex. "#/reliability". */
  href: string | null;
}

export interface OverviewInsights {
  from: number;
  to: number;
  kpis: {
    requests: KpiValue;
    tokens: KpiValue;
    prompt_tokens: KpiValue;
    completion_tokens: KpiValue;
    active_users: KpiValue;
    /** Requêtes abouties / (abouties + erreurs serveur + refus de capacité). */
    availability: KpiValue;
    refused: KpiValue;
    ttft_p50_ms: KpiValue;
    ttft_p95_ms: KpiValue;
    decode_tps_p50: KpiValue;
    wait_p95_ms: KpiValue;
    cache_hit_ratio: KpiValue;
  };
  attention: AttentionItem[];
}

// ── /admin/insights/performance?period=&model= ───────────────────────────────

export interface PerformancePoint {
  t: number;
  requests: number;
  ttft_p50: Num;
  ttft_p95: Num;
  ttft_p99: Num;
  duration_p50: Num;
  duration_p95: Num;
  wait_p50: Num;
  wait_p95: Num;
  decode_tps_p50: Num;
  decode_tps_p10: Num;
  decode_tps_p90: Num;
  prefill_tps_p50: Num;
  cache_hit_ratio: Num;
  acceptance_ratio: Num;
  phases: PhaseBreakdown;
}

export interface PerformanceSummary {
  requests: number;
  timed: number;
  streamed: number;
  ttft_ms: Percentiles;
  duration_ms: Percentiles;
  wait_ms: Percentiles;
  decode_tps: Percentiles;
  prefill_tps: Percentiles;
  cache_hit_ratio: Num;
  acceptance_ratio: Num;
  phases: PhaseBreakdown;
}

export interface PerformanceInsights extends WindowMeta {
  model: string | null;
  /** Modèles ayant du trafic sur la période, pour le filtre. */
  models: string[];
  summary: PerformanceSummary;
  previous: PerformanceSummary | null;
  series: PerformancePoint[];
  histograms: { ttft_ms: HistogramBin[]; duration_ms: HistogramBin[]; decode_tps: HistogramBin[] };
  /** Le premier token selon la taille du prompt réellement évaluée (hors cache). */
  ttft_by_prompt: { from: number; to: Num; requests: number; ttft_p50: Num; ttft_p95: Num }[];
  /** Changements de configuration sur la période, à marquer sur les courbes. */
  markers: HistoryMarker[];
}

// ── /admin/insights/capacity?period=&model=&tz= ──────────────────────────────

export interface CapacityInsights extends WindowMeta {
  model: string | null;
  models: string[];
  /** Slots du modèle filtré, ou somme des modèles ayant servi. */
  slots: Num;
  series: { t: number; concurrency_avg: number; concurrency_peak: number; wait_p95: Num; refused: number }[];
  /** Temps passé à chaque niveau de simultanéité (0 = inactif). */
  occupancy: { level: number; seconds: number }[];
  /** Vitesse servie selon le nombre de requêtes simultanées. */
  speed_by_concurrency: {
    level: number;
    requests: number;
    decode_tps_p50: Num;
    decode_tps_p10: Num;
    decode_tps_p90: Num;
    /** Débit total estimé à ce niveau : level × vitesse médiane. */
    total_tps: Num;
    wait_p95: Num;
  }[];
  /** Heure locale (paramètre `tz`), lundi = 0. */
  heatmap: { weekday: number; hour: number; concurrency_avg: number; concurrency_peak: number }[];
  per_model: {
    model: string;
    slots: Num;
    concurrency_p95: number;
    concurrency_peak: number;
    /** Part du temps d'activité où tous les slots étaient pris. */
    saturated_ratio: Num;
    wait_p95: Num;
    ctx_per_request: Num;
    tokens_p95: Num;
    tokens_max: Num;
  }[];
  /** Taille totale des requêtes face au contexte. */
  request_sizes: HistogramBin[];
  loads: { count: number; seconds_p50: Num; seconds_total: number; affected_requests: number; admission_p95_ms: Num };
}

// ── /admin/insights/reliability?period=&model= ───────────────────────────────

export interface OutcomeCounts {
  ok: number;
  /** Erreurs 4xx répondues par le modèle, hors abandon. */
  client_error: number;
  server_error: number;
  /** Client parti avant la fin (499). */
  aborted: number;
  /** Refus avant le modèle (table `refusals`). */
  refused: number;
}

export interface RefusalBreakdown {
  reason: string;
  status: number;
  count: number;
  users: number;
  last_at: number;
}

export interface FleetEvent {
  id: number;
  created_at: string;
  model_id: string;
  kind: string;
  source: string;
  detail: string | null;
  data: Record<string, unknown>;
  acknowledged_at: string | null;
}

export interface ReliabilityInsights extends WindowMeta {
  model: string | null;
  models: string[];
  totals: OutcomeCounts;
  previous: OutcomeCounts | null;
  availability: Num;
  previous_availability: Num;
  series: ({ t: number } & OutcomeCounts)[];
  status_codes: { status: number; source: "model" | "gateway"; count: number }[];
  refusals: RefusalBreakdown[];
  refusal_series: { t: number; by_reason: Record<string, number> }[];
  finish_reasons: { reason: string; count: number }[];
  per_model: { model: string; totals: OutcomeCounts; truncated_ratio: Num; crashes: number; load_failures: number; evictions: number }[];
  /** Présence en mémoire, tirée de la télémétrie : segments [début, fin]. */
  residency: { model: string; segments: [number, number][] }[];
  events: FleetEvent[];
}

// ── /admin/insights/traffic?period=&tz= ──────────────────────────────────────

export interface TrafficInsights extends WindowMeta {
  totals: { requests: number; prompt_tokens: number; completion_tokens: number; cached_tokens: number; active_users: number; peak_rpm: number; peak_rpm_at: Num };
  previous: { requests: number; prompt_tokens: number; completion_tokens: number; active_users: number } | null;
  series: { t: number; requests: number; prompt_tokens: number; cached_tokens: number; completion_tokens: number; by_model: Record<string, number> }[];
  /** Modèles par tokens décroissants ; `by_model` compte des tokens. */
  models: { model: string; requests: number; tokens: number }[];
  heatmap: { weekday: number; hour: number; requests: number; tokens: number }[];
  endpoints: { endpoint: string; requests: number }[];
  features: { measured: number; streamed: number; with_tools: number; with_images: number };
  prompt_sizes: HistogramBin[];
  completion_sizes: HistogramBin[];
  top_users: { username: string; requests: number; tokens: number; last_request: number }[];
}

// ── /admin/insights/models?period= ───────────────────────────────────────────

export interface ModelComparisonRow {
  model: string;
  state: string;
  requests: number;
  tokens: number;
  error_ratio: Num;
  truncated_ratio: Num;
  ttft_p50: Num;
  ttft_p95: Num;
  decode_tps_p50: Num;
  prefill_tps_p50: Num;
  wait_p95: Num;
  cache_hit_ratio: Num;
  acceptance_ratio: Num;
  concurrency_peak: number;
  slots: Num;
  ctx_per_request: Num;
  tokens_p95: Num;
  loads: number;
  load_seconds_p50: Num;
  crashes: number;
  evictions: number;
  last_request: Num;
  /** Requêtes par intervalle, pour une courbe miniature. */
  trend: number[];
}

export interface ModelsInsights extends WindowMeta {
  models: ModelComparisonRow[];
}

// ── /admin/insights/requests ─────────────────────────────────────────────────
// ?period= | from=&to= (ISO) ; model, username, endpoint, finish, status=ok|error|aborted,
// min_duration_ms, q (préfixe de request_id), sort=recent|duration|ttft|wait|tokens, offset, limit (≤ 200)

export interface RequestRow {
  id: number;
  request_id: string | null;
  /** Arrivée estimée (admission comprise) et fin. */
  started_at: number;
  ended_at: number;
  username: string;
  key_prefix: string | null;
  model: string;
  node: string | null;
  endpoint: string | null;
  stream: boolean | null;
  status: Num;
  finish_reason: string | null;
  prompt_tokens: number;
  cached_tokens: Num;
  completion_tokens: number;
  admission_ms: Num;
  slot_wait_ms: Num;
  prompt_ms: Num;
  generation_ms: Num;
  ttft_ms: Num;
  duration_ms: Num;
  decode_tps: Num;
  prefill_tps: Num;
  draft_tokens: Num;
  draft_accepted: Num;
  has_tools: boolean | null;
  has_images: boolean | null;
}

export interface RequestList {
  items: RequestRow[];
  total: number;
  offset: number;
  limit: number;
}

/** /admin/insights/requests/{id} */
export interface RequestDetail {
  request: RequestRow;
  /** Requêtes du même modèle actives pendant celle-ci (elle-même exclue), sans identité. */
  concurrent: { id: number; started_at: number; ended_at: number }[];
  /** Médianes du modèle sur 7 jours, pour situer la requête. */
  typical: { ttft_ms: Num; duration_ms: Num; decode_tps: Num; wait_ms: Num; prompt_tokens: Num };
}

// ── /admin/insights/events?limit=&kind=&model=&before= ───────────────────────

export interface FleetEvents {
  items: FleetEvent[];
  /** `before` de la page suivante, null à la fin. */
  next_before: Num;
}

// ── /admin/insights/posture ──────────────────────────────────────────────────

export interface KeyAttention {
  username: string;
  key_prefix: string;
  reason: "expired" | "expires_soon" | "never_used" | "dormant";
  expires_at: string | null;
  last_used: string | null;
  created_at: string;
}

export interface PostureInsights {
  gateway: { version: string; started_at: number; uptime_seconds: number; mode: string; schema_version: number };
  storage: {
    database_bytes: Num;
    wal_bytes: Num;
    tables: { name: string; rows: number }[];
    oldest_usage: Num;
    usage_retention_days: number;
    telemetry_retention_days: number;
  };
  keys: { active: number; expired: number; expires_soon: number; never_used: number; dormant: number; attention: KeyAttention[] };
  quotas: { username: string; used: number; limit: number; ratio: number; projected_ratio: Num }[];
  integrity: { model: string; enabled: boolean; sha256: "configured" | "missing" }[];
}

// ── Ajout à /admin/users/{u}/usage : clé `insights` ──────────────────────────

export interface UserInsights {
  wait_ms: Percentiles;
  decode_tps: Percentiles;
  prefill_tps_p50: Num;
  phases: PhaseBreakdown;
  /** Même découpage que `series` (clé `bucket`). */
  series: { bucket: string; ttft_p50: Num; ttft_p95: Num; decode_tps_p50: Num; wait_p95: Num; refused: number; cache_hit_ratio: Num }[];
  refusals: { reason: string; status: number; count: number; last_at: number }[];
  finish_reasons: { reason: string; count: number }[];
  endpoints: { endpoint: string; requests: number }[];
  features: { measured: number; streamed: number; with_tools: number; with_images: number };
  prompt_sizes: HistogramBin[];
  completion_sizes: HistogramBin[];
  /** Médianes de TOUS les utilisateurs sur la période, pour comparer. */
  fleet: { ttft_p50: Num; decode_tps_p50: Num; wait_p95: Num; cache_hit_ratio: Num };
}
