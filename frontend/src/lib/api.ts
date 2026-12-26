import type {
  AutotuneSchedule,
  BenchmarkJob,
  ConfigCard,
  Experiment,
  ExperimentRequest,
  ClusterNodeStatus,
  ClusterResponse,
  GatewayStatus,
  HubPullJob,
  HubPullPayload,
  HubResolveResponse,
  KeyCreatePayload,
  KeyCreateResponse,
  KeyRecord,
  DraftSearchResponse,
  LlamaMetricsMap,
  ModelAdvice,
  ModelEvent,
  ModelEventsAckResponse,
  MetricsOverview,
  ModelEntryCreatePayload,
  ModelEntryUpdatePayload,
  ModelFilesResponse,
  ModelInspectResponse,
  ModelStatus,
  ReadinessResponse,
  RuntimeActionResponse,
  RuntimeLatest,
  RuntimeStatus,
  StatusCodeStat,
  SystemHardwareResponse,
  TimeseriesBucket,
  UsageEntry,
  UsageDailyEntry,
  UsageSummaryEntry,
  UserAnonymizeResponse,
  UserCreatePayload,
  UserPeriodMetric,
  UserRecord,
  UserUpdatePayload,
  UserUsage,
} from "../types/api";

const TOKEN_STORAGE_KEY = "eva_admin_token";

type AuthExpiredListener = () => void;
let authExpiredListener: AuthExpiredListener | null = null;

export function setAuthExpiredListener(fn: AuthExpiredListener | null): void {
  authExpiredListener = fn;
}

export function getStoredToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string): void {
  try {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
  } catch {
    // sessionStorage unavailable
  }
}

export function clearStoredToken(): void {
  try {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore
  }
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  /** Corps d'erreur décodé, pour les champs en plus de `detail` (ex. `candidates`). */
  readonly body: unknown;

  constructor(status: number, detail: string, body: unknown = null) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.body = body;
  }

  /**
   * 409 levé parce que des requêtes sont encore actives après le drain : seul
   * cas où « Réessayer » ou « Forcer » peuvent aboutir. Les autres 409
   * (modèle réservé par le labo, transition bootstrap) sont des erreurs simples.
   */
  get isBusyConflict(): boolean {
    return this.status === 409 && /requête|ne peut pas être déchargé/i.test(this.detail);
  }
}

function extractErrorDetail(body: unknown, fallback: string): string {
  if (typeof body === "string" && body.trim()) return body.trim();
  if (body && typeof body === "object") {
    const record = body as Record<string, unknown>;
    if (typeof record.detail === "string") return record.detail;
    if (Array.isArray(record.detail)) {
      const msgs = record.detail
        .map((item) => {
          if (item && typeof item === "object") {
            const d = item as Record<string, unknown>;
            const loc = Array.isArray(d.loc) ? d.loc.slice(1).join(".") : "";
            const msg = typeof d.msg === "string" ? d.msg : JSON.stringify(d);
            return loc ? `${loc}: ${msg}` : msg;
          }
          return String(item);
        })
        .filter(Boolean);
      if (msgs.length > 0) return msgs.join(" ; ");
    }
    if (typeof record.message === "string") return record.message;
  }
  return fallback;
}

const AUTH_REFUSAL_DETAILS = new Set(["Accès refusé.", "Secret admin incorrect."]);

export function isAuthRefusal(status: number, body: unknown): boolean {
  if (status === 401) return true;
  if (status !== 403) return false;
  const detail = body && typeof body === "object" ? (body as Record<string, unknown>).detail : null;
  return typeof detail === "string" && AUTH_REFUSAL_DETAILS.has(detail);
}

interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  body?: unknown;
  tokenOverride?: string;
  acceptNonOkStatuses?: number[];
  skipAuthExpiredHook?: boolean;
  signal?: AbortSignal;
}

export async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const token = opts.tokenOverride ?? getStoredToken();
  const headers: Record<string, string> = {
    Accept: "application/json",
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  if (opts.body !== undefined) {
    headers["Content-Type"] = "application/json";
  }

  const resp = await fetch(path, {
    method: opts.method ?? "GET",
    headers,
    body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
    credentials: "same-origin",
    signal: opts.signal,
  });

  const contentType = resp.headers.get("content-type") ?? "";
  let parsed: unknown = null;
  if (contentType.includes("application/json")) {
    try {
      parsed = await resp.json();
    } catch {
      parsed = null;
    }
  } else {
    try {
      parsed = await resp.text();
    } catch {
      parsed = null;
    }
  }

  // Seul le refus du secret admin (auth.require_admin) verrouille la session :
  // un 403 métier (modèle désactivé…) reste une erreur affichée sur place.
  if (!opts.skipAuthExpiredHook && isAuthRefusal(resp.status, parsed)) {
    clearStoredToken();
    authExpiredListener?.();
  }

  const allowedNonOk = opts.acceptNonOkStatuses ?? [];
  if (!resp.ok && !allowedNonOk.includes(resp.status)) {
    throw new ApiError(
      resp.status,
      extractErrorDetail(parsed, `Erreur HTTP ${resp.status}`),
      parsed
    );
  }

  return parsed as T;
}

// ── Admin API methods ────────────────────────────────────────────────────────

export const api = {
  verifyToken: (token: string) =>
    request<GatewayStatus>("/admin/status", {
      tokenOverride: token,
      skipAuthExpiredHook: true,
    }),

  getStatus: () => request<GatewayStatus>("/admin/status"),

  getReady: () =>
    request<ReadinessResponse>("/ready", {
      acceptNonOkStatuses: [503],
    }),

  getSystemHardware: () =>
    request<SystemHardwareResponse>("/admin/system/hardware"),

  getAutotuneSchedule: () => request<AutotuneSchedule>("/admin/autotune/schedule"),

  getCluster: () => request<ClusterResponse>("/admin/cluster"),

  getRuntime: () => request<RuntimeStatus>("/admin/runtime"),

  getRuntimeLatest: () => request<RuntimeLatest>("/admin/runtime/latest"),

  requestRuntimeAction: (action: "update" | "rollback") =>
    request<RuntimeActionResponse>("/admin/runtime/actions", {
      method: "POST",
      body: { action },
    }),

  /** Met un nœud en drain (true) ou l'en sort (false). Idempotent ; renvoie l'entrée du nœud. */
  setNodeDraining: (nodeId: string, draining: boolean) =>
    request<ClusterNodeStatus>(
      `/admin/cluster/nodes/${encodeURIComponent(nodeId)}/drain`,
      { method: draining ? "POST" : "DELETE" }
    ),

  // Metrics
  getMetricsOverview: () => request<MetricsOverview>("/admin/metrics/overview"),

  getTimeseries: (period: "24h" | "7d" | "30d") =>
    request<TimeseriesBucket[]>(
      `/admin/metrics/timeseries?period=${encodeURIComponent(period)}`
    ),

  getStatusCodes: (period: "24h" | "7d" | "30d") =>
    request<StatusCodeStat[]>(
      `/admin/metrics/status-codes?period=${encodeURIComponent(period)}`
    ),

  getLlamaMetrics: () => request<LlamaMetricsMap>("/admin/metrics/llama"),

  getUserMetrics: (period: "7d" | "30d" | "90d" = "30d") =>
    request<UserPeriodMetric[]>(
      `/admin/metrics/users?period=${encodeURIComponent(period)}`
    ),

  // Models
  listModels: () => request<ModelStatus[]>("/admin/models"),

  listModelFiles: () => request<ModelFilesResponse>("/admin/models/files"),

  getModelAdvice: (modelId: string) =>
    request<ModelAdvice>(`/admin/models/${encodeURIComponent(modelId)}/advice`),

  listModelEvents: (modelId: string, limit = 50) =>
    request<ModelEvent[]>(
      `/admin/models/${encodeURIComponent(modelId)}/events?limit=${limit}`
    ),

  acknowledgeModelEvents: (modelId: string) =>
    request<ModelEventsAckResponse>(
      `/admin/models/${encodeURIComponent(modelId)}/events/ack`,
      { method: "POST" }
    ),

  searchHubDrafts: (modelId: string, reference?: string) =>
    request<DraftSearchResponse>(
      `/admin/models/${encodeURIComponent(modelId)}/drafts/search`,
      { method: "POST", body: reference ? { reference } : {} }
    ),

  inspectModelFile: (path: string) =>
    request<ModelInspectResponse>("/admin/models/inspect", {
      method: "POST",
      body: { path },
    }),

  createModel: (payload: ModelEntryCreatePayload) =>
    request<ModelStatus>("/admin/models", {
      method: "POST",
      body: payload,
    }),

  updateModel: (
    modelId: string,
    payload: ModelEntryUpdatePayload,
    force = false
  ) =>
    request<ModelStatus>(
      `/admin/models/${encodeURIComponent(modelId)}${force ? "?force=true" : ""}`,
      {
        method: "PATCH",
        body: payload,
      }
    ),

  deleteModel: (modelId: string, force = false) =>
    request<{ message: string }>(
      `/admin/models/${encodeURIComponent(modelId)}${force ? "?force=true" : ""}`,
      {
        method: "DELETE",
      }
    ),

  loadModel: (modelId: string) =>
    request<{ message: string }>(
      `/admin/models/${encodeURIComponent(modelId)}/load`,
      {
        method: "POST",
      }
    ),

  unloadModel: (modelId: string, force = false) =>
    request<{ message: string }>(
      `/admin/models/${encodeURIComponent(modelId)}/unload${force ? "?force=true" : ""}`,
      {
        method: "POST",
      }
    ),

  unloadAllModels: () =>
    request<{ message: string }>("/admin/unload", {
      method: "POST",
    }),

  // Benchmarks
  startBenchmark: (modelId: string) =>
    request<BenchmarkJob>(
      `/admin/models/${encodeURIComponent(modelId)}/benchmark`,
      {
        method: "POST",
      }
    ),

  listModelBenchmarks: (modelId: string) =>
    request<BenchmarkJob[]>(
      `/admin/models/${encodeURIComponent(modelId)}/benchmarks`
    ),

  getBenchmarkJob: (jobId: string) =>
    request<BenchmarkJob>(`/admin/benchmarks/${encodeURIComponent(jobId)}`),

  // Labo de performance
  startExperiment: (modelId: string, body: ExperimentRequest) =>
    request<Experiment>(`/admin/models/${encodeURIComponent(modelId)}/experiments`, {
      method: "POST",
      body,
    }),

  getConfigCard: (modelId: string) =>
    request<ConfigCard>(`/admin/models/${encodeURIComponent(modelId)}/config-card`),

  trialConfigCard: (modelId: string, card: ConfigCard) =>
    request<Experiment>(`/admin/models/${encodeURIComponent(modelId)}/config-card/trial`, {
      method: "POST",
      body: card,
    }),

  listExperiments: (modelId: string) =>
    request<Experiment[]>(`/admin/models/${encodeURIComponent(modelId)}/experiments`),

  getExperiment: (experimentId: string) =>
    request<Experiment>(`/admin/experiments/${encodeURIComponent(experimentId)}`),

  cancelExperiment: (experimentId: string) =>
    request<Experiment>(`/admin/experiments/${encodeURIComponent(experimentId)}/cancel`, {
      method: "POST",
    }),

  // Hugging Face
  resolveHubModel: (reference: string, ctxSize?: number) =>
    request<HubResolveResponse>("/admin/hub/resolve", {
      method: "POST",
      body: ctxSize ? { reference, ctx_size: ctxSize } : { reference },
    }),

  startHubPull: (payload: HubPullPayload) =>
    request<HubPullJob>("/admin/hub/pulls", {
      method: "POST",
      body: payload,
    }),

  listHubPulls: () => request<HubPullJob[]>("/admin/hub/pulls"),

  getHubPull: (jobId: string) =>
    request<HubPullJob>(`/admin/hub/pulls/${encodeURIComponent(jobId)}`),

  cancelHubPull: (jobId: string) =>
    request<HubPullJob>(`/admin/hub/pulls/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
    }),

  // Users & API Keys
  listUsers: () => request<UserRecord[]>("/admin/users"),

  createUser: (payload: UserCreatePayload) =>
    request<UserRecord>("/admin/users", {
      method: "POST",
      body: payload,
    }),

  updateUser: (username: string, payload: UserUpdatePayload) =>
    request<UserRecord>(`/admin/users/${encodeURIComponent(username)}`, {
      method: "PATCH",
      body: payload,
    }),

  anonymizeUser: (username: string) =>
    request<UserAnonymizeResponse>(
      `/admin/users/${encodeURIComponent(username)}`,
      {
        method: "DELETE",
      }
    ),

  listUserKeys: (username: string) =>
    request<KeyRecord[]>(`/admin/users/${encodeURIComponent(username)}/keys`),

  createUserKey: (username: string, payload: KeyCreatePayload) =>
    request<KeyCreateResponse>(
      `/admin/users/${encodeURIComponent(username)}/keys`,
      {
        method: "POST",
        body: payload,
      }
    ),

  revokeKey: (keyPrefix: string) =>
    request<{ message: string }>(
      `/admin/keys/${encodeURIComponent(keyPrefix)}`,
      {
        method: "DELETE",
      }
    ),

  // Usage
  getUsage: (params: {
    username?: string;
    from_date?: string;
    to_date?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params.username) qs.set("username", params.username);
    if (params.from_date) qs.set("from_date", params.from_date);
    if (params.to_date) qs.set("to_date", params.to_date);
    if (params.limit) qs.set("limit", String(params.limit));
    const query = qs.toString();
    return request<UsageEntry[]>(`/admin/usage${query ? `?${query}` : ""}`);
  },

  getUserUsage: (username: string, params: { from_date?: string; to_date?: string }) => {
    const qs = new URLSearchParams();
    if (params.from_date) qs.set("from_date", params.from_date);
    if (params.to_date) qs.set("to_date", params.to_date);
    const query = qs.toString();
    return request<UserUsage>(
      `/admin/users/${encodeURIComponent(username)}/usage${query ? `?${query}` : ""}`
    );
  },

  getUsageDaily: (params: { username?: string; from_date?: string; to_date?: string }) => {
    const qs = new URLSearchParams();
    if (params.username) qs.set("username", params.username);
    if (params.from_date) qs.set("from_date", params.from_date);
    if (params.to_date) qs.set("to_date", params.to_date);
    const query = qs.toString();
    return request<UsageDailyEntry[]>(`/admin/usage/daily${query ? `?${query}` : ""}`);
  },

  getUsageSummary: (params: { from_date?: string; to_date?: string }) => {
    const qs = new URLSearchParams();
    if (params.from_date) qs.set("from_date", params.from_date);
    if (params.to_date) qs.set("to_date", params.to_date);
    const query = qs.toString();
    return request<UsageSummaryEntry[]>(
      `/admin/usage/summary${query ? `?${query}` : ""}`
    );
  },
};
