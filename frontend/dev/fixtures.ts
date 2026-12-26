import type * as T from "../src/types/insights";

/** Données inventées mais plausibles, au format du contrat : une DGX Spark un jour ouvré. */

const MIN = 60_000;
const HOUR = 60 * MIN;
const DAY = 24 * HOUR;

function random(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) % 4294967296;
    return s / 4294967296;
  };
}

export const MODELS = ["qwen3-coder-30b", "gpt-oss-120b", "gemma-3-27b-vision", "bge-m3"];
const MAIN = MODELS[0]!;

/** Activité d'une heure locale : bureaux pleins, nuits et week-ends calmes. */
export function load(t: number): number {
  const d = new Date(t);
  const h = d.getHours() + d.getMinutes() / 60;
  const day = Math.exp(-((h - 10.5) ** 2) / 5) + 0.9 * Math.exp(-((h - 15.5) ** 2) / 6);
  return Math.max(0.01, day * (d.getDay() % 6 === 0 ? 0.12 : 1));
}

const span = { "24h": DAY, "7d": 7 * DAY, "30d": 30 * DAY } as const;
const windowMeta = (period: T.InsightPeriod): T.WindowMeta & { ts: number[] } => {
  const bucket = period === "24h" ? HOUR / 2 : period === "7d" ? 3 * HOUR : 12 * HOUR;
  const to = Date.now();
  const last = Math.floor(to / bucket) * bucket;
  const count = span[period] / bucket;
  const ts = Array.from({ length: count }, (_, i) => last - (count - 1 - i) * bucket);
  return { period, from: ts[0]!, to, bucket_seconds: bucket / 1000, ts };
};

const percentiles = (p50: number, spread: number, n: number): T.Percentiles => ({
  p10: p50 / spread, p50, p90: p50 * spread, p95: p50 * spread * 1.4, p99: p50 * spread * 2.6, n,
});

const phases = (wait: number): T.PhaseBreakdown => ({
  admission_ms: 40 + wait * 0.4, slot_wait_ms: wait, prompt_ms: 640, generation_ms: 7400,
});

const bins = (edges: number[], center: number, total: number): T.HistogramBin[] => {
  const w = edges.map((_, i) => Math.exp(-((i - center) ** 2) / 4.5));
  const sum = w.reduce((a, b) => a + b, 0);
  return edges.map((from, i) => ({ from, to: edges[i + 1] ?? null, count: Math.round((w[i]! / sum) * total) }));
};

export function performance(period: T.InsightPeriod, model: string | null): T.PerformanceInsights {
  const { ts, ...meta } = windowMeta(period);
  const r = random(7);
  const series = ts.map<T.PerformancePoint>((t) => {
    const a = load(t);
    const requests = Math.round(a * 90 * (0.7 + r() * 0.6));
    const busy = requests < 3;
    const n = <V>(v: V): V | null => (busy ? null : v);
    const wait = a ** 3 * 5200 * (0.5 + r());
    const ttft = 420 + a * 700 * (0.7 + r() * 0.6);
    const tps = 62 - a * 30 + r() * 5;
    return {
      t, requests,
      ttft_p50: n(ttft), ttft_p95: n(ttft * 2.4 + wait), ttft_p99: n(ttft * 4 + wait * 1.8),
      duration_p50: n(6200 + a * 5200), duration_p95: n(21000 + a * 26000),
      wait_p50: n(wait * 0.12), wait_p95: n(wait),
      decode_tps_p50: n(tps), decode_tps_p10: n(tps * 0.62), decode_tps_p90: n(tps * 1.35),
      prefill_tps_p50: n(1900 - a * 500 + r() * 200),
      cache_hit_ratio: n(0.55 + r() * 0.2), acceptance_ratio: n(0.68 + r() * 0.08),
      phases: busy ? { admission_ms: null, slot_wait_ms: null, prompt_ms: null, generation_ms: null } : phases(wait * 0.4),
    };
  });
  const summary: T.PerformanceSummary = {
    requests: 4312, timed: 4120, streamed: 3890,
    ttft_ms: percentiles(820, 2.4, 3890), duration_ms: percentiles(8400, 2.9, 4120),
    wait_ms: percentiles(180, 7, 4120), decode_tps: percentiles(41, 1.7, 4100), prefill_tps: percentiles(1640, 1.9, 4100),
    cache_hit_ratio: 0.64, acceptance_ratio: 0.71, phases: phases(920),
  };
  return {
    ...meta, model, models: MODELS, summary, series,
    previous: { ...summary, ttft_ms: percentiles(710, 2.3, 3400), decode_tps: percentiles(44, 1.7, 3400) },
    histograms: {
      ttft_ms: bins([0, 100, 250, 500, 1000, 2000, 5000, 10000, 30000], 3.2, 3890),
      duration_ms: bins([0, 500, 1000, 2000, 5000, 10000, 20000, 60000, 120000, 300000], 4.6, 4120),
      decode_tps: bins([0, 5, 10, 20, 30, 40, 50, 60, 80, 100], 4.8, 4100),
    },
    ttft_by_prompt: [[0, 500, 310, 640], [500, 2000, 520, 1300], [2000, 8000, 1450, 3900], [8000, 32000, 5200, 11800], [32000, null, 17400, 31000]]
      .map(([from, to, p50, p95], i) => ({ from: from!, to: to!, requests: [1400, 1210, 890, 310, 42][i]!, ttft_p50: p50!, ttft_p95: p95! })),
    markers: markers(meta.from, meta.to).filter((m) => m.kind === "config_changed"),
  };
}

export const markers = (from: number, to: number): T.HistoryMarker[] => {
  const at = (f: number) => from + (to - from) * f;
  return [
    { t: at(0.18), kind: "config_changed", model_id: MAIN },
    { t: at(0.52), kind: "crashed", model_id: MODELS[1]! },
    { t: at(0.523), kind: "load_ok", model_id: MODELS[1]! },
    { t: at(0.81), kind: "evicted", model_id: MODELS[2]! },
  ];
};

export function capacity(period: T.InsightPeriod, model: string | null): T.CapacityInsights {
  const { ts, ...meta } = windowMeta(period);
  const r = random(11);
  return {
    ...meta, model, models: MODELS, slots: 6,
    series: ts.map((t) => {
      const a = load(t);
      const avg = a * 4.6 * (0.7 + r() * 0.5);
      return { t, concurrency_avg: avg, concurrency_peak: Math.ceil(avg * 1.7), wait_p95: a < 0.05 ? null : a ** 3 * 5200, refused: r() > 0.93 ? Math.ceil(r() * 6) : 0 };
    }),
    occupancy: [52000, 11200, 8300, 5900, 3900, 2400, 1700, 620, 180].map((seconds, level) => ({ level, seconds })),
    speed_by_concurrency: [58, 49, 41, 35, 30.5, 27, 26.4, 26].map((v, i) => ({
      level: i + 1, requests: [900, 820, 640, 480, 300, 210, 90, 24][i]!, decode_tps_p50: v, decode_tps_p10: v * 0.66, decode_tps_p90: v * 1.28,
      total_tps: v * Math.min(6, i + 1), wait_p95: i < 5 ? 40 : 900 * (i - 4) ** 2,
    })),
    heatmap: week((d, h) => load(new Date(2026, 11, 21 + d, h).getTime())).map((c) => ({ weekday: c.weekday, hour: c.hour, concurrency_avg: c.v * 4.4, concurrency_peak: Math.ceil(c.v * 7) })),
    per_model: MODELS.map((m, i) => ({
      model: m, slots: [6, 4, 2, 4][i]!, concurrency_p95: [5, 2, 1, 1][i]!, concurrency_peak: [8, 4, 2, 2][i]!, saturated_ratio: [0.14, 0.03, 0.01, 0][i]!,
      wait_p95: [1240, 320, 90, null][i]!, ctx_per_request: [32768, 16384, 8192, 8192][i]!, tokens_p95: [21400, 9800, 3100, 510][i]!, tokens_max: [32768, 16100, 7000, 2048][i]!,
    })),
    request_sizes: bins([0, 512, 2048, 4096, 8192, 16384, 32768, 65536], 2.6, 4312),
    loads: { count: 9, seconds_p50: 24.5, seconds_total: 241, affected_requests: 31, admission_p95_ms: 26800 },
  };
}

export const week = (value: (day: number, hour: number) => number) =>
  Array.from({ length: 168 }, (_, i) => ({ weekday: Math.floor(i / 24), hour: i % 24, v: value(Math.floor(i / 24), i % 24) }));

export function reliability(period: T.InsightPeriod, model: string | null): T.ReliabilityInsights {
  const { ts, ...meta } = windowMeta(period);
  const r = random(23);
  const series = ts.map((t) => {
    const ok = Math.round(load(t) * 90 * (0.7 + r() * 0.6));
    const some = (p: number, k: number) => (r() < p ? Math.ceil(r() * k * load(t)) : 0);
    return { t, ok, client_error: some(0.3, 5), server_error: some(0.12, 9), aborted: some(0.6, 7), refused: some(0.35, 14) };
  });
  const total = (k: keyof T.OutcomeCounts) => series.reduce((a, s) => a + s[k], 0);
  const totals: T.OutcomeCounts = { ok: total("ok"), client_error: total("client_error"), server_error: total("server_error"), aborted: total("aborted"), refused: total("refused") };
  const at = (f: number) => meta.from + (meta.to - meta.from) * f;
  return {
    ...meta, model, models: MODELS, totals,
    previous: { ok: 3900, client_error: 21, server_error: 4, aborted: 70, refused: 38 },
    availability: 0.9932, previous_availability: 0.9981, series,
    status_codes: [{ status: 200, source: "model", count: totals.ok }, { status: 499, source: "model", count: totals.aborted }, { status: 429, source: "gateway", count: 74 }, { status: 502, source: "model", count: totals.server_error }, { status: 400, source: "model", count: totals.client_error }],
    refusals: ["rate_limit", "auth_invalid", "quota", "queue_timeout", "model_unknown"].map((reason, i) => ({ reason, status: [429, 401, 429, 503, 404][i]!, count: [48, 21, 12, 6, 3][i]!, users: [3, 0, 1, 4, 2][i]!, last_at: meta.to - (i + 1) * 47 * MIN })),
    refusal_series: series.map((s) => ({ t: s.t, by_reason: { rate_limit: Math.ceil(s.refused * 0.6), auth_invalid: Math.floor(s.refused * 0.4) } })),
    finish_reasons: [{ reason: "stop", count: 3510 }, { reason: "tool_calls", count: 520 }, { reason: "length", count: 240 }],
    per_model: MODELS.map((m, i) => ({ model: m, totals: { ok: [3100, 820, 210, 90][i]!, client_error: i, server_error: [2, 9, 0, 0][i]!, aborted: [60, 22, 4, 0][i]!, refused: [30, 18, 2, 0][i]! }, truncated_ratio: [0.06, 0.02, 0, null][i]!, crashes: [0, 1, 0, 0][i]!, load_failures: 0, evictions: [0, 1, 3, 0][i]! })),
    residency: [
      { model: MODELS[0]!, segments: [[at(0), at(1)]] },
      { model: MODELS[1]!, segments: [[at(0.08), at(0.52)], [at(0.523), at(0.74)]] },
      { model: MODELS[2]!, segments: [[at(0.3), at(0.41)], [at(0.6), at(0.67)], [at(0.76), at(0.81)]] },
    ],
    events: markers(meta.from, meta.to).map((m, id) => ({ id, created_at: new Date(m.t).toISOString(), model_id: m.model_id, kind: m.kind, source: "watchdog", detail: null, data: {}, acknowledged_at: null })),
  };
}

export function traffic(period: T.InsightPeriod): T.TrafficInsights {
  const { ts, ...meta } = windowMeta(period);
  const r = random(5);
  const series = ts.map((t) => {
    const requests = Math.round(load(t) * 90 * (0.7 + r() * 0.6));
    const tokens = requests * 2400;
    return { t, requests, prompt_tokens: tokens * 0.8, cached_tokens: tokens * 0.5, completion_tokens: tokens * 0.2, by_model: Object.fromEntries(MODELS.map((m, i) => [m, Math.round(tokens * [0.62, 0.24, 0.1, 0.04][i]! * (0.8 + r() * 0.4))])) };
  });
  return {
    ...meta, series,
    totals: { requests: 4312, prompt_tokens: 8.3e6, completion_tokens: 2.1e6, cached_tokens: 5.2e6, active_users: 38, peak_rpm: 41, peak_rpm_at: meta.to - 5 * HOUR },
    previous: { requests: 3900, prompt_tokens: 7.9e6, completion_tokens: 2.2e6, active_users: 35 },
    models: MODELS.map((model, i) => ({ model, requests: [3100, 820, 300, 92][i]!, tokens: [6.4e6, 2.5e6, 1.1e6, 4e5][i]! })),
    heatmap: week((d, h) => load(new Date(2026, 11, 21 + d, h).getTime())).map((c) => ({ weekday: c.weekday, hour: c.hour, requests: Math.round(c.v * 180), tokens: Math.round(c.v * 430_000) })),
    endpoints: [{ endpoint: "/v1/chat/completions", requests: 4100 }, { endpoint: "/v1/embeddings", requests: 212 }],
    features: { measured: 4200, streamed: 3890, with_tools: 910, with_images: 74 },
    prompt_sizes: bins([0, 256, 1024, 4096, 16384, 65536], 2.2, 4312), completion_sizes: bins([0, 64, 256, 1024, 4096], 1.8, 4312),
    top_users: ["alice", "ci-revue", "labo-nlp", "bob", "chloe"].map((username, i) => ({ username, requests: 1200 / (i + 1), tokens: 3.1e6 / (i + 1), last_request: Date.now() - i * 11 * MIN })),
  };
}

export function overview(): T.OverviewInsights {
  const to = Date.now();
  const r = random(3);
  const hours = Array.from({ length: 24 }, (_, i) => to - (23 - i) * HOUR);
  const kpi = (value: number | null, previous: number | null, base: number, swing: number): T.KpiValue => ({ value, previous, spark: hours.map((t) => (load(t) < 0.03 ? null : base + load(t) * swing * (0.7 + r() * 0.6))) });
  return {
    from: to - DAY, to,
    kpis: {
      requests: kpi(4312, 3900, 0, 180), tokens: kpi(10.4e6, 10.1e6, 0, 5e5), prompt_tokens: kpi(8.3e6, 7.9e6, 0, 4e5), completion_tokens: kpi(2.1e6, 2.2e6, 0, 1e5),
      active_users: kpi(38, 35, 0, 20), availability: kpi(0.9932, 0.9981, 0.98, 0.01), refused: kpi(90, 38, 0, 10),
      ttft_p50_ms: kpi(820, 710, 400, 500), ttft_p95_ms: kpi(2750, 2100, 900, 2400), decode_tps_p50: kpi(41, 44, 60, -25), wait_p95_ms: kpi(1240, 1230, 40, 1600), cache_hit_ratio: kpi(0.64, 0.58, 0.55, 0.1),
    },
    attention: [
      { code: "crash", severity: "critical", title: "gpt-oss-120b s'est arrêté à 03:12", detail: "Redémarré en 38 s ; 9 requêtes ont échoué.", href: "#/reliability" },
      { code: "saturation", severity: "warning", title: "Slots saturés 14 % du temps", detail: "qwen3-coder-30b, surtout entre 10 h et 12 h.", href: "#/capacity" },
    ],
  };
}

export function requestList(params: URLSearchParams): T.RequestList {
  const limit = Number(params.get("limit") ?? 50);
  const offset = Number(params.get("offset") ?? 0);
  const total = 4312;
  return { items: Array.from({ length: Math.min(limit, total - offset) }, (_, i) => requestRow(offset + i)), total, offset, limit };
}

export function requestRow(id: number): T.RequestRow {
  const r = random(id + 91);
  const model = MODELS[Math.floor(r() * 3)]!;
  const aborted = r() > 0.95;
  const failed = !aborted && r() > 0.96;
  const prompt = Math.round(300 + r() ** 3 * 24000);
  const cached = Math.round(prompt * r() * 0.8);
  const completion = Math.round(20 + r() ** 2 * 1800);
  const tps = 24 + r() * 40;
  const admission = Math.round(r() > 0.9 ? 24000 * r() : 12 + r() * 40);
  const wait = Math.round(r() > 0.7 ? r() * 3000 : 4);
  const promptMs = Math.round(80 + (prompt - cached) / 1.7);
  const generation = Math.round((completion / tps) * 1000);
  const ended = Date.now() - id * 21_000 - 9000;
  const duration = wait + promptMs + generation;
  return {
    id, request_id: `req_${(id * 7919 + 100000).toString(16)}`, started_at: ended - duration - admission, ended_at: ended,
    username: ["alice", "ci-revue", "labo-nlp", "bob"][Math.floor(r() * 4)]!, key_prefix: "sk-eva-4f2a", model, node: null, endpoint: "/v1/chat/completions", stream: r() > 0.1,
    status: failed ? 502 : aborted ? 499 : 200, finish_reason: failed || aborted ? null : r() > 0.94 ? "length" : r() > 0.8 ? "tool_calls" : "stop",
    prompt_tokens: prompt, cached_tokens: cached, completion_tokens: completion, admission_ms: admission,
    slot_wait_ms: failed ? null : wait, prompt_ms: failed ? null : promptMs, generation_ms: failed ? null : generation, ttft_ms: failed ? null : wait + promptMs + 20, duration_ms: duration,
    decode_tps: failed ? null : tps, prefill_tps: failed ? null : ((prompt - cached) / promptMs) * 1000, draft_tokens: 400, draft_accepted: 290, has_tools: r() > 0.7, has_images: false,
  };
}

const gb = (n: number) => n * 1024 ** 3;

export function live(): T.LiveSnapshot {
  const now = Date.now();
  const wobble = (base: number, amp: number, period: number) => base + amp * Math.sin(now / period);
  const slot = (id: number): T.LiveSlot => {
    const phase = id < 3 ? "generation" : id === 3 ? "prompt" : "idle";
    return { id, phase, n_ctx: 32768, context_tokens: phase === "idle" ? 0 : 4200 + id * 5100, prompt_processed: phase === "prompt" ? 6200 : 4200, prompt_cached: 1800, decoded: phase === "generation" ? 240 + id * 310 : 0, tokens_per_second: phase === "generation" ? wobble(34, 4, 9000 + id * 900) : null, busy_seconds: phase === "idle" ? null : 4 + id * 6 };
  };
  const model = (id: string, i: number): T.LiveModel => ({
    id, node: "local", state: "ready", decode_tps: [wobble(104, 14, 8000), 31, 0][i]!, prefill_tps: [1800, 0, 0][i]!, per_request_tps: [34, 31, null][i]!,
    slots_busy: [4, 1, 0][i]!, slots_total: [6, 4, 2][i]!, requests_deferred: 0, context_used_tokens: [41000, 9000, 0][i]!, context_total_tokens: [196608, 65536, 16384][i]!, longest_sequence: 18200, ctx_per_request: [32768, 16384, 8192][i]!,
    cache_hit_ratio: 0.64, acceptance_ratio: i === 0 ? 0.71 : null, acceptance_by_position: i === 0 ? [0.86, 0.71, 0.55] : [], tokens_per_decode: [5.8, 1, null][i]!, uptime_seconds: 86400 * (3 - i), idle_seconds: i === 2 ? 1240 : 0, idle_timeout_seconds: 1800,
    rss_bytes: gb(3), cpu_pct: 38, gpu_memory_mb: [34 * 1024, 62 * 1024, 17 * 1024][i]!, slots: Array.from({ length: [6, 4, 2][i]! }, (_, s) => (i === 0 ? slot(s) : { ...slot(9), id: s })),
  });
  return {
    enabled: true, ts: now - 1500, interval_seconds: 5, stale: false, unavailable: {},
    gateway: { uptime_seconds: 412_000, in_flight: 5, streaming: 4, requests_per_minute: 23, refusals_per_minute: 1, active_users_5m: 9, reserved_tokens: 18_000, queue_enabled: true, queue_waiters: 0, queue_max: 32, event_loop_lag_ms: 1.8, rss_bytes: gb(0.21), cpu_pct: 6 },
    totals: { decode_tps: wobble(135, 14, 8000), prefill_tps: 1800, slots_busy: 5, slots_total: 12, requests_deferred: 0 },
    models: MODELS.slice(0, 3).map(model),
    gpus: [{ node: "local", index: 0, uuid: "GPU-0", name: "NVIDIA GB10", visible: true, utilization_pct: wobble(88, 8, 7000), memory_utilization_pct: null, temperature_c: wobble(71, 3, 30000), temperature_limit_c: 95, power_w: wobble(118, 14, 8000), power_limit_w: 140, clock_sm_mhz: 2480, clock_sm_max_mhz: 3003, clock_mem_mhz: null, fan_pct: null, pstate: "P0", throttle_reasons: ["power_cap"], memory_used_mb: null, memory_total_mb: null, pcie_gen: null, pcie_width: null, ecc_uncorrected: null, processes: MODELS.slice(0, 3).map((id, i) => ({ pid: 4100 + i, name: "llama-server", memory_mb: [34, 62, 17][i]! * 1024, model_id: id })) }],
    hosts: [{ node: "local", cpu_pct: wobble(31, 8, 9000), cores: 20, load_1m: 6.4, load_5m: 5.9, load_15m: 5.1, memory_total_bytes: gb(119.7), memory_available_bytes: gb(11.8), swap_total_bytes: gb(16), swap_used_bytes: gb(0.4), network_rx_bps: 1.4e6, network_tx_bps: 5.2e6, disk_read_bps: 2e5, disk_write_bps: 9e5, unified_memory: true, disks: [{ role: "models", total_bytes: gb(3700), free_bytes: gb(820) }, { role: "database", total_bytes: gb(930), free_bytes: gb(71) }] }],
  };
}

const HISTORY: Record<T.HistoryWindow, [number, number]> = { "15m": [15 * MIN, 5000], "1h": [HOUR, 5000], "6h": [6 * HOUR, 60_000], "24h": [DAY, 120_000], "7d": [7 * DAY, 15 * MIN], "30d": [30 * DAY, HOUR] };

export function history(window: T.HistoryWindow): T.TelemetryHistory {
  const [length, step] = HISTORY[window];
  const end = Math.floor(Date.now() / step) * step;
  const ts = Array.from({ length: length / step }, (_, i) => end - (length / step - 1 - i) * step);
  // Gateway redémarrée : un vrai trou de mesure au milieu.
  const hole = (i: number) => i > ts.length * 0.6 && i < ts.length * 0.64;
  const column = (seed: number, value: (t: number, noise: number) => number, spread = 1.25): Record<"avg" | "max", T.Num[]> => {
    const r = random(seed);
    let drift = 0.5;
    const avg = ts.map((t, i) => {
      drift = Math.min(1, Math.max(0, drift + (r() - 0.5) * 0.22));
      return hole(i) ? null : value(t, drift);
    });
    return { avg, max: avg.map((v) => (v === null ? null : v * (1 + (spread - 1) * r()))) };
  };
  const metrics = (all: Record<string, ReturnType<typeof column>>): T.MetricColumns =>
    Object.fromEntries(Object.entries(all).flatMap(([k, c]) => (length >= 6 * HOUR ? [[k, c.avg], [`${k}_max`, c.max]] : [[k, c.avg]])));
  const busy = (t: number) => 0.25 + 0.75 * Math.min(1, load(t));
  return {
    window, step_seconds: step / 1000, ts,
    gateway: metrics({ decode_tps: column(1, (t, n) => busy(t) * 60 + n * 95), prefill_tps: column(2, (_, n) => n * 1900), slots_busy: column(3, (_, n) => n * 7), slots_total: column(4, () => 12, 1), requests_deferred: column(5, (_, n) => Math.max(0, n * 6 - 4)), requests_per_minute: column(6, (t, n) => busy(t) * n * 40), in_flight: column(7, (_, n) => n * 7), event_loop_lag_ms: column(8, (_, n) => 1 + n * 5, 4), cpu_pct: column(9, (_, n) => 4 + n * 6), rss_bytes: column(10, (_, n) => gb(0.2 + n * 0.02)) }),
    models: MODELS.slice(0, 3).map((id, i) => ({ id, node: "local", metrics: metrics({ decode_tps: column(20 + i, (_, n) => n * [110, 34, 9][i]!), slots_busy: column(30 + i, (_, n) => n * [5, 2, 1][i]!), gpu_memory_mb: column(40 + i, () => [34, 62, 17][i]! * 1024, 1) }) })),
    gpus: [{ node: "local", uuid: "GPU-0", index: 0, name: "NVIDIA GB10", metrics: metrics({ utilization_pct: column(50, (_, n) => 40 + n * 56, 1.05), temperature_c: column(51, (_, n) => 58 + n * 20, 1.04), power_w: column(52, (_, n) => 48 + n * 88, 1.1), clock_sm_mhz: column(53, (_, n) => 2100 + n * 600, 1.05) }) }],
    hosts: [{ node: "local", metrics: metrics({ cpu_pct: column(60, (_, n) => 12 + n * 40), memory_available_bytes: column(61, (_, n) => gb(8 + n * 9)), network_rx_bps: column(62, (_, n) => n * 3e6), network_tx_bps: column(63, (_, n) => n * 9e6) }) }],
    markers: markers(ts[0]!, end),
  };
}

const status = () => ({
  models: MODELS.map((id, i) => ({ id, description: "", state: i < 3 ? "ready" : "unloaded", enabled: true, vram_gb: [34, 62, 17, 2][i], active_requests: i === 0 ? 4 : 0, llama_params: { parallel: [6, 4, 2, 4][i], ctx_size: 65536 }, capabilities: ["text_generation"], speculative: null, port: 8100 + i })),
  vram_budget: { total_gb: 119.7, budget_net_gb: 113.7, used_gb: 113, available_gb: 0.7, nodes: null },
  capacity_queue: { enabled: true, waiters: 0, max_waiters: 32 },
});

const period = (p: URLSearchParams) => (p.get("period") ?? "24h") as T.InsightPeriod;

/** Réponse simulée d'une route ; undefined = 404. */
export function respond(path: string, params: URLSearchParams): unknown {
  const model = params.get("model");
  const detail = /^\/admin\/insights\/requests\/(\d+)$/.exec(path)?.[1];
  if (detail) {
    const request = requestRow(Number(detail));
    return {
      request, concurrent: [1, 2, 3].map((i) => ({ id: Number(detail) + i, started_at: request.started_at - i * 900, ended_at: request.ended_at - i * 1200 })),
      typical: { ttft_ms: 820, duration_ms: 8400, decode_tps: 41, wait_ms: 180, prompt_tokens: 1900 },
    } satisfies T.RequestDetail;
  }
  switch (path) {
    case "/admin/status": return status();
    case "/admin/telemetry/live": return live();
    case "/admin/telemetry/history": return history((params.get("window") ?? "1h") as T.HistoryWindow);
    case "/admin/insights/overview": return overview();
    case "/admin/insights/performance": return performance(period(params), model);
    case "/admin/insights/capacity": return capacity(period(params), model);
    case "/admin/insights/reliability": return reliability(period(params), model);
    case "/admin/insights/traffic": return traffic(period(params));
    case "/admin/insights/requests": return requestList(params);
    case "/admin/insights/events": return { items: reliability("7d", null).events, next_before: null } satisfies T.FleetEvents;
    case "/admin/users": case "/admin/usage": case "/admin/metrics/timeseries": case "/admin/metrics/status-codes": return [];
    default: return undefined;
  }
}
