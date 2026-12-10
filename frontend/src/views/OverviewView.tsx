import { useEffect, useMemo, useRef, useState } from "react";
import {
  Chart,
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  DoughnutController,
  ArcElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend,
  Filler,
} from "chart.js";
import {
  Layers,
  HardDrive,
  Activity,
  Zap,
  Gauge,
  Clock,
  Cpu,
  AlertTriangle,
  Users,
} from "lucide-react";
import { api } from "../lib/api";
import {
  formatCompactNumber,
  formatGb,
  formatMs,
  formatPct,
} from "../lib/format";
import type {
  GatewayStatus,
  LlamaMetricsMap,
  MetricsOverview,
  StatusCodeStat,
  TimeseriesBucket,
} from "../types/api";
import { Badge, ModelStateBadge, SpeculativeBadge } from "../components/Badge";
import { ProgressBar } from "../components/ProgressBar";

Chart.register(
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  DoughnutController,
  ArcElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend,
  Filler
);

interface OverviewViewProps {
  status: GatewayStatus | null;
  theme: "dark" | "light";
  refreshTick: number;
  onNavigateModels: () => void;
}

type Period = "24h" | "7d" | "30d";

function statusColor(code: string): string {
  if (code.startsWith("2")) return "#10b981";
  if (code.startsWith("4")) return "#f59e0b";
  if (code.startsWith("5")) return "#f43f5e";
  return "#64748b";
}

export function OverviewView({
  status,
  theme,
  refreshTick,
  onNavigateModels,
}: OverviewViewProps) {
  const [period, setPeriod] = useState<Period>("24h");
  const [overview, setOverview] = useState<MetricsOverview | null>(null);
  const [series, setSeries] = useState<TimeseriesBucket[]>([]);
  const [statusCodes, setStatusCodes] = useState<StatusCodeStat[]>([]);
  const [llamaMetrics, setLlamaMetrics] = useState<LlamaMetricsMap>({});
  const [loading, setLoading] = useState(true);

  const trafficCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const statusCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const trafficChartRef = useRef<Chart | null>(null);
  const statusChartRef = useRef<Chart | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    Promise.all([
      api.getMetricsOverview().catch(() => null),
      api.getTimeseries(period).catch(() => []),
      api.getStatusCodes(period).catch(() => []),
      api.getLlamaMetrics().catch(() => ({})),
    ])
      .then(([ov, ts, sc, lm]) => {
        if (cancelled) return;
        setOverview(ov);
        setSeries(ts);
        setStatusCodes(sc);
        setLlamaMetrics(lm);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [period, refreshTick]);

  // Traffic & Tokens chart
  useEffect(() => {
    const canvas = trafficCanvasRef.current;
    if (!canvas) return;
    if (trafficChartRef.current) {
      trafficChartRef.current.destroy();
      trafficChartRef.current = null;
    }

    const isDark = theme === "dark";
    const gridColor = isDark ? "rgba(148, 163, 184, 0.1)" : "rgba(15, 23, 42, 0.08)";
    const textColor = isDark ? "#94a3b8" : "#475569";

    const labels = series.map((b) =>
      period === "24h" ? b.bucket.slice(11, 16) : b.bucket.slice(5)
    );

    trafficChartRef.current = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            type: "bar",
            label: "Requêtes",
            data: series.map((b) => b.request_count),
            backgroundColor: isDark
              ? "rgba(6, 182, 212, 0.45)"
              : "rgba(6, 182, 212, 0.65)",
            borderColor: "#06b6d4",
            borderWidth: 1,
            borderRadius: 4,
            yAxisID: "yReq",
          },
          {
            type: "line",
            label: "Tokens (total)",
            data: series.map((b) => b.total_tokens),
            borderColor: "#6366f1",
            backgroundColor: "rgba(99, 102, 241, 0.14)",
            borderWidth: 2,
            tension: 0.3,
            fill: true,
            pointRadius: 2.5,
            yAxisID: "yTok",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            align: "end",
            labels: { color: textColor, boxWidth: 10, font: { size: 11 } },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            ticks: { color: textColor, font: { size: 10 }, maxRotation: 0 },
          },
          yReq: {
            type: "linear",
            position: "left",
            beginAtZero: true,
            grid: { color: gridColor },
            ticks: { color: textColor, font: { size: 10 }, precision: 0 },
          },
          yTok: {
            type: "linear",
            position: "right",
            beginAtZero: true,
            grid: { drawOnChartArea: false },
            ticks: {
              color: textColor,
              font: { size: 10 },
              callback: (v) => formatCompactNumber(Number(v)),
            },
          },
        },
      },
    });

    return () => {
      trafficChartRef.current?.destroy();
      trafficChartRef.current = null;
    };
  }, [series, period, theme]);

  // Status codes doughnut
  useEffect(() => {
    const canvas = statusCanvasRef.current;
    if (!canvas) return;
    if (statusChartRef.current) {
      statusChartRef.current.destroy();
      statusChartRef.current = null;
    }
    if (statusCodes.length === 0) return;

    const isDark = theme === "dark";
    const textColor = isDark ? "#cbd5e1" : "#334155";

    statusChartRef.current = new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: statusCodes.map((s) => `HTTP ${s.status_code}`),
        datasets: [
          {
            data: statusCodes.map((s) => s.count),
            backgroundColor: statusCodes.map((s) => statusColor(s.status_code)),
            borderWidth: 0,
            hoverOffset: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: textColor, boxWidth: 10, font: { size: 11 } },
          },
        },
      },
    });

    return () => {
      statusChartRef.current?.destroy();
      statusChartRef.current = null;
    };
  }, [statusCodes, theme]);

  const budget = status?.vram_budget ?? overview?.models.vram_budget;
  const models = status?.models ?? overview?.models.models ?? [];
  const loadedModels = useMemo(
    () => models.filter((m) => m.state === "ready" || m.state === "loading"),
    [models]
  );

  const liveTps = useMemo(() => {
    let total = 0;
    let found = false;
    for (const m of Object.values(llamaMetrics)) {
      const tps = m.predicted_tokens_seconds ?? m.tokens_per_second;
      if (typeof tps === "number" && Number.isFinite(tps) && tps > 0) {
        total += tps;
        found = true;
      }
    }
    return found ? total : null;
  }, [llamaMetrics]);

  const netBudget = budget?.budget_net_gb ?? budget?.total_gb ?? 0;
  const usedGb = budget?.used_gb ?? 0;
  const vramPct = netBudget > 0 ? (usedGb / netBudget) * 100 : 0;
  const measuredGb =
    budget?.gpu_used_mb_measured !== null && budget?.gpu_used_mb_measured !== undefined
      ? budget.gpu_used_mb_measured / 1024
      : null;
  const driftMb = budget?.vram_drift_mb ?? null;

  const successRate =
    overview && overview.requests_24h > 0
      ? (1 - overview.error_rate_24h) * 100
      : null;

  const p50 = overview?.latency_p50_ms ?? null;
  const p95 = overview?.latency_p95_ms ?? null;
  const p99 = overview?.latency_p99_ms ?? null;
  const maxLatency = Math.max(p99 ?? 0, p95 ?? 0, p50 ?? 0, 1);

  return (
    <div className="space-y-6">
      {/* Top KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
        {/* KPI 1: Active Models */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Modèles actifs</span>
            <Layers className="w-4 h-4 text-cyan-500" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono tabular-nums">
              {models.filter((m) => m.state === "ready").length}
            </span>
            <span className="text-xs text-slate-500 font-mono">
              / {models.length} enregistrés
            </span>
          </div>
          <div className="text-[11px] text-slate-500">
            {models.filter((m) => m.enabled).length} activé(s) dans le catalogue
          </div>
        </div>

        {/* KPI 2: VRAM */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>VRAM allouée</span>
            <HardDrive className="w-4 h-4 text-indigo-500" />
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-2xl font-bold font-mono tabular-nums">
              {formatGb(usedGb)}
            </span>
            <span className="text-xs text-slate-500 font-mono">
              / {formatGb(netBudget)}
            </span>
          </div>
          <ProgressBar
            value={vramPct}
            variant={vramPct > 90 ? "rose" : vramPct > 75 ? "amber" : "indigo"}
            size="sm"
            label="Occupation VRAM"
          />
          <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono">
            <span>
              {measuredGb !== null ? `nvidia-smi: ${measuredGb.toFixed(1)} Go` : "Sonde GPU: —"}
            </span>
            {driftMb !== null && (
              <span
                className={
                  Math.abs(driftMb) > 1024
                    ? "text-amber-500 font-semibold"
                    : "text-slate-500"
                }
              >
                Δ {driftMb > 0 ? "+" : ""}
                {Math.round(driftMb)} Mo
              </span>
            )}
          </div>
        </div>

        {/* KPI 3: 24h Requests */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Requêtes (24h)</span>
            <Activity className="w-4 h-4 text-emerald-500" />
          </div>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono tabular-nums">
              {formatCompactNumber(overview?.requests_24h ?? 0)}
            </span>
            {successRate !== null && (
              <Badge tone={successRate >= 98 ? "emerald" : successRate >= 90 ? "amber" : "rose"}>
                {successRate.toFixed(1)}% OK
              </Badge>
            )}
          </div>
          <div className="text-[11px] text-slate-500 flex items-center justify-between">
            <span>Aujourd&apos;hui: {formatCompactNumber(overview?.requests_today ?? 0)}</span>
            <span className="inline-flex items-center gap-1">
              <Users className="w-3 h-3" />
              {overview?.active_users_7d ?? 0}/{overview?.total_users ?? 0}
            </span>
          </div>
        </div>

        {/* KPI 4: 24h Tokens */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Tokens (24h)</span>
            <Zap className="w-4 h-4 text-amber-500" />
          </div>
          <div className="text-2xl font-bold font-mono tabular-nums">
            {formatCompactNumber(overview?.tokens_24h ?? 0)}
          </div>
          <div className="text-[11px] text-slate-500 font-mono flex items-center justify-between">
            <span>In: {formatCompactNumber(overview?.prompt_tokens_today ?? 0)}</span>
            <span>Out: {formatCompactNumber(overview?.completion_tokens_today ?? 0)}</span>
          </div>
        </div>

        {/* KPI 5: Live Decode Throughput */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span>Débit Decode Live</span>
            <Gauge className="w-4 h-4 text-cyan-500" />
          </div>
          <div className="text-2xl font-bold font-mono tabular-nums text-cyan-600 dark:text-cyan-400">
            {liveTps !== null ? `${liveTps.toFixed(1)} tok/s` : "—"}
          </div>
          <div className="text-[11px] text-slate-500">
            Agrégé depuis <code className="font-mono">/metrics</code> llama-server
          </div>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Traffic & Tokens */}
        <div className="lg:col-span-8 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold">Trafic &amp; Consommation de tokens</h2>
              <p className="text-xs text-slate-500">
                Volume de requêtes et tokens générés par tranche temporelle
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100/70 dark:bg-slate-900">
              {(
                [
                  { id: "24h", label: "24h" },
                  { id: "7d", label: "7j" },
                  { id: "30d", label: "30j" },
                ] as const
              ).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setPeriod(p.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition cursor-pointer ${
                    period === p.id
                      ? "bg-white dark:bg-slate-800 text-cyan-600 dark:text-cyan-300 shadow-xs"
                      : "text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="eva-chart-h-64">
            {series.length === 0 && !loading ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Aucune requête enregistrée sur cette période.
              </div>
            ) : (
              <canvas ref={trafficCanvasRef} />
            )}
          </div>
        </div>

        {/* Status Codes + Latency Percentiles */}
        <div className="lg:col-span-4 flex flex-col gap-4">
          {/* Status Codes */}
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-3 flex-1">
            <div>
              <h2 className="text-sm font-semibold">Codes HTTP ({period})</h2>
              <p className="text-xs text-slate-500">Distribution des statuts de réponse</p>
            </div>
            <div className="eva-chart-h-52">
              {statusCodes.length === 0 ? (
                <div className="h-full flex items-center justify-center text-xs text-slate-500">
                  Aucune donnée disponible.
                </div>
              ) : (
                <canvas ref={statusCanvasRef} />
              )}
            </div>
          </div>

          {/* Latency Percentiles */}
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-sm font-semibold">
                <Clock className="w-4 h-4 text-cyan-500" />
                <span>Latence (7j)</span>
              </div>
              <span className="text-[11px] font-mono text-slate-500">
                Moy. 24h: {formatMs(overview?.avg_latency_24h_ms)}
              </span>
            </div>
            <div className="space-y-2.5 text-xs">
              {(
                [
                  { label: "P50 (médiane)", val: p50, variant: "emerald" as const },
                  { label: "P95", val: p95, variant: "amber" as const },
                  { label: "P99", val: p99, variant: "rose" as const },
                ] as const
              ).map((row) => (
                <div key={row.label} className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">{row.label}</span>
                    <span className="font-mono font-semibold tabular-nums">
                      {formatMs(row.val)}
                    </span>
                  </div>
                  <ProgressBar
                    value={row.val !== null ? (row.val / maxLatency) * 100 : 0}
                    variant={row.variant}
                    size="sm"
                    label={row.label}
                  />
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Fleet Health Strip */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Cpu className="w-4 h-4 text-cyan-500" />
            <h2 className="text-sm font-semibold">Santé de la flotte active</h2>
          </div>
          <div className="flex items-center gap-3">
            {status?.capacity_queue && (
              <Badge tone={status.capacity_queue.waiters > 0 ? "amber" : "slate"}>
                Queue VRAM: {status.capacity_queue.waiters}/{status.capacity_queue.max_waiters}
              </Badge>
            )}
            <button
              type="button"
              onClick={onNavigateModels}
              className="text-xs font-medium text-cyan-600 dark:text-cyan-400 hover:underline cursor-pointer"
            >
              Gérer tous les modèles →
            </button>
          </div>
        </div>

        {status?.bootstrap_transitions && status.bootstrap_transitions.length > 0 && (
          <div className="flex items-center gap-2.5 p-3 rounded-xl border border-amber-500/30 bg-amber-500/10 text-xs text-amber-800 dark:text-amber-200">
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-500" />
            <span>
              Transition bootstrap-sync active :{" "}
              {status.bootstrap_transitions
                .map((b) => `${b.model_id} (${b.phase})`)
                .join(", ")}
            </span>
          </div>
        )}

        {loadedModels.length === 0 ? (
          <div className="py-6 text-center text-xs text-slate-500">
            Aucun modèle chargé en VRAM actuellement (chargement à la demande actif).
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
            {loadedModels.map((m) => {
              const lm = llamaMetrics[m.id];
              const kvPct =
                lm?.kv_cache_usage_ratio !== null &&
                lm?.kv_cache_usage_ratio !== undefined
                  ? lm.kv_cache_usage_ratio * 100
                  : null;
              const tps = lm?.predicted_tokens_seconds ?? lm?.tokens_per_second ?? null;

              return (
                <div
                  key={m.id}
                  className="p-3.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/50 space-y-2.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-xs font-mono font-semibold truncate">
                        {m.id}
                      </div>
                      <div className="text-[11px] text-slate-500 font-mono">
                        {formatGb(m.vram_gb)}
                        {m.node ? ` • ${m.node}` : m.port ? ` • :${m.port}` : ""}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <SpeculativeBadge speculative={m.speculative} />
                      <ModelStateBadge state={m.state} />
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
                    <div>
                      <span className="text-slate-500 block">Decode</span>
                      <span className="font-semibold text-cyan-600 dark:text-cyan-400">
                        {tps !== null ? `${tps.toFixed(1)} t/s` : "—"}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">KV Cache</span>
                      <span className="font-semibold">
                        {kvPct !== null ? `${kvPct.toFixed(0)}%` : "—"}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Slots</span>
                      <span className="font-semibold">
                        {lm?.requests_processing ?? m.active_requests ?? 0}
                        {lm?.requests_deferred ? ` (+${lm.requests_deferred})` : ""}
                      </span>
                    </div>
                  </div>

                  {kvPct !== null && (
                    <ProgressBar
                      value={kvPct}
                      variant={kvPct > 85 ? "rose" : kvPct > 65 ? "amber" : "cyan"}
                      size="sm"
                      label={`KV Cache ${m.id}`}
                    />
                  )}
                  {lm?.speculative_acceptance_ratio !== null &&
                    lm?.speculative_acceptance_ratio !== undefined && (
                      <div className="text-[11px] text-violet-600 dark:text-violet-400 font-mono">
                        Speculative acceptation : {formatPct(lm.speculative_acceptance_ratio)}
                      </div>
                    )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
