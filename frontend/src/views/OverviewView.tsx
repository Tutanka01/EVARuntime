import { useEffect, useMemo, useRef, useState } from "react";
import {
  Chart,
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend,
} from "chart.js";
import { AlertTriangle, ArrowRight } from "lucide-react";
import { api } from "../lib/api";
import {
  formatCompactNumber,
  formatExactInt,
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
import { Badge, ModelStateBadge, SpeculativeBadge, TechTag } from "../components/Badge";
import { ProgressBar } from "../components/ProgressBar";
import { SegmentedControl } from "../components/SegmentedControl";

Chart.register(
  BarController,
  BarElement,
  LineController,
  LineElement,
  PointElement,
  CategoryScale,
  LinearScale,
  Tooltip,
  Legend
);

interface OverviewViewProps {
  status: GatewayStatus | null;
  theme: "dark" | "light";
  refreshTick: number;
  onNavigateModels: () => void;
}

type Period = "24h" | "7d" | "30d";

function statusTone(code: string): "ok" | "warn" | "danger" | "muted" {
  if (code.startsWith("2")) return "ok";
  if (code.startsWith("4")) return "warn";
  if (code.startsWith("5")) return "danger";
  return "muted";
}

function statusDotClass(code: string): string {
  if (code.startsWith("2")) return "bg-[var(--signal-ok)]";
  if (code.startsWith("4")) return "bg-[var(--signal-warn)]";
  if (code.startsWith("5")) return "bg-[var(--signal-danger)]";
  return "bg-[var(--text-faint)]";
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
  const trafficChartRef = useRef<Chart | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    // Rafraîchi toutes les 15 s : un échec ponctuel garde les valeurs déjà
    // affichées au lieu de les remplacer par des zéros.
    Promise.all([
      api.getMetricsOverview().catch(() => undefined),
      api.getTimeseries(period).catch(() => undefined),
      api.getStatusCodes(period).catch(() => undefined),
      api.getLlamaMetrics().catch(() => undefined),
    ])
      .then(([ov, ts, sc, lm]) => {
        if (cancelled) return;
        if (ov !== undefined) setOverview(ov);
        if (ts !== undefined) setSeries(ts);
        if (sc !== undefined) setStatusCodes(sc);
        if (lm !== undefined) setLlamaMetrics(lm);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [period, refreshTick]);

  const seriesKey = useMemo(() => JSON.stringify(series), [series]);

  // Traffic & Tokens chart — restrained Vercel/Linear precision styling
  useEffect(() => {
    const canvas = trafficCanvasRef.current;
    if (!canvas) return;
    if (trafficChartRef.current) {
      trafficChartRef.current.destroy();
      trafficChartRef.current = null;
    }
    if (series.length === 0) return;

    const isDark = theme === "dark";
    const gridColor = isDark ? "rgba(255, 255, 255, 0.06)" : "rgba(9, 9, 11, 0.06)";
    const textColor = isDark ? "#71717a" : "#71717a";
    const barFill = isDark ? "rgba(129, 140, 248, 0.72)" : "rgba(79, 70, 229, 0.78)";
    const barHover = isDark ? "#a5b4fc" : "#4338ca";
    const lineStroke = isDark ? "#e4e4e7" : "#18181b";
    const tooltipBg = isDark ? "#18181b" : "#18181b";
    const tooltipBorder = isDark ? "rgba(255, 255, 255, 0.14)" : "rgba(9, 9, 11, 0.2)";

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
            backgroundColor: barFill,
            hoverBackgroundColor: barHover,
            borderWidth: 0,
            borderRadius: 3,
            maxBarThickness: 24,
            yAxisID: "yReq",
          },
          {
            type: "line",
            label: "Tokens",
            data: series.map((b) => b.total_tokens),
            borderColor: lineStroke,
            backgroundColor: lineStroke,
            borderWidth: 1.5,
            tension: 0.25,
            fill: false,
            pointRadius: 0,
            pointHoverRadius: 3.5,
            pointHoverBorderWidth: 0,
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
            labels: {
              color: textColor,
              boxWidth: 8,
              boxHeight: 8,
              usePointStyle: true,
              pointStyle: "circle",
              padding: 14,
              font: { size: 11, weight: 500 },
            },
          },
          tooltip: {
            backgroundColor: tooltipBg,
            borderColor: tooltipBorder,
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: "#f4f4f5",
            bodyColor: "#d4d4d8",
            titleFont: { family: "ui-monospace, monospace", size: 11, weight: 600 },
            bodyFont: { family: "ui-monospace, monospace", size: 11 },
            displayColors: true,
            boxPadding: 4,
          },
        },
        scales: {
          x: {
            border: { display: false },
            grid: { display: false },
            ticks: {
              color: textColor,
              font: { family: "ui-monospace, monospace", size: 10 },
              maxRotation: 0,
              autoSkipPadding: 14,
            },
          },
          yReq: {
            type: "linear",
            position: "left",
            beginAtZero: true,
            border: { display: false },
            grid: { color: gridColor },
            ticks: {
              color: textColor,
              font: { family: "ui-monospace, monospace", size: 10 },
              precision: 0,
              maxTicksLimit: 5,
            },
          },
          yTok: {
            type: "linear",
            position: "right",
            beginAtZero: true,
            border: { display: false },
            grid: { drawOnChartArea: false },
            ticks: {
              color: textColor,
              font: { family: "ui-monospace, monospace", size: 10 },
              maxTicksLimit: 5,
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
    // Clé de contenu : le sondage renvoie souvent les mêmes séries, qu'il ne
    // faut pas redessiner (l'animation rejouerait toutes les 15 s).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seriesKey, period, theme]);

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

  const errorRatePct =
    overview && overview.requests_24h > 0 ? overview.error_rate_24h * 100 : null;
  const readyCount = models.filter((m) => m.state === "ready").length;
  const enabledCount = models.filter((m) => m.enabled).length;

  const totalStatusCount = useMemo(
    () => statusCodes.reduce((acc, s) => acc + s.count, 0),
    [statusCodes]
  );

  const p50 = overview?.latency_p50_ms ?? null;
  const p95 = overview?.latency_p95_ms ?? null;
  const p99 = overview?.latency_p99_ms ?? null;
  const maxLatency = Math.max(p99 ?? 0, p95 ?? 0, p50 ?? 0, 1);

  return (
    <div className="space-y-5">
      {/* Unified KPI Metric Strip (gap-px hairline grid — crisp at every breakpoint) */}
      <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--border-subtle)] overflow-hidden grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-px">
        {/* Metric 1: Fleet */}
        <div className="bg-[var(--bg-surface)] p-4 flex flex-col justify-between gap-2">
          <div className="text-[11px] font-medium text-[var(--text-muted)]">
            Modèles en mémoire
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-2xl font-semibold tracking-tight font-mono tabular-nums text-[var(--text-primary)]">
              {readyCount}
            </span>
            <span className="text-xs font-mono text-[var(--text-muted)]">
              / {models.length}
            </span>
          </div>
          <div className="text-[11px] text-[var(--text-muted)]">
            {enabledCount} activé(s) dans le catalogue
          </div>
        </div>

        {/* Metric 2: VRAM */}
        <div className="bg-[var(--bg-surface)] p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-medium text-[var(--text-muted)]">VRAM allouée</span>
            <span className="font-mono tabular-nums text-[var(--text-secondary)]">
              {netBudget > 0 ? `${vramPct.toFixed(0)}%` : "—"}
            </span>
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-2xl font-semibold tracking-tight font-mono tabular-nums text-[var(--text-primary)]">
              {formatGb(usedGb)}
            </span>
            <span className="text-xs font-mono text-[var(--text-muted)]">
              / {formatGb(netBudget)}
            </span>
          </div>
          <div className="space-y-1.5">
            <ProgressBar
              value={vramPct}
              variant={vramPct > 90 ? "danger" : vramPct > 75 ? "warn" : "accent"}
              size="xs"
              label="Occupation VRAM"
            />
            <div className="flex items-center justify-between text-[10px] font-mono text-[var(--text-muted)]">
              <span>
                {measuredGb !== null ? `GPU ${measuredGb.toFixed(1)} Go` : "Sonde GPU —"}
              </span>
              {driftMb !== null && (
                <span
                  className={
                    Math.abs(driftMb) > 1024
                      ? "text-[var(--signal-warn-text)] font-medium"
                      : ""
                  }
                >
                  Δ {driftMb > 0 ? "+" : ""}
                  {Math.round(driftMb)} Mo
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Metric 3: Requests 24h */}
        <div className="bg-[var(--bg-surface)] p-4 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-medium text-[var(--text-muted)]">Requêtes (24h)</span>
            {errorRatePct !== null && (
              <span
                className={`font-mono tabular-nums ${
                  errorRatePct === 0
                    ? "text-[var(--signal-ok-text)]"
                    : errorRatePct < 5
                      ? "text-[var(--signal-warn-text)]"
                      : "text-[var(--signal-danger-text)]"
                }`}
              >
                {errorRatePct.toFixed(1)}% err
              </span>
            )}
          </div>
          <div className="text-2xl font-semibold tracking-tight font-mono tabular-nums text-[var(--text-primary)]">
            {formatCompactNumber(overview?.requests_24h ?? 0)}
          </div>
          <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)] font-mono tabular-nums">
            <span>Auj. {formatCompactNumber(overview?.requests_today ?? 0)}</span>
            <span>
              {overview?.active_users_7d ?? 0}/{overview?.total_users ?? 0} util.
            </span>
          </div>
        </div>

        {/* Metric 4: Tokens 24h */}
        <div className="bg-[var(--bg-surface)] p-4 flex flex-col justify-between gap-2">
          <div className="text-[11px] font-medium text-[var(--text-muted)]">
            Tokens (24h)
          </div>
          <div className="text-2xl font-semibold tracking-tight font-mono tabular-nums text-[var(--text-primary)]">
            {formatCompactNumber(overview?.tokens_24h ?? 0)}
          </div>
          <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)] font-mono tabular-nums">
            <span>In {formatCompactNumber(overview?.prompt_tokens_today ?? 0)}</span>
            <span>Out {formatCompactNumber(overview?.completion_tokens_today ?? 0)}</span>
          </div>
        </div>

        {/* Metric 5: Decode throughput */}
        <div className="bg-[var(--bg-surface)] p-4 flex flex-col justify-between gap-2 sm:col-span-2 xl:col-span-1">
          <div className="text-[11px] font-medium text-[var(--text-muted)]">
            Débit decode live
          </div>
          <div className="text-2xl font-semibold tracking-tight font-mono tabular-nums text-[var(--text-primary)]">
            {liveTps !== null ? (
              <>
                {liveTps.toFixed(1)}{" "}
                <span className="text-xs font-normal text-[var(--text-muted)]">tok/s</span>
              </>
            ) : (
              <span className="text-[var(--text-faint)]">—</span>
            )}
          </div>
          <div className="text-[11px] text-[var(--text-muted)]">
            Agrégé depuis <code className="font-mono">/metrics</code>
          </div>
        </div>
      </section>

      {/* Main Analytics Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Traffic & Tokens Chart */}
        <section className="lg:col-span-8 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)]">
            <div>
              <h2 className="text-xs font-semibold text-[var(--text-primary)]">
                Trafic &amp; volume de tokens
              </h2>
              <p className="text-[11px] text-[var(--text-muted)]">
                Requêtes traitées et tokens générés par tranche temporelle
              </p>
            </div>
            <SegmentedControl
              value={period}
              onChange={setPeriod}
              options={[
                { id: "24h", label: "24h" },
                { id: "7d", label: "7j" },
                { id: "30d", label: "30j" },
              ]}
            />
          </div>

          <div className="p-4 flex-1">
            <div className="eva-chart-h-72">
              {series.length === 0 ? (
                <div className="h-full flex items-center justify-center text-xs text-[var(--text-muted)]">
                  {loading
                    ? "Chargement des séries temporelles…"
                    : "Aucune requête enregistrée sur cette période."}
                </div>
              ) : (
                <canvas ref={trafficCanvasRef} />
              )}
            </div>
          </div>
        </section>

        {/* Right Telemetry Column: HTTP Status + Latency */}
        <div className="lg:col-span-4 flex flex-col gap-4">
          {/* HTTP Status Distribution */}
          <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex-1 flex flex-col">
            <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)]">
              <h2 className="text-xs font-semibold text-[var(--text-primary)]">
                Codes HTTP
              </h2>
              <span className="text-[11px] font-mono text-[var(--text-muted)]">
                {period} • {formatExactInt(totalStatusCount)} req
              </span>
            </div>

            <div className="p-4 flex-1 flex flex-col justify-center">
              {statusCodes.length === 0 ? (
                <div className="py-6 text-center text-xs text-[var(--text-muted)]">
                  Aucune réponse enregistrée.
                </div>
              ) : (
                <div className="space-y-3">
                  {statusCodes.map((s) => {
                    const pct = totalStatusCount > 0 ? (s.count / totalStatusCount) * 100 : 0;
                    return (
                      <div key={s.status_code} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="inline-flex items-center gap-2 font-mono font-medium text-[var(--text-primary)]">
                            <span
                              className={`w-1.5 h-1.5 rounded-full ${statusDotClass(s.status_code)}`}
                            />
                            HTTP {s.status_code}
                          </span>
                          <span className="font-mono tabular-nums text-[var(--text-secondary)]">
                            {formatExactInt(s.count)}{" "}
                            <span className="text-[var(--text-muted)]">
                              ({pct.toFixed(1)}%)
                            </span>
                          </span>
                        </div>
                        <ProgressBar
                          value={pct}
                          variant={statusTone(s.status_code)}
                          size="xs"
                          label={`HTTP ${s.status_code}`}
                        />
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </section>

          {/* Latency Percentiles */}
          <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
            <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)]">
              <h2 className="text-xs font-semibold text-[var(--text-primary)]">
                Latence (7j)
              </h2>
              <span className="text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
                Moy. 24h : {formatMs(overview?.avg_latency_24h_ms)}
              </span>
            </div>

            <div className="p-4 space-y-3">
              {(
                [
                  { label: "P50", hint: "médiane", val: p50, variant: "neutral" as const },
                  { label: "P95", hint: "queue", val: p95, variant: "warn" as const },
                  { label: "P99", hint: "extrême", val: p99, variant: "danger" as const },
                ] as const
              ).map((row) => (
                <div key={row.label} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-[var(--text-secondary)]">
                      {row.label}{" "}
                      <span className="font-sans text-[11px] text-[var(--text-muted)]">
                        {row.hint}
                      </span>
                    </span>
                    <span className="font-mono font-medium tabular-nums text-[var(--text-primary)]">
                      {formatMs(row.val)}
                    </span>
                  </div>
                  <ProgressBar
                    value={row.val !== null ? (row.val / maxLatency) * 100 : 0}
                    variant={row.variant}
                    size="xs"
                    label={row.label}
                  />
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>

      {/* Active Fleet Table */}
      <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)]">
          <div className="flex items-center gap-2.5">
            <h2 className="text-xs font-semibold text-[var(--text-primary)]">
              Flotte active en VRAM
            </h2>
            <span className="font-mono text-[11px] text-[var(--text-muted)]">
              {loadedModels.length} instance(s)
            </span>
          </div>

          <div className="flex items-center gap-3">
            {status?.capacity_queue && (
              <Badge
                tone={status.capacity_queue.waiters > 0 ? "warn" : "neutral"}
                mono
              >
                Queue {status.capacity_queue.waiters}/{status.capacity_queue.max_waiters}
              </Badge>
            )}
            <button
              type="button"
              onClick={onNavigateModels}
              className="inline-flex items-center gap-1 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            >
              <span>Gérer le catalogue</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {status?.bootstrap_transitions && status.bootstrap_transitions.length > 0 && (
          <div className="flex items-center gap-2 px-4 py-2.5 border-b border-[var(--border-subtle)] bg-[var(--signal-warn-soft)] text-[var(--signal-warn-text)] text-xs">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>
              Transition bootstrap-sync active :{" "}
              <span className="font-mono">
                {status.bootstrap_transitions
                  .map((b) => `${b.model_id} (${b.phase})`)
                  .join(", ")}
              </span>
            </span>
          </div>
        )}

        {loadedModels.length === 0 ? (
          <div className="px-4 py-8 text-center text-xs text-[var(--text-muted)]">
            Aucun modèle chargé en VRAM actuellement — le chargement à la demande reste actif.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                  <th className="text-left px-4 py-2.5">Modèle</th>
                  <th className="text-left px-4 py-2.5">État</th>
                  <th className="text-right px-4 py-2.5">VRAM</th>
                  <th className="text-right px-4 py-2.5">Decode</th>
                  <th className="text-left px-4 py-2.5" title="Slots occupés en moyenne par passe de décodage">
                    Occupation
                  </th>
                  <th className="text-right px-4 py-2.5">Slots</th>
                  <th className="text-right px-4 py-2.5">Cible</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {loadedModels.map((m) => {
                  const lm = llamaMetrics[m.id];
                  // b13079 ne publie plus l'occupation du cache KV : on suit celle des slots.
                  const slots = m.llama_params?.parallel ?? 1;
                  const busySlots = lm?.busy_slots_per_decode ?? null;
                  const kvPct =
                    busySlots !== null && slots > 0 ? Math.min(100, (busySlots / slots) * 100) : null;
                  const tps = lm?.predicted_tokens_seconds ?? lm?.tokens_per_second ?? null;

                  return (
                    <tr
                      key={m.id}
                      className="hover:bg-[var(--bg-subtle)] transition-colors"
                    >
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-medium text-[var(--text-primary)]">
                            {m.id}
                          </span>
                          <SpeculativeBadge speculative={m.speculative} />
                          {lm?.speculative_acceptance_ratio !== null &&
                            lm?.speculative_acceptance_ratio !== undefined && (
                              <TechTag>
                                acc {formatPct(lm.speculative_acceptance_ratio)}
                              </TechTag>
                            )}
                        </div>
                      </td>
                      <td className="px-4 py-2.5">
                        <ModelStateBadge state={m.state} />
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {formatGb(m.vram_gb)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums font-medium text-[var(--text-primary)]">
                        {tps !== null ? `${tps.toFixed(1)} t/s` : "—"}
                      </td>
                      <td className="px-4 py-2.5 min-w-[140px]">
                        {kvPct !== null ? (
                          <div className="flex items-center gap-2.5 max-w-[160px]">
                            <div className="flex-1">
                              <ProgressBar
                                value={kvPct}
                                variant={
                                  kvPct > 85 ? "danger" : kvPct > 65 ? "warn" : "accent"
                                }
                                size="xs"
                                label={`Occupation des slots ${m.id}`}
                              />
                            </div>
                            <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)] w-8 text-right">
                              {kvPct.toFixed(0)}%
                            </span>
                          </div>
                        ) : (
                          <span className="font-mono text-[var(--text-faint)]">—</span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {lm?.requests_processing ?? m.active_requests ?? 0}
                        {lm?.requests_deferred ? (
                          <span className="text-[var(--signal-warn-text)]">
                            {" "}
                            (+{lm.requests_deferred})
                          </span>
                        ) : null}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-[11px] text-[var(--text-muted)]">
                        {m.node ? m.node : m.port ? `:${m.port}` : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
