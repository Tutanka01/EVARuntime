import { useMemo, type ReactNode } from "react";
import { TriangleAlert } from "lucide-react";
import { ChartCard, formatUnit, InfoHint, Meter, modelColor, ROLE, seriesColor, Swatch, TimeSeriesChart, timeSeriesTable, type ChartSeries, type UnitName } from "../../components/charts";
import { formatByteRate, formatBytes, formatDecimal, formatMb } from "../../lib/format";
import { throttleLabel } from "../../lib/labels";
import type { LiveDisk, LiveGpu, LiveHost, LiveSnapshot, Num } from "../../types/insights";
import { gpuName, isCluster, MEMORY_DANGER, MEMORY_WARN, usedMemory } from "./diagnosis";
import { SYNC } from "./ServiceCharts";
import { column, highest, measured, metricLine, peak, type Track } from "./useTelemetry";

// ── Courbes ───────────────────────────────────────────────────────────────────

interface GpuPlot {
  metric: string;
  title: string;
  unit: UnitName;
  definition: string;
  now: (gpu: LiveGpu) => Num;
  limit?: { metric: string; label: string };
  yMax?: number;
}

const GPU_PLOTS: GpuPlot[] = [
  {
    metric: "utilization_pct",
    title: "Utilisation du GPU",
    unit: "percent",
    yMax: 100,
    definition: "Part du temps où le GPU exécutait au moins un calcul. À 100 % il est toujours occupé, pas forcément à pleine puissance.",
    now: (g) => g.utilization_pct,
  },
  {
    metric: "temperature_c",
    title: "Température",
    unit: "celsius",
    definition: "Température de la puce. Au-delà de sa limite, le GPU ralentit pour se protéger.",
    now: (g) => g.temperature_c,
    limit: { metric: "temperature_limit_c", label: "Limite" },
  },
  {
    metric: "power_w",
    title: "Puissance",
    unit: "watts",
    definition: "Puissance électrique tirée par le GPU : le meilleur indice de son travail réel.",
    now: (g) => g.power_w,
    limit: { metric: "power_limit_w", label: "Limite" },
  },
  {
    metric: "clock_sm_mhz",
    title: "Fréquence de calcul",
    unit: "mhz",
    definition: "Fréquence des unités de calcul. Une baisse alors que l'utilisation reste haute signale un bridage.",
    now: (g) => g.clock_sm_mhz,
  },
];

const VRAM_PLOT: GpuPlot = {
  metric: "memory_used_mb",
  title: "Mémoire du GPU",
  unit: "megabytes",
  definition: "Mémoire dédiée occupée, tous programmes confondus.",
  now: (g) => g.memory_used_mb,
  limit: { metric: "memory_total_mb", label: "Total" },
};

function nowText(plot: GpuPlot, gpus: LiveGpu[], top: Num): string | undefined {
  const values = gpus.map(plot.now).filter((v): v is number => v !== null);
  if (values.length === 0) return undefined;
  const low = formatUnit(plot.unit, Math.min(...values));
  const high = formatUnit(plot.unit, Math.max(...values));
  if (values.length > 1) return low === high ? `${low} partout à l'instant.` : `De ${low} à ${high} à l'instant.`;
  return `${low} à l'instant${top !== null ? `, ${formatUnit(plot.unit, top)} au plus haut` : ""}.`;
}

function GpuCharts({ track, live }: { track: Track; live: LiveSnapshot }) {
  const { history, state, ts, stepMs, averaged } = track;
  const plots = useMemo(() => {
    const gpus = history?.gpus ?? [];
    const cluster = new Set(gpus.map((g) => g.node)).size > 1;
    // Mémoire unifiée : pas de courbe plutôt qu'une courbe vide.
    return [...GPU_PLOTS, VRAM_PLOT].flatMap((plot) => {
      const known = gpus.filter((g) => measured(column(g.metrics, plot.metric)));
      if (known.length === 0) return [];
      const alone = known.length === 1;
      const series = known.map<ChartSeries>((g, i) => {
        const base = { id: `${g.node}/${g.uuid}`, label: gpuName(g, cluster, gpus.length > 1), color: alone ? ROLE.primary : seriesColor(i) };
        return alone ? metricLine(base, g.metrics, plot.metric, averaged) : { ...base, data: column(g.metrics, plot.metric) };
      });
      const limits = plot.limit ? known.flatMap((g) => column(g.metrics, plot.limit!.metric).filter((v): v is number => v !== null).slice(-1)) : [];
      const thresholds = limits.length > 0 ? [{ value: Math.min(...limits), label: plot.limit!.label }] : [];
      const top = known.reduce<Num>((max, g) => {
        const p = peak(g.metrics, plot.metric);
        return p !== null && (max === null || p > max) ? p : max;
      }, null);
      return [{ plot, series, thresholds, top }];
    });
  }, [history, averaged]);

  if (history && plots.length === 0) return null;
  const cards = history ? plots : GPU_PLOTS.map((plot) => ({ plot, series: [], thresholds: [], top: null }));
  return cards.map(({ plot, series, thresholds, top }) => (
    <ChartCard
      key={plot.metric}
      title={plot.title}
      height="sm"
      subtitle={nowText(plot, live.gpus, top)}
      definition={plot.definition}
      state={state}
      legend={series.length > 1 ? series : []}
      csvName={`gpu-${plot.metric.replace(/_\w+$/, "")}`}
      table={() => timeSeriesTable(ts, series, plot.unit)}
    >
      <TimeSeriesChart ariaLabel={plot.title} ts={ts} stepMs={stepMs} series={series} unit={plot.unit} yMax={plot.yMax} thresholds={thresholds} syncGroup={SYNC} />
    </ChartCard>
  ));
}

function HostCharts({ track, live }: { track: Track; live: LiveSnapshot }) {
  const { history, state, ts, stepMs, averaged } = track;
  const { cpu, memory, total } = useMemo(() => {
    const hosts = history?.hosts ?? [];
    const alone = hosts.length === 1;
    const name = (node: string) => (alone ? "Processeur" : node);
    return {
      cpu: hosts
        .filter((h) => measured(column(h.metrics, "cpu_pct")))
        .map<ChartSeries>((h, i) =>
          alone
            ? metricLine({ id: h.node, label: name(h.node), color: ROLE.primary }, h.metrics, "cpu_pct", averaged)
            : { id: h.node, label: h.node, color: seriesColor(i), data: column(h.metrics, "cpu_pct") }
        ),
      memory: hosts
        .filter((h) => measured(column(h.metrics, "memory_available_bytes")))
        .map<ChartSeries>((h, i) => {
          const free = column(h.metrics, "memory_available_bytes");
          return {
            id: h.node,
            label: alone ? "Mémoire utilisée" : h.node,
            color: alone ? ROLE.primary : seriesColor(i),
            data: column(h.metrics, "memory_total_bytes").map((t, j) => (t !== null && (free[j] ?? null) !== null ? t - free[j]! : null)),
          };
        }),
      total: alone ? (column(hosts[0]!.metrics, "memory_total_bytes").filter((v): v is number => v !== null).at(-1) ?? null) : null,
    };
  }, [history, averaged]);

  const one = live.hosts.length === 1 ? live.hosts[0]! : null;
  const top = highest(memory.flatMap((m) => m.data));
  const busiest = highest((history?.hosts ?? []).map((h) => peak(h.metrics, "cpu_pct")));
  return (
    <>
      {(!history || cpu.length > 0) && (
        <ChartCard
          title="Processeur"
          height="sm"
          subtitle={
            busiest === null
              ? undefined
              : `${one && one.cpu_pct !== null ? `${formatDecimal(one.cpu_pct, 0)}\u00a0% à l'instant, ` : ""}${formatDecimal(busiest, 0)}\u00a0% au plus haut.`
          }
          definition="Occupation moyenne de tous les cœurs. Avec un modèle entièrement sur GPU, elle reste basse."
          state={state}
          legend={cpu.length > 1 ? cpu : []}
          csvName="processeur"
          table={() => timeSeriesTable(ts, cpu, "percent")}
        >
          <TimeSeriesChart ariaLabel="Occupation du processeur" ts={ts} stepMs={stepMs} series={cpu} unit="percent" yMax={100} syncGroup={SYNC} />
        </ChartCard>
      )}
      {(!history || memory.length > 0) && (
        <ChartCard
          title={one?.unified_memory ? "Mémoire unifiée" : "Mémoire de la machine"}
          height="sm"
          subtitle={top !== null ? `${formatBytes(top)} au plus haut.` : undefined}
          definition={one?.unified_memory ? UNIFIED : "Mémoire vive utilisée par tous les programmes, hors cache disque récupérable."}
          state={state}
          legend={memory.length > 1 ? memory : []}
          csvName="memoire"
          table={() => timeSeriesTable(ts, memory, "bytes")}
        >
          <TimeSeriesChart
            ariaLabel="Mémoire utilisée"
            ts={ts}
            stepMs={stepMs}
            series={memory}
            unit="bytes"
            yMax={total ?? undefined}
            thresholds={total !== null ? [{ value: total, label: "Total" }] : []}
            syncGroup={SYNC}
          />
        </ChartCard>
      )}
    </>
  );
}

// ── Occupation à l'instant ────────────────────────────────────────────────────

const UNIFIED = "Le processeur et le GPU partagent la même mémoire : les poids et le contexte des modèles y sont comptés. Il n'y a pas de mémoire GPU séparée, donc rien d'autre à surveiller.";

const DISK_ROLE: Record<string, string> = { models: "modèles", database: "base", logs: "journaux" };

/** Modèles, base et journaux partagent souvent un disque : une seule ligne alors. */
function volumes(disks: readonly LiveDisk[]) {
  const out: { total: number; free: number; roles: string[] }[] = [];
  for (const d of disks) {
    const role = DISK_ROLE[d.role] ?? d.role.replace(/^models-/, "modèles ");
    const same = out.find((v) => v.total === d.total_bytes && Math.abs(v.free - d.free_bytes) < d.total_bytes / 100);
    if (same) same.roles.push(role);
    else out.push({ total: d.total_bytes, free: d.free_bytes, roles: [role] });
  }
  return out;
}

function Processes({ gpus, showGpu }: { gpus: LiveGpu[]; showGpu: boolean }) {
  const rows = gpus.flatMap((g) => g.processes.map((p) => ({ ...p, gpu: g.index }))).sort((a, b) => (b.memory_mb ?? 0) - (a.memory_mb ?? 0));
  if (rows.length === 0) return <p className="text-xs text-[var(--text-muted)]">Aucun programme ne se sert du GPU.</p>;
  const foreign = rows.filter((p) => p.model_id === null);
  return (
    <>
      <ul className="space-y-1.5">
        {rows.map((p) => (
          <li key={`${p.gpu}:${p.pid}`} className="flex items-baseline justify-between gap-3 text-xs">
            <span className="flex min-w-0 items-center gap-2">
              {p.model_id !== null ? <Swatch color={modelColor(p.model_id)} /> : <TriangleAlert className="h-3 w-3 shrink-0 text-[var(--signal-warn-text)]" aria-hidden="true" />}
              <span className="truncate font-mono text-[var(--text-primary)]">{p.model_id ?? p.name}</span>
              <span className="shrink-0 text-[11px] text-[var(--text-muted)]">
                {p.model_id === null && "hors EVARuntime, "}
                {showGpu && `GPU ${p.gpu ?? "?"}, `}pid {p.pid}
              </span>
            </span>
            <span className="whitespace-nowrap tabular-nums text-[var(--text-secondary)]">{formatMb(p.memory_mb)}</span>
          </li>
        ))}
      </ul>
      {foreign.length > 0 && (
        <p className="mt-2 text-[11px] leading-relaxed text-[var(--signal-warn-text)]">
          {foreign.length === 1 ? "Un programme étranger occupe" : `${foreign.length} programmes étrangers occupent`} le GPU : sa mémoire et son calcul manquent aux modèles, et la gateway ne peut pas les libérer.
        </p>
      )}
    </>
  );
}

function Block({ title, hint, children }: { title: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <h4 className="mb-2 text-[11px] font-medium text-[var(--text-muted)]">
        {hint ? (
          <InfoHint label={title} trigger={title}>
            {hint}
          </InfoHint>
        ) : (
          title
        )}
      </h4>
      {children}
    </div>
  );
}

/** Mesures que le pilote ne publie pas, nommées une fois au lieu de tirets partout. */
function silent(gpus: LiveGpu[]): string[] {
  const missing = (pick: (g: LiveGpu) => Num) => gpus.every((g) => pick(g) === null);
  return [
    missing((g) => g.memory_total_mb) && "mémoire dédiée",
    missing((g) => g.power_limit_w) && "limite de puissance",
    missing((g) => g.temperature_limit_c) && "limite de température",
  ].filter((s): s is string => Boolean(s));
}

function NodeCard({ host, gpus, cluster }: { host: LiveHost; gpus: LiveGpu[]; cluster: boolean }) {
  const used = usedMemory(host);
  const total = host.memory_total_bytes;
  const dedicated = gpus.filter((g) => g.memory_total_mb !== null && g.memory_used_mb !== null);
  const throttles = [...new Set(gpus.flatMap((g) => g.throttle_reasons))].map(throttleLabel);
  const absent = gpus.length > 0 ? silent(gpus) : [];
  const names = [...new Set(gpus.map((g) => g.name))].map((n) => {
    const count = gpus.filter((g) => g.name === n).length;
    return count > 1 ? `${count} × ${n}` : n;
  });
  const swapping = host.swap_used_bytes !== null && host.swap_total_bytes ? host.swap_used_bytes / host.swap_total_bytes : 0;
  const rate = (a: Num, b: Num) => (a === null && b === null ? null : [a, b]);
  const network = rate(host.network_rx_bps, host.network_tx_bps);
  const io = rate(host.disk_read_bps, host.disk_write_bps);

  return (
    <article className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <h3 className="flex flex-wrap items-baseline gap-x-2 text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">
        {cluster ? <span className="font-mono text-xs">{host.node}</span> : "Occupation à l'instant"}
        <span className="text-[11px] font-normal text-[var(--text-muted)]">{names.join(", ") || "aucun GPU mesuré"}</span>
      </h3>
      <div className="mt-3.5 grid gap-x-8 gap-y-5 md:grid-cols-2 xl:grid-cols-3">
        <div className="min-w-0 space-y-3.5">
          <Meter
            label={host.unified_memory ? "Mémoire unifiée" : "Mémoire vive"}
            value={used}
            max={total}
            unit="bytes"
            warn={total ? total * MEMORY_WARN : undefined}
            danger={total ? total * MEMORY_DANGER : undefined}
            definition={host.unified_memory ? UNIFIED : "Mémoire vive utilisée par tous les programmes, hors cache disque récupérable."}
            detail={
              host.swap_used_bytes === null || !host.swap_total_bytes
                ? undefined
                : `Swap : ${formatBytes(host.swap_used_bytes)} sur ${formatBytes(host.swap_total_bytes)}${swapping > 0.5 ? ", la mémoire a déjà débordé" : ""}`
            }
          />
          {dedicated.map((g) => (
            <Meter key={g.uuid} label={`Mémoire ${gpuName(g, false, gpus.length > 1)}`} value={g.memory_used_mb} max={g.memory_total_mb} unit="megabytes" />
          ))}
          {volumes(host.disks).map((v) => (
            <Meter
              key={v.roles.join()}
              label={`Disque ${v.roles.join(", ")}`}
              value={v.total - v.free}
              max={v.total}
              unit="bytes"
              warn={v.total * 0.9}
              danger={v.total * 0.95}
              detail={`${formatBytes(v.free)} libres`}
            />
          ))}
        </div>
        {gpus.length > 0 && (
          <Block
            title="Qui occupe le GPU"
            hint="Programmes qui ont réservé de la mémoire GPU, d'après le pilote. Ceux d'EVARuntime portent le nom de leur modèle."
          >
            <Processes gpus={gpus} showGpu={gpus.length > 1} />
          </Block>
        )}
        <Block title="Activité">
          <dl className="space-y-1.5 text-xs [&>div]:flex [&>div]:items-baseline [&>div]:justify-between [&>div]:gap-3 [&_dd]:text-right [&_dd]:tabular-nums [&_dd]:text-[var(--text-primary)] [&_dt]:text-[var(--text-secondary)]">
            {cluster && host.cpu_pct !== null && (
              <div>
                <dt>Processeur</dt>
                <dd>{formatDecimal(host.cpu_pct, 0)}&nbsp;%</dd>
              </div>
            )}
            {host.load_1m !== null && (
              <div>
                <dt>
                  <InfoHint label="Charge" trigger="Charge">
                    Tâches qui veulent le processeur, en moyenne sur 1, 5 et 15 minutes. Au-delà du nombre de cœurs ({host.cores ?? "?"}), elles se gênent.
                  </InfoHint>
                </dt>
                <dd>{[host.load_1m, host.load_5m, host.load_15m].map((v) => formatDecimal(v, 1, 1)).join(" · ")}</dd>
              </div>
            )}
            {network && (
              <div>
                <dt>Réseau, reçu et envoyé</dt>
                <dd>{network.map(formatByteRate).join(" · ")}</dd>
              </div>
            )}
            {io && (
              <div>
                <dt>Disque, lu et écrit</dt>
                <dd>{io.map(formatByteRate).join(" · ")}</dd>
              </div>
            )}
            {gpus.length > 0 && (
              <div>
                <dt>Bridage du GPU</dt>
                <dd>{throttles.length > 0 ? throttles.map((t) => t.label).join(", ") : "aucun"}</dd>
              </div>
            )}
          </dl>
          {absent.length > 0 && (
            <p className="mt-2.5 text-[11px] leading-relaxed text-[var(--text-muted)]">
              Non publié par ce GPU : {absent.join(", ")}.
            </p>
          )}
        </Block>
      </div>
    </article>
  );
}

export function MachineSection({ live, track }: { live: LiveSnapshot; track: Track }) {
  const cluster = isCluster(live);
  // Sans relevé, un hôte n'a que son nom : aucune carte à montrer.
  const hosts = live.hosts.filter((h) => h.memory_total_bytes !== null || h.cpu_pct !== null || h.disks.length > 0 || live.gpus.some((g) => g.node === h.node));
  return (
    <div className="space-y-4">
      {hosts.map((h) => (
        <NodeCard key={h.node} host={h} gpus={live.gpus.filter((g) => g.node === h.node)} cluster={cluster} />
      ))}
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        <GpuCharts track={track} live={live} />
        <HostCharts track={track} live={live} />
      </div>
    </div>
  );
}
