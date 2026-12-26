import { useMemo } from "react";
import { formatDecimal, formatInstant, formatMs } from "../../lib/format";
import type { ChartMarker } from "./Cartesian";
import { ChartTooltip } from "./ChartTooltip";
import { useCursor } from "./cursor";
import { ROLE, type ChartColor } from "./palette";
import { timeTicks } from "./scale";
import type { ChartTable } from "./table";
import { useSize } from "./useSize";

export interface Lane {
  id: string;
  label: string;
  color?: ChartColor;
  /** [début, fin] en epoch ms, croissants et sans recouvrement. */
  segments: readonly (readonly [number, number])[];
  /** Incidents propres à cette ligne (crash, éviction). */
  markers?: readonly ChartMarker[];
}

interface SwimlaneProps {
  lanes: readonly Lane[];
  from: number;
  to: number;
  ariaLabel: string;
  /** Ce que veut dire un segment : « en mémoire ». */
  activeLabel: string;
  syncGroup?: string;
}

const ROW = 30;
const LABEL = 15;
const AXIS = 20;
const READS = 240;

const covered = (lane: Lane, from: number, to: number) =>
  lane.segments.reduce((acc, [a, b]) => acc + Math.max(0, Math.min(b, to) - Math.max(a, from)), 0);

// En dessous de cette largeur moyenne, des segments distincts se toucheraient à l'écran.
const DENSE_PX = 12;
const BIN_PX = 4;

/**
 * Ligne trop hachée pour la largeur : taux de présence par tranche de quelques
 * pixels. La largeur minimale d'un segment la ferait sinon paraître pleine.
 */
function densityBins(lane: Lane, from: number, to: number, width: number): { x: number; w: number; share: number }[] {
  if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from || width <= 0) return [];
  const count = Math.max(1, Math.floor(width / BIN_PX));
  const size = (to - from) / count;
  const present = Array.from({ length: count }, () => 0);
  for (const [a, b] of lane.segments) {
    const start = Math.max(a, from);
    const end = Math.min(b, to);
    if (end <= start) continue;
    for (let i = Math.floor((start - from) / size); i < count && from + i * size < end; i++) {
      present[i] = present[i]! + Math.min(end, from + (i + 1) * size) - Math.max(start, from + i * size);
    }
  }
  const bins: { x: number; w: number; share: number }[] = [];
  const step = width / count;
  present.forEach((ms, i) => {
    const share = Math.ceil((ms / size) * 5 - 0.05) / 5;
    const last = bins[bins.length - 1];
    if (share <= 0) return;
    if (last && last.share === share && Math.abs(last.x + last.w - i * step) < 0.01) last.w += step;
    else bins.push({ x: i * step, w: step, share });
  });
  return bins;
}

/** Une ligne par modèle, un segment par période de présence, sur le même axe de temps. */
export function Swimlane({ lanes, from, to, ariaLabel, activeLabel, syncGroup }: SwimlaneProps) {
  const [ref, { width }] = useSize<HTMLDivElement>();
  const validSpan = Number.isFinite(from) && Number.isFinite(to) && to > from;
  const span = validSpan ? to - from : 1;
  const px = (t: number) => ((t - from) / span) * width;
  const height = lanes.length * (ROW + LABEL) + AXIS;
  // Le curseur avance par pas fixes : les segments n'ont pas de grille commune.
  const at = (i: number) => from + ((i + 0.5) / READS) * span;
  const { cursor, props } = useCursor({
    count: validSpan ? READS : 0,
    indexAt: (x) => (!validSpan || width === 0 ? null : Math.min(READS - 1, Math.max(0, Math.floor((x / width) * READS)))),
    group: syncGroup,
    toShared: at,
    fromShared: (t) => (!validSpan || t < from || t > to ? null : Math.min(READS - 1, Math.floor(((t - from) / span) * READS))),
  });
  const { index, own, pointerY } = cursor;
  const t = index === null ? null : at(index);

  const states = useMemo(
    () =>
      t === null
        ? []
        : lanes.map((lane) => {
            const segment = lane.segments.find(([a, b]) => t >= a && t < b);
            return { lane, segment };
          }),
    [lanes, t]
  );
  const describe = (s: (typeof states)[number]) =>
    s.segment ? `${activeLabel} depuis ${formatMs((t ?? 0) - s.segment[0])}` : "absent";
  const near = t === null ? [] : lanes.flatMap((l) => (l.markers ?? []).filter((m) => Math.abs(m.at - t) <= span / READS));

  return (
    <div
      ref={ref}
      {...props}
      aria-label={ariaLabel}
      aria-valuetext={
        t === null ? "Flèches gauche et droite pour lire" : [formatInstant(t), ...states.map((s) => `${s.lane.label} ${describe(s)}`)].join(", ")
      }
      className="eva-plot relative w-full min-w-0 rounded-sm select-none"
    >
      <svg width="100%" height={height} className="eva-appear block overflow-visible" aria-hidden="true">
        {width > 0 && validSpan && (
          <>
            {timeTicks(from, to, Math.max(2, Math.floor(width / 56))).map((tick) => {
              const half = tick.text.length * 2.8;
              return (
                <g key={tick.t} className="fill-[var(--text-muted)] text-[10px] tabular-nums">
                  <path d={`M${Math.round(px(tick.t)) + 0.5} 0V${height - AXIS}`} stroke="var(--plot-grid)" />
                  <text x={Math.min(width - half, Math.max(half, px(tick.t)))} y={height - 5} textAnchor="middle">
                    {tick.text}
                  </text>
                </g>
              );
            })}
            {lanes.map((lane, row) => {
              const y = row * (ROW + LABEL) + LABEL + 3;
              return (
                <g key={lane.id}>
                  <text x="0" y={y - 6} className="eva-halo fill-[var(--text-primary)] font-mono text-[11px] font-medium">
                    {lane.label}
                  </text>
                  <text x={width} y={y - 6} textAnchor="end" className="eva-halo fill-[var(--text-muted)] text-[10px] tabular-nums">
                    {formatDecimal((covered(lane, from, to) / span) * 100, 0)}&nbsp;% du temps
                  </text>
                  <rect x="0" y={y} width={width} height="16" rx="4" fill="var(--series-track)" fillOpacity="0.55" />
                  {width / lane.segments.length < DENSE_PX
                    ? densityBins(lane, from, to, width).map((bin) => (
                        <rect key={bin.x} x={bin.x} y={y} width={bin.w} height="16" fill={lane.color ?? ROLE.primary} fillOpacity={0.15 + 0.85 * bin.share} />
                      ))
                    : lane.segments.map(([a, b], segIdx) => {
                    const x = Math.max(0, px(a));
                    const w = Math.max(2, Math.min(width, px(b)) - x);
                    return b <= from || a >= to ? null : (
                      <rect key={`${a}-${segIdx}`} x={x} y={y} width={w} height="16" rx={Math.min(4, w / 2)} fill={lane.color ?? ROLE.primary} />
                    );
                  })}
                  {(lane.markers ?? []).map((m, i) =>
                    m.at < from || m.at > to ? null : (
                      <path
                        key={i}
                        d={`M${px(m.at) - 5} ${y + 3}h10l-5 9.5z`}
                        fill={m.tone === "danger" ? "var(--signal-danger)" : "var(--signal-warn)"}
                        stroke="var(--bg-surface)"
                        strokeWidth="2"
                        paintOrder="stroke"
                      />
                    )
                  )}
                </g>
              );
            })}
            {t !== null && <path d={`M${px(t)} 0V${height - AXIS}`} stroke="var(--text-muted)" strokeOpacity={own ? 0.9 : 0.5} />}
          </>
        )}
      </svg>
      {width > 0 && validSpan && t !== null && own && (
        <ChartTooltip
          x={px(t)}
          y={pointerY ?? height / 2}
          title={formatInstant(t)}
          rows={states.map((s) => ({ label: s.lane.label, value: describe(s), color: s.segment ? (s.lane.color ?? ROLE.primary) : "var(--series-track)", shape: "rect" as const }))}
          note={near.length > 0 ? near.map((m, i) => <div key={i}>{m.label}</div>) : null}
        />
      )}
    </div>
  );
}

export function swimlaneTable(lanes: readonly Lane[]): ChartTable {
  return {
    columns: [
      { label: "Ligne" },
      { label: "Début", format: (v) => formatInstant(Number(v)), csv: (v) => new Date(Number(v)).toISOString() },
      { label: "Fin", format: (v) => formatInstant(Number(v)), csv: (v) => new Date(Number(v)).toISOString() },
      { label: "Durée", unit: "ms" },
    ],
    rows: lanes.flatMap((l) => l.segments.map(([a, b]) => [l.label, a, b, b - a])),
  };
}
