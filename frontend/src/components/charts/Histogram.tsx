import { useMemo } from "react";
import type { HistogramBin, Num, Percentiles } from "../../types/insights";
import { formatExactInt, formatPct } from "../../lib/format";
import { ChartTooltip } from "./ChartTooltip";
import { HEIGHT_CLASS, useChartContext, type PlotHeight } from "./context";
import { useCursor } from "./cursor";
import { ROLE, type ChartColor } from "./palette";
import { barPath, valueScale } from "./scale";
import type { ChartTable } from "./table";
import { resolveUnit, UNITS, type Unit, type UnitName } from "./units";
import { useSize } from "./useSize";

export interface HistogramProps {
  ariaLabel: string;
  /** Classes de l'API, de largeur variable ; `to: null` = dernière classe ouverte. */
  bins: readonly HistogramBin[];
  /** Unité de la grandeur mesurée (abscisse), pas des effectifs. */
  unit: UnitName | Unit;
  /** Ce qu'on compte ; « requêtes » par défaut. */
  countUnit?: Unit;
  /** Traits nommés : p50, p95, limite… */
  marks?: readonly { label: string; value: Num }[];
  color?: ChartColor;
  height?: PlotHeight;
}

const RIGHT = 10;
const CHAR = 5.6;

/** Traits p50 et p95 d'un `Percentiles` du contrat. */
export const percentileMarks = (p: Percentiles): { label: string; value: Num }[] => [
  { label: "p50", value: p.p50 },
  { label: "p95", value: p.p95 },
];

/** Répartition : colonnes de même largeur, classes nommées par leurs bornes. */
export function Histogram({
  ariaLabel,
  bins,
  unit: unitProp,
  countUnit = UNITS.requests,
  marks = [],
  color = ROLE.primary,
  height,
}: HistogramProps) {
  const context = useChartContext();
  const [ref, { width, height: total }] = useSize<HTMLDivElement>();
  const unit = resolveUnit(unitProp);
  const sum = useMemo(() => bins.reduce((acc, b) => acc + b.count, 0), [bins]);
  const scale = useMemo(
    () => valueScale(Math.max(0, ...bins.map((b) => b.count)), UNITS.count, total > 0 && total < 160 ? 2 : 4),
    [bins, total]
  );

  const left = Math.max(30, 10 + CHAR * Math.max(...scale.ticks.map((t) => t.text.length)));
  const plotWidth = Math.max(0, width - left - RIGHT);
  const slot = bins.length > 0 ? plotWidth / bins.length : 0;

  // Position d'une valeur : dans sa classe, au prorata. La classe ouverte n'a pas
  // de borne haute : le trait y est placé au milieu, sa valeur est écrite.
  const xOf = (value: number): number | null => {
    if (!Number.isFinite(value)) return null;
    const i = bins.findIndex((b, idx) =>
      value >= b.from && (b.to === null || (idx === bins.length - 1 ? value <= b.to : value < b.to))
    );
    const bin = bins[i];
    if (!bin) return null;
    return left + slot * (i + (bin.to === null ? 0.5 : (value - bin.from) / (bin.to - bin.from || 1)));
  };

  // Étiquettes sur autant de rangs que nécessaire : deux percentiles proches restent lisibles.
  const ends: number[] = [];
  // Rang croissant avec la valeur : aucun trait ne traverse l'étiquette d'un autre.
  const placed = [...marks].sort((a, b) => (a.value ?? 0) - (b.value ?? 0)).flatMap((m) => {
    const x = m.value === null ? null : xOf(m.value);
    if (x === null || m.value === null) return [];
    const text = `${m.label} · ${unit.format(m.value)}`;
    const w = text.length * CHAR + 10;
    const flip = x + w > width;
    const from = flip ? x - w : x;
    let row = ends.findIndex((end) => from > end);
    if (row < 0) row = ends.length;
    ends[row] = from + w;
    return [{ ...m, x, text, flip, row }];
  });
  const top = 14 + Math.max(0, ends.length) * 13;
  const plotHeight = Math.max(0, total - top - 22);
  const py = (v: number) => top + plotHeight * (1 - v / (scale.max || 1));
  const ready = plotWidth > 0 && plotHeight > 0;

  const { cursor, props } = useCursor({
    count: bins.length,
    indexAt: (mx) => (slot === 0 || mx < left || mx > width ? null : Math.min(bins.length - 1, Math.floor((mx - left) / slot))),
  });
  const { index, own, pointerY } = cursor;

  const name = (b: HistogramBin) =>
    b.to === null ? `${unit.format(b.from)} et plus` : `${unit.format(b.from)} – ${unit.format(b.to)}`;
  const share = (n: number) => (sum > 0 ? formatPct(n / sum) : "—");
  const cumulated = (i: number) => bins.slice(0, i + 1).reduce((acc, b) => acc + b.count, 0);
  const current = index === null ? undefined : bins[index];

  // Bornes écrites une fois sur n, selon la plus longue.
  const edges = [...bins.map((b) => b.from), ...(bins.at(-1)?.to != null ? [bins.at(-1)!.to!] : [])];
  const edgeText = edges.map((e, i) => (i === edges.length - 1 && bins.at(-1)?.to === null ? `≥ ${unit.format(e)}` : unit.format(e)));
  const every = Math.max(1, Math.ceil((Math.max(1, ...edgeText.map((t) => t.length)) * CHAR + 10) / (slot || 1)));
  // La dernière borne, calée au bord droit, déborde vers la gauche : sa voisine s'efface.
  const lastShown = (edges.length - 1) % every === 0;
  const lastWidth = (edgeText.at(-1)?.length ?? 0) * CHAR;
  const lastLeft = Math.min(left + slot * (edges.length - 1) - lastWidth / 2, width - lastWidth);
  const hitsLast = (i: number) =>
    lastShown && i > 0 && i < edges.length - 1 && left + slot * i + (edgeText[i]!.length * CHAR) / 2 + 6 > lastLeft;

  return (
    <div
      ref={ref}
      {...props}
      aria-label={ariaLabel}
      aria-valuetext={
        current && index !== null
          ? `${name(current)} : ${countUnit.format(current.count)}, ${share(current.count)}, cumul ${share(cumulated(index))}`
          : "Flèches gauche et droite pour lire les classes"
      }
      className={`eva-plot relative w-full min-w-0 rounded-sm select-none ${HEIGHT_CLASS[height ?? context.height]}`}
    >
      {ready && (
        <svg width={width} height={total} aria-hidden="true" className="eva-appear absolute inset-0 overflow-visible">
          <g className="fill-[var(--text-muted)] text-[10px] tabular-nums">
            {scale.ticks.map((t) => (
              <g key={t.value}>
                <path d={`M${left} ${Math.round(py(t.value)) + 0.5}H${width - RIGHT}`} stroke="var(--plot-grid)" />
                <text x={left - 7} y={py(t.value)} dy="0.32em" textAnchor="end">
                  {t.text}
                </text>
              </g>
            ))}
            {scale.label && (
              <text x="0" y="9">
                {scale.label}
              </text>
            )}
            {edges.map((_, i) =>
              i % every !== 0 || hitsLast(i) || (i > edges.length - 1 - every / 2 && i !== edges.length - 1) ? null : (
                <text
                  key={i}
                  x={left + slot * i}
                  y={total - 6}
                  textAnchor={i === 0 ? "start" : left + slot * i + (edgeText[i]!.length * CHAR) / 2 > width ? "end" : "middle"}
                >
                  {edgeText[i]}
                </text>
              )
            )}
          </g>
          {index !== null && (
            <rect x={left + slot * index} y={top} width={slot} height={plotHeight} fill="var(--text-primary)" fillOpacity="0.05" />
          )}
          <path
            d={bins
              .map((b, i) => {
                const h = Math.max(b.count > 0 ? 1.5 : 0, top + plotHeight - py(b.count));
                const w = Math.max(1, slot - Math.max(2, Math.min(slot * 0.18, 10)));
                return barPath(left + slot * i + (slot - w) / 2, top + plotHeight - h, w, h, true);
              })
              .join("")}
            fill={color}
          />
          {placed.map((m, i) => (
            <g key={`${m.label}-${i}`}>
              {/* Liseré de surface : le trait reste lisible par-dessus une barre. */}
              <path d={`M${Math.round(m.x) + 0.5} ${top}V${top + plotHeight}`} stroke="var(--bg-surface)" strokeWidth="4.5" strokeOpacity="0.85" />
              <path d={`M${Math.round(m.x) + 0.5} ${10 + m.row * 13}V${top + plotHeight}`} stroke="var(--text-secondary)" strokeWidth="1.5" strokeDasharray="6 4" />
              <text
                x={m.flip ? m.x - 5 : m.x + 5}
                y={10 + m.row * 13}
                dy="0.32em"
                textAnchor={m.flip ? "end" : "start"}
                className="eva-halo fill-[var(--text-primary)] text-[10px] font-medium"
              >
                {m.text}
              </text>
            </g>
          ))}
        </svg>
      )}
      {ready && own && current && index !== null && (
        <ChartTooltip
          x={left + slot * (index + 0.5)}
          y={pointerY ?? top + plotHeight / 2}
          title={name(current)}
          rows={[
            { label: "Effectif", value: countUnit.format(current.count), color, shape: "rect" },
            { label: "Part", value: share(current.count), secondary: true },
            { label: "Jusqu'à cette classe", value: share(cumulated(index)), secondary: true },
          ]}
        />
      )}
    </div>
  );
}

export function histogramTable(bins: readonly HistogramBin[], unit: UnitName | Unit, label: string): ChartTable {
  const u = resolveUnit(unit);
  const sum = bins.reduce((acc, b) => acc + b.count, 0);
  let running = 0;
  return {
    columns: [{ label }, { label: "Effectif", format: (v) => formatExactInt(Number(v)) }, { label: "Part", unit: "ratio" }, { label: "Cumul", unit: "ratio" }],
    rows: bins.map((b) => {
      running += b.count;
      return [
        b.to === null ? `${u.format(b.from)} et plus` : `${u.format(b.from)} – ${u.format(b.to)}`,
        b.count,
        sum > 0 ? b.count / sum : null,
        sum > 0 ? running / sum : null,
      ];
    }),
  };
}
