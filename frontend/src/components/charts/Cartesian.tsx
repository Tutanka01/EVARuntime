import { useMemo, type ReactNode } from "react";
import type { Num } from "../../types/insights";
import type { BadgeTone } from "../Badge";
import { ChartTooltip, type TooltipRow } from "./ChartTooltip";
import { HEIGHT_CLASS, useChartContext, type PlotHeight } from "./context";
import { useCursor } from "./cursor";
import { STATUS, type ChartColor } from "./palette";
import {
  areaPath,
  barPath,
  isolatedPoints,
  linePath,
  segments,
  valueScale,
  type Point,
} from "./scale";
import type { SwatchShape } from "./Swatch";
import { formatUnit, resolveUnit, type Unit, type UnitName } from "./units";
import { useSize } from "./useSize";

export interface ChartSeries {
  id: string;
  label: string;
  color: ChartColor;
  /** Une valeur par abscisse ; null = non mesuré, dessiné comme un trou. */
  data: readonly Num[];
  /** `area` et `bar` s'empilent dans l'ordre donné ; `line` se superpose. */
  kind?: "line" | "area" | "bar";
  /** Comparaison (période précédente, estimation) : trait pointillé. */
  dashed?: boolean;
  /** Dispersion autour de la courbe : p50–p95, moyenne–max, p10–p90. */
  band?: { low: readonly Num[]; high: readonly Num[]; label: string };
}

/** Seuil horizontal nommé (limite, objectif). */
export interface Threshold {
  value: number;
  label: string;
}

/** Repère vertical : événement daté ou valeur remarquable de l'axe horizontal. */
export interface ChartMarker {
  at: number;
  label: string;
  /** Libellé écrit sur le tracé, quand `label` est long. */
  short?: string;
  tone?: BadgeTone;
}

export interface XTick {
  at: number;
  text: string;
  major?: boolean;
}

interface CartesianProps {
  ariaLabel: string;
  x: readonly number[];
  domain: [number, number];
  /** Abscisse du point ou du milieu de la barre `i`. */
  center: (i: number) => number;
  /** Largeur d'un intervalle, dans l'unité de l'axe. */
  band: number;
  xTicks: (maxCount: number) => XTick[];
  xLabel?: string;
  indexAt: (value: number) => number;
  title: (i: number) => string;
  note?: (i: number) => ReactNode;
  /** Repères lus avec l'intervalle `i`. */
  markersAt: (i: number) => ChartMarker[];
  series: readonly ChartSeries[];
  unit: UnitName | Unit;
  /** Impose le haut de l'axe (nombre de slots, 100 %). */
  yMax?: number;
  thresholds?: readonly Threshold[];
  markers?: readonly ChartMarker[];
  height?: PlotHeight;
  dots?: boolean;
  totalLabel?: string;
  extraRows?: (i: number) => TooltipRow[];
  onSelect?: (i: number) => void;
  syncGroup?: string;
}

const RIGHT = 10;
const TOP = 22;
// Largeur moyenne d'un caractère à 10 px : évite de mesurer chaque libellé.
const CHAR = 5.6;
// Place du rappel de trait devant l'étiquette d'un seuil déportée.
const RECALL = 22;

const MARKER_COLOR: Record<BadgeTone, ChartColor> = {
  neutral: "var(--text-muted)",
  accent: "var(--accent)",
  ok: STATUS.ok,
  info: STATUS.info,
  warn: STATUS.warn,
  danger: STATUS.danger,
};

/** Forme et couleur : la gravité d'un repère ne tient pas à la seule teinte. */
function MarkerGlyph({ x, y, tone }: { x: number; y: number; tone: BadgeTone }) {
  const fill = MARKER_COLOR[tone];
  if (tone === "danger") return <path d={`M${x - 4.5} ${y - 4}H${x + 4.5}L${x} ${y + 4}Z`} fill={fill} />;
  if (tone === "warn") return <path d={`M${x} ${y - 4.5}L${x + 4.5} ${y}L${x} ${y + 4.5}L${x - 4.5} ${y}Z`} fill={fill} />;
  return <circle cx={x} cy={y} r="3" fill={fill} />;
}

interface Stacked {
  series: ChartSeries;
  low: Num[];
  high: Num[];
}

const isFiniteNum = (v: Num | undefined): v is number => typeof v === "number" && Number.isFinite(v);

/** Empile aires et barres ; une mesure absente ne coupe la pile que si toutes manquent. */
function stack(series: readonly ChartSeries[], count: number): Stacked[] {
  const base = Array.from({ length: count }, () => 0);
  return series.map((s) => {
    const low: Num[] = [];
    const high: Num[] = [];
    for (let i = 0; i < count; i++) {
      if (series.every((other) => !isFiniteNum(other.data[i]))) {
        low.push(null);
        high.push(null);
        continue;
      }
      const v = s.data[i];
      low.push(base[i]!);
      base[i] = base[i]! + (isFiniteNum(v) ? v : 0);
      high.push(base[i]!);
    }
    return { series: s, low, high };
  });
}

const maxOf = (values: readonly Num[], from = 0, limit = values.length): number => {
  let max = from;
  const end = Math.min(values.length, limit);
  for (let i = 0; i < end; i++) {
    const v = values[i];
    if (isFiniteNum(v) && v > max) max = v;
  }
  return max;
};

export const swatchShape = (s: Pick<ChartSeries, "kind" | "dashed">): SwatchShape =>
  s.kind === "bar" || s.kind === "area" ? "rect" : s.dashed ? "dash" : "line";

/** Repère cartésien commun à TimeSeriesChart et CurveChart ; non exporté par l'index. */
export function Cartesian({
  ariaLabel,
  x,
  domain,
  center,
  band,
  xTicks,
  xLabel,
  indexAt,
  title,
  note,
  markersAt,
  series,
  unit: unitProp,
  yMax,
  thresholds = [],
  markers = [],
  height,
  dots = false,
  totalLabel,
  extraRows,
  onSelect,
  syncGroup,
}: CartesianProps) {
  const context = useChartContext();
  const { hidden, highlight } = context;
  const [ref, { width, height: total }] = useSize<HTMLDivElement>();
  const unit = resolveUnit(unitProp);
  const count = x.length;

  const visible = useMemo(() => series.filter((s) => !hidden.has(s.id)), [series, hidden]);

  const data = useMemo(() => {
    const areas = stack(visible.filter((s) => s.kind === "area"), count);
    const bars = stack(visible.filter((s) => s.kind === "bar"), count);
    const lines = visible.filter((s) => (s.kind ?? "line") === "line");
    let max = 0;
    for (const s of [...areas, ...bars]) max = maxOf(s.high, max, count);
    for (const s of lines) {
      max = maxOf(s.data, max, count);
      if (s.band) max = maxOf(s.band.high, max, count);
    }
    const empty =
      count === 0 ||
      !visible.some((s) => {
        const end = Math.min(s.data.length, count);
        for (let i = 0; i < end; i++) if (isFiniteNum(s.data[i])) return true;
        return false;
      });
    return { areas, bars, lines, max, empty };
  }, [visible, count]);

  // Un seuil très au-dessus des mesures les écraserait : il est alors annoncé hors échelle.
  const safeYMax = yMax !== undefined && Number.isFinite(yMax) ? yMax : 0;
  const validThresholds = thresholds.filter((t) => Number.isFinite(t.value));
  const inScale = validThresholds.filter((t) => t.value <= Math.max(data.max * 3, safeYMax) || data.max === 0);
  const offScale = validThresholds.filter((t) => !inScale.includes(t));
  const rawMax = Math.max(safeYMax, data.max, ...inScale.map((t) => t.value));
  const paddedThresholds = inScale.map((t) =>
    unit.ceiling !== undefined && rawMax <= unit.ceiling ? Math.min(unit.ceiling, t.value * 1.02) : t.value * 1.02
  );
  const wantedMax = Math.max(safeYMax, data.max, ...paddedThresholds);
  const scale = useMemo(
    () => valueScale(wantedMax, unit, total > 0 && total < 130 ? 2 : total > 250 ? 5 : 4),
    [wantedMax, unit, total]
  );

  const bottom = xLabel ? 36 : 22;
  const left = Math.max(30, 10 + CHAR * Math.max(...scale.ticks.map((t) => t.text.length)));
  const plotWidth = Math.max(0, width - left - RIGHT);
  const plotHeight = Math.max(0, total - TOP - bottom);
  const span = domain[1] - domain[0] || 1;
  const px = (value: number) => left + ((value - domain[0]) / span) * plotWidth;
  const py = (value: number) => TOP + plotHeight * (1 - value / (scale.max || 1));
  const cx = (i: number) => px(center(i));
  const ready = plotWidth > 0 && plotHeight > 0;

  const { cursor, props } = useCursor({
    count,
    indexAt: (mx) => {
      if (count === 0 || mx < left - 12 || mx > width) return null;
      return Math.min(count - 1, Math.max(0, indexAt(domain[0] + ((mx - left) / (plotWidth || 1)) * span)));
    },
    group: syncGroup,
    toShared: center,
    fromShared: (at) => (count === 0 || at < domain[0] || at > domain[1] ? null : indexAt(at)),
    onSelect,
  });

  // Recalculé seulement quand données ou taille changent, jamais au survol.
  const shapes = useMemo(() => {
    if (!ready) return null;
    const point = (i: number, value: number): Point => ({ x: cx(i), y: py(value) });
    const bandPx = (band / span) * plotWidth;
    const gap = bandPx > 12 ? Math.max(2, bandPx * 0.22) : bandPx > 5 ? 2 : bandPx > 2.5 ? 1 : 0;
    const barWidth = Math.min(24, Math.max(1, bandPx - gap));
    const topmost = Array.from({ length: count }, (_, i) => {
      for (let s = data.bars.length - 1; s >= 0; s--) {
        const v = data.bars[s]!.series.data[i];
        if (isFiniteNum(v) && v > 0) return s;
      }
      return -1;
    });
    const voids: [number, number][] = [];
    if (!data.empty && visible.length > 0) {
      for (let i = 0; i < count; i++) {
        if (!visible.every((s) => !isFiniteNum(s.data[i]))) continue;
        const from = i;
        while (i + 1 < count && visible.every((s) => !isFiniteNum(s.data[i + 1]))) i += 1;
        voids.push([cx(from) - bandPx / 2, cx(i) + bandPx / 2]);
      }
    }
    return {
      voids,
      bars: data.bars.map((b, order) => ({
        id: b.series.id,
        color: b.series.color,
        d: b.high
          .map((high, i) => {
            const low = b.low[i] ?? null;
            if (!isFiniteNum(high) || !isFiniteNum(low) || high <= low) return "";
            const y = py(high);
            const full = py(low) - y;
            // Filet de surface entre deux segments, sans jamais effacer une petite valeur.
            const trimmed = low > 0 && full > 3 ? full - 1.5 : Math.max(full, 1);
            return barPath(cx(i) - barWidth / 2, y, barWidth, trimmed, topmost[i] === order);
          })
          .join(""),
      })),
      areas: data.areas.map((a) => {
        const upper = segments(a.high, point);
        return {
          id: a.series.id,
          color: a.series.color,
          fill: areaPath(upper, segments(a.low, point)),
          line: linePath(upper),
          points: isolatedPoints(upper),
        };
      }),
      lines: data.lines.map((s) => {
        const slice = s.data.length > count ? s.data.slice(0, count) : s.data;
        const segs = segments(slice, point);
        // Une bande n'existe que là où ses deux bords sont mesurés et finis.
        const lowVals: Num[] = [];
        const highVals: Num[] = [];
        if (s.band) {
          const len = Math.min(count, s.band.low.length, s.band.high.length);
          for (let i = 0; i < len; i++) {
            const lo = s.band.low[i];
            const hi = s.band.high[i];
            if (isFiniteNum(lo) && isFiniteNum(hi)) {
              lowVals.push(lo);
              highVals.push(hi);
            } else {
              lowVals.push(null);
              highVals.push(null);
            }
          }
        }
        return {
          id: s.id,
          color: s.color,
          dashed: s.dashed,
          line: linePath(segs),
          points: dots ? segs.flat() : isolatedPoints(segs),
          band: s.band ? areaPath(segments(highVals, point), segments(lowVals, point)) : "",
        };
      }),
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, data, scale, width, total, left, domain[0], domain[1], band, dots, x, visible]);

  // Étiquette d'un seuil : la première place, le long de sa ligne, qu'aucun tracé ne traverse.
  const curves = [...data.lines.map((s) => s.data), ...data.areas.map((a) => a.high), ...data.bars.map((b) => b.high)];
  const placeLabel = (value: number, text: string) => {
    const labelWidth = text.length * CHAR;
    const line = py(value);
    // Étendue verticale de chaque tracé sur la largeur de l'étiquette, segments compris.
    const crossed = (from: number, to: number, middle: number) =>
      curves.filter((c) => {
        for (let i = 0; i < count; i++) {
          const a = c[i];
          if (!isFiniteNum(a)) continue;
          const next = i + 1 < count ? c[i + 1] : undefined;
          const b = isFiniteNum(next) ? next : a;
          const x0 = cx(i);
          const x1 = i + 1 < count ? cx(i + 1) : x0;
          if (x1 < from || x0 > to) continue;
          const at = (x: number) => (x1 > x0 ? a + ((b - a) * (x - x0)) / (x1 - x0) : a);
          const y0 = py(at(Math.max(x0, from)));
          const y1 = py(at(Math.min(x1, to)));
          if (Math.min(y0, y1) < middle + 8 && Math.max(y0, y1) > middle - 8) return true;
        }
        return false;
      }).length;
    let best = { x: width - RIGHT, y: line - 5, hits: Infinity };
    for (let k = 0; k <= 8 && best.hits > 0; k++) {
      const end = width - RIGHT - (k / 8) * Math.max(0, plotWidth - labelWidth);
      for (const y of [line - 5, line + 13]) {
        if (y > TOP + plotHeight - 2) continue;
        const hits = crossed(end - labelWidth - 3, end + 3, y - 4);
        if (hits < best.hits) best = { x: end, y, hits };
      }
    }
    // Tracés trop agités autour du seuil : l'étiquette monte en haut, précédée d'un rappel du trait.
    let recalled = false;
    for (let k = 0; k <= 8 && best.hits > 0; k++) {
      const end = width - RIGHT - (k / 8) * Math.max(0, plotWidth - labelWidth - RECALL);
      const hits = crossed(end - labelWidth - RECALL, end + 3, TOP + 7);
      if (hits < best.hits) {
        best = { x: end, y: TOP + 11, hits };
        recalled = true;
      }
    }
    return { ...best, width: labelWidth, recalled };
  };

  const heightClass = HEIGHT_CLASS[height ?? context.height];
  const { index, own, pointerY } = cursor;
  const stacked = data.areas.length + data.bars.length > 1;

  const read = (i: number): { rows: TooltipRow[]; events: ChartMarker[] } => {
    const rows: TooltipRow[] = [];
    // Même ordre que la pile, de haut en bas.
    for (const s of [...data.lines, ...[...data.areas, ...data.bars].reverse().map((a) => a.series)]) {
      rows.push({ label: s.label, value: formatUnit(unit, s.data[i]), color: s.color, shape: swatchShape(s) });
      const low = s.band?.low[i] ?? null;
      const high = s.band?.high[i] ?? null;
      if (s.band && isFiniteNum(low) && isFiniteNum(high)) {
        rows.push({
          label: s.band.label,
          value: `${formatUnit(unit, low)} – ${formatUnit(unit, high)}`,
          color: s.color,
          shape: "band",
          secondary: true,
        });
      }
    }
    if (stacked) {
      const sum = [...data.areas, ...data.bars].reduce<Num>((acc, s) => {
        const v = s.series.data[i];
        return !isFiniteNum(v) ? acc : (acc ?? 0) + v;
      }, null);
      rows.push({ label: totalLabel ?? "Total", value: formatUnit(unit, sum), secondary: true });
    }
    for (const t of validThresholds) rows.push({ label: t.label, value: formatUnit(unit, t.value), secondary: true });
    rows.push(...(extraRows?.(i).map((r) => ({ ...r, secondary: true })) ?? []));
    return { rows, events: markersAt(i) };
  };

  const active = index !== null ? read(index) : null;
  const valueText =
    index !== null && active
      ? [
          title(index),
          ...active.rows.map((r) => `${r.label} ${r.value}`),
          ...active.events.map((m) => m.label),
        ].join(", ")
      : "Flèches gauche et droite pour lire les valeurs";

  // Repères regroupés à moins de 9 px, libellés seulement là où ils tiennent.
  const lane = useMemo(() => {
    if (!ready) return [];
    const order: BadgeTone[] = ["neutral", "accent", "ok", "info", "warn", "danger"];
    const groups: { x: number; tone: BadgeTone; labels: string[] }[] = [];
    const name = (m: ChartMarker) => m.short ?? m.label;
    for (const m of [...markers].sort((a, b) => a.at - b.at)) {
      if (m.at < domain[0] || m.at > domain[1]) continue;
      const mx = px(m.at);
      const tone = m.tone ?? "neutral";
      const last = groups.at(-1);
      if (last && mx - last.x < 9) {
        last.labels.push(name(m));
        if (order.indexOf(tone) > order.indexOf(last.tone)) last.tone = tone;
      } else {
        groups.push({ x: mx, tone, labels: [name(m)] });
      }
    }
    let taken = scale.label ? scale.label.length * CHAR + 8 : 0;
    return groups.map((g, i) => {
      const text = g.labels.length > 1 ? `${g.labels.length} événements` : g.labels[0]!;
      const w = text.length * CHAR + 4;
      const next = groups[i + 1]?.x ?? width;
      const fitsRight = g.x + 8 + w < Math.min(next - 6, width) && g.x - 5 > taken;
      const fitsLeft = !fitsRight && g.x - 8 - w > taken;
      taken = fitsRight ? g.x + 8 + w : g.x + 6;
      return { ...g, text: fitsRight || fitsLeft ? text : null, side: fitsRight ? ("start" as const) : ("end" as const) };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, markers, width, left, domain[0], domain[1], scale.label]);

  const dim = (id: string) => (highlight !== null && highlight !== id ? 0.18 : 1);
  const bandPx = (band / span) * plotWidth;
  const hasBars = data.bars.length > 0;

  return (
    <div
      ref={ref}
      {...props}
      aria-label={ariaLabel}
      aria-valuetext={valueText}
      className={`eva-plot relative w-full min-w-0 rounded-sm select-none ${heightClass} ${onSelect ? "cursor-pointer" : ""}`}
    >
      {ready && shapes && (
        <svg width={width} height={total} aria-hidden="true" className="eva-appear absolute inset-0 overflow-visible">
          {/* Grille et axes */}
          <g className="fill-[var(--text-muted)] text-[10px] tabular-nums">
            {scale.ticks.map((t) => (
              <g key={t.value}>
                <path d={`M${left} ${Math.round(py(t.value)) + 0.5}H${width - RIGHT}`} stroke="var(--plot-grid)" />
                {!data.empty && (
                  <text x={left - 7} y={py(t.value)} dy="0.32em" textAnchor="end">
                    {t.text}
                  </text>
                )}
              </g>
            ))}
            {scale.label && !data.empty && (
              <text x="0" y="9">
                {scale.label}
              </text>
            )}
            {count > 0 &&
              xTicks(Math.max(2, Math.floor(plotWidth / 54))).map((t, i) => {
                const tx = px(t.at);
                const half = (t.text.length * CHAR) / 2;
                return (
                  <text
                    key={`${t.at}-${i}`}
                    x={Math.min(width - half, Math.max(half, tx))}
                    y={TOP + plotHeight + 15}
                    textAnchor="middle"
                    className={t.major ? "fill-[var(--text-secondary)] font-medium" : undefined}
                  >
                    {t.text}
                  </text>
                );
              })}
            {xLabel && (
              <text x={left + plotWidth / 2} y={total - 4} textAnchor="middle">
                {xLabel}
              </text>
            )}
          </g>

          {/* Intervalles sans aucune mesure */}
          {shapes.voids.map(([a, b], i) => (
            <rect key={`${a}-${i}`} x={a} y={TOP} width={Math.max(0, b - a)} height={plotHeight} fill="var(--plot-void)" />
          ))}

          {index !== null && hasBars && (
            <rect
              x={cx(index) - bandPx / 2}
              y={TOP}
              width={Math.max(2, bandPx)}
              height={plotHeight}
              fill="var(--text-primary)"
              fillOpacity="0.06"
            />
          )}

          {shapes.lines.map((s) => (s.band ? <path key={s.id} d={s.band} fill={s.color} fillOpacity={0.15 * dim(s.id)} /> : null))}
          {shapes.areas.map((s) => (
            <g key={s.id} opacity={dim(s.id)}>
              <path d={s.fill} fill={s.color} fillOpacity={data.areas.length > 1 ? 0.88 : 0.13} />
              <path
                d={s.line}
                fill="none"
                stroke={data.areas.length > 1 ? "var(--bg-surface)" : s.color}
                strokeWidth={data.areas.length > 1 ? 1.5 : 2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              {s.points.length > 0 && (
                <path
                  d={s.points.map((p) => `M${p.x} ${p.y}h0`).join("")}
                  fill="none"
                  stroke={s.color}
                  strokeWidth="4"
                  strokeLinecap="round"
                />
              )}
            </g>
          ))}
          {shapes.bars.map((s) => (
            <path key={s.id} d={s.d} fill={s.color} opacity={dim(s.id)} />
          ))}

          {/* Repères verticaux */}
          {lane.map((m, i) => (
            <g key={`${m.x}-${i}`}>
              <path d={`M${Math.round(m.x) + 0.5} ${TOP - 5}V${TOP + plotHeight}`} stroke={MARKER_COLOR[m.tone]} strokeOpacity="0.55" strokeDasharray="2 3" />
              <MarkerGlyph x={m.x} y={TOP - 11} tone={m.tone} />
              {m.text && (
                <text x={m.side === "start" ? m.x + 8 : m.x - 8} y={TOP - 7.5} textAnchor={m.side} className="fill-[var(--text-secondary)] text-[10px]">
                  {m.text}
                </text>
              )}
            </g>
          ))}

          {shapes.lines.map((s) => (
            <g key={s.id} opacity={dim(s.id)} stroke={s.color} fill="none" strokeLinecap="round" strokeLinejoin="round">
              <path d={s.line} strokeWidth="2" strokeDasharray={s.dashed ? "2 5" : undefined} />
              {dots && <path d={s.points.map((p) => `M${p.x} ${p.y}h0`).join("")} stroke="var(--bg-surface)" strokeWidth="11" />}
              <path d={s.points.map((p) => `M${p.x} ${p.y}h0`).join("")} strokeWidth={dots ? 7 : 4} />
            </g>
          ))}

          {/* Seuils nommés */}
          {inScale.map((t, i) => {
            const text = `${t.label} · ${unit.format(t.value)}`;
            const at = placeLabel(t.value, text);
            return (
              <g key={`${t.label}-${i}`}>
                <path d={`M${left} ${py(t.value)}H${width - RIGHT}`} stroke="var(--text-secondary)" strokeWidth="1.5" strokeDasharray="6 4" />
                {at.hits > 0 && (
                  <rect x={at.x - at.width - 3} y={at.y - 10} width={at.width + 6} height="13" rx="3" fill="var(--bg-surface)" fillOpacity="0.9" />
                )}
                {at.recalled && (
                  <path d={`M${at.x - at.width * 0.88 - RECALL} ${at.y - 3}h16`} stroke="var(--text-secondary)" strokeWidth="1.5" strokeDasharray="4 2" />
                )}
                <text x={at.x} y={at.y} textAnchor="end" className="eva-halo fill-[var(--text-secondary)] text-[10px] font-medium">
                  {text}
                </text>
              </g>
            );
          })}
          {offScale.length > 0 && (
            <text x={width - RIGHT} y={TOP + 9} textAnchor="end" className="eva-halo fill-[var(--text-muted)] text-[10px]">
              ↑ {offScale.map((t) => `${t.label} · ${unit.format(t.value)}`).join(" ; ")}
            </text>
          )}

          {/* Lecture */}
          {index !== null && !hasBars && (
            <path d={`M${cx(index)} ${TOP}V${TOP + plotHeight}`} stroke="var(--text-muted)" strokeOpacity={own ? 0.9 : 0.5} />
          )}
          {index !== null &&
            [
              ...data.lines.map((s) => ({ id: s.id, color: s.color, value: s.data[index] ?? null })),
              ...data.areas.map((a) => ({ id: a.series.id, color: a.series.color, value: a.high[index] ?? null })),
            ].map((d, i) =>
              !isFiniteNum(d.value) ? null : (
                <circle key={`${d.id}-${i}`} cx={cx(index)} cy={py(d.value)} r="4" fill={d.color} stroke="var(--bg-surface)" strokeWidth="2" />
              )
            )}
        </svg>
      )}

      {ready && data.empty && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <span className="bg-[var(--bg-surface)] px-2 text-[11px] text-[var(--text-muted)]">Aucune mesure sur cet intervalle</span>
        </div>
      )}

      {ready && index !== null && own && active && !data.empty && (
        <ChartTooltip
          x={cx(index)}
          y={pointerY ?? TOP + plotHeight / 2}
          title={title(index)}
          rows={active.rows}
          note={
            active.events.length > 0 || note?.(index) ? (
              <>
                {active.events.map((m, i) => (
                  <span key={i} className="flex items-start gap-1.5 text-[var(--text-secondary)]">
                    <svg width="10" height="12" className="mt-px shrink-0">
                      <MarkerGlyph x={5} y={6} tone={m.tone ?? "neutral"} />
                    </svg>
                    {m.label}
                  </span>
                ))}
                {note?.(index)}
              </>
            ) : null
          }
        />
      )}
    </div>
  );
}

