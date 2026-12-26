import { useMemo } from "react";
import { formatDecimal } from "../../lib/format";
import { Cartesian, type ChartMarker, type ChartSeries, type Threshold } from "./Cartesian";
import type { TooltipRow } from "./ChartTooltip";
import type { PlotHeight } from "./context";
import { nearestIndex } from "./scale";
import type { ChartTable } from "./table";
import type { Unit, UnitName } from "./units";

export interface CurveChartProps {
  ariaLabel: string;
  /** Abscisses numériques croissantes (simultanéité, taille de prompt…). */
  x: readonly number[];
  xLabel: string;
  /** Titre de l'infobulle : « 4 requêtes simultanées ». */
  formatX?: (x: number) => string;
  /** Graduation de l'axe horizontal ; le nombre seul par défaut. */
  formatTick?: (x: number) => string;
  series: readonly ChartSeries[];
  unit: UnitName | Unit;
  yMax?: number;
  thresholds?: readonly Threshold[];
  /** Repères verticaux nommés : « 6 slots ». Étendent l'axe s'ils en sortent. */
  markers?: readonly ChartMarker[];
  height?: PlotHeight;
  extraRows?: (index: number) => TooltipRow[];
  onSelect?: (index: number) => void;
}

/** Une grandeur en fonction d'une autre, points mesurés et bande de dispersion. */
export function CurveChart({ x, formatX, formatTick = (v) => formatDecimal(v, 1), markers = [], ...rest }: CurveChartProps) {
  const domain = useMemo<[number, number]>(() => {
    const all = [...x, ...markers.map((m) => m.at)];
    if (all.length === 0) return [0, 1];
    const min = Math.min(...all);
    const max = Math.max(...all);
    const pad = (max - min || 1) * 0.04;
    return [min - pad, max + pad];
  }, [x, markers]);

  return (
    <Cartesian
      {...rest}
      x={x}
      domain={domain}
      band={0}
      dots
      center={(i) => x[i] ?? 0}
      indexAt={(v) => nearestIndex(x, v)}
      // Seules les abscisses mesurées sont graduées, éclaircies si elles se touchent.
      xTicks={(max) => {
        const every = Math.max(1, Math.ceil(x.length / max));
        return x.filter((_, i) => i % every === 0).map((at) => ({ at, text: formatTick(at) }));
      }}
      title={(i) => (formatX ?? formatTick)(x[i] ?? 0)}
      markers={markers}
      markersAt={(i) => markers.filter((m) => m.at === x[i])}
    />
  );
}

export function curveTable(
  xLabel: string,
  x: readonly number[],
  series: readonly ChartSeries[],
  unit: UnitName | Unit,
  extra: readonly { label: string; unit?: UnitName | Unit; data: readonly (number | null)[] }[] = []
): ChartTable {
  const columns = series.flatMap((s) => [
    { label: s.label, unit, data: s.data },
    ...(s.band
      ? [
          { label: `${s.band.label} (bas)`, unit, data: s.band.low },
          { label: `${s.band.label} (haut)`, unit, data: s.band.high },
        ]
      : []),
  ]);
  const all = [...columns, ...extra];
  return {
    columns: [{ label: xLabel }, ...all.map(({ label, unit: u }) => ({ label, unit: u }))],
    rows: x.map((v, i) => [v, ...all.map((c) => c.data[i] ?? null)]),
  };
}
