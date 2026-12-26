import { useMemo } from "react";
import type { HistoryMarker } from "../../types/insights";
import { eventLabel } from "../../lib/labels";
import { formatHourMinute, formatInstant, formatInterval } from "../../lib/format";
import { Cartesian, type ChartMarker, type ChartSeries, type Threshold } from "./Cartesian";
import type { TooltipRow } from "./ChartTooltip";
import type { PlotHeight } from "./context";
import { inferStep, lastIndexBefore, timeTicks } from "./scale";
import type { ChartTable } from "./table";
import type { Unit, UnitName } from "./units";

const DAY = 86_400_000;

export interface TimeSeriesChartProps {
  ariaLabel: string;
  /** Début de chaque intervalle, epoch ms croissants. */
  ts: readonly number[];
  /** Durée d'un intervalle ; déduite de `ts` si absente. */
  stepMs?: number;
  series: readonly ChartSeries[];
  /** Une seule unité, donc un seul axe : deux grandeurs font deux graphes. */
  unit: UnitName | Unit;
  /** Haut de l'axe imposé (nombre de slots, total de mémoire). */
  yMax?: number;
  thresholds?: readonly Threshold[];
  markers?: readonly ChartMarker[];
  /** Graphes du même groupe : réticule commun. */
  syncGroup?: string;
  height?: PlotHeight;
  /** Libellé de la somme d'une pile ; « Total » par défaut. */
  totalLabel?: string;
  /** Contexte ajouté à l'infobulle : effectif mesuré, autre unité… */
  extraRows?: (index: number) => TooltipRow[];
  /** Clic ou Entrée sur un intervalle, par exemple pour ouvrir ses requêtes. */
  onSelect?: (from: number, to: number) => void;
}

/** Séries temporelles : lignes, aires et barres empilées, bandes, seuils, événements. */
export function TimeSeriesChart({ ts, stepMs, markers = [], onSelect, ...rest }: TimeSeriesChartProps) {
  const step = useMemo(() => stepMs ?? inferStep(ts), [ts, stepMs]);
  const from = ts[0] ?? 0;
  const to = (ts.at(-1) ?? 0) + step;
  const bucket = (t: number) => Math.max(0, lastIndexBefore(ts, t));

  return (
    <Cartesian
      {...rest}
      x={ts}
      domain={[from, to]}
      band={step}
      // La mesure porte sur tout l'intervalle : point et barre sont au milieu.
      center={(i) => (ts[i] ?? 0) + step / 2}
      xTicks={(max) =>
        ts.length === 0
          ? []
          : timeTicks(from, to, max).flatMap((t) => {
              // Barre d'un jour ou plus : la date la nomme, donc se place dessous et non sur son bord.
              if (step < DAY) return [{ at: t.t, text: t.text, major: t.major }];
              return t.t < to ? [{ at: ts[bucket(t.t)] === t.t ? t.t + step / 2 : t.t, text: t.text, major: t.major }] : [];
            })
      }
      indexAt={bucket}
      title={(i) => formatInterval(ts[i] ?? 0, (ts[i] ?? 0) + step)}
      note={(i) => (step >= 60_000 && (ts[i] ?? 0) <= Date.now() && (ts[i] ?? 0) + step > Date.now() ? "Intervalle en cours, encore incomplet." : null)}
      markers={markers}
      markersAt={(i) => markers.filter((m) => m.at >= (ts[i] ?? 0) && m.at < (ts[i] ?? 0) + step)}
      onSelect={onSelect ? (i) => onSelect(ts[i] ?? 0, (ts[i] ?? 0) + step) : undefined}
    />
  );
}

/** Chargements, crashs, changements de configuration → repères verticaux. */
export function eventMarkers(events: readonly HistoryMarker[], { model }: { model?: string | null } = {}): ChartMarker[] {
  return events
    .filter((e) => !model || e.model_id === model)
    .map((e) => {
      const meta = eventLabel(e.kind);
      const what = model || !e.model_id ? meta.label : `${meta.label} : ${e.model_id}`;
      return { at: e.t, tone: meta.tone, short: meta.label, label: `${formatHourMinute(e.t)} ${what}` };
    });
}

/** Tableau équivalent d'un graphe temporel, pour `table` de ChartCard. */
export function timeSeriesTable(ts: readonly number[], series: readonly ChartSeries[], unit: UnitName | Unit): ChartTable {
  return {
    columns: [
      { label: "Début", format: (v) => formatInstant(Number(v)), csv: (v) => new Date(Number(v)).toISOString() },
      ...series.flatMap((s) => [
        { label: s.label, unit },
        ...(s.band ? [{ label: `${s.band.label} (bas)`, unit }, { label: `${s.band.label} (haut)`, unit }] : []),
      ]),
    ],
    rows: ts.map((t, i) => [
      t,
      ...series.flatMap((s) => [
        s.data[i] ?? null,
        ...(s.band ? [s.band.low[i] ?? null, s.band.high[i] ?? null] : []),
      ]),
    ]),
  };
}
