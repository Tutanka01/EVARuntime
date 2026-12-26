import { useMemo } from "react";
import type { ChartMarker, ChartSeries } from "../../components/charts";
import { eventMarkers } from "../../components/charts";
import { insights, useInsight, type Insight } from "../../lib/insights";
import type { HistoryWindow, LiveSnapshot, MetricColumns, Num, TelemetryHistory } from "../../types/insights";

export const LIVE_POLL_MS = 5000;

// Un point couvre de 5 s à 2 h : relire plus souvent rendrait la même courbe.
const HISTORY_POLL_MS: Record<HistoryWindow, number> = {
  "15m": 5000,
  "1h": 10_000,
  "6h": 60_000,
  "24h": 120_000,
  "7d": 300_000,
  "30d": 300_000,
};

export const useLive = (refreshTick: number, enabled = true): Insight<LiveSnapshot> =>
  useInsight((s) => insights.live(s), [refreshTick], { pollMs: LIVE_POLL_MS, enabled });

/** Courbes de la fenêtre ; en pause, un changement de fenêtre charge encore. */
export function useHistory(window: HistoryWindow, refreshTick: number, paused: boolean): Insight<TelemetryHistory> {
  const history = useInsight((s) => insights.history(window, s), [window, refreshTick], {
    pollMs: paused ? undefined : HISTORY_POLL_MS[window],
  });
  // Seul un changement de fenêtre périme les courbes : un simple rechargement ne les estompe pas.
  const stale = history.data !== null && history.data.window !== window;
  return useMemo(
    () => ({ ...history, stale }),
    [history.data, history.error, history.loading, history.refreshing, history.updatedAt, history.reload, stale]
  );
}

/** Ce que les graphes de la vue partagent : abscisses, pas, repères. */
export interface Track {
  history: TelemetryHistory | null;
  state: Insight<TelemetryHistory>;
  ts: readonly number[];
  stepMs: number;
  markers: readonly ChartMarker[];
  /** Moyenne ET maximum disponibles : un point couvre au moins une minute. */
  averaged: boolean;
}

const INCIDENTS = new Set(["load_failed", "crashed", "evicted", "config_changed"]);

export function useTrack(state: Insight<TelemetryHistory>): Track {
  const history = state.data;
  return useMemo(() => {
    const long = history?.window === "7d" || history?.window === "30d";
    return {
      history,
      state,
      ts: history?.ts ?? [],
      stepMs: (history?.step_seconds ?? 5) * 1000,
      // Sur plusieurs jours, chaque chargement ferait un rideau de repères : seuls les incidents restent.
      markers: eventMarkers((history?.markers ?? []).filter((m) => !long || INCIDENTS.has(m.kind))),
      averaged: (history?.step_seconds ?? 0) >= 60,
    };
  }, [history, state]);
}

export const column = (metrics: MetricColumns | undefined, name: string): readonly Num[] => metrics?.[name] ?? [];

export const measured = (values: readonly Num[]) => values.some((v) => v !== null);

export const highest = (values: readonly Num[]): Num => {
  let max: Num = null;
  for (const v of values) if (v !== null && (max === null || v > max)) max = v;
  return max;
};

/** Ligne d'une mesure, avec sa bande moyenne – maximum sur les longues fenêtres. */
export function metricLine(
  base: Pick<ChartSeries, "id" | "label" | "color">,
  metrics: MetricColumns | undefined,
  name: string,
  averaged: boolean
): ChartSeries {
  const data = column(metrics, name);
  const high = column(metrics, `${name}_max`);
  return averaged && high.length > 0 ? { ...base, data, band: { low: data, high, label: "moyenne – max" } } : { ...base, data };
}

/** Plus haute valeur connue : le maximum des intervalles quand il existe. */
export const peak = (metrics: MetricColumns | undefined, name: string): Num =>
  highest(metrics?.[`${name}_max`] ?? column(metrics, name));
