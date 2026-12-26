import { useCallback, useMemo } from "react";
import type { ReliabilityInsights } from "../../types/insights";
import { formatExactInt, formatInterval, formatPct, toEpoch } from "../../lib/format";
import type { Insight } from "../../lib/insights";
import { OUTCOME_LABELS } from "../../lib/labels";
import { routeHref } from "../../lib/urlState";
import { ChartCard, eventMarkers, OUTCOME, OUTCOME_ORDER, STATUS, TimeSeriesChart, timeSeriesTable, type ChartSeries } from "../../components/charts";
import type { ViewProps } from "../viewProps";

export interface ReliabilityCardProps {
  state: Insight<ReliabilityInsights>;
  className?: string;
}

// Refus imputables au service, comme dans la définition de la disponibilité (insights_data.py).
const SERVICE_REFUSALS = ["queue_full", "queue_timeout", "model_reserved", "no_capacity", "load_failed", "internal"];
const INCIDENTS = new Set(["crashed", "load_failed", "config_changed"]);

const useMarkers = (d: ReliabilityInsights | null) =>
  useMemo(
    () =>
      eventMarkers(
        (d?.events ?? []).flatMap((e) => {
          if (!INCIDENTS.has(e.kind)) return [];
          const t = toEpoch(e.created_at);
          return t !== null ? [{ t, kind: e.kind, model_id: e.model_id }] : [];
        }),
        { model: d?.model }
      ),
    [d]
  );

/** Tout ce qui n'a pas abouti, sans les réussites : elles écraseraient l'échelle. */
export function FailuresChart({ state, className, onNotify }: ReliabilityCardProps & Pick<ViewProps, "onNotify">) {
  const d = state.data;
  const { ts, step, series, worst } = useMemo(() => {
    const points = d?.series ?? [];
    const failures = (p: (typeof points)[number]) => p.client_error + p.server_error + p.aborted + p.refused;
    return {
      ts: points.map((p) => p.t),
      step: (d?.bucket_seconds ?? 0) * 1000,
      series: OUTCOME_ORDER.filter((o) => o !== "ok").map<ChartSeries>((o) => ({
        id: o,
        label: OUTCOME_LABELS[o].label,
        color: OUTCOME[o],
        kind: "bar",
        data: points.map((p) => p[o]),
      })),
      worst: points.reduce<{ t: number; n: number } | null>((top, p) => (failures(p) > (top?.n ?? 0) ? { t: p.t, n: failures(p) } : top), null),
    };
  }, [d]);

  const open = useCallback(
    (from: number, to: number) => {
      const point = d?.series.find((p) => p.t === from);
      if (!point) return;
      const status =
        point.server_error > 0
          ? point.client_error > 0 ? "error" : "server_error"
          : point.client_error > 0 ? "client_error" : point.aborted > 0 ? "aborted" : null;
      if (!status) {
        onNotify("info", point.refused > 0 ? "Cet intervalle ne contient que des refus : leur raison est détaillée plus bas." : "Aucun échec dans cet intervalle.");
        return;
      }
      window.location.hash = routeHref("usage", { status, from: new Date(from).toISOString(), to: new Date(to).toISOString() });
    },
    [d, onNotify]
  );

  return (
    <ChartCard
      title="Requêtes non abouties"
      subtitle={worst && `Le plus touché : ${formatInterval(worst.t, worst.t + step)}, ${formatExactInt(worst.n)} requêtes.`}
      definition="Erreurs, refus et abandons par intervalle. Les réussites ne sont pas dessinées, elles écraseraient le reste ; leur nombre est dans l'infobulle. Cliquer sur une barre ouvre ses erreurs dans le journal."
      state={state}
      empty={worst === null && { title: "Rien à signaler", detail: "Toutes les requêtes de la période ont abouti." }}
      legend={series}
      csvName="fiabilite-issues"
      table={() => timeSeriesTable(ts, [{ id: "ok", label: "Réussies", color: OUTCOME.ok, data: (d?.series ?? []).map((p) => p.ok) }, ...series], "requests")}
      className={className}
    >
      <TimeSeriesChart
        ariaLabel="Requêtes non abouties par intervalle"
        ts={ts}
        stepMs={step}
        series={series}
        unit="requests"
        syncGroup="fiabilite"
        totalLabel="Non abouties"
        extraRows={(i) => [{ label: "Réussies", value: formatExactInt(d?.series[i]?.ok ?? 0) }]}
        onSelect={open}
      />
    </ChartCard>
  );
}

/** Le complément de la disponibilité, dont l'échelle laisse voir les incidents. */
export function LossChart({ state, className }: ReliabilityCardProps) {
  const d = state.data;
  const markers = useMarkers(d);
  const { ts, step, series, worst } = useMemo(() => {
    const points = d?.series ?? [];
    const lost = points.map((p, i) => {
      const reasons = d?.refusal_series[i]?.by_reason ?? {};
      const failed = p.server_error + SERVICE_REFUSALS.reduce((acc, r) => acc + (reasons[r] ?? 0), 0);
      return p.ok + failed > 0 ? failed / (p.ok + failed) : null;
    });
    const top = lost.reduce<number>((best, v, i) => ((v ?? 0) > (lost[best] ?? 0) ? i : best), 0);
    return {
      ts: points.map((p) => p.t),
      step: (d?.bucket_seconds ?? 0) * 1000,
      series: [{ id: "lost", label: "Demandes perdues", color: STATUS.danger, kind: "bar", data: lost }] satisfies ChartSeries[],
      worst: (lost[top] ?? 0) > 0 ? { t: points[top]!.t, ratio: lost[top]! } : null,
    };
  }, [d]);
  return (
    <ChartCard
      title="Part des demandes perdues"
      subtitle={worst ? `Jusqu'à ${formatPct(worst.ratio)}, ${formatInterval(worst.t, worst.t + step)}.` : d && "Aucune demande perdue par le service."}
      definition="Complément de la disponibilité : erreurs serveur et refus dus au service, rapportés aux demandes qu'il pouvait honorer. Un intervalle peu fréquenté monte vite : une erreur sur dix requêtes fait 10 %. Repères : arrêts brutaux, chargements ratés, changements de configuration."
      state={state}
      empty={d !== null && d.availability === null && { title: "Aucune demande à juger", detail: "Il faut au moins une requête aboutie ou en échec." }}
      csvName="fiabilite-pertes"
      table={() => timeSeriesTable(ts, series, "ratio")}
      className={className}
    >
      <div className="mt-auto">
        <TimeSeriesChart ariaLabel="Part des demandes perdues par intervalle" ts={ts} stepMs={step} series={series} unit="ratio" markers={markers} syncGroup="fiabilite" />
      </div>
    </ChartCard>
  );
}
