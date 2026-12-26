import { useCallback, useMemo, useState } from "react";
import { ChartCard, OUTCOME, OUTCOME_ORDER, ROLE, TimeSeriesChart, timeSeriesTable, type ChartSeries } from "../../components/charts";
import { PeriodPicker } from "../../components/AnalysisToolbar";
import { SegmentedControl } from "../../components/SegmentedControl";
import { formatCompactNumber, formatExactInt, formatPct } from "../../lib/format";
import { insights, useInsight } from "../../lib/insights";
import { OUTCOME_LABELS } from "../../lib/labels";
import { routeHref, usePeriod } from "../../lib/urlState";
import type { ReliabilityInsights, TrafficInsights } from "../../types/insights";

type Measure = "requests" | "tokens";

const MEASURES = [
  { id: "requests", label: "Requêtes" },
  { id: "tokens", label: "Tokens" },
] as const;

function requestSeries(data: ReliabilityInsights | null): ChartSeries[] {
  // Une issue absente de la période n'encombre pas la légende.
  return OUTCOME_ORDER.filter((k) => k === "ok" || (data?.totals[k] ?? 0) > 0).map((k) => ({
    id: k,
    label: OUTCOME_LABELS[k].label,
    color: OUTCOME[k],
    kind: "bar",
    data: data?.series.map((p) => p[k]) ?? [],
  }));
}

function tokenSeries(data: TrafficInsights | null): ChartSeries[] {
  const points = data?.series ?? [];
  return [
    { id: "generated", label: "Réponses", color: ROLE.generation, kind: "bar", data: points.map((p) => p.completion_tokens) },
    { id: "read", label: "Entrée lue", color: ROLE.prompt, kind: "bar", data: points.map((p) => Math.max(0, p.prompt_tokens - p.cached_tokens)) },
    { id: "cached", label: "Entrée reprise du cache", color: ROLE.cache, kind: "bar", data: points.map((p) => p.cached_tokens) },
  ];
}

function requestSummary({ totals }: ReliabilityInsights): string {
  const served = totals.ok + totals.client_error + totals.server_error + totals.aborted;
  const failed = totals.server_error;
  const parts = [`${formatExactInt(served)} requêtes traitées`];
  if (served > 0) parts.push(failed > 0 ? `${formatPct(failed / served)} en erreur serveur` : "aucune erreur serveur");
  if (totals.refused > 0) parts.push(`${formatExactInt(totals.refused)} refusées`);
  return `${parts.join(", ")}.`;
}

function tokenSummary({ totals }: TrafficInsights): string {
  const share = totals.prompt_tokens > 0 ? `, dont ${formatPct(totals.cached_tokens / totals.prompt_tokens)} repris du cache` : "";
  return `${formatCompactNumber(totals.completion_tokens)} tokens générés pour ${formatCompactNumber(totals.prompt_tokens)} en entrée${share}.`;
}

/** L'activité par période : combien, et avec quelle issue. */
export function ActivityCard({ refreshTick }: { refreshTick: number }) {
  const [period] = usePeriod();
  const [measure, setMeasure] = useState<Measure>("requests");
  const byRequest = measure === "requests";
  const outcomes = useInsight((s) => insights.reliability({ period }, s), [period, refreshTick], { enabled: byRequest });
  const traffic = useInsight((s) => insights.traffic(period, null, s), [period, refreshTick], { enabled: !byRequest });
  const active = byRequest ? outcomes : traffic;
  const data = active.data;

  const series = useMemo(() => (byRequest ? requestSeries(outcomes.data) : tokenSeries(traffic.data)), [byRequest, outcomes.data, traffic.data]);
  const ts = useMemo(() => data?.series.map((p) => p.t) ?? [], [data]);
  const empty = series.every((s) => s.data.every((v) => !v));
  const unit = byRequest ? "requests" : "tokens";
  const subtitle = data === null || empty ? undefined : byRequest ? outcomes.data && requestSummary(outcomes.data) : traffic.data && tokenSummary(traffic.data);
  const open = useCallback(
    (from: number, to: number) => {
      window.location.hash = routeHref("usage", { period, model: null, from: new Date(from).toISOString(), to: new Date(to).toISOString() });
    },
    [period]
  );

  return (
    <ChartCard
      title="Activité"
      subtitle={subtitle}
      definition={
        byRequest
          ? "Requêtes terminées dans chaque intervalle, selon leur issue. Un abandon est un client parti avant la fin. Cliquer sur une barre ouvre ses requêtes."
          : "Tokens des requêtes terminées dans chaque intervalle. Entrée lue : tokens réellement calculés ; le reste de l'entrée vient du cache. Cliquer sur une barre ouvre ses requêtes."
      }
      // Le sondage recharge en silence ; seul un changement de période estompe.
      state={{ ...active, stale: data !== null && data.period !== period }}
      empty={data !== null && empty && { title: "Aucune activité sur cette période", detail: "Les requêtes apparaissent ici dès qu'elles se terminent." }}
      legend={series}
      csvName={`activite-${measure}-${period}`}
      table={() => timeSeriesTable(ts, series, unit)}
      footer={
        <div className="flex flex-wrap items-center justify-between gap-2">
          <PeriodPicker />
          <SegmentedControl value={measure} onChange={setMeasure} options={MEASURES} />
        </div>
      }
    >
      <TimeSeriesChart
        ariaLabel={byRequest ? "Requêtes par issue" : "Tokens par nature"}
        ts={ts}
        stepMs={(data?.bucket_seconds ?? 1800) * 1000}
        series={series}
        unit={unit}
        onSelect={open}
      />
    </ChartCard>
  );
}
