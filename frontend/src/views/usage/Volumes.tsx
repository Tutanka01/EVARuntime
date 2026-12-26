import { useMemo, useState } from "react";
import type { TrafficInsights } from "../../types/insights";
import { formatCompactNumber, formatInterval, formatPct } from "../../lib/format";
import type { Insight } from "../../lib/insights";
import { ChartCard, modelColor, ROLE, TimeSeriesChart, timeSeriesTable, topSeries, type ChartSeries } from "../../components/charts";
import { SegmentedControl } from "../../components/SegmentedControl";

export interface TrafficCardProps {
  state: Insight<TrafficInsights>;
  className?: string;
}

interface VolumeProps extends TrafficCardProps {
  /** Ouvre les requêtes d'un intervalle. */
  onSelect: (from: number, to: number) => void;
}

const NO_TRAFFIC = {
  title: "Aucune requête sur la période",
  detail: "Le graphe se remplit dès la première requête servie par un modèle.",
};

export function RequestsChart({ state, onSelect, className }: VolumeProps) {
  const t = state.data;
  const { ts, series, step, peak } = useMemo(() => {
    const points = t?.series ?? [];
    const best = points.reduce<(typeof points)[number] | null>((top, p) => (p.requests > (top?.requests ?? 0) ? p : top), null);
    return {
      ts: points.map((p) => p.t),
      series: [{ id: "requests", label: "Requêtes", color: ROLE.primary, kind: "bar", data: points.map((p) => p.requests) }] satisfies ChartSeries[],
      step: (t?.bucket_seconds ?? 0) * 1000,
      peak: best,
    };
  }, [t]);
  return (
    <ChartCard
      title="Requêtes dans le temps"
      subtitle={peak && `Le plus chargé : ${formatInterval(peak.t, peak.t + step)}, ${formatCompactNumber(peak.requests)} requêtes.`}
      definition="Requêtes terminées dans chaque intervalle, réussies ou non. Cliquer sur une barre ouvre ses requêtes dans le journal."
      state={state}
      empty={t?.totals.requests === 0 && NO_TRAFFIC}
      csvName="trafic-requetes"
      table={() => timeSeriesTable(ts, series, "requests")}
      className={className}
    >
      {/* Aligné sur l'axe du graphe voisin, qui porte une légende. */}
      <div className="mt-auto">
        <TimeSeriesChart ariaLabel="Requêtes par intervalle" ts={ts} stepMs={step} series={series} unit="requests" syncGroup="trafic" onSelect={onSelect} />
      </div>
    </ChartCard>
  );
}

const SPLITS = [
  { id: "kind", label: "Par nature" },
  { id: "model", label: "Par modèle" },
] as const;

export function TokensChart({ state, onSelect, className }: VolumeProps) {
  const [split, setSplit] = useState<(typeof SPLITS)[number]["id"]>("kind");
  const t = state.data;
  const { ts, step, kinds, models } = useMemo(() => {
    const points = t?.series ?? [];
    return {
      ts: points.map((p) => p.t),
      step: (t?.bucket_seconds ?? 0) * 1000,
      kinds: [
        { id: "completion", label: "Réponses", color: ROLE.generation, kind: "bar", data: points.map((p) => p.completion_tokens) },
        { id: "read", label: "Entrée lue", color: ROLE.prompt, kind: "bar", data: points.map((p) => Math.max(0, p.prompt_tokens - p.cached_tokens)) },
        { id: "cached", label: "Entrée reprise du cache", color: ROLE.cache, kind: "bar", data: points.map((p) => p.cached_tokens) },
      ] satisfies ChartSeries[],
      models: topSeries(points.map((p) => p.by_model), { color: modelColor }),
    };
  }, [t]);
  const series = split === "kind" ? kinds : models;

  const subtitle = useMemo(() => {
    if (!t || t.totals.requests === 0) return null;
    if (split === "kind") {
      const { cached_tokens: cached, prompt_tokens: prompt } = t.totals;
      if (prompt === 0) return null;
      return cached > 0
        ? `${formatPct(cached / prompt)} de l'entrée vient du cache (${formatCompactNumber(cached)} tokens).`
        : "Aucun token repris du cache : chaque prompt est relu en entier.";
    }
    const total = t.models.reduce((acc, m) => acc + m.tokens, 0);
    // Vue filtrée : une seule série, dont on donne la part dans le parc.
    const first = models.length === 1 ? t.models.find((m) => m.model === models[0]!.id) : t.models[0];
    return first && total > 0 ? `${first.model} porte ${formatPct(first.tokens / total)} des tokens.` : null;
  }, [t, split, models]);

  const splitControl = <SegmentedControl value={split} onChange={setSplit} options={SPLITS} />;

  return (
    <ChartCard
      // Une légende masquée ne vaut que pour son découpage.
      key={split}
      title="Tokens dans le temps"
      subtitle={subtitle}
      definition="Entrée lue : tokens de prompt réellement évalués. Reprise du cache : début de prompt déjà connu du modèle, non recalculé. Réponses : tokens générés."
      state={state}
      empty={t?.totals.requests === 0 && NO_TRAFFIC}
      legend={series}
      csvName={split === "kind" ? "trafic-tokens" : "trafic-tokens-par-modele"}
      table={() => timeSeriesTable(ts, series, "tokens")}
      actions={
        <span className="mr-1 max-sm:hidden">{splitControl}</span>
      }
      className={className}
    >
      {/* Sur téléphone, à côté du titre, il l'écraserait. */}
      <div className="mb-2 sm:hidden">{splitControl}</div>
      <TimeSeriesChart ariaLabel="Tokens par intervalle" ts={ts} stepMs={step} series={series} unit="tokens" syncGroup="trafic" onSelect={onSelect} />
    </ChartCard>
  );
}
