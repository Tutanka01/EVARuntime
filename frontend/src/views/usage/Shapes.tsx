import { useMemo } from "react";
import type { HistogramBin, InsightPeriod } from "../../types/insights";
import { formatCompactNumber, formatDecimal, formatExactInt } from "../../lib/format";
import { setUrlParams } from "../../lib/urlState";
import { Button } from "../../components/Button";
import { ChartCard, Heatmap, heatmapTable, Histogram, histogramTable, ROLE, type HeatCell } from "../../components/charts";
import type { TrafficCardProps } from "./Volumes";

const DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"];
const HOUR = 3_600_000;

/** Combien de fois chaque heure de la semaine est passée dans la fenêtre. */
function occurrences(from: number, to: number): Map<number, number> {
  const counts = new Map<number, number>();
  for (let t = from; t < to; t += HOUR) {
    const d = new Date(t);
    const slot = ((d.getDay() + 6) % 7) * 24 + d.getHours();
    counts.set(slot, (counts.get(slot) ?? 0) + 1);
  }
  return counts;
}

const perHour = { format: (v: number) => `${formatDecimal(v, v < 10 ? 1 : 0)}\u00a0requêtes/h`, axis: () => ({ factor: 1, label: "" }) };

export function WeekCard({ state, period, className }: TrafficCardProps & { period: InsightPeriod }) {
  const t = state.data;
  const { cells, busy, night } = useMemo(() => {
    if (!t) return { cells: [] as HeatCell[], busy: null, night: null };
    const times = occurrences(t.from, t.to);
    const averaged = t.heatmap.map((c) => {
      const n = times.get(c.weekday * 24 + c.hour) ?? 1;
      return { weekday: c.weekday, hour: c.hour, value: c.requests / n, detail: `${formatCompactNumber(c.tokens / n)} tokens/h` };
    });
    const byDay = DAYS.map((name, d) => ({ name, requests: averaged.filter((c) => c.weekday === d).reduce((acc, c) => acc + c.value, 0) }));
    const total = byDay.reduce((acc, d) => acc + d.requests, 0);
    const best = byDay.reduce((a, b) => (b.requests > a.requests ? b : a));
    const office = averaged.filter((c) => c.weekday < 5 && c.hour >= 8 && c.hour < 19).reduce((acc, c) => acc + c.value, 0);
    return { cells: averaged, busy: total > 0 ? best : null, night: total > 0 ? 1 - office / total : null };
  }, [t]);
  return (
    <ChartCard
      title="Semaine type"
      subtitle={
        period !== "24h" &&
        busy &&
        night !== null &&
        `Le ${busy.name} est le jour le plus chargé, ${formatExactInt(busy.requests)} requêtes en moyenne. ${formatDecimal(night * 100, 0)}\u00a0% du trafic arrive hors des heures de bureau.`
      }
      definition="Requêtes par heure, en moyenne sur la période, à l'heure locale de ce navigateur. Heures de bureau : du lundi au vendredi, de 8 h à 19 h. Les creux conviennent aux traitements par lots et à la maintenance."
      state={state}
      empty={
        period === "24h"
          ? {
              title: "Une semaine type demande au moins 7 jours",
              detail: (
                <span className="mt-1 inline-flex flex-col items-center gap-2">
                  Sur 24 h, chaque case ne montrerait qu&apos;une heure isolée.
                  <Button size="xs" onClick={() => setUrlParams({ period: "7d" })}>Passer à 7 jours</Button>
                </span>
              ),
            }
          : t?.totals.requests === 0 && { title: "Aucune requête sur la période", detail: "La carte se remplit avec le trafic." }
      }
      csvName="trafic-semaine-type"
      table={() => heatmapTable(cells, perHour)}
      height={period === "24h" ? "xs" : "md"}
      className={className}
    >
      <Heatmap ariaLabel="Requêtes par jour et heure" cells={cells} unit={perHour} />
    </ChartCard>
  );
}

/** Borne sous laquelle tient au moins cette part des mesures. */
function boundOf(bins: readonly HistogramBin[], share: number): number | null {
  const total = bins.reduce((acc, b) => acc + b.count, 0);
  let seen = 0;
  for (const b of bins) {
    seen += b.count;
    if (total > 0 && seen >= total * share) return b.to;
  }
  return null;
}

const sizesText = (bins: readonly HistogramBin[], half: string, most: string): string | null => {
  const p50 = boundOf(bins, 0.5);
  const p90 = boundOf(bins, 0.9);
  if (p50 === null || p90 === null) return null;
  return p50 === p90
    ? `Neuf sur dix ${most} ${formatCompactNumber(p90)} tokens.`
    : `La moitié ${half} ${formatCompactNumber(p50)} tokens, neuf sur dix ${most} ${formatCompactNumber(p90)}.`;
};

export function SizesCards({ state }: TrafficCardProps) {
  const t = state.data;
  const prompts = t?.prompt_sizes ?? [];
  const completions = t?.completion_sizes ?? [];
  return (
    <>
      <ChartCard
        title="Taille des prompts"
        subtitle={sizesText(prompts, "tient sous", "sous")}
        definition="Tokens d'entrée des requêtes réussies, cache compris. À comparer au contexte par requête du modèle (vue Capacité)."
        state={state}
        empty={prompts.every((b) => b.count === 0) && { title: "Aucune requête réussie", detail: "Rien à répartir sur la période." }}
        csvName="trafic-taille-prompts"
        table={() => histogramTable(prompts, "tokens", "Taille du prompt")}
        height="sm"
      >
        <Histogram ariaLabel="Répartition des tailles de prompt" bins={prompts} unit="tokens" color={ROLE.prompt} />
      </ChartCard>
      <ChartCard
        title="Longueur des réponses"
        subtitle={sizesText(completions, "tient sous", "sous")}
        definition="Tokens générés par les requêtes réussies ; les embeddings, sans génération, n'y figurent pas."
        state={state}
        empty={completions.every((b) => b.count === 0) && { title: "Aucune réponse générée", detail: "Rien à répartir sur la période." }}
        csvName="trafic-longueur-reponses"
        table={() => histogramTable(completions, "tokens", "Longueur de la réponse")}
        height="sm"
      >
        <Histogram ariaLabel="Répartition des longueurs de réponse" bins={completions} unit="tokens" color={ROLE.generation} />
      </ChartCard>
    </>
  );
}
