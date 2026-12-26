import { useMemo } from "react";
import { Count, DataTable, Headline, TD, TD_NUM, type UserActions } from "./parts";
import { officeShare, usageHeadline } from "./diagnosis";
import {
  ChartCard,
  Heatmap,
  heatmapTable,
  Histogram,
  histogramTable,
  modelColor,
  ROLE,
  ShareBars,
  shareTable,
  Swatch,
  type ShareItem,
} from "../../components/charts";
import { formatAgo, formatCompactNumber, formatDateTime, formatDecimal, formatExactInt, formatMs, formatPct, formatTps } from "../../lib/format";
import { endpointLabel } from "../../lib/labels";
import { localWeek } from "../../lib/userUsage";
import type { UserUsage } from "../../types/api";
import type { HistogramBin } from "../../types/insights";

/** Classe où tombe le quantile `q` : ce que l'histogramme permet de dire sans inventer. */
function quantileBin(bins: readonly HistogramBin[], q: number): HistogramBin | null {
  const total = bins.reduce((acc, b) => acc + b.count, 0);
  let seen = 0;
  for (const b of bins) {
    seen += b.count;
    if (total > 0 && seen >= total * q) return b;
  }
  return null;
}

function SizeCard({ title, definition, bins, csv, color, verb }: { title: string; definition: string; bins: HistogramBin[]; csv: string; color: typeof ROLE.prompt | typeof ROLE.generation; verb: string }) {
  const median = quantileBin(bins, 0.5);
  const large = quantileBin(bins, 0.95);
  const sentence = [
    median?.to != null ? `La moitié des requêtes ${verb} moins de ${formatBound(median.to)} tokens` : null,
    large && large.from > 0 ? `au moins une sur vingt dépasse ${formatBound(large.from)}` : null,
  ].filter(Boolean);
  return (
    <ChartCard
      title={title}
      subtitle={sentence.length > 0 ? `${sentence.join(" ; ")}.` : undefined}
      definition={definition}
      height="sm"
      table={() => histogramTable(bins, "count", "Tokens")}
      csvName={csv}
      empty={bins.length === 0 && { title: "Aucune requête réussie", detail: "Les tailles sont relevées sur les requêtes réussies." }}
    >
      <Histogram ariaLabel={title} bins={bins} unit={TOKENS} color={color} />
    </ChartCard>
  );
}

/** Bornes d'histogramme : courtes, elles tiennent sous l'axe. */
const formatBound = (v: number) => (v >= 1000 ? `${formatDecimal(v / 1000, v >= 10_000 ? 0 : 1)}\u00a0k` : formatExactInt(v));
const TOKENS = { format: formatBound, axis: () => ({ factor: 1, label: "" }), integer: true };

export function UsageTab({ usage, actions }: { usage: UserUsage; actions: UserActions }) {
  const { insights, by_model, totals } = usage;
  const { features } = insights;
  const week = useMemo(() => localWeek(usage.heatmap), [usage.heatmap]);
  const cells = useMemo(
    () => week.cells.map((c) => ({ weekday: c.weekday, hour: c.hour, value: c.request_count, detail: `${formatCompactNumber(c.total_tokens)} tokens` })),
    [week]
  );
  const office = officeShare(week.cells);

  const routes: ShareItem[] = insights.endpoints.map((e) => {
    const label = endpointLabel(e.endpoint);
    return { id: e.endpoint, label: label.label, value: e.requests, detail: label.explain, href: actions.tabHref("requetes", { endpoint: e.endpoint }) };
  });
  const uses = [
    { id: "stream", label: "Réponse en continu", n: features.streamed, detail: "Le texte s'affiche au fil de la génération (streaming)." },
    { id: "tools", label: "Avec des outils", n: features.with_tools, detail: "Le modèle peut demander l'appel d'une fonction." },
    { id: "images", label: "Avec des images", n: features.with_images, detail: "Au moins une image jointe au prompt." },
  ];
  const top = by_model[0];

  return (
    <div className="space-y-4">
      <Headline tone="neutral" {...usageHeadline(usage, week.cells)} />

      <ChartCard
        title="Ses modèles"
        subtitle={top && `${top.model} porte ${formatPct(totals.total_tokens > 0 ? top.total_tokens / totals.total_tokens : null)} de ses tokens.`}
        definition="Vitesse : tokens générés rapportés au temps de génération, requêtes réussies seulement. Durée : moyenne des requêtes réussies."
        height="xs"
        csvName="compte-modeles"
        table={() => ({
          columns: [
            { label: "Modèle" },
            { label: "Requêtes", unit: "count" },
            { label: "Prompt", unit: "tokens" },
            { label: "Génération", unit: "tokens" },
            { label: "Total tokens", unit: "tokens" },
            { label: "Durée moyenne", unit: "ms" },
            { label: "Vitesse", unit: "tps" },
            { label: "Erreurs", unit: "count" },
            { label: "Dernière requête", format: (v) => formatDateTime(String(v)) },
          ],
          rows: by_model.map((m) => [m.model, m.request_count, m.prompt_tokens, m.completion_tokens, m.total_tokens, m.avg_duration_ms, m.tokens_per_second, m.error_count, m.last_request]),
        })}
      >
        <div className="-mx-4 -mb-3.5">
          <DataTable
            caption="Modèles utilisés par ce compte"
            columns={[
              { label: "Modèle" },
              { label: "Tokens", right: true },
              { label: "Part des tokens" },
              { label: "Requêtes", right: true },
              { label: "Durée moyenne", right: true },
              { label: "Vitesse", right: true },
              { label: "Erreurs", right: true },
              { label: "Dernière", right: true },
            ]}
          >
            {by_model.map((m) => {
              const share = totals.total_tokens > 0 ? m.total_tokens / totals.total_tokens : 0;
              return (
                <tr key={m.model} className="transition-colors hover:bg-[var(--bg-canvas)]">
                  <td className={TD}>
                    <span className="flex items-center gap-2">
                      <Swatch color={modelColor(m.model)} />
                      <a href={actions.tabHref("requetes", { model: m.model })} className="font-mono font-medium whitespace-nowrap text-[var(--text-primary)] underline decoration-transparent underline-offset-[3px] hover:decoration-[var(--text-muted)]" title="Ouvrir ses requêtes sur ce modèle">
                        {m.model}
                      </a>
                    </span>
                  </td>
                  <td className={`${TD_NUM} font-medium text-[var(--text-primary)]`}>{formatCompactNumber(m.total_tokens)}</td>
                  <td className={`${TD} min-w-36`}>
                    <span className="flex items-center gap-2">
                      <svg width="100%" height="6" className="block min-w-16 flex-1" aria-hidden="true">
                        <rect width="100%" height="6" rx="3" fill="var(--series-track)" />
                        {share > 0 && <rect width={`${Math.max(1, share * 100).toFixed(1)}%`} height="6" rx="3" fill={modelColor(m.model)} />}
                      </svg>
                      <span className="w-12 text-right text-[11px] tabular-nums text-[var(--text-muted)]">{formatPct(share)}</span>
                    </span>
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(m.request_count)}</td>
                  <td className={`${TD_NUM} text-[var(--text-secondary)]`}>{formatMs(m.avg_duration_ms)}</td>
                  <td className={`${TD_NUM} text-[var(--text-secondary)]`}>{formatTps(m.tokens_per_second)}</td>
                  <td className={TD_NUM}>
                    <Count value={m.error_count} format={formatExactInt} />
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-muted)]`} title={formatDateTime(m.last_request)}>
                    {formatAgo(m.last_request)}
                  </td>
                </tr>
              );
            })}
          </DataTable>
        </div>
      </ChartCard>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {usage.bucket === "day" && (
          <ChartCard
            className="lg:col-span-7"
            title="Sa semaine type"
            subtitle={
              office === null ? undefined : `${formatPct(office)} de ses requêtes tombent en semaine entre 8 h et 19 h ; une activité constante donnerait 33 %.`
            }
            definition={`Requêtes cumulées sur la période, par jour de semaine et heure de fin, en heure ${week.local ? "locale" : "UTC"}.`}
            height="md"
            table={() => heatmapTable(cells, "requests")}
            csvName="compte-semaine"
          >
            <Heatmap cells={cells} unit="requests" peakLabel="Pic d'activité" ariaLabel={`Requêtes par jour et heure ${week.local ? "locale" : "UTC"}`} />
          </ChartCard>
        )}
        <ChartCard
          className={usage.bucket === "day" ? "lg:col-span-5" : "lg:col-span-12"}
          title="Ce qu'il appelle"
          definition="Routes et options relevées sur les requêtes qui portent cette mesure ; les lignes anciennes n'en ont pas."
          height="xs"
          table={shareTable("Route", routes, "count", "Requêtes")}
          csvName="compte-routes"
          empty={routes.length === 0 && { title: "Routes non mesurées", detail: "Requêtes antérieures à cette mesure." }}
        >
          <ShareBars items={routes} unit="count" />
          {features.measured > 0 && (
            <dl className="mt-4 grid grid-cols-3 gap-3 border-t border-[var(--border-subtle)] pt-3.5">
              {uses.map((u) => (
                <div key={u.id} title={u.detail} className="min-w-0">
                  <dt className="text-[11px] leading-snug text-[var(--text-secondary)]">{u.label}</dt>
                  <dd className="mt-0.5 text-sm font-semibold tabular-nums text-[var(--text-primary)]">
                    {formatPct(u.n / features.measured)}
                    <span className="block text-[11px] font-normal text-[var(--text-muted)]">{formatExactInt(u.n)} requêtes</span>
                  </dd>
                </div>
              ))}
            </dl>
          )}
        </ChartCard>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <SizeCard
          title="Taille de ses prompts"
          definition="Tokens d'entrée par requête réussie, cache compris. Un grand prompt retarde le premier token et occupe le contexte."
          bins={insights.prompt_sizes}
          csv="compte-prompts"
          color={ROLE.prompt}
          verb="envoient"
        />
        <SizeCard
          title="Taille de ses réponses"
          definition="Tokens générés par requête réussie. C'est ce qui fait durer une requête."
          bins={insights.completion_sizes}
          csv="compte-reponses"
          color={ROLE.generation}
          verb="reçoivent"
        />
      </div>
    </div>
  );
}
