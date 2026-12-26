import { useMemo, type ReactNode } from "react";
import { ChartCard, InfoHint, OUTCOME, ROLE, TimeSeriesChart, timeSeriesTable, type ChartSeries } from "../../components/charts";
import { formatBytes, formatDecimal, formatExactInt, formatMs, formatSeconds } from "../../lib/format";
import type { LiveGateway } from "../../types/insights";
import { LAG_WARN_MS } from "./diagnosis";
import { SYNC, WHOLE } from "./ServiceCharts";
import { column, metricLine, peak, type Track } from "./useTelemetry";

const THRESHOLDS = [{ value: LAG_WARN_MS, label: "Gênant" }];

function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1 text-xs">
      <dt className="text-[var(--text-secondary)]">
        {hint ? (
          <InfoHint label={label} trigger={label}>
            {hint}
          </InfoHint>
        ) : (
          label
        )}
      </dt>
      <dd className="text-right font-medium tabular-nums text-[var(--text-primary)]">{children}</dd>
    </div>
  );
}

/** La gateway elle-même : reçoit-elle, et suit-elle ? */
export function GatewaySection({ gateway, track }: { gateway: LiveGateway; track: Track }) {
  const { history, state, ts, stepMs, averaged } = track;
  const series = useMemo(() => {
    const g = history?.gateway;
    const lag: ChartSeries[] = [metricLine({ id: "lag", label: "Retard", color: ROLE.primary }, g, "event_loop_lag_ms", averaged)];
    const traffic: ChartSeries[] = [
      { id: "requests", label: "Reçues", color: ROLE.primary, data: column(g, "requests_per_minute") },
      { id: "refusals", label: "Refusées", color: OUTCOME.refused, data: column(g, "refusals_per_minute") },
    ];
    return { lag, traffic };
  }, [history, averaged]);
  const worst = peak(history?.gateway, "event_loop_lag_ms");
  const busiest = peak(history?.gateway, "requests_per_minute");

  return (
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
      <ChartCard
        title="Requêtes par minute"
        height="sm"
        subtitle={busiest !== null ? `Jusqu'à ${formatDecimal(busiest, 0)} reçues en une minute.` : undefined}
        definition="Requêtes d'inférence arrivées pendant la minute écoulée. Les refusées l'ont été avant d'atteindre un modèle : clé, débit, quota ou capacité."
        state={state}
        legend={series.traffic}
        csvName="requetes-par-minute"
        table={() => timeSeriesTable(ts, series.traffic, "level")}
      >
        <TimeSeriesChart ariaLabel="Requêtes par minute" ts={ts} stepMs={stepMs} series={series.traffic} unit={WHOLE} syncGroup={SYNC} />
      </ChartCard>
      <ChartCard
        title="Retard de la gateway"
        height="sm"
        subtitle={worst === null ? undefined : worst < LAG_WARN_MS ? `Au pire ${formatMs(worst)} : elle suit sans peine.` : `Jusqu'à ${formatMs(worst)} : elle a retardé des tokens.`}
        definition="Temps de réaction de la boucle asyncio. Au-delà de 50 ms, tous les streams saccadent, quel que soit le modèle."
        state={state}
        csvName="retard-gateway"
        table={() => timeSeriesTable(ts, series.lag, "ms")}
      >
        <TimeSeriesChart ariaLabel="Retard de la boucle asyncio" ts={ts} stepMs={stepMs} series={series.lag} unit="ms" thresholds={THRESHOLDS} syncGroup={SYNC} />
      </ChartCard>
      <article className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 md:col-span-2 xl:col-span-1">
        <h3 className="text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">Processus de la gateway</h3>
        <dl className="mt-2">
          <Row label="En marche depuis">{formatSeconds(gateway.uptime_seconds)}</Row>
          <Row label="Retard à l'instant" hint="Pire retard de la boucle asyncio depuis le relevé précédent.">
            {formatMs(gateway.event_loop_lag_ms)}
          </Row>
          <Row label="File de capacité" hint="Requêtes qui attendent qu'un modèle entre en mémoire, et le nombre au-delà duquel elles sont refusées.">
            {gateway.queue_enabled ? `${formatExactInt(gateway.queue_waiters)} / ${formatExactInt(gateway.queue_max)}` : "désactivée"}
          </Row>
          <Row label="Tokens réservés" hint="Mis de côté sur les quotas pour les réponses en cours, puis remplacés par la consommation réelle.">
            {formatExactInt(gateway.reserved_tokens)}
          </Row>
          <Row label="Mémoire">{formatBytes(gateway.rss_bytes)}</Row>
          <Row label="Processeur" hint="Part d'un cœur : la gateway n'en utilise qu'un.">
            {gateway.cpu_pct === null ? "—" : `${formatDecimal(gateway.cpu_pct, 0)}\u00a0%`}
          </Row>
        </dl>
      </article>
    </div>
  );
}
