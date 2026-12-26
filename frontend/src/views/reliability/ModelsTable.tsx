import type { ReactNode } from "react";
import type { ReliabilityInsights } from "../../types/insights";
import { formatExactInt, formatPct } from "../../lib/format";
import { routeHref, setUrlParams } from "../../lib/urlState";
import { ChartCard, modelColor, OUTCOME, PhaseBar, Swatch, type ChartTable } from "../../components/charts";
import type { ReliabilityCardProps } from "./Outcomes";

type Row = ReliabilityInsights["per_model"][number];

const received = ({ totals: t }: Row) => t.ok + t.client_error + t.server_error + t.aborted + t.refused;
/** Sur les requêtes confiées au modèle : un refus ne dit rien de sa santé. */
const errorRate = ({ totals: t }: Row) => {
  const served = t.ok + t.client_error + t.server_error + t.aborted;
  return served > 0 ? t.server_error / served : null;
};

export function ModelsTable({ state }: ReliabilityCardProps) {
  const d = state.data;
  const rows = d?.per_model ?? [];
  const worst = rows.filter((r) => received(r) >= 20 && (errorRate(r) ?? 0) > 0).sort((a, b) => (errorRate(b) ?? 0) - (errorRate(a) ?? 0))[0];
  return (
    <ChartCard
      title="Santé par modèle"
      subtitle={worst && rows.length > 1 ? `${worst.model} échoue le plus souvent : ${formatPct(errorRate(worst))} de ses requêtes finissent en erreur serveur.` : null}
      definition="Le taux d'erreur porte sur les requêtes confiées au modèle. Les refus visent un modèle nommé dans l'appel ; ceux sans modèle (clé absente) ne sont pas répartis ici. Les nombres soulignés ouvrent les requêtes concernées."
      state={state}
      empty={rows.length === 0 && { title: "Aucun modèle à juger", detail: "Ni requête, ni incident sur la période." }}
      csvName="fiabilite-modeles"
      table={() => modelsTable(rows)}
      height="xs"
    >
      <div className="-mx-4 -mb-3.5 overflow-x-auto" tabIndex={0} role="region" aria-label="Santé par modèle">
        <table className="w-full min-w-[56rem] text-xs">
          <thead className="border-y border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] text-[var(--text-muted)]">
            <tr>
              <Head left>Modèle</Head>
              <Head>Reçues</Head>
              <Head left>Répartition des échecs</Head>
              <Head>Taux d&apos;erreur</Head>
              <Head>Err. serveur</Head>
              <Head>Err. client</Head>
              <Head>Abandons</Head>
              <Head>Refus</Head>
              <Head>Tronquées</Head>
              <Head>Arrêts</Head>
              <Head>Évictions</Head>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {rows.map((r) => {
              const { totals: t } = r;
              const stops = r.crashes + r.load_failures;
              return (
                <tr key={r.model}>
                  <th scope="row" className="py-2.5 pr-2.5 pl-4 text-left font-normal">
                    <button
                      type="button"
                      title={d?.model ? r.model : `Limiter la vue à ${r.model}`}
                      onClick={() => setUrlParams({ model: r.model })}
                      className="flex max-w-60 cursor-pointer items-center gap-2 underline-offset-2 hover:underline"
                    >
                      <Swatch color={modelColor(r.model)} />
                      <span className="truncate font-mono font-medium text-[var(--text-primary)]">{r.model}</span>
                    </button>
                  </th>
                  <Cell>{formatExactInt(received(r))}</Cell>
                  <td className="w-40 px-2.5 py-2.5">
                    <PhaseBar
                      compact
                      unit="requests"
                      ariaLabel="Échecs"
                      segments={[
                        { id: "aborted", label: "Abandons", value: t.aborted, color: OUTCOME.aborted },
                        { id: "client", label: "Erreurs client", value: t.client_error, color: OUTCOME.client_error },
                        { id: "refused", label: "Refus", value: t.refused, color: OUTCOME.refused },
                        { id: "server", label: "Erreurs serveur", value: t.server_error, color: OUTCOME.server_error },
                      ]}
                    />
                  </td>
                  <Cell strong>{formatPct(errorRate(r))}</Cell>
                  <Cell href={t.server_error > 0 ? routeHref("usage", { model: r.model, status: "server_error" }) : undefined}>{formatExactInt(t.server_error)}</Cell>
                  <Cell href={t.client_error > 0 ? routeHref("usage", { model: r.model, status: "client_error" }) : undefined}>{formatExactInt(t.client_error)}</Cell>
                  <Cell href={t.aborted > 0 ? routeHref("usage", { model: r.model, status: "aborted" }) : undefined}>{formatExactInt(t.aborted)}</Cell>
                  <Cell>{formatExactInt(t.refused)}</Cell>
                  <Cell href={r.truncated_ratio ? routeHref("usage", { model: r.model, finish: "length" }) : undefined}>{formatPct(r.truncated_ratio)}</Cell>
                  <Cell danger={stops > 0} title={`${formatExactInt(r.crashes)} arrêt(s) brutal(aux), ${formatExactInt(r.load_failures)} chargement(s) raté(s)`}>
                    {formatExactInt(stops)}
                  </Cell>
                  <Cell>{formatExactInt(r.evictions)}</Cell>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </ChartCard>
  );
}

function Head({ left = false, children }: { left?: boolean; children: ReactNode }) {
  return (
    <th scope="col" className={`px-2.5 py-2 font-medium first:pl-4 last:pr-4 whitespace-nowrap ${left ? "text-left" : "text-right"}`}>
      {children}
    </th>
  );
}

function Cell({ children, href, strong, danger, title }: { children: ReactNode; href?: string; strong?: boolean; danger?: boolean; title?: string }) {
  const tone = danger ? "font-semibold text-[var(--signal-danger-text)]" : strong ? "font-semibold text-[var(--text-primary)]" : "text-[var(--text-secondary)]";
  return (
    <td title={title} className={`px-2.5 py-2.5 text-right last:pr-4 whitespace-nowrap tabular-nums ${tone}`}>
      {href ? (
        <a href={href} className="underline decoration-[var(--text-faint)] decoration-dotted underline-offset-[3px] hover:text-[var(--text-primary)] hover:decoration-solid">
          {children}
        </a>
      ) : (
        children
      )}
    </td>
  );
}

function modelsTable(rows: readonly Row[]): ChartTable {
  return {
    columns: [
      { label: "Modèle" },
      ...["Réussies", "Erreurs serveur", "Erreurs client", "Abandons", "Refus"].map((label) => ({ label, unit: "count" as const })),
      { label: "Taux d'erreur", unit: "ratio" },
      { label: "Tronquées", unit: "ratio" },
      ...["Arrêts brutaux", "Chargements ratés", "Évictions"].map((label) => ({ label, unit: "count" as const })),
    ],
    rows: rows.map((r) => [
      r.model, r.totals.ok, r.totals.server_error, r.totals.client_error, r.totals.aborted, r.totals.refused,
      errorRate(r), r.truncated_ratio, r.crashes, r.load_failures, r.evictions,
    ]),
  };
}
