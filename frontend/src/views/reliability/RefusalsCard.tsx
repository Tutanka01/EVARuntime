import { useMemo } from "react";
import { formatAgo, formatExactInt, formatPct } from "../../lib/format";
import { httpLabel, refusalLabel } from "../../lib/labels";
import { ChartCard, refusalColor, Sparkline, Swatch, type ChartTable } from "../../components/charts";
import { routeHref } from "../../lib/urlState";
import type { ReliabilityCardProps } from "./Outcomes";

interface Refusal {
  reason: string;
  statuses: number[];
  count: number;
  users: number;
  last: number;
  trend: number[];
}

/** Où corriger, quand la console a l'écran pour. */
const FIX: Record<string, { label: string; href: () => string }> = {
  rate_limit: { label: "Régler les limites", href: () => routeHref("users") },
  quota: { label: "Régler les quotas", href: () => routeHref("users") },
  auth_invalid: { label: "Voir les clés à surveiller", href: () => routeHref("users", { voir: "cles" }) },
  model_unknown: { label: "Voir le registre", href: () => routeHref("models") },
  model_disabled: { label: "Voir le registre", href: () => routeHref("models") },
  capability: { label: "Voir le registre", href: () => routeHref("models") },
  load_failed: { label: "Voir les modèles", href: () => routeHref("models") },
  queue_full: { label: "Voir la capacité", href: () => routeHref("capacity") },
  queue_timeout: { label: "Voir la capacité", href: () => routeHref("capacity") },
  no_capacity: { label: "Voir la capacité", href: () => routeHref("capacity") },
};

// « 0 % » ferait croire qu'il n'y a rien.
const shareText = (n: number, total: number) => (total > 0 && n / total < 0.001 ? "<\u00a00,1\u00a0%" : formatPct(total > 0 ? n / total : null));

export function RefusalsCard({ state }: ReliabilityCardProps) {
  const d = state.data;
  const rows = useMemo<Refusal[]>(() => {
    const byReason = new Map<string, Refusal>();
    for (const r of d?.refusals ?? []) {
      const row = byReason.get(r.reason);
      if (!row) {
        const trend = (d?.refusal_series ?? []).map((p) => p.by_reason[r.reason] ?? 0);
        byReason.set(r.reason, { reason: r.reason, statuses: [r.status], count: r.count, users: r.users, last: r.last_at, trend });
        continue;
      }
      row.statuses.push(r.status);
      row.count += r.count;
      // Les mêmes comptes peuvent recevoir deux codes : le plus grand effectif est un minimum sûr.
      row.users = Math.max(row.users, r.users);
      row.last = Math.max(row.last, r.last_at);
    }
    return [...byReason.values()].sort((a, b) => b.count - a.count);
  }, [d]);
  const total = d?.totals.refused ?? 0;
  const received = d ? total + d.totals.ok + d.totals.aborted + d.totals.client_error + d.totals.server_error : 0;

  return (
    <ChartCard
      title="Refus avant modèle, par raison"
      subtitle={received > 0 && total > 0 ? `${formatPct(total / received)} des requêtes reçues ont été arrêtées par la gateway.` : null}
      definition="La gateway répond elle-même, sans solliciter de modèle. Le graphe miniature suit la période, chaque raison à sa propre échelle."
      state={state}
      empty={rows.length === 0 && { title: "Aucun refus", detail: "La gateway a transmis à un modèle toutes les requêtes reçues sur la période." }}
      csvName="fiabilite-refus"
      table={() => refusalTable(rows, total)}
      height="sm"
    >
      <ul className="-my-3 divide-y divide-[var(--border-subtle)]">
        {rows.map((r) => {
          const label = refusalLabel(r.reason);
          const fix = FIX[r.reason];
          return (
            <li key={r.reason} className="grid items-center gap-x-6 gap-y-2 py-3 md:grid-cols-[13rem_minmax(0,1fr)_9rem]">
              <div className="min-w-0">
                <p className="flex items-center gap-2 text-xs font-medium text-[var(--text-primary)]">
                  <Swatch color={refusalColor(r.reason)} />
                  {label.label}
                </p>
                <p className="mt-1 text-xl leading-6 font-semibold tracking-tight tabular-nums text-[var(--text-primary)]">
                  {formatExactInt(r.count)}
                  <span className="ml-2 text-[11px] font-normal tracking-normal text-[var(--text-muted)]">{shareText(r.count, total)} des refus</span>
                </p>
              </div>
              <div className="min-w-0 text-xs leading-relaxed">
                <p className="text-[var(--text-secondary)]">{label.explain}</p>
                {label.action && <p className="text-[var(--text-primary)]">{label.action}</p>}
                <p className="mt-0.5 flex flex-wrap gap-x-3 text-[11px] text-[var(--text-muted)]">
                  <span title={r.statuses.map((s) => httpLabel(s).label).join(", ")}>HTTP {r.statuses.join(", ")}</span>
                  <span>{r.users > 0 ? `${formatExactInt(r.users)} utilisateur${r.users > 1 ? "s" : ""}` : "auteur inconnu"}</span>
                  <span>dernier {formatAgo(r.last)}</span>
                  {fix && (
                    <a href={fix.href()} className="font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
                      {fix.label}
                    </a>
                  )}
                </p>
              </div>
              <Sparkline data={r.trend} kind="bar" color={refusalColor(r.reason)} className="h-8 w-full" />
            </li>
          );
        })}
      </ul>
    </ChartCard>
  );
}

function refusalTable(rows: readonly Refusal[], total: number): ChartTable {
  return {
    columns: [{ label: "Raison" }, { label: "Codes HTTP" }, { label: "Refus", unit: "count" }, { label: "Part", unit: "ratio" }, { label: "Utilisateurs", unit: "count" }],
    rows: rows.map((r) => [refusalLabel(r.reason).label, r.statuses.join(", "), r.count, total > 0 ? r.count / total : null, r.users]),
  };
}
