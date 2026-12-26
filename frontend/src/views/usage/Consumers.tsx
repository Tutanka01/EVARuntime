import type { InsightPeriod, TrafficInsights } from "../../types/insights";
import { formatAgo, formatCompactNumber, formatExactInt, formatPct } from "../../lib/format";
import { endpointLabel } from "../../lib/labels";
import { useModelFilter } from "../../lib/urlState";
import { userHref } from "../../lib/userUsage";
import { ChartCard, type ChartTable, modelColor, ROLE, ShareBars, shareTable, type ShareItem, type Unit } from "../../components/charts";
import type { TrafficCardProps } from "./Volumes";

const TOP = 6;
/** Volumes : l'ordre de grandeur suffit, la valeur exacte est dans le tableau. */
const TOKENS: Unit = { format: (v) => `${formatCompactNumber(v)}\u00a0tok.`, axis: () => ({ factor: 1, label: "tokens" }) };

const requests = (n: number) => `${formatExactInt(n)}\u00a0requête${n > 1 ? "s" : ""}`;

export function UsersCard({ state, period }: TrafficCardProps & { period: InsightPeriod }) {
  const t = state.data;
  const total = t ? t.totals.prompt_tokens + t.totals.completion_tokens : 0;
  const top = t?.top_users ?? [];
  // La fiche compte en jours : la semaine est le plus court contexte utile.
  const all: ShareItem[] = top.map((u) => ({
    id: u.username,
    label: u.username,
    value: u.tokens,
    detail: `${requests(u.requests)} · dernière ${formatAgo(u.last_request)}`,
    href: userHref(u.username, { preset: period === "30d" ? "30" : "7" }),
  }));
  const items = all.slice(0, TOP);
  // L'API ne nomme que les premiers : le reste se déduit du total.
  const others = (t?.totals.active_users ?? 0) - items.length;
  if (others > 0) {
    const rest = total - items.reduce((acc, u) => acc + u.value, 0);
    items.push({ id: "__rest__", label: `Autres utilisateurs (${others})`, value: Math.max(0, rest), color: ROLE.neutral, last: true });
  }
  const lead = top.slice(0, 3).reduce((acc, u) => acc + u.tokens, 0);
  return (
    <ChartCard
      title="Principaux consommateurs"
      subtitle={
        top.length > 3 && total > 0
          ? `Les trois premiers utilisent ${formatPct(lead / total)} des tokens.`
          : top[0] && total > 0
            ? `${top[0].username} utilise ${formatPct(top[0].tokens / total)} des tokens.`
            : null
      }
      definition="Tokens d'entrée et de sortie de chaque utilisateur sur la période. Le nom ouvre sa fiche."
      state={state}
      empty={top.length === 0 && { title: "Aucun utilisateur actif", detail: "Personne n'a appelé un modèle sur la période." }}
      csvName="trafic-utilisateurs"
      table={usersTable(top, total)}
      height="sm"
    >
      <ShareBars items={items} unit={TOKENS} />
    </ChartCard>
  );
}

export function ModelsCard({ state, onSelect }: TrafficCardProps & { onSelect: (model: string) => void }) {
  const t = state.data;
  const models = t?.models ?? [];
  const items: ShareItem[] = models.map((m) => ({
    id: m.model,
    label: m.model,
    value: m.tokens,
    color: modelColor(m.model),
    detail: (
      <button type="button" onClick={() => onSelect(m.model)} className="cursor-pointer text-left underline-offset-2 hover:text-[var(--text-primary)] hover:underline">
        {requests(m.requests)}, {formatExactInt(m.requests > 0 ? m.tokens / m.requests : 0)} tokens en moyenne
      </button>
    ),
    href: `#/models/${encodeURIComponent(m.model)}`,
  }));
  const [filter] = useModelFilter();
  const total = models.reduce((acc, m) => acc + m.requests, 0);
  const cited = models.find((m) => m.model === filter) ?? [...models].sort((a, b) => b.requests - a.requests)[0];
  return (
    <ChartCard
      title="Modèles sollicités"
      subtitle={
        cited && total > 0 ? `${cited.model} reçoit ${formatPct(cited.requests / total)} des requêtes.` : null
      }
      definition="Part des tokens par modèle, tous modèles confondus même si la vue est filtrée. Le nom ouvre sa fiche, le nombre de requêtes filtre la vue."
      state={state}
      empty={models.length === 0 && { title: "Aucun modèle sollicité", detail: "Aucune requête n'est parvenue à un modèle sur la période." }}
      csvName="trafic-modeles"
      table={shareTable("Modèle", items, "tokens", "Tokens")}
      height="sm"
    >
      <ShareBars items={items} unit={TOKENS} mono />
    </ChartCard>
  );
}

function usersTable(top: TrafficInsights["top_users"], total: number): ChartTable {
  return {
    columns: [{ label: "Utilisateur" }, { label: "Requêtes", unit: "count" }, { label: "Tokens", unit: "tokens" }, { label: "Part", unit: "ratio" }],
    rows: top.map((u) => [u.username, u.requests, u.tokens, total > 0 ? u.tokens / total : null]),
  };
}

/** Routes et fonctions : ce que les clients utilisent vraiment de l'API. */
export function CallersCard({ state }: TrafficCardProps) {
  const t = state.data;
  const items: ShareItem[] = (t?.endpoints ?? []).map((e) => {
    const label = endpointLabel(e.endpoint);
    return { id: e.endpoint, label: label.label, value: e.requests, detail: label.explain };
  });
  const f = t?.features;
  const uses = f
    ? [
        { label: "Réponse en flux", n: f.streamed, hint: "Le client reçoit la réponse au fil de la génération." },
        { label: "Outils déclarés", n: f.with_tools, hint: "La requête propose des fonctions que le modèle peut appeler." },
        { label: "Images jointes", n: f.with_images, hint: "Le prompt contient au moins une image." },
      ]
    : [];
  return (
    <ChartCard
      title="Routes et fonctions"
      subtitle={f && f.measured > 0 ? `${formatPct(f.streamed / f.measured)} des appels demandent une réponse en flux.` : null}
      definition="Routes OpenAI appelées et fonctions demandées. Les requêtes antérieures à cette mesure ne sont pas comptées."
      state={state}
      empty={items.length === 0 && { title: "Pas encore mesuré", detail: "Les routes sont relevées depuis la dernière mise à jour de la gateway : les prochaines requêtes apparaîtront ici." }}
      csvName="trafic-routes"
      table={shareTable("Route", items, "requests", "Requêtes")}
      height="sm"
    >
      <ShareBars items={items} unit="requests" />
      {f && f.measured > 0 && (
        <dl className="mt-4 space-y-2 border-t border-[var(--border-subtle)] pt-3 text-xs">
          {uses.map((u) => (
            <div key={u.label} className="flex items-baseline justify-between gap-3" title={u.hint}>
              <dt className="text-[var(--text-secondary)]">{u.label}</dt>
              <dd className="tabular-nums text-[var(--text-primary)]">
                {formatExactInt(u.n)}
                <span className="ml-2 inline-block w-12 text-right text-[11px] text-[var(--text-muted)]">{formatPct(u.n / f.measured)}</span>
              </dd>
            </div>
          ))}
        </dl>
      )}
    </ChartCard>
  );
}
