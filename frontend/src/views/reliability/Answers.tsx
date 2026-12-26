import type { ReliabilityInsights } from "../../types/insights";
import { formatExactInt, formatPct } from "../../lib/format";
import { finishLabel, httpLabel } from "../../lib/labels";
import { routeHref } from "../../lib/urlState";
import { ChartCard, OUTCOME, ROLE, ShareBars, shareTable, type ChartColor, type ShareItem } from "../../components/charts";
import type { ReliabilityCardProps } from "./Outcomes";

const codeColor = (status: number, source: "model" | "gateway"): ChartColor => {
  if (source === "gateway") return status >= 500 ? OUTCOME.server_error : OUTCOME.refused;
  if (status === 499) return OUTCOME.aborted;
  return status >= 500 ? OUTCOME.server_error : OUTCOME.client_error;
};

function codeItems(d: ReliabilityInsights | null, source: "model" | "gateway"): ShareItem[] {
  return (d?.status_codes ?? [])
    .filter((c) => c.source === source && c.status !== 200)
    .map((c) => {
      const label = httpLabel(c.status);
      return {
        id: String(c.status),
        label: `${c.status} · ${label.label}`,
        value: c.count,
        color: codeColor(c.status, source),
        // Les refus ont déjà leur explication, raison par raison.
        detail: source === "model" ? (label.action ?? label.explain) : undefined,
        // Seules les requêtes parvenues à un modèle sont dans le journal.
        href: source === "model" ? routeHref("usage", { status: c.status === 499 ? "aborted" : c.status >= 500 ? "server_error" : "client_error" }) : undefined,
      };
    });
}

export function CodesCard({ state }: ReliabilityCardProps) {
  const d = state.data;
  const model = codeItems(d, "model");
  const gateway = codeItems(d, "gateway");
  const table = () => {
    const rows = [...model.map((i) => ({ ...i, id: `m${i.id}`, label: `Modèle ${i.label}` })), ...gateway.map((i) => ({ ...i, id: `g${i.id}`, label: `Gateway ${i.label}` }))];
    return shareTable("Code", rows, "count", "Réponses");
  };
  return (
    <ChartCard
      title="Codes d'erreur HTTP"
      subtitle={d && d.totals.ok > 0 ? `En plus de ${formatExactInt(d.totals.ok)} réponses 200, non dessinées.` : null}
      definition="« Pendant l'appel au modèle » : la requête avait été acceptée. « Avant le modèle » : la gateway l'a refusée elle-même. Un même code n'a pas la même cause des deux côtés."
      state={state}
      empty={model.length + gateway.length === 0 && { title: "Aucun code d'erreur", detail: "Toutes les réponses de la période sont des 200." }}
      csvName="fiabilite-codes"
      table={table}
      height="sm"
    >
      <div className="grid gap-x-6 gap-y-5 sm:grid-cols-2">
        <Side title="Pendant l'appel au modèle" items={model} none="Aucune erreur pendant un appel." />
        <Side title="Avant le modèle" items={gateway} none="Aucun refus de la gateway." />
      </div>
    </ChartCard>
  );
}

function Side({ title, items, none }: { title: string; items: ShareItem[]; none: string }) {
  return (
    <div className="min-w-0">
      <h4 className="mb-2.5 text-[11px] font-medium text-[var(--text-secondary)]">{title}</h4>
      {items.length > 0 ? <ShareBars items={items} unit="count" /> : <p className="text-xs text-[var(--text-muted)]">{none}</p>}
    </div>
  );
}

const ENDING_COLOR: Record<string, ChartColor> = {
  stop: ROLE.generation,
  tool_calls: ROLE.prompt,
  function_call: ROLE.prompt,
  length: ROLE.wait,
};

export function EndingsCard({ state }: ReliabilityCardProps) {
  const d = state.data;
  const total = (d?.finish_reasons ?? []).reduce((acc, f) => acc + f.count, 0);
  const cut = d?.finish_reasons.find((f) => f.reason === "length")?.count ?? 0;
  const worst = [...(d?.per_model ?? [])].sort((a, b) => (b.truncated_ratio ?? 0) - (a.truncated_ratio ?? 0))[0];
  const items: ShareItem[] = (d?.finish_reasons ?? []).map((f) => {
    const label = finishLabel(f.reason);
    return {
      id: f.reason,
      label: label.label,
      value: f.count,
      color: ENDING_COLOR[f.reason] ?? ROLE.neutral,
      detail: label.action ? `${label.explain} ${label.action}` : label.explain,
      href: routeHref("usage", { finish: f.reason }),
    };
  });
  return (
    <ChartCard
      title="Comment les réponses se terminent"
      subtitle={
        total === 0
          ? null
          : cut === 0
            ? "Aucune réponse tronquée."
            : `${formatPct(cut / total)} des réponses sont tronquées${
                !d?.model && worst?.truncated_ratio && (d?.per_model.length ?? 0) > 1 ? `, jusqu'à ${formatPct(worst.truncated_ratio)} sur ${worst.model}` : ""
              }.`
      }
      definition="Raison de fin rapportée par le modèle sur les requêtes réussies. Une réponse tronquée est comptée comme réussie : le client reçoit un 200, mais un texte coupé."
      state={state}
      empty={total === 0 && { title: "Pas encore mesuré", detail: "Aucune réponse générée sur la période, ou requêtes antérieures à cette mesure." }}
      csvName="fiabilite-fins"
      table={shareTable("Raison de fin", items, "requests", "Requêtes")}
      height="sm"
    >
      <ShareBars items={items} unit="requests" />
    </ChartCard>
  );
}
