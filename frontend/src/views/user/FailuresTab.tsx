import { useMemo } from "react";
import { truncation, userOutcomes } from "./diagnosis";
import { ActionLink, Card, DataTable, Headline, TD, TD_NUM, type UserActions } from "./parts";
import { Badge } from "../../components/Badge";
import { Button } from "../../components/Button";
import {
  ChartCard,
  OUTCOME,
  OUTCOME_ORDER,
  PhaseBar,
  refusalColor,
  ROLE,
  ShareBars,
  shareTable,
  STATUS,
  Swatch,
  TimeSeriesChart,
  timeSeriesTable,
  type ChartSeries,
  type Segment,
  type ShareItem,
} from "../../components/charts";
import { formatAgo, formatDateTime, formatExactInt, formatPct } from "../../lib/format";
import { finishLabel, httpLabel, OUTCOME_LABELS, refusalLabel } from "../../lib/labels";
import { volumeSeries, type UserPoint, type UserSeries } from "../../lib/userUsage";
import type { UserRecord, UserUsage } from "../../types/api";

/** Le geste qui lève un refus, quand il se fait depuis la fiche. */
function RefusalAction({ reason, actions }: { reason: string; actions: UserActions }) {
  if (reason === "rate_limit" || reason === "quota") {
    return (
      <Button size="xs" onClick={actions.onEdit}>
        Modifier les limites
      </Button>
    );
  }
  if (reason.startsWith("auth")) {
    return (
      <Button size="xs" onClick={actions.onOpenKeys}>
        Gérer les clés
      </Button>
    );
  }
  if (["queue_full", "queue_timeout", "no_capacity"].includes(reason)) return <ActionLink href="#/capacity">Capacité</ActionLink>;
  if (["model_unknown", "model_disabled", "capability"].includes(reason)) return <ActionLink href="#/models">Modèles</ActionLink>;
  return null;
}

function personalNote(reason: string, user: UserRecord, usage: UserUsage): string | null {
  if (reason === "rate_limit") {
    return `Limite actuelle : ${formatExactInt(user.rpm_limit)} par minute ; pic accepté sur la période : ${formatExactInt(usage.rate.peak_rpm)}.`;
  }
  if (reason === "quota" && usage.quota.monthly_token_limit > 0) {
    return `Consommé aujourd'hui : ${formatPct((usage.quota.used_30d + usage.quota.in_flight_tokens) / usage.quota.monthly_token_limit)} du quota.`;
  }
  return null;
}

/** Une part minuscule n'est pas nulle. */
const share = (n: number, total: number) => (n > 0 && n / total < 0.001 ? "< 0,1 %" : formatPct(n / total));

export function FailuresTab({
  user,
  usage,
  series,
  actions,
  onSelect,
}: {
  user: UserRecord;
  usage: UserUsage;
  series: UserSeries;
  actions: UserActions;
  onSelect: (p: UserPoint, granularity: UserSeries["granularity"]) => void;
}) {
  const outcomes = useMemo(() => userOutcomes(usage), [usage]);
  const cut = truncation(usage);
  const { refusals, finish_reasons } = usage.insights;
  const volume = useMemo(() => volumeSeries(series), [series]);
  const lost = outcomes.sent - outcomes.ok;

  const segments: Segment[] = OUTCOME_ORDER.map((id) => ({
    id,
    label: OUTCOME_LABELS[id].label,
    value: outcomes[id],
    color: OUTCOME[id],
    hint: OUTCOME_LABELS[id].explain,
  }));

  const failures = useMemo<ChartSeries[]>(
    () => [
      { id: "refused", label: "Refusées", color: OUTCOME.refused, kind: "bar", data: volume.points.map((p) => p.refused) },
      { id: "errors", label: "En erreur", color: OUTCOME.server_error, kind: "bar", data: volume.points.map((p) => p.errors) },
    ],
    [volume]
  );

  // Où regarder d'abord : la première cause de perte.
  const causes = [
    { n: outcomes.refused, text: `la première cause est un refus${refusals[0] ? ` (${refusalLabel(refusals[0].reason).label.toLowerCase()})` : ""}` },
    { n: outcomes.aborted, text: "la première cause est l'abandon par le client" },
    { n: outcomes.client_error, text: "la première cause est un appel invalide" },
    { n: outcomes.server_error, text: "la première cause est une erreur du serveur" },
  ].sort((a, b) => b.n - a.n);
  const ratio = outcomes.sent > 0 ? lost / outcomes.sent : 0;

  const finishItems: ShareItem[] = finish_reasons.map((f) => {
    const label = finishLabel(f.reason);
    return {
      id: f.reason,
      label: label.label,
      value: f.count,
      color: f.reason === "length" ? STATUS.warn : f.reason === "stop" ? ROLE.generation : ROLE.neutral,
      detail: f.reason === "length" ? `${label.explain} ${label.action ?? ""}` : label.explain,
      href: actions.tabHref("requetes", { finish: f.reason }),
    };
  });

  return (
    <div className="space-y-4">
      <Headline
        tone={outcomes.server_error > 0 && outcomes.server_error / outcomes.sent >= 0.01 ? "warn" : ratio >= 0.05 ? "warn" : "ok"}
        title={lost === 0 ? "Tous ses appels ont abouti" : `${formatExactInt(lost)} appels sur ${formatExactInt(outcomes.sent)} n'ont pas abouti (${formatPct(ratio)})`}
        detail={lost === 0 ? "Aucun refus, aucune erreur, aucun abandon sur la période." : `${causes[0]!.text.charAt(0).toUpperCase()}${causes[0]!.text.slice(1)}.`}
        aside={outcomes.client_error + outcomes.server_error > 0 && <ActionLink href={actions.tabHref("requetes", { status: "error" })}>Ses requêtes en erreur</ActionLink>}
      />

      <Card title="Issue de ses appels" subtitle="Tout ce que le compte a envoyé sur la période, refus compris.">
        <PhaseBar ariaLabel="Issue des appels du compte" segments={segments} unit="count" />
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card
          className="lg:col-span-7"
          flush
          title="Refus prononcés par la gateway"
          subtitle={refusals.length > 0 ? "Arrêtés avant le modèle : ils n'apparaissent pas dans le journal des requêtes." : undefined}
        >
          {refusals.length === 0 ? (
            <p className="flex flex-1 items-center justify-center px-4 py-10 text-center text-xs text-[var(--text-muted)]">Aucun refus sur la période.</p>
          ) : (
            <ul className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)]">
              {refusals.map((r) => {
                const label = refusalLabel(r.reason);
                const note = personalNote(r.reason, user, usage);
                return (
                  <li key={`${r.reason}-${r.status}`} className="flex flex-wrap items-start gap-x-4 gap-y-2 px-4 py-3">
                    <div className="min-w-0 flex-1 basis-64">
                      <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs">
                        <Swatch color={refusalColor(r.reason)} />
                        <span className="font-semibold text-[var(--text-primary)]">{label.label}</span>
                        <span className="tabular-nums text-[var(--text-primary)]">{formatExactInt(r.count)}</span>
                        <span className="text-[11px] tabular-nums text-[var(--text-muted)]">
                          {share(r.count, outcomes.sent)} de ses appels · dernier {formatAgo(r.last_at)} · HTTP {r.status}
                        </span>
                      </p>
                      <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">
                        {label.explain} {note}
                      </p>
                      {label.action && <p className="mt-0.5 text-xs leading-relaxed font-medium text-[var(--text-primary)]">{label.action}</p>}
                    </div>
                    <RefusalAction reason={r.reason} actions={actions} />
                  </li>
                );
              })}
            </ul>
          )}
        </Card>

        <ChartCard
          className="lg:col-span-5"
          title="Quand cela arrive"
          definition="Refus de la gateway et réponses 4xx ou 5xx, sans les abandons du client. Des pics isolés désignent un incident ou une rafale ; un bruit continu, un réglage ou un client à corriger."
          legend={failures}
          table={() => timeSeriesTable(volume.ts, failures, "count")}
          csvName="compte-echecs"
          empty={outcomes.refused + usage.totals.error_count === 0 && { title: "Aucun refus ni erreur", detail: "Rien à montrer sur cette période." }}
        >
          <TimeSeriesChart
            ariaLabel="Refus et erreurs dans le temps"
            ts={volume.ts}
            stepMs={volume.stepMs}
            series={failures}
            unit="requests"
            onSelect={(from) => {
              const point = volume.points.find((p) => p.t === from);
              if (point) onSelect(point, volume.granularity);
            }}
          />
        </ChartCard>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card
          className="lg:col-span-7"
          flush
          title="Codes HTTP"
          subtitle="Réponses rendues par le modèle ou la gateway une fois la requête prise en charge."
        >
          <DataTable
            caption="Codes HTTP du compte"
            columns={[{ label: "Code" }, { label: "Signification" }, { label: "Requêtes", right: true }, { label: "Part", right: true }, { label: "Dernière", right: true }]}
          >
            {usage.status_codes.map((row) => {
              const label = httpLabel(row.status_code);
              return (
                <tr key={row.status_code ?? "none"}>
                  <td className={TD}>
                    <Badge tone={label.tone} mono>
                      {row.status_code ?? "?"}
                    </Badge>
                  </td>
                  <td className={`${TD} min-w-44`}>
                    <span className="text-[var(--text-primary)]">{label.label}</span>
                    <span className="block text-[11px] leading-snug text-[var(--text-muted)]">{label.explain}</span>
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(row.request_count)}</td>
                  <td className={`${TD_NUM} text-[var(--text-muted)]`}>{share(row.request_count, usage.totals.request_count)}</td>
                  <td className={`${TD_NUM} text-[var(--text-muted)]`} title={formatDateTime(row.last_request)}>
                    {formatAgo(row.last_request)}
                  </td>
                </tr>
              );
            })}
          </DataTable>
        </Card>

        <ChartCard
          className="lg:col-span-5"
          title="Comment finissent ses réponses"
          subtitle={
            cut.ratio === null
              ? undefined
              : cut.count === 0
                ? "Aucune réponse coupée."
                : `${formatExactInt(cut.count)} réponses coupées avant la fin, soit ${formatPct(cut.ratio)}.`
          }
          definition="Raison de fin rapportée par le modèle, sur les requêtes réussies qui en portent une."
          height="xs"
          table={shareTable("Fin", finishItems, "count", "Réponses")}
          csvName="compte-fins"
          empty={finishItems.length === 0 && { title: "Raison de fin non mesurée", detail: "Requêtes antérieures à cette mesure, ou sans génération (embeddings)." }}
        >
          <ShareBars items={finishItems} unit="count" />
        </ChartCard>
      </div>
    </div>
  );
}
