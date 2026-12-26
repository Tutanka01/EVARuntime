import { useMemo, type ReactNode } from "react";
import { Card, Count, DataTable, Headline, TD, TD_NUM, type UserActions } from "./parts";
import { Badge, type BadgeTone } from "../../components/Badge";
import { Button } from "../../components/Button";
import { ChartCard, exportTable, Meter, ROLE, SectionHeader, TimeSeriesChart, timeSeriesTable, type ChartSeries } from "../../components/charts";
import { formatAgo, formatCompactNumber, formatDateTime, formatExactInt, formatInstant, formatPct, formatShortDate } from "../../lib/format";
import type { Insight } from "../../lib/insights";
import { keyAttentionLabel } from "../../lib/labels";
import { dayStart, formatPlainDay, keyCondition, type KeyCondition, type QuotaForecast } from "../../lib/userUsage";
import type { KeyRecord, UserRecord, UserUsage, UserUsageKey } from "../../types/api";

const CONDITION: Partial<Record<KeyCondition, { label: string; explain: string; tone: BadgeTone }>> = {
  ok: { label: "En ordre", explain: "Utilisée récemment, loin de son échéance.", tone: "ok" },
  new: { label: "Nouvelle", explain: "Créée il y a moins de 7 jours, pas encore utilisée.", tone: "info" },
  revoked: { label: "Révoquée", explain: "Refusée à chaque appel ; gardée pour l'historique.", tone: "neutral" },
};

const TOKENS = { format: formatCompactNumber, axis: (max: number) => (max >= 1e6 ? { factor: 1e6, label: "M tokens" } : max >= 1e4 ? { factor: 1e3, label: "k tokens" } : { factor: 1, label: "tokens" }), integer: false };

function quotaHeadline(usage: UserUsage, forecast: QuotaForecast | null): { tone: "ok" | "warn" | "danger" | "neutral"; title: string; detail: string } {
  const limit = usage.quota.monthly_token_limit;
  const used = usage.quota.used_30d + usage.quota.in_flight_tokens;
  const pace = forecast?.perDay != null ? `${formatCompactNumber(Math.round(forecast.perDay))} tokens par jour sur les 7 derniers jours` : null;
  if (limit <= 0) {
    return { tone: "neutral", title: "Aucun quota : consommation illimitée", detail: `${formatCompactNumber(used)} tokens sur 30 jours${pace ? `, ${pace}` : ""}. Un quota protège la machine d'un client qui s'emballe.` };
  }
  if (used >= limit) {
    return {
      tone: "danger",
      title: `Quota épuisé : ${formatPct(used / limit)} de la limite`,
      detail: forecast?.recoversOn
        ? `Ses requêtes sont refusées. Sans nouvelle consommation, la fenêtre de 30 jours repasse sous la limite vers le ${formatPlainDay(forecast.recoversOn)}.`
        : "Ses requêtes sont refusées jusqu'à ce que d'anciennes consommations sortent de la fenêtre de 30 jours.",
    };
  }
  if (forecast === null || forecast.perDay === null || forecast.projected === null) {
    return { tone: "ok", title: `${formatPct(used / limit)} du quota consommé`, detail: "Moins de 7 jours d'historique : trop peu pour projeter une date d'épuisement." };
  }
  if (forecast.exhaustedOn) {
    return { tone: "warn", title: `Quota épuisé vers le ${formatPlainDay(forecast.exhaustedOn)} si le rythme se maintient`, detail: `${formatPct(used / limit)} consommé aujourd'hui, ${pace}.` };
  }
  return {
    tone: used / limit >= 0.8 ? "warn" : "ok",
    title: `Quota suffisant : ${formatPct(used / limit)} consommé, ${formatPct(forecast.projected / limit)} au rythme actuel`,
    detail: `${pace!.charAt(0).toUpperCase()}${pace!.slice(1)}. À ce rythme, la limite n'est pas atteinte dans les 30 prochains jours.`,
  };
}

function QuotaChart({ usage, forecast, history }: { usage: UserUsage; forecast: QuotaForecast | null; history: Pick<Insight<unknown>, "data" | "error" | "loading" | "stale" | "reload"> }) {
  const limit = usage.quota.monthly_token_limit;
  const ts = useMemo(() => (forecast?.days ?? []).map((d) => dayStart(d.day)), [forecast]);
  const series = useMemo<ChartSeries[]>(
    () => [
      { id: "used", label: "Consommé sur 30 jours glissants", color: ROLE.primary, kind: "area", data: (forecast?.days ?? []).map((d) => d.used) },
      { id: "projected", label: "Au rythme des 7 derniers jours", color: ROLE.neutral, dashed: true, data: (forecast?.days ?? []).map((d) => d.projected) },
    ],
    [forecast]
  );
  const thresholds = useMemo(() => [{ value: limit, label: "Quota" }], [limit]);
  return (
    <ChartCard
      className="lg:col-span-8"
      title="Consommation glissante et projection"
      subtitle="Chaque jour ajoute sa consommation et retire celle d'un mois plus tôt : la courbe peut redescendre."
      definition="Pour chaque jour UTC, somme des tokens des 30 jours précédents. La projection rejoue la sortie des anciens jours et ajoute la moyenne quotidienne des 7 derniers."
      legend={series}
      state={history}
      table={() => timeSeriesTable(ts, series, "tokens")}
      csvName="compte-quota"
    >
      <TimeSeriesChart ariaLabel="Consommation glissante sur 30 jours et projection" ts={ts} stepMs={86_400_000} series={series} unit={TOKENS} thresholds={thresholds} />
    </ChartCard>
  );
}

interface KeyRow {
  id: string;
  key: KeyRecord | null;
  usage: UserUsageKey | null;
}

/** Toutes les clés du compte, et l'usage sans clé connue (lignes anciennes). */
function keyRows(keys: readonly KeyRecord[], used: readonly UserUsageKey[]): KeyRow[] {
  const byPrefix = new Map(used.map((u) => [u.key_prefix, u]));
  const known = new Set(keys.map((k) => k.key_prefix));
  const rank: Record<KeyCondition, number> = { expired: 0, expires_soon: 1, dormant: 2, never_used: 3, ok: 4, new: 5, revoked: 6 };
  return [
    ...[...keys]
      .sort((a, b) => rank[keyCondition(a)] - rank[keyCondition(b)])
      .map((k) => ({ id: k.key_prefix, key: k, usage: byPrefix.get(k.key_prefix) ?? null })),
    ...used.filter((u) => u.key_prefix === null || !known.has(u.key_prefix)).map((u) => ({ id: u.key_prefix ?? "none", key: null, usage: u })),
  ];
}

export function QuotaKeysTab({
  user,
  usage,
  keys,
  history,
  forecast,
  periodBar,
  actions,
}: {
  user: UserRecord;
  usage: UserUsage;
  keys: Insight<KeyRecord[]>;
  history: Insight<unknown>;
  forecast: QuotaForecast | null;
  periodBar: ReactNode;
  actions: UserActions;
}) {
  const { quota, rate } = usage;
  const limit = quota.monthly_token_limit;
  const used = quota.used_30d + quota.in_flight_tokens;
  const editable = !user.anonymized_at;
  const rows = useMemo(() => keyRows(keys.data ?? [], usage.by_key), [keys.data, usage.by_key]);
  const watch = (keys.data ?? []).filter((k) => !["ok", "new", "revoked"].includes(keyCondition(k))).length;
  const usable = (keys.data ?? []).filter((k) => !["revoked", "expired"].includes(keyCondition(k))).length;
  const edit = editable && <Button onClick={actions.onEdit}>Modifier les limites</Button>;

  return (
    <div className="space-y-4">
      <Headline {...quotaHeadline(usage, forecast)} aside={edit} />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {limit > 0 && <QuotaChart usage={usage} forecast={forecast} history={history} />}
        <Card className={limit > 0 ? "lg:col-span-4" : "lg:col-span-12"} title="Limites du compte" subtitle="Relevé à l'actualisation.">
          <div className={limit > 0 ? "space-y-5" : "grid gap-5 sm:grid-cols-2"}>
            {limit > 0 && (
              <Meter
                label="Tokens sur 30 jours"
                value={used}
                max={limit}
                unit={{ format: formatCompactNumber, axis: () => ({ factor: 1, label: "" }) }}
                warn={limit * 0.8}
                danger={limit}
                detail={quota.in_flight_tokens > 0 ? `Dont ${formatCompactNumber(quota.in_flight_tokens)} réservés par des requêtes en cours.` : `${formatExactInt(Math.max(0, limit - used))} tokens restants.`}
              />
            )}
            <Meter
              label="Requêtes sur la dernière minute"
              value={rate.current_rpm}
              max={rate.rpm_limit}
              unit="count"
              warn={rate.rpm_limit * 0.8}
              danger={rate.rpm_limit}
              detail="Au-delà, les appels sont refusés (429) sans atteindre le modèle."
            />
            <Meter
              label="Pic accepté sur la période"
              value={rate.peak_rpm}
              max={rate.rpm_limit}
              unit="count"
              warn={rate.rpm_limit * 0.8}
              detail={rate.peak_rpm_at ? `Le ${formatInstant(Date.parse(`${rate.peak_rpm_at.replace(" ", "T")}Z`))}.` : "Aucune requête sur la période."}
            />
          </div>
        </Card>
      </div>

      <SectionHeader
        title="Ses clés API"
        description={
          keys.data === null
            ? undefined
            : usable === 0
              ? "Aucune clé utilisable : ce compte ne peut pas appeler la gateway."
              : watch === 0
                ? `${usable} clé${usable > 1 ? "s" : ""} utilisable${usable > 1 ? "s" : ""}, aucune à revoir.`
                : `${usable} clé${usable > 1 ? "s" : ""} utilisable${usable > 1 ? "s" : ""}, ${watch} à revoir.`
        }
        aside={<Button onClick={actions.onOpenKeys}>{editable ? "Créer ou révoquer une clé" : "Voir les clés"}</Button>}
      />
      {periodBar}
      <Card
        flush
        title="Santé et usage par clé"
        subtitle="Requêtes, tokens et erreurs portent sur la période choisie ; l'état et le dernier usage sont actuels."
        aside={
          <Button
            size="xs"
            disabled={rows.length === 0}
            onClick={() =>
              exportTable("compte-cles", {
                columns: ["Préfixe", "Nom", "État", "Créée", "Dernier usage", "Expiration", "Requêtes", "Tokens", "Erreurs"].map((label) => ({ label })),
                rows: rows.map(({ key: k, usage: u }) => [
                  k?.key_prefix ?? u?.key_prefix ?? null,
                  k?.name ?? u?.name ?? null,
                  k ? (CONDITION[keyCondition(k)] ?? keyAttentionLabel(keyCondition(k))).label : null,
                  k?.created_at ?? null,
                  k?.last_used ?? null,
                  k?.expires_at ?? null,
                  u?.request_count ?? 0,
                  u?.total_tokens ?? 0,
                  u?.error_count ?? 0,
                ]),
              })
            }
          >
            Exporter CSV
          </Button>
        }
      >
        {keys.data === null ? (
          <p className="px-4 py-10 text-center text-xs text-[var(--text-muted)]">{keys.error ?? "Chargement des clés…"}</p>
        ) : rows.length === 0 ? (
          <p className="px-4 py-10 text-center text-xs text-[var(--text-muted)]">Aucune clé n&apos;a été créée pour ce compte.</p>
        ) : (
          <DataTable
            caption="Clés du compte"
            columns={[
              { label: "Clé" },
              { label: "État" },
              { label: "Dernier usage", right: true },
              { label: "Expiration", right: true },
              { label: "Requêtes", right: true },
              { label: "Tokens", right: true },
              { label: "Erreurs", right: true },
            ]}
          >
            {rows.map(({ id, key: k, usage: u }) => {
              const condition = k ? keyCondition(k) : null;
              const state = condition && (CONDITION[condition] ?? keyAttentionLabel(condition));
              return (
                <tr key={id}>
                  <td className={TD}>
                    <span className="font-medium text-[var(--text-primary)]">{k ? (k.name ?? "Sans nom") : (u?.name ?? "Sans clé connue")}</span>
                    <span className="block font-mono text-[11px] text-[var(--text-muted)]">{k ? `${k.key_prefix}…` : u?.key_prefix ? `${u.key_prefix}…` : "Lignes sans clé enregistrée"}</span>
                  </td>
                  <td className={`${TD} min-w-52`}>
                    {state ? (
                      <>
                        <Badge tone={state.tone}>{state.label}</Badge>
                        <span className="mt-1 block text-[11px] leading-snug text-[var(--text-muted)]">{state.explain}</span>
                      </>
                    ) : (
                      "—"
                    )}
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-secondary)]`} title={k ? formatDateTime(k.last_used) : undefined}>
                    {k ? (k.last_used ? formatAgo(k.last_used) : "Jamais") : formatAgo(u?.last_request)}
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-secondary)]`}>
                    {k?.expires_at ? (
                      <>
                        {formatShortDate(k.expires_at)}
                        <span className="block text-[11px] text-[var(--text-muted)]">{formatAgo(k.expires_at)}</span>
                      </>
                    ) : k ? (
                      "Aucune"
                    ) : (
                      "—"
                    )}
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(u?.request_count ?? 0)}</td>
                  <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatCompactNumber(u?.total_tokens ?? 0)}</td>
                  <td className={TD_NUM}>
                    <Count value={u?.error_count ?? 0} format={formatExactInt} />
                  </td>
                </tr>
              );
            })}
          </DataTable>
        )}
      </Card>
    </div>
  );
}
