import { useMemo, useState } from "react";
import { ActionLink, Card, FindingList, type UserActions } from "./parts";
import { allClear, compareToFleet, keyName, truncation, userOutcomes, type Finding } from "./diagnosis";
import { Badge } from "../../components/Badge";
import { SegmentedControl } from "../../components/SegmentedControl";
import {
  ChartCard,
  Meter,
  OUTCOME,
  ROLE,
  StatStrip,
  StatTile,
  TimeSeriesChart,
  type ChartSeries,
  type ChartTable,
} from "../../components/charts";
import { formatAgo, formatCompactNumber, formatExactInt, formatInstant, formatPct } from "../../lib/format";
import { keyAttentionLabel } from "../../lib/labels";
import { formatDay, formatPlainDay, keyCondition, volumeSeries, type QuotaForecast, type UserPoint, type UserSeries } from "../../lib/userUsage";
import type { KeyRecord, UserUsage } from "../../types/api";

type Mode = "tokens" | "requests" | "rate";

const MODES = [
  { id: "tokens", label: "Tokens" },
  { id: "requests", label: "Requêtes" },
  { id: "rate", label: "Débit" },
] as const;

const TITLE: Record<Mode, string> = { tokens: "Tokens consommés", requests: "Appels envoyés", rate: "Pic de débit par minute" };
const GRAIN = { hour: "par heure", day: "par jour UTC", week: "par semaine" } as const;

/** « Tokens consommés » → ce que la courbe dit : l'intervalle le plus chargé. */
function busiest(series: UserSeries, value: (p: UserPoint) => number): UserPoint | null {
  return series.points.reduce<UserPoint | null>((best, p) => (value(p) > (best ? value(best) : 0) ? p : best), null);
}

function pointName(p: UserPoint, granularity: UserSeries["granularity"]): string {
  if (granularity === "hour") return formatInstant(p.t);
  return granularity === "week" ? `semaine du ${formatPlainDay(p.from)}` : formatDay(p.from);
}

function ActivityCard({ series: daily, usage, onSelect }: { series: UserSeries; usage: UserUsage; onSelect: (p: UserPoint, granularity: UserSeries["granularity"]) => void }) {
  const [mode, setMode] = useState<Mode>("tokens");
  const volume = useMemo(() => volumeSeries(daily), [daily]);
  const { points, ts, stepMs, granularity } = volume;

  const series = useMemo<ChartSeries[]>(() => {
    const column = (pick: (p: UserPoint) => number) => points.map(pick);
    if (mode === "tokens") {
      return [
        { id: "prompt", label: "Prompt", color: ROLE.prompt, kind: "bar", data: column((p) => p.prompt) },
        { id: "completion", label: "Génération", color: ROLE.generation, kind: "bar", data: column((p) => p.completion) },
      ];
    }
    if (mode === "requests") {
      return [
        { id: "served", label: "Servies ou abandonnées", color: OUTCOME.ok, kind: "bar", data: column((p) => p.requests - p.errors) },
        { id: "refused", label: "Refusées", color: OUTCOME.refused, kind: "bar", data: column((p) => p.refused) },
        { id: "errors", label: "En erreur", color: OUTCOME.server_error, kind: "bar", data: column((p) => p.errors) },
      ];
    }
    return [{ id: "rate", label: "Pic sur 60 s", color: ROLE.primary, kind: "bar", data: column((p) => p.peakRpm) }];
  }, [points, mode]);

  const pick = { tokens: (p: UserPoint) => p.prompt + p.completion, requests: (p: UserPoint) => p.requests + p.refused, rate: (p: UserPoint) => p.peakRpm }[mode];
  const top = busiest(volume, pick);
  const limit = usage.rate.rpm_limit;
  const subtitle = top
    ? `Maximum ${pointName(top, granularity)} : ${
        mode === "tokens" ? `${formatCompactNumber(pick(top))} tokens` : mode === "requests" ? `${formatExactInt(pick(top))} appels` : `${formatExactInt(pick(top))} requêtes en une minute`
      }.`
    : undefined;

  const table = (): ChartTable => ({
    columns: [
      granularity === "hour"
        ? { label: "Heure", format: (v) => formatInstant(Number(v)), csv: (v) => new Date(Number(v)).toISOString() }
        : { label: granularity === "week" ? "Semaine du (UTC)" : "Jour (UTC)", format: (v) => formatDay(String(v)) },
      { label: "Requêtes", unit: "count" },
      { label: "En erreur", unit: "count" },
      { label: "Refusées", unit: "count" },
      { label: "Prompt", unit: "tokens" },
      { label: "Génération", unit: "tokens" },
      { label: "Total tokens", unit: "tokens" },
      { label: "Pic req/min", unit: "count" },
    ],
    rows: points
      .map((p) => [granularity === "hour" ? p.t : p.from, p.requests, p.errors, p.refused, p.prompt, p.completion, p.prompt + p.completion, p.peakRpm])
      .reverse(),
  });

  return (
    <ChartCard
      className="lg:col-span-8"
      title={`${TITLE[mode]}, ${GRAIN[granularity]}`}
      subtitle={subtitle}
      definition={
        mode === "rate"
          ? "Plus grand nombre de requêtes arrivées en 60 secondes glissantes, comme le compte le limiteur. Les requêtes refusées n'y figurent pas."
          : mode === "requests"
            ? "Tout ce que le compte a envoyé. Les refus sont prononcés par la gateway avant le modèle ; un abandon est un client parti avant la fin."
            : "Tokens de prompt (cache compris) et tokens générés, comptés dans le quota."
      }
      legend={series}
      table={table}
      csvName="compte-chronologie"
      height="md"
      footer={granularity === "hour" ? "Cliquez sur une heure pour ouvrir ses requêtes." : `Cliquez sur ${granularity === "week" ? "une semaine" : "un jour"} pour l'ouvrir. Le tableau s'exporte en CSV.`}
    >
      <div className="mb-2">
        <SegmentedControl value={mode} onChange={setMode} options={MODES} />
      </div>
      <TimeSeriesChart
        ariaLabel={`${TITLE[mode]} ${GRAIN[granularity]}`}
        ts={ts}
        stepMs={stepMs}
        series={series}
        unit={mode === "tokens" ? "tokens" : "requests"}
        thresholds={mode === "rate" && limit > 0 ? [{ value: limit, label: `Limite ${formatExactInt(limit)}/min` }] : undefined}
        onSelect={(from) => {
          const point = points.find((p) => p.t === from);
          if (point) onSelect(point, granularity);
        }}
      />
    </ChartCard>
  );
}

function LimitsCard({ usage, keys, forecast, actions }: { usage: UserUsage; keys: readonly KeyRecord[] | null; forecast: QuotaForecast | null; actions: UserActions }) {
  const { quota, rate } = usage;
  const limit = quota.monthly_token_limit;
  const used = quota.used_30d + quota.in_flight_tokens;
  const active = keys?.filter((k) => k.is_active) ?? [];
  const attention = active.filter((k) => !["ok", "new"].includes(keyCondition(k)));
  return (
    <Card className="lg:col-span-4" title="Limites et accès" subtitle="État présent, quelle que soit la période." aside={<ActionLink href={actions.tabHref("quota")}>Détail</ActionLink>}>
      <div className="flex flex-1 flex-col gap-5">
        {limit > 0 ? (
          <Meter
            label="Quota de tokens"
            definition="Consommation des 30 derniers jours glissants, réservations en cours comprises. Au-delà, les requêtes sont refusées."
            value={used}
            max={limit}
            unit={COMPACT_TOKENS}
            warn={limit * 0.8}
            danger={limit}
            detail={
              used >= limit
                ? `${formatPct(used / limit)} du quota.${forecast?.recoversOn ? ` Sous la limite vers le ${formatPlainDay(forecast.recoversOn)} sans nouvelle consommation.` : ""}`
                : forecast?.exhaustedOn
                  ? `Épuisé vers le ${formatPlainDay(forecast.exhaustedOn)} au rythme actuel.`
                  : forecast?.projected != null
                    ? `Au rythme actuel, se stabilise à ${formatPct(forecast.projected / limit)}.`
                    : "Trop peu d'historique pour projeter."
            }
          />
        ) : (
          <Fact label="Quota de tokens" value="Illimité" detail={`${formatCompactNumber(used)} tokens sur 30 jours.`} />
        )}
        <Meter
          label="Pic de débit sur la période"
          definition="Plus grand nombre de requêtes acceptées en 60 secondes glissantes, face à la limite actuelle du compte. Au-delà, les appels sont refusés (429)."
          value={rate.peak_rpm}
          max={rate.rpm_limit}
          unit="count"
          warn={rate.rpm_limit * 0.8}
          detail={
            <>
              {rate.peak_rpm_at && `Atteint le ${formatInstant(Date.parse(`${rate.peak_rpm_at.replace(" ", "T")}Z`))}. `}
              {formatExactInt(rate.current_rpm)} sur la dernière minute.
            </>
          }
        />
        <div className="space-y-1.5">
          <div className="flex items-baseline justify-between gap-3 text-xs">
            <span className="text-[var(--text-secondary)]">Clés API</span>
            <span className="font-medium tabular-nums text-[var(--text-primary)]">{keys ? `${active.length} active${active.length > 1 ? "s" : ""}` : "—"}</span>
          </div>
          {attention.slice(0, 3).map((k) => {
            const meta = keyAttentionLabel(keyCondition(k));
            return (
              <div key={k.id} className="flex items-center justify-between gap-3 text-[11px] text-[var(--text-muted)]">
                <span className="truncate">{keyName(k)}</span>
                <Badge tone={meta.tone}>{meta.label}</Badge>
              </div>
            );
          })}
          {keys && attention.length === 0 && active.length > 0 && (
            <p className="text-[11px] text-[var(--text-muted)]">
              Aucune à revoir, dernier appel {formatAgo(active.map((k) => k.last_used ?? "").sort().at(-1) || null)}.
            </p>
          )}
        </div>
      </div>
    </Card>
  );
}

const COMPACT_TOKENS = { format: formatCompactNumber, axis: () => ({ factor: 1, label: "tokens" }), integer: true };

function Fact({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-3 text-xs">
        <span className="text-[var(--text-secondary)]">{label}</span>
        <span className="font-medium text-[var(--text-primary)]">{value}</span>
      </div>
      <p className="text-[11px] text-[var(--text-muted)]">{detail}</p>
    </div>
  );
}

const rate = (part: number, whole: number) => (whole > 0 ? part / whole : null);

export function SummaryTab({
  usage,
  series,
  keys,
  forecast,
  findings,
  actions,
  onSelect,
}: {
  usage: UserUsage;
  series: UserSeries;
  keys: readonly KeyRecord[] | null;
  forecast: QuotaForecast | null;
  findings: readonly Finding[];
  actions: UserActions;
  onSelect: (p: UserPoint, granularity: UserSeries["granularity"]) => void;
}) {
  const { totals, previous } = usage;
  const outcomes = useMemo(() => userOutcomes(usage), [usage]);
  const comparisons = useMemo(() => compareToFleet(usage), [usage]);
  const cut = truncation(usage);
  const versusFleet = (id: "ttft" | "speed") => {
    const c = comparisons.find((x) => x.id === id);
    return c?.gap ? (c.verdict === "similar" ? "comparable aux autres" : `${c.gap} que les autres`) : undefined;
  };
  const versus = previous ? `la période précédente (${formatPlainDay(previous.from_time)} – ${formatPlainDay(previous.to_time)})` : "la période précédente";

  return (
    <div className="space-y-4">
      <FindingList findings={findings.length > 0 ? findings : [allClear(usage)]} actions={actions} />

      <StatStrip columns={6} label="Indicateurs du compte">
        <StatTile
          label="Requêtes"
          definition="Requêtes arrivées jusqu'à un modèle, réussies ou non. Les refus sont comptés à part."
          value={totals.request_count}
          unit="count"
          previous={previous?.request_count ?? null}
          versus={versus}
          detail={`${formatExactInt(totals.active_days)} jour${totals.active_days > 1 ? "s" : ""} d'activité`}
          href={actions.tabHref("requetes")}
        />
        <StatTile
          label="Tokens"
          definition="Prompt (cache compris) et réponses. C'est ce que compte le quota."
          value={totals.total_tokens}
          unit="tokens"
          format={formatCompactNumber}
          previous={previous?.total_tokens ?? null}
          versus={versus}
          detail={`${formatPct(rate(totals.completion_tokens, totals.total_tokens))} générés`}
          href={actions.tabHref("usage")}
        />
        <StatTile
          label="Premier token"
          definition="Temps médian avant le début de la réponse, sur les requêtes réussies en streaming."
          value={usage.ttft_ms.p50}
          unit="ms"
          detail={versusFleet("ttft") ?? "Médiane"}
          href={actions.tabHref("experience")}
        />
        <StatTile
          label="Vitesse"
          definition="Vitesse de génération médiane d'une requête réussie."
          value={usage.insights.decode_tps.p50}
          unit="tps"
          detail={versusFleet("speed") ?? "Médiane"}
          href={actions.tabHref("experience")}
        />
        <StatTile
          label="Appels refusés"
          definition="Part des appels arrêtés par la gateway avant le modèle : débit, quota, corps invalide, capacité."
          value={rate(outcomes.refused, outcomes.sent)}
          unit="ratio"
          detail={`${formatExactInt(outcomes.refused)} sur ${formatExactInt(outcomes.sent)}`}
          href={actions.tabHref("echecs")}
        />
        <StatTile
          label="Requêtes en erreur"
          definition="Réponses 4xx et 5xx rendues après la prise en charge, abandons du client exclus."
          value={rate(totals.error_count, totals.request_count)}
          unit="ratio"
          previous={previous ? rate(previous.error_count, previous.request_count) : null}
          goodWhen="down"
          versus={versus}
          detail={cut.ratio !== null && cut.count > 0 ? `${formatPct(cut.ratio)} de réponses coupées` : undefined}
          href={actions.tabHref("echecs")}
        />
      </StatStrip>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <ActivityCard series={series} usage={usage} onSelect={onSelect} />
        <LimitsCard usage={usage} keys={keys} forecast={forecast} actions={actions} />
      </div>
    </div>
  );
}
