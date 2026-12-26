import { useMemo } from "react";
import { compareToFleet, experienceHeadline, judge, phaseSentence, TOLERANCE, type Comparison, type Tolerance, type Verdict } from "./diagnosis";
import { ActionLink, Headline, type UserActions } from "./parts";
import { Badge, type BadgeTone } from "../../components/Badge";
import {
  ChartCard,
  formatUnit,
  InfoHint,
  PhaseBar,
  phaseSegments,
  ROLE,
  Swatch,
  TimeSeriesChart,
  timeSeriesTable,
  type ChartColor,
  type ChartSeries,
} from "../../components/charts";
import { formatExactInt, formatInstant, formatMs, formatTps } from "../../lib/format";
import { formatDay, type UserPoint, type UserSeries } from "../../lib/userUsage";
import type { UserUsage } from "../../types/api";
import type { Num } from "../../types/insights";

const VERDICT: Record<Verdict, { label: string; tone: BadgeTone }> = {
  better: { label: "Mieux", tone: "ok" },
  similar: { label: "Comparable", tone: "neutral" },
  worse: { label: "Moins bien", tone: "warn" },
};

function ComparisonBar({ value, max, color }: { value: Num; max: number; color: ChartColor }) {
  return (
    <svg width="100%" height="6" className="block" aria-hidden="true">
      <rect width="100%" height="6" rx="3" fill="var(--series-track)" />
      {value !== null && value > 0 && max > 0 && <rect width={`${Math.max(1, (value / max) * 100).toFixed(2)}%`} height="6" rx="3" fill={color} />}
    </svg>
  );
}

/** Une mesure du compte au-dessus de la même mesure pour tous. */
function ComparisonTile({ c }: { c: Comparison }) {
  const max = Math.max(c.own ?? 0, c.fleet ?? 0);
  const verdict = c.verdict ? VERDICT[c.verdict] : null;
  return (
    <div className="-mr-px -mb-px min-w-0 border-r border-b border-[var(--border-subtle)] px-4 py-3.5">
      <div className="flex min-h-6 items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
        <InfoHint label={c.label} trigger={c.label}>
          {c.definition}
        </InfoHint>
        {verdict && <Badge tone={verdict.tone}>{verdict.label}</Badge>}
      </div>
      <div className="mt-2.5 space-y-2.5">
        <div>
          <div className="mb-1 flex items-baseline justify-between gap-2">
            <span className="text-[11px] text-[var(--text-secondary)]">Ce compte</span>
            <span className="text-base font-semibold tracking-tight text-[var(--text-primary)]">{formatUnit(c.unit, c.own)}</span>
          </div>
          <ComparisonBar value={c.own} max={max} color={ROLE.primary} />
        </div>
        <div>
          <div className="mb-1 flex items-baseline justify-between gap-2 text-[11px]">
            <span className="text-[var(--text-secondary)]">Tous les comptes</span>
            <span className="tabular-nums text-[var(--text-primary)]">{formatUnit(c.unit, c.fleet)}</span>
          </div>
          <ComparisonBar value={c.fleet} max={max} color={ROLE.neutral} />
        </div>
      </div>
      <p className="mt-2.5 min-h-4 text-[11px] text-[var(--text-muted)]">
        {c.gap ? `${c.gap.charAt(0).toUpperCase()}${c.gap.slice(1)}${c.verdict === "similar" ? "" : " que l'ensemble"}` : c.own === null ? "Non mesuré sur la période" : "Trop peu de requêtes pour conclure"}
      </p>
    </div>
  );
}

interface TrendSpec {
  title: string;
  definition: string;
  unit: "ms" | "tps";
  pick: (p: UserPoint) => Num;
  color: ChartColor;
  /** Référence de tous les comptes. */
  fleet: Num;
  fleetLabel: string;
  worst: "high" | "low";
  /** Écart à la référence sous lequel un jour est comparable, comme dans les tuiles. */
  tolerance: Tolerance;
  csv: string;
}

function TrendCard({ spec, series, onSelect }: { spec: TrendSpec; series: UserSeries; onSelect: (from: number) => void }) {
  const lines = useMemo<ChartSeries[]>(
    () => [{ id: "own", label: spec.title, color: spec.color, data: series.points.map(spec.pick) }],
    [series, spec]
  );
  const thresholds = useMemo(() => (spec.fleet === null ? [] : [{ value: spec.fleet, label: spec.fleetLabel }]), [spec]);
  const measured = series.points.flatMap((p) => {
    const value = spec.pick(p);
    return value === null ? [] : [{ p, value }];
  });
  const worst = measured.reduce<(typeof measured)[number] | null>(
    (best, m) => (best === null || (spec.worst === "high" ? m.value > best.value : m.value < best.value) ? m : best),
    null
  );
  const beyond = measured.filter((m) => judge(m.value, spec.fleet, spec.tolerance) === "worse").length;
  const noun = series.granularity === "hour" ? "heure" : "jour";
  const when = worst ? (series.granularity === "hour" ? formatInstant(worst.p.t) : formatDay(worst.p.from)) : "";
  const subtitle =
    worst && measured.length >= 3
      ? `${beyond > 0 ? `Moins bien que l'ensemble ${beyond} ${noun}${beyond > 1 ? "s" : ""} sur ${measured.length}` : "Jamais nettement moins bien que l'ensemble"}. Pire ${noun} : ${when} (${formatUnit(spec.unit, worst.value)}).`
      : undefined;
  return (
    <ChartCard
      title={spec.title}
      subtitle={subtitle}
      definition={spec.definition}
      height="sm"
      table={() => timeSeriesTable(series.ts, lines, spec.unit)}
      csvName={spec.csv}
      empty={measured.length === 0 && { title: "Aucune mesure sur la période", detail: "Les embeddings et les requêtes sans streaming n'ont pas de premier token." }}
    >
      <TimeSeriesChart
        ariaLabel={spec.title}
        ts={series.ts}
        stepMs={series.stepMs}
        series={lines}
        unit={spec.unit}
        thresholds={thresholds}
        syncGroup="compte"
        extraRows={(i) => [{ label: "Requêtes", value: formatExactInt(series.points[i]?.requests ?? 0), secondary: true }]}
        onSelect={onSelect}
      />
    </ChartCard>
  );
}

export function ExperienceTab({
  usage,
  series,
  actions,
  onSelect,
}: {
  usage: UserUsage;
  series: UserSeries;
  actions: UserActions;
  onSelect: (p: UserPoint, granularity: UserSeries["granularity"]) => void;
}) {
  const { insights, duration_ms } = usage;
  const comparisons = useMemo(() => compareToFleet(usage), [usage]);
  const headline = experienceHeadline(usage, comparisons);
  const segments = phaseSegments(insights.phases);
  const timed = segments.some((x) => (x.value ?? 0) > 0);
  const select = (from: number) => {
    const point = series.points.find((p) => p.t === from);
    if (point) onSelect(point, series.granularity);
  };

  const trends = useMemo<TrendSpec[]>(
    () => [
      {
        title: "Premier token, médiane",
        definition: "Sur les requêtes réussies en streaming. Le trait horizontal est la médiane de tous les comptes sur la période.",
        unit: "ms",
        pick: (p) => p.ttftP50,
        color: ROLE.primary,
        fleet: insights.fleet.ttft_p50,
        fleetLabel: "Tous les comptes",
        worst: "high",
        csv: "compte-premier-token",
        tolerance: TOLERANCE.ttft,
      },
      {
        title: "Vitesse de génération, médiane",
        definition: "Vitesse à laquelle une requête reçoit ses tokens. Elle baisse quand plusieurs requêtes partagent le modèle.",
        unit: "tps",
        pick: (p) => p.decodeP50,
        color: ROLE.generation,
        fleet: insights.fleet.decode_tps_p50,
        fleetLabel: "Tous les comptes",
        worst: "low",
        csv: "compte-vitesse",
        tolerance: TOLERANCE.speed,
      },
      {
        title: "Attente, p95",
        definition: "File, chargement et attente d'un slot : 95 % des requêtes réussies attendent moins.",
        unit: "ms",
        pick: (p) => p.waitP95,
        color: ROLE.wait,
        fleet: insights.fleet.wait_p95,
        fleetLabel: "Tous les comptes",
        worst: "high",
        csv: "compte-attente",
        tolerance: TOLERANCE.wait,
      },
    ],
    [insights]
  );

  return (
    <div className="space-y-4">
      <Headline
        tone={headline.tone}
        title={headline.title}
        detail={headline.detail}
        aside={<ActionLink href={actions.tabHref("requetes", { sort: "ttft" })}>Ses requêtes les plus lentes</ActionLink>}
      />

      <section aria-label="Comparaison avec tous les comptes" className="grid grid-cols-1 overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] sm:grid-cols-2 xl:grid-cols-4">
        {comparisons.map((c) => (
          <ComparisonTile key={c.id} c={c} />
        ))}
      </section>

      <ChartCard
        title="Où passe le temps d'une requête"
        subtitle={phaseSentence(usage)}
        definition="Moyenne des requêtes réussies et chronométrées de ce compte sur la période, étape par étape."
        height="xs"
        empty={!timed && { title: "Aucune requête chronométrée", detail: "La décomposition vient des mesures de llama-server, présentes sur les requêtes réussies." }}
        footer={
          <span className="flex flex-wrap gap-x-5 gap-y-1">
            <span>
              Durée totale : médiane {formatMs(duration_ms.p50)}, 95 % sous {formatMs(duration_ms.p95)}, 99 % sous {formatMs(duration_ms.p99)}
            </span>
            <span>
              Lecture du prompt : {formatTps(insights.prefill_tps_p50)} (médiane, hors cache)
            </span>
            <span>
              Vitesse : une requête sur dix sous {formatTps(insights.decode_tps.p10)}, une sur dix au-dessus de {formatTps(insights.decode_tps.p90)}
            </span>
          </span>
        }
      >
        <PhaseBar ariaLabel="Décomposition moyenne d'une requête" segments={segments} />
      </ChartCard>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        {trends.map((spec) => (
          <TrendCard key={spec.csv} spec={spec} series={series} onSelect={select} />
        ))}
      </div>
      <p className="flex items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
        <Swatch color={ROLE.neutral} />
        La référence « tous les comptes » inclut celui-ci. Cliquez sur un point pour ouvrir {series.granularity === "hour" ? "les requêtes de cette heure" : "cette journée"}.
      </p>
    </div>
  );
}
