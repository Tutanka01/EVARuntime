import { useMemo, useState, type ReactNode } from "react";
import { TriangleAlert } from "lucide-react";
import { AnalysisToolbar } from "../components/AnalysisToolbar";
import { Badge, type BadgeTone } from "../components/Badge";
import { SegmentedControl } from "../components/SegmentedControl";
import {
  ChartCard,
  countUnit,
  CurveChart,
  curveTable,
  Heatmap,
  heatmapTable,
  Histogram,
  histogramTable,
  InfoHint,
  refusalColor,
  ROLE,
  SectionHeader,
  TimeSeriesChart,
  timeSeriesTable,
  type ChartSeries,
  type HeatCell,
} from "../components/charts";
import { formatCompactNumber, formatDecimal, formatExactInt, formatInstant, formatMs, formatSeconds, toEpoch } from "../lib/format";
import { insights, useInsight, type Insight } from "../lib/insights";
import { routeHref, useModelFilter, usePeriod } from "../lib/urlState";
import type { CapacityInsights } from "../types/insights";
import type { ModelStatus } from "../types/api";
import type { ViewProps } from "./viewProps";
import { LevelBars, levelTable } from "./capacity/LevelBars";
import { ModelTable } from "./capacity/ModelTable";
import {
  contextUse,
  idleShare,
  lastStepGain,
  measuredLevels,
  pressure,
  PRESSURE_META,
  SATURATED,
  soloModel,
  speedCost,
  totalRefused,
} from "./capacity/findings";
import { Conclusion, modelHref, openRequests, PlotCaption, POLL_MS, roundShare, roundTps, TextLink } from "./performance/common";

const SYNC = "capacity";
const SIMULTANEOUS = countUnit("requêtes simultanées", "requête simultanée");
const REFUSALS = countUnit("refus", "refus");
const NO_SERIES: CapacityInsights["series"] = [];

type Capacity = Insight<CapacityInsights>;

/** Faut-il plus de slots, plus de contexte, une autre machine, ou rien ? */
export function CapacityView({ refreshTick, status }: ViewProps) {
  const [period] = usePeriod();
  const [model] = useModelFilter();
  const capacity = useInsight((s) => insights.capacity({ period, model }, s), [period, model, refreshTick], { pollMs: POLL_MS });
  const data = capacity.data;
  const solo = data ? soloModel(data) : null;
  const facts = status?.models.find((m) => m.id === solo?.model) ?? null;
  const none = data !== null && data.per_model.length === 0;

  return (
    <div className="space-y-5">
      <AnalysisToolbar models={data?.models ?? []} range={data} />
      <Verdict capacity={capacity} facts={facts} />

      {!none && (
        <>
          {data && !solo && (
            <>
              <SectionHeader title="Par modèle" description="Chaque modèle a ses propres slots. Choisir une ligne pour lire sa vitesse, son attente et son contexte sans mélange." />
              <div className={capacity.stale ? "opacity-50 transition-opacity" : "transition-opacity"}>
                <ModelTable data={data} />
              </div>
            </>
          )}

          <SectionHeader title="Ce que coûte la simultanéité" description="Les requêtes servies ensemble se partagent la machine : chacune ralentit, puis les suivantes attendent." />
          <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <SpeedByLevel capacity={capacity} />
            <div className="grid content-start gap-4 md:max-xl:grid-cols-2">
              <TimeByLevel capacity={capacity} />
              <Loads capacity={capacity} />
            </div>
          </div>

          <SectionHeader title="Quand" description="Cliquer un intervalle ouvre ses requêtes, les plus longues attentes d'abord." />
          <OverTime capacity={capacity} />
          <div className={`grid gap-4 ${solo ? "xl:grid-cols-2" : ""}`}>
            <BusyHours capacity={capacity} />
            {solo && <RequestSizes capacity={capacity} />}
          </div>
        </>
      )}
    </div>
  );
}

// ── Conclusion ────────────────────────────────────────────────────────────────

interface Answer {
  question: string;
  hint: ReactNode;
  badge: { label: string; tone: BadgeTone };
  /** Ce que les mesures montrent. */
  shown: ReactNode;
  /** Ce qu'elles ne permettent pas de dire, et où l'apprendre. */
  unknown: ReactNode;
}

function Verdict({ capacity, facts }: { capacity: Capacity; facts: ModelStatus | null }) {
  const data = capacity.data;
  if (!data) {
    if (capacity.loading) return <Conclusion title="" loading stale={false} />;
    return <ChartCard title="Capacité" state={capacity} height="sm" />;
  }
  if (data.per_model.length === 0) {
    return (
      <Conclusion title={`Aucune requête${data.model ? ` pour « ${data.model} »` : ""} sur cette période`} loading={false} stale={capacity.stale}>
        <p className="mt-1 text-[13px] text-[var(--text-secondary)]">La capacité se lit sur du trafic réel. Essayer une période plus longue.</p>
      </Conclusion>
    );
  }
  const answers = [slotsAnswer(data), contextAnswer(data, facts), machineAnswer(data)];
  return (
    <Conclusion title={headline(data)} loading={false} stale={capacity.stale}>
      <SlotChange data={data} />
      <dl className="mt-3 grid overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] lg:grid-cols-3">
        {answers.map((a) => (
          <div key={a.question} className="-mr-px -mb-px flex min-w-0 flex-col gap-1.5 border-r border-b border-[var(--border-subtle)] px-4 py-3.5 text-xs leading-relaxed">
            <dt className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[13px] font-semibold tracking-tight">
                <InfoHint label={a.question} trigger={a.question}>
                  {a.hint}
                </InfoHint>
              </span>
              <Badge tone={a.badge.tone}>{a.badge.label}</Badge>
            </dt>
            <dd className="text-[var(--text-primary)]">{a.shown}</dd>
            <dd className="mt-auto pt-1 text-[11px] text-[var(--text-muted)]">{a.unknown}</dd>
          </div>
        ))}
      </dl>
    </Conclusion>
  );
}

/** En dessous, une attente ne se remarque pas. */
const FELT_WAIT_MS = 250;

function headline(data: CapacityInsights): string {
  const solo = soloModel(data);
  const busy = data.per_model.filter((m) => pressure(m) === "high");
  const refused = totalRefused(data);
  if (solo) {
    if (busy.length > 0) {
      const full = `tous les slots sont pris ${roundShare(solo.saturated_ratio ?? 0)} du temps d'activité`;
      // Des slots pleins ne gênent personne tant que presque aucune requête n'attend.
      return refused === 0 && (solo.wait_p95 ?? Infinity) < FELT_WAIT_MS
        ? `T${full.slice(1)}, mais 95\u00a0% des requêtes sont traitées sans attendre`
        : `La simultanéité est la limite, par moments : ${full}`;
    }
    if (refused > 0) return `${formatExactInt(refused)} requêtes refusées faute de place, sans que les slots soient souvent pleins`;
    if (pressure(solo) === "unknown") return `Le nombre de slots de ${solo.model} est inconnu : la saturation ne peut pas être calculée`;
    return contextUse(solo).near
      ? "Un slot est presque toujours libre, mais des requêtes atteignent la limite de contexte"
      : "Rien ne manque sur cette période : un slot est presque toujours libre";
  }
  if (busy.length > 0) {
    return busy.length === 1
      ? `Un modèle sur ${data.per_model.length} a par moments tous ses slots pris : ${busy[0]!.model}`
      : `${busy.length} modèles sur ${data.per_model.length} ont par moments tous leurs slots pris`;
  }
  if (refused > 0) return `${formatExactInt(refused)} requêtes refusées faute de place, sans que les slots soient souvent pleins`;
  if (data.per_model.every((m) => pressure(m) === "unknown")) {
    return "Le nombre de slots est inconnu : la saturation ne peut pas être calculée";
  }
  return data.per_model.some((m) => contextUse(m).near)
    ? "Chaque modèle a presque toujours un slot libre, mais des requêtes atteignent la limite de contexte"
    : "Rien ne manque sur cette période : chaque modèle a presque toujours un slot libre";
}

function slotsAnswer(data: CapacityInsights): Answer {
  const question = "Plus de slots ?";
  const hint = `Saturé : tous les slots pris pendant au moins ${roundShare(SATURATED)} du temps d'activité. Calculé en rejouant le début et la fin de chaque requête.`;
  const solo = soloModel(data);
  if (!solo) {
    const known = data.per_model.filter((m) => m.saturated_ratio !== null);
    if (known.length === 0) {
      return {
        question,
        hint,
        badge: PRESSURE_META.unknown,
        shown: "Nombre de slots inconnu pour les modèles actifs : la saturation ne peut pas être calculée.",
        unknown: "Tous modèles réunis, l'effet d'un slot de plus ne se lit pas : filtrer un modèle.",
      };
    }
    const busy = known.filter((m) => pressure(m) === "high");
    const worst = [...known].sort((a, b) => b.saturated_ratio! - a.saturated_ratio!)[0]!;
    return {
      question,
      hint,
      badge: busy.length > 0 ? PRESSURE_META.high : PRESSURE_META[pressure(worst)],
      shown:
        busy.length > 0
          ? `Part du temps d'activité avec tous les slots pris : ${busy.map((m) => `${roundShare(m.saturated_ratio ?? 0)} pour ${m.model}`).join(", ")}.`
          : `Au plus fort, ${worst.model} n'a tous ses slots pris que ${roundShare(worst.saturated_ratio ?? 0)} de son temps d'activité.`,
      unknown: "Tous modèles réunis, l'effet d'un slot de plus ne se lit pas : filtrer un modèle.",
    };
  }
  const cost = speedCost(data, solo.slots);
  const gain = lastStepGain(data, solo.slots);
  const level = pressure(solo);
  const refused = totalRefused(data);
  return {
    question,
    hint,
    badge: PRESSURE_META[level],
    shown: (
      <>
        {solo.slots === null
          ? "Nombre de slots inconnu. "
          : level === "high"
            ? ""
            : solo.saturated_ratio === 0
              ? `Ses ${solo.slots} slots n'ont jamais été tous pris. `
              : `Ses ${solo.slots} slots ne sont tous pris que ${roundShare(solo.saturated_ratio ?? 0)} du temps d'activité. `}
        {`Une requête sur vingt attend plus de ${formatMs(solo.wait_p95)} avant d'être traitée${refused > 0 ? `, et ${formatExactInt(refused)} ont été refusées faute de place` : ""}. `}
        {cost && level !== "none" && gain && gain.gain < 0.1 &&
          `Mais de ${gain.from.level} à ${gain.to.level} requêtes simultanées, le débit total estimé n'augmente déjà plus que de ${roundShare(Math.max(0, gain.gain))}.`}
      </>
    ),
    unknown:
      level === "none" ? (
        "Au-delà des niveaux observés, rien n'est mesuré."
      ) : (
        <>
          Ajouter un slot échange de l&apos;attente contre de la vitesse. Le résultat avec plus de {solo.slots ?? "ces"} slots n&apos;a pas été
          observé : <TextLink href={modelHref(solo.model, data.period)}>le mesurer au labo</TextLink>
        </>
      ),
  };
}

function contextAnswer(data: CapacityInsights, facts: ModelStatus | null): Answer {
  const question = "Plus de contexte ?";
  const hint = "Taille des requêtes servies (prompt et réponse) face au contexte dont une requête dispose aujourd'hui.";
  const link = <TextLink href={routeHref("reliability")}>erreurs et réponses tronquées</TextLink>;
  const solo = soloModel(data);
  const unknown = <>Une requête refusée parce que trop longue, ou coupée avant la fin, ne se voit pas ici : {link}</>;
  if (!solo) {
    const known = data.per_model.filter((m) => contextUse(m).max !== null);
    const near = known.filter((m) => contextUse(m).near);
    return {
      question,
      hint,
      badge: known.length === 0 ? { label: "Non mesurable", tone: "neutral" } : near.length > 0 ? { label: "À vérifier", tone: "warn" } : { label: "De la marge", tone: "ok" },
      shown:
        near.length > 0
          ? `La plus longue requête atteint ou dépasse la limite actuelle pour ${near.map((m) => m.model).join(", ")}.`
          : "Aucun modèle n'a servi de requête proche de sa limite.",
      unknown,
    };
  }
  const use = contextUse(solo);
  if (use.max === null || solo.ctx_per_request === null) {
    return { question, hint, badge: { label: "Non mesurable", tone: "neutral" }, shown: "Contexte par requête inconnu pour ce modèle.", unknown };
  }
  const shared = facts?.llama_params?.kv_unified === true && (solo.slots ?? 1) > 1;
  const limit = `${formatCompactNumber(solo.ctx_per_request)} tokens`;
  return {
    question,
    hint,
    badge: use.exceeded || use.near ? { label: "À vérifier", tone: "warn" } : { label: "De la marge", tone: "ok" },
    shown: use.exceeded
      ? `La plus longue requête (${formatCompactNumber(solo.tokens_max)} tokens) dépasse la limite actuelle de ${limit} : le réglage a sans doute changé depuis. 95 % des requêtes tiennent dans ${formatCompactNumber(solo.tokens_p95)}.`
      : `La plus longue requête a utilisé ${roundShare(use.max)} des ${limit} permis ; 95 % tiennent dans ${formatCompactNumber(solo.tokens_p95)}.${
          shared ? ` Ce contexte est commun aux ${solo.slots} slots : plusieurs longues requêtes ensemble peuvent le remplir.` : ""
        }`,
    unknown,
  };
}

function machineAnswer(data: CapacityInsights): Answer {
  const question = "Une autre machine ?";
  const hint = "Vitesse médiane d'une requête seule, puis au niveau le plus chargé qui tient dans les slots.";
  const solo = soloModel(data);
  const cost = speedCost(data, solo ? solo.slots : null);
  const unknown = (
    <>
      Rien ici ne dit ce que ferait une autre machine. Charge actuelle du GPU et de la mémoire : <TextLink href={routeHref("live")}>vue Direct</TextLink>
    </>
  );
  if (!cost) {
    return { question, hint, badge: { label: "Non mesurable", tone: "neutral" }, shown: "Pas assez de générations à plusieurs niveaux de charge pour mesurer un ralentissement.", unknown };
  }
  const { alone, crowded } = cost;
  const kept = crowded.decode_tps_p50! / alone.decode_tps_p50!;
  return {
    question,
    hint,
    badge: { label: "Ne se déduit pas d'ici", tone: "neutral" },
    shown: solo
      ? `Seule, une requête reçoit ${roundTps(alone.decode_tps_p50!)} : c'est ce que ce modèle, ainsi réglé, tire de la machine. À ${crowded.level} simultanées, il en reste ${roundTps(crowded.decode_tps_p50!)}, soit ${roundShare(kept)}.`
      : `Tous modèles mélangés, une requête passe de ${roundTps(alone.decode_tps_p50!)} seule à ${roundTps(crowded.decode_tps_p50!)} quand ${crowded.level} tournent ensemble.`,
    unknown,
  };
}

/** Un nombre de slots modifié en cours de période fausse la saturation d'avant : le dire. */
function SlotChange({ data }: { data: CapacityInsights }) {
  const model = data.model;
  const journal = useInsight((s) => insights.events({ kind: "config_changed", model, limit: 100 }, s), [model]);
  const change = journal.data?.items.find((e) => {
    const t = toEpoch(e.created_at);
    const keys = e.data.changed_keys;
    return t !== null && t >= data.from && t <= data.to && Array.isArray(keys) && (keys.includes("parallel") || keys.includes("ctx_size"));
  });
  if (!change) return null;
  return (
    <p className="mt-2 flex max-w-3xl items-start gap-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
      <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--signal-warn-text)]" aria-hidden="true" />
      <span>
        Les slots ou le contexte de {change.model_id} ont changé le {formatInstant(toEpoch(change.created_at))}. Toute la période est comparée
        aux valeurs actuelles, faute d&apos;historique.
      </span>
    </p>
  );
}

// ── Vitesse et attente par niveau ─────────────────────────────────────────────

const LEVEL_NOTE =
  "Niveau d'une requête : nombre moyen de requêtes en cours pendant sa propre génération, elle comprise. Un niveau porté par moins de dix requêtes n'est pas affiché.";

function SpeedByLevel({ capacity }: { capacity: Capacity }) {
  const data = capacity.data;
  const solo = data ? soloModel(data) : null;
  const slots = solo?.slots ?? null;
  const levels = useMemo(() => (data ? measuredLevels(data) : []), [data]);
  const x = useMemo(() => levels.map((l) => l.level), [levels]);
  const speed = useMemo<ChartSeries[]>(() => {
    const out: ChartSeries[] = [
      {
        id: "each",
        label: "Par requête (médiane)",
        color: ROLE.generation,
        data: levels.map((l) => l.decode_tps_p50),
        band: { low: levels.map((l) => l.decode_tps_p10), high: levels.map((l) => l.decode_tps_p90), label: "8 requêtes sur 10" },
      },
    ];
    // Le total n'a de sens que pour un modèle, et tant que chaque requête a un slot.
    if (solo) {
      out.push({
        id: "total",
        label: "Débit total estimé",
        color: ROLE.neutral,
        dashed: true,
        data: levels.map((l) => (slots === null || l.level <= slots ? l.total_tps : null)),
      });
    }
    return out;
  }, [levels, solo, slots]);
  const wait = useMemo<ChartSeries[]>(() => [{ id: "wait", label: "Attente (p95)", color: ROLE.wait, data: levels.map((l) => l.wait_p95) }], [levels]);
  const markers = useMemo(() => (slots === null ? [] : [{ at: slots, label: `${slots} slots : au-delà, on attend`, short: `${slots} slots` }]), [slots]);
  const cost = data && speedCost(data, slots);
  const mixed = data !== null && !solo;
  const common = { x, markers, formatX: (n: number) => SIMULTANEOUS.format(n) };

  return (
    <ChartCard
      title="Vitesse servie selon la simultanéité"
      subtitle={
        cost &&
        `À ${crowdedText(cost.crowded.level)}, chacune reçoit ${roundTps(cost.crowded.decode_tps_p50!)} au lieu de ${roundTps(cost.alone.decode_tps_p50!)} seule${mixed ? ", tous modèles mélangés" : ""}.`
      }
      definition={
        <>
          {LEVEL_NOTE} Le débit total est estimé : niveau × vitesse médiane. C&apos;est un maximum, car une partie des requêtes en cours lit
          encore son prompt.
        </>
      }
      state={capacity}
      empty={levels.length === 0 && { title: "Pas encore de vitesse par niveau", detail: "Il faut au moins dix générations au même niveau de simultanéité. Un modèle d'embeddings n'en produit pas." }}
      legend={speed}
      height={levels.length > 0 || !data ? "lg" : "sm"}
      csvName="vitesse-par-simultaneite"
      table={() => curveTable("Requêtes simultanées", x, speed, "tps", [
        { label: "Requêtes", unit: "count", data: levels.map((l) => l.requests) },
        { label: "Attente (p95)", unit: "ms", data: levels.map((l) => l.wait_p95) },
      ])}
      footer={
        mixed && (
          <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              Plusieurs modèles, aux vitesses et aux slots différents, sont mélangés ici : ni débit total, ni limite de slots ne peuvent être
              tracés. Un seul modèle :
            </span>
            {data.per_model.filter((m) => m.concurrency_peak > 1).map((m) => (
              <a key={m.model} href={routeHref("capacity", { model: m.model })} className="rounded-sm font-mono font-medium text-[var(--accent-text)] underline decoration-transparent underline-offset-[3px] hover:decoration-current">
                {m.model}
              </a>
            ))}
          </span>
        )
      }
    >
      <CurveChart
        ariaLabel="Vitesse par requête selon la simultanéité"
        xLabel="Requêtes simultanées"
        series={speed}
        unit="tps"
        extraRows={(i) => [{ label: "Mesuré sur", value: `${formatExactInt(levels[i]?.requests)} requêtes` }]}
        {...common}
      />
      <PlotCaption>Attente avant d&apos;être servie (p95), au même niveau</PlotCaption>
      <CurveChart ariaLabel="Attente selon la simultanéité" xLabel="Requêtes simultanées" series={wait} unit="ms" height="sm" {...common} />
    </ChartCard>
  );
}

const crowdedText = (level: number) => `${level} requêtes simultanées`;

function TimeByLevel({ capacity }: { capacity: Capacity }) {
  const data = capacity.data;
  const solo = data ? soloModel(data) : null;
  const occupancy = data?.occupancy ?? [];
  const idle = data && idleShare(data);
  return (
    <ChartCard
      title="Temps passé à chaque niveau"
      subtitle={idle !== null && `${data?.model ?? (solo ? solo.model : "La gateway")} n'a aucune requête en cours ${roundShare(idle)} du temps. Le reste se répartit ainsi.`}
      definition="Nombre de requêtes traitées à chaque instant, sans celles qui attendent un slot. Le journal est daté à la seconde : un court dépassement du nombre de slots vient de cet arrondi. Les parts sont celles du temps d'activité."
      state={capacity}
      empty={occupancy.length < 2 && { title: "Aucune activité", detail: "Aucune requête chronométrée sur la période." }}
      height={data ? "xs" : "md"}
      csvName="temps-par-niveau"
      table={() => levelTable(occupancy)}
    >
      <LevelBars occupancy={occupancy} slots={solo?.slots ?? null} />
    </ChartCard>
  );
}

// ── Au fil du temps ───────────────────────────────────────────────────────────

function OverTime({ capacity }: { capacity: Capacity }) {
  const data = capacity.data;
  const solo = data ? soloModel(data) : null;
  const slots = solo?.slots ?? null;
  const points = data?.series ?? NO_SERIES;
  const step = (data?.bucket_seconds ?? 0) * 1000;
  const refused = data ? totalRefused(data) : 0;
  const ts = useMemo(() => points.map((p) => p.t), [points]);
  const level = useMemo<ChartSeries[]>(
    () => [
      { id: "peak", label: "Pic", color: "var(--series-1)", data: points.map((p) => p.concurrency_peak) },
      { id: "avg", label: "Moyenne", color: ROLE.primary, kind: "area", data: points.map((p) => p.concurrency_avg) },
    ],
    [points]
  );
  const wait = useMemo<ChartSeries[]>(() => [{ id: "wait", label: "Attente (p95)", color: ROLE.wait, data: points.map((p) => p.wait_p95) }], [points]);
  const denied = useMemo<ChartSeries[]>(() => [{ id: "refused", label: "Refus de capacité", color: refusalColor("queue_full"), kind: "bar", data: points.map((p) => p.refused) }], [points]);
  const thresholds = useMemo(() => (slots === null ? [] : [{ value: slots, label: "Slots" }]), [slots]);
  const full = slots === null ? 0 : points.filter((p) => p.concurrency_peak >= slots).length;
  const common = { ts, stepMs: step, syncGroup: SYNC, onSelect: (from: number, to: number) => openRequests(from, to, "wait") } as const;
  return (
    <ChartCard
      title="Simultanéité, attente et refus aux mêmes instants"
      subtitle={
        data &&
        (slots !== null
          ? full === 0
            ? "Il est toujours resté un slot libre. "
            : `Tous les slots ont été pris, au moins un instant, dans ${full} intervalle${full > 1 ? "s" : ""} sur ${points.length}. `
          : "La limite de slots n'est tracée que pour un seul modèle. ") + (refused === 0 ? "Aucun refus faute de place." : `${REFUSALS.format(refused)} faute de place.`)
      }
      definition="Requêtes traitées en même temps, sans celles qui attendent un slot, reconstruites depuis le journal à la seconde près : le pic peut dépasser les slots de peu. Refus : file pleine, attente expirée, mémoire insuffisante, modèle réservé ou chargement échoué."
      state={capacity}
      legend={level}
      height="md"
      csvName="simultaneite"
      table={() => ({
        columns: [
          ...timeSeriesTable(ts, level, "level").columns,
          { label: "Attente (p95)", unit: "ms" as const },
          { label: "Refus de capacité", unit: "count" as const },
        ],
        rows: points.map((p) => [p.t, p.concurrency_peak, p.concurrency_avg, p.wait_p95, p.refused]),
      })}
    >
      <TimeSeriesChart ariaLabel="Requêtes simultanées" series={level} unit="level" yMax={slots ?? undefined} thresholds={thresholds} {...common} />
      <PlotCaption>Attente (p95)</PlotCaption>
      <TimeSeriesChart ariaLabel="Attente p95" series={wait} unit="ms" height="sm" {...common} />
      {refused > 0 && (
        <>
          <PlotCaption>Refus faute de place</PlotCaption>
          <TimeSeriesChart ariaLabel="Refus de capacité" series={denied} unit={REFUSALS} height="xs" {...common} />
        </>
      )}
    </ChartCard>
  );
}

const HEAT_MODES = [
  { id: "avg", label: "Moyenne" },
  { id: "peak", label: "Pic" },
] as const;

function BusyHours({ capacity }: { capacity: Capacity }) {
  const [mode, setMode] = useState<(typeof HEAT_MODES)[number]["id"]>("avg");
  const data = capacity.data;
  const cells = useMemo<HeatCell[]>(() => {
    if (!data) return [];
    const seen = new Map(data.heatmap.map((c) => [c.weekday * 24 + c.hour, c]));
    // Une heure hors de la période n'est pas une heure calme : non mesurée, pas zéro.
    return Array.from({ length: 168 }, (_, i) => {
      const c = seen.get(i);
      const base = { weekday: Math.floor(i / 24), hour: i % 24 };
      if (!c) return { ...base, value: null };
      return mode === "avg"
        ? { ...base, value: c.concurrency_avg, detail: `pic ${c.concurrency_peak}` }
        : { ...base, value: c.concurrency_peak, detail: `moyenne ${formatDecimal(c.concurrency_avg, 1)}` };
    });
  }, [data, mode]);
  const slots = data ? (soloModel(data)?.slots ?? null) : null;
  return (
    <ChartCard
      title="Heures chargées"
      subtitle={data && data.period !== "24h" && busiest(data)}
      definition="Requêtes simultanées par jour et par heure, à l'heure de ce navigateur. En pic, l'échelle va jusqu'au nombre de slots quand un seul modèle est affiché."
      state={capacity}
      empty={data?.period === "24h" && { title: "Il faut au moins une semaine", detail: "Passer à 7 j ou 30 j pour comparer les jours et les heures." }}
      height="md"
      csvName="heures-chargees"
      table={() => heatmapTable(cells, "level")}
    >
      <div className="mb-3">
        <SegmentedControl options={HEAT_MODES} value={mode} onChange={setMode} />
      </div>
      <Heatmap ariaLabel="Simultanéité par jour et par heure" cells={cells} unit="level" max={mode === "peak" && slots !== null ? slots : undefined} />
    </ChartCard>
  );
}

const DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"];

/** Part de la charge dans les 40 heures (sur 168) les plus occupées. */
function busiest(data: CapacityInsights): string | null {
  const byDay = DAYS.map((_, d) => data.heatmap.filter((c) => c.weekday === d).reduce((acc, c) => acc + c.concurrency_avg, 0));
  const total = byDay.reduce((acc, v) => acc + v, 0);
  if (total <= 0) return null;
  const sorted = data.heatmap.map((c) => c.concurrency_avg).sort((a, b) => b - a);
  const share = sorted.slice(0, 40).reduce((acc, v) => acc + v, 0) / total;
  const day = byDay.indexOf(Math.max(...byDay));
  return `Les 40 heures les plus chargées de la semaine portent ${roundShare(share)} de la charge. Jour le plus chargé : ${DAYS[day]}.`;
}

function RequestSizes({ capacity }: { capacity: Capacity }) {
  const data = capacity.data;
  const solo = data ? soloModel(data) : null;
  const bins = data?.request_sizes ?? [];
  const limit = solo?.ctx_per_request ?? null;
  const top = bins.at(-1)?.to ?? null;
  const visible = limit !== null && top !== null && limit < top;
  return (
    <ChartCard
      title="Taille des requêtes face au contexte"
      subtitle={solo && solo.tokens_p95 !== null && `95 % des requêtes utilisent moins de ${formatCompactNumber(solo.tokens_p95)} tokens, prompt et réponse réunis${limit !== null ? `, sur ${formatCompactNumber(limit)} permis` : ""}.`}
      definition="Prompt et réponse réunis, cache compris. Chaque classe est deux fois plus large que la précédente."
      state={capacity}
      empty={bins.length === 0 && { title: "Aucune taille mesurée", detail: "Aucune requête servie sur la période." }}
      height="md"
      csvName="taille-des-requetes"
      table={() => histogramTable(bins, "tokens", "Tokens")}
    >
      <Histogram
        ariaLabel="Taille des requêtes"
        bins={bins}
        unit="tokens"
        marks={[{ label: "p95", value: solo?.tokens_p95 ?? null }, ...(visible ? [{ label: "Contexte permis", value: limit }] : [])]}
      />
    </ChartCard>
  );
}

function Loads({ capacity }: { capacity: Capacity }) {
  const data = capacity.data;
  const loads = data?.loads;
  const items = loads
    ? [
        { label: "Durée typique", value: formatSeconds(loads.seconds_p50), hint: "Médiane, du lancement au modèle prêt." },
        { label: "Temps cumulé", value: formatSeconds(loads.seconds_total), hint: "Somme de tous les chargements de la période." },
        { label: "Requêtes retardées", value: formatExactInt(loads.affected_requests), hint: "Requêtes réussies arrivées pendant un chargement de leur modèle, à une seconde près." },
        { label: "Leur attente (p95)", value: formatMs(loads.admission_p95_ms), hint: "Temps passé par ces requêtes avant que le modèle soit prêt." },
      ]
    : [];
  return (
    <ChartCard
      title="Chargements à froid"
      subtitle={
        loads &&
        loads.count > 0 &&
        (loads.affected_requests === 0
          ? `${formatExactInt(loads.count)} chargements, sans requête retardée.`
          : `${formatExactInt(loads.count)} chargements ; ${loads.affected_requests === 1 ? "une requête a dû attendre" : `${formatExactInt(loads.affected_requests)} requêtes ont dû attendre`} que le modèle soit prêt.`)
      }
      definition="Un modèle absent de la mémoire doit être relu depuis le disque avant de répondre. Les chargements demandés à la main ne retardent personne."
      state={capacity}
      empty={loads?.count === 0 && { title: "Aucun chargement", detail: "Aucun chargement n'est enregistré sur cette période." }}
      height="xs"
      footer={
        <>
          Pourquoi un modèle quitte la mémoire : <TextLink href={routeHref("reliability")}>évictions et présence en mémoire</TextLink>
        </>
      }
    >
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
        {items.map((i) => (
          <div key={i.label} className="min-w-0">
            <dt className="text-[11px] text-[var(--text-secondary)]">
              <InfoHint label={i.label} trigger={i.label}>
                {i.hint}
              </InfoHint>
            </dt>
            <dd className="mt-0.5 text-base font-semibold tracking-tight tabular-nums">{i.value}</dd>
          </div>
        ))}
      </dl>
    </ChartCard>
  );
}
