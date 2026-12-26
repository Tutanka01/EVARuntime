import { useMemo, useState } from "react";
import { AnalysisToolbar } from "../components/AnalysisToolbar";
import { SegmentedControl } from "../components/SegmentedControl";
import {
  ChartCard,
  eventMarkers,
  Histogram,
  histogramTable,
  PhaseBar,
  phaseSegments,
  ROLE,
  SectionHeader,
  StatStrip,
  StatTile,
  TimeSeriesChart,
  timeSeriesTable,
  type ChartSeries,
  type Threshold,
} from "../components/charts";
import { formatDecimal, formatMs, formatPct } from "../lib/format";
import { insights, useInsight, type Insight } from "../lib/insights";
import { routeHref, useModelFilter, usePeriod } from "../lib/urlState";
import type { PerformanceInsights, PerformancePoint, PerformanceSummary } from "../types/insights";
import type { ViewProps } from "./viewProps";
import { ConfigChanges } from "./performance/ConfigChanges";
import { PromptLadder, promptRange, promptTable } from "./performance/PromptLadder";
import {
  BEFORE_FIRST_TOKEN,
  dominantPhase,
  PHASE_CAUSE,
  PHASE_NAME,
  shareBelow,
  WHOLE_REQUEST,
  type PhaseId,
} from "./performance/findings";
import { Conclusion, isNumber, MIN_REQUESTS, modelHref, openRequests, PlotCaption, POLL_MS, PREVIOUS_PERIOD, roundShare, roundTps, TextLink } from "./performance/common";

const SYNC = "performance";
const NONE: PerformancePoint[] = [];

const LATENCY = {
  ttft: {
    noun: "Premier token",
    definition: "De l'arrivée au modèle prêt jusqu'au premier token reçu, sur les requêtes réussies en streaming.",
  },
  duration: {
    noun: "Durée totale",
    definition: "Du modèle prêt à la fin de la réponse, sur les requêtes réussies. Elle suit surtout la longueur des réponses.",
  },
} as const;

type Latency = keyof typeof LATENCY;
const LATENCY_OPTIONS = [
  { id: "ttft", label: "Premier token" },
  { id: "duration", label: "Durée totale" },
] as const;

const SPANS = [
  { id: "before", label: "Avant le premier token" },
  { id: "whole", label: "Requête entière" },
] as const;

/** Est-ce rapide, et sinon où passe le temps ? */
export function PerformanceView({ refreshTick }: ViewProps) {
  const [period] = usePeriod();
  const [model] = useModelFilter();
  const perf = useInsight((s) => insights.performance({ period, model }, s), [period, model, refreshTick], { pollMs: POLL_MS });
  const data = perf.data;
  const [wanted, setLatency] = useState<Latency>("ttft");
  // Sans streaming (embeddings), le premier token n'existe pas : la durée le remplace.
  const latency: Latency = data && data.summary.ttft_ms.n === 0 ? "duration" : wanted;
  const latencyPicker = data && data.summary.ttft_ms.n > 0 && (
    <SegmentedControl options={LATENCY_OPTIONS} value={latency} onChange={setLatency} />
  );
  const none = data?.summary.requests === 0;

  return (
    <div className="space-y-5">
      <AnalysisToolbar models={data?.models ?? []} range={data} />
      <Headline perf={perf} />
      <Figures perf={perf} />

      {!none && (
        <>
          <SectionHeader title="Où passe le temps" description="Chaque requête réussie, découpée dans l'ordre où elle avance." />
          <div className="grid gap-4">
            <PhaseAverages perf={perf} />
            <PhasesOverTime perf={perf} />
          </div>

          <SectionHeader
            title="Au fil du temps"
            description={`Cliquer un intervalle ouvre ses requêtes.${data?.previous ? " Le trait horizontal rappelle la période précédente." : ""}`}
            aside={latencyPicker}
          />
          <div className="grid gap-4 xl:grid-cols-2">
            <LatencyOverTime perf={perf} metric={latency} />
            <SpeedOverTime perf={perf} />
          </div>
          {data && data.markers.length > 0 && <ConfigChanges data={data} />}

          <SectionHeader title="Ce qui fait varier l'attente" description="La taille du prompt restant à lire, et ce que le cache évite de relire." />
          <div className="grid gap-4 xl:grid-cols-2">
            <PromptSize perf={perf} />
            <Reuse perf={perf} />
          </div>

          <SectionHeader title="Répartition" description="Une médiane cache les extrêmes : voici toutes les requêtes." />
          <div className="grid gap-4 xl:grid-cols-2">
            <LatencyHistogram perf={perf} metric={latency} />
            <SpeedHistogram perf={perf} />
          </div>
        </>
      )}
    </div>
  );
}

type Perf = Insight<PerformanceInsights>;

// ── Conclusion ────────────────────────────────────────────────────────────────

function Headline({ perf }: { perf: Perf }) {
  const data = perf.data;
  if (!data) return perf.loading ? <Conclusion title="" loading stale={false} /> : null;
  const { summary } = data;
  const who = data.model ? ` pour « ${data.model} »` : "";
  if (summary.requests === 0) {
    return (
      <Conclusion title={`Aucune requête${who} sur cette période`} loading={false} stale={perf.stale}>
        <p className="mt-1 text-[13px] text-[var(--text-secondary)]">Les mesures apparaissent dès la première requête servie. Essayer une période plus longue.</p>
      </Conclusion>
    );
  }
  if (summary.timed < MIN_REQUESTS) {
    return (
      <Conclusion title={`Trop peu de requêtes mesurées${who} pour conclure (${summary.timed})`} loading={false} stale={perf.stale}>
        <p className="mt-1 text-[13px] text-[var(--text-secondary)]">Les chiffres ci-dessous décrivent ces requêtes, sans valeur statistique.</p>
      </Conclusion>
    );
  }
  const streamed = summary.ttft_ms.n >= MIN_REQUESTS;
  const measure = streamed ? summary.ttft_ms : summary.duration_ms;
  const before = dominantPhase(summary.phases, BEFORE_FIRST_TOKEN);
  const whole = dominantPhase(summary.phases, WHOLE_REQUEST);
  // Moyenne tirée par quelques attentes : sans le dire, on croirait que toutes attendent.
  const waits = whole?.id === "generation" ? before?.id : whole?.id;
  const uneven = (waits === "admission" || waits === "slot_wait") && (summary.wait_ms.p50 ?? Infinity) < 100;
  return (
    <Conclusion
      loading={false}
      stale={perf.stale}
      title={
        streamed
          ? `Premier token en ${formatMs(measure.p50)} pour une requête sur deux, mais plus de ${formatMs(measure.p95)} pour une sur vingt`
          : `Réponse complète en ${formatMs(measure.p50)} pour une requête sur deux, plus de ${formatMs(measure.p95)} pour une sur vingt`
      }
    >
      {whole && (
        <p className="mt-1.5 max-w-3xl text-[13px] leading-relaxed text-[var(--text-secondary)]">
          {before && whole.id === "generation" ? (
            <>
              En moyenne, {PHASE_NAME[whole.id]} prend {roundShare(whole.share)} du temps d&apos;une requête. Avant elle, l&apos;essentiel
              de l&apos;attente vient de {PHASE_NAME[before.id]} ({roundShare(before.share)}). {PHASE_CAUSE[before.id]}
            </>
          ) : (
            <>
              En moyenne, {PHASE_NAME[whole.id]} prend {roundShare(whole.share)} du temps d&apos;une requête. {PHASE_CAUSE[whole.id]}
            </>
          )}
          {uneven && " La plupart des requêtes n'attendent pas : quelques-unes attendent longtemps."}
        </p>
      )}
    </Conclusion>
  );
}

// ── Chiffres ──────────────────────────────────────────────────────────────────

function Figures({ perf }: { perf: Perf }) {
  const data = perf.data;
  if (perf.error && !data) {
    return <ChartCard title="Performance" state={perf} height="sm" />;
  }
  if (data?.summary.requests === 0) return null;
  const now = data?.summary;
  const before = data?.previous;
  const versus = data ? PREVIOUS_PERIOD[data.period] : undefined;
  const noStream = now !== undefined && now.ttft_ms.n === 0;
  const latency = (s: PerformanceSummary | null | undefined) => (noStream ? s?.duration_ms : s?.ttft_ms);
  const silent = now !== undefined && now.decode_tps.n === 0;
  const speed = (s: PerformanceSummary | null | undefined) => (silent ? s?.prefill_tps : s?.decode_tps);
  const noun = noStream ? "Durée" : "Premier token";
  const definition = noStream ? LATENCY.duration.definition : LATENCY.ttft.definition;
  const common = { loading: perf.loading, versus };
  return (
    <div className={`transition-opacity duration-200 ${perf.stale ? "opacity-50" : ""}`}>
      <StatStrip columns={6} label="Indicateurs de performance">
        <StatTile {...common} label={`${noun} (médiane)`} definition={`${definition} La moitié des requêtes fait mieux.`} unit="ms" goodWhen="down" value={latency(now)?.p50 ?? null} previous={latency(before)?.p50 ?? null} />
        <StatTile {...common} label={`${noun} (p95)`} definition="Une requête sur vingt attend plus longtemps que cela." unit="ms" goodWhen="down" value={latency(now)?.p95 ?? null} previous={latency(before)?.p95 ?? null} />
        <StatTile {...common} label={`${noun} (p99)`} definition="Une requête sur cent attend plus longtemps que cela. Peu stable quand il y a peu de requêtes." unit="ms" goodWhen="down" value={latency(now)?.p99 ?? null} previous={latency(before)?.p99 ?? null} />
        <StatTile {...common} label={silent ? "Lecture du prompt" : "Vitesse par requête"} definition={silent ? "Tokens évalués par seconde, hors cache, médiane." : "Vitesse de génération vue par une requête, médiane. Ce n'est pas le débit total du modèle, qui sert plusieurs requêtes à la fois."} unit="tps" goodWhen="up" value={speed(now)?.p50 ?? null} previous={speed(before)?.p50 ?? null} />
        <StatTile {...common} label={silent ? "Lecture la plus lente" : "Vitesse des plus lentes"} definition={`Une requête sur dix est ${silent ? "lue" : "générée"} plus lentement que cela (p10).`} unit="tps" goodWhen="up" value={speed(now)?.p10 ?? null} previous={speed(before)?.p10 ?? null} />
        <StatTile {...common} label="Attente (p95)" definition="Temps sans aucun travail pour la requête : file, chargement du modèle et attente d'un slot. Une requête sur vingt attend davantage." unit="ms" goodWhen="down" value={now?.wait_ms.p95 ?? null} previous={before?.wait_ms.p95 ?? null} href={routeHref("capacity")} />
      </StatStrip>
    </div>
  );
}

// ── Où passe le temps ─────────────────────────────────────────────────────────

function PhaseAverages({ perf }: { perf: Perf }) {
  const phases = perf.data?.summary.phases;
  const segments = useMemo(
    () => (phases ? phaseSegments(phases).map((s) => ({ ...s, hint: PHASE_CAUSE[s.id as PhaseId] })) : []),
    [phases]
  );
  const before = segments.filter((s) => s.id !== "generation");
  const sum = (list: typeof segments) => (list.some((s) => s.value !== null) ? list.reduce((acc, s) => acc + (s.value ?? 0), 0) : null);
  const [all, waiting] = [sum(segments), sum(before)];
  return (
    <ChartCard
      title="Temps moyen d'une requête"
      subtitle={all !== null && waiting !== null && all > 0 && `${formatMs(all)} en tout${waiting < all ? `, dont ${formatMs(waiting)} avant que la réponse commence` : ""}.`}
      definition="Moyenne sur les requêtes réussies et chronométrées par le modèle. Une moyenne donne du poids aux requêtes longues : elle dit où va le temps, pas ce que vit une requête typique."
      state={perf}
      empty={all === null && { title: "Aucune requête chronométrée", detail: "Le modèle n'a pas renvoyé ses durées sur cette période." }}
      height="xs"
      csvName="temps-moyen"
      table={() => ({ columns: [{ label: "Étape" }, { label: "Temps moyen", unit: "ms" }], rows: segments.map((s) => [s.label, s.value]) })}
      footer={
        <>
          Attente d&apos;un slot et vitesse de génération dépendent de la charge : <TextLink href={routeHref("capacity")}>voir la capacité</TextLink>
        </>
      }
    >
      <PhaseBar ariaLabel="Temps moyen d'une requête" segments={segments} />
    </ChartCard>
  );
}

function PhasesOverTime({ perf }: { perf: Perf }) {
  const [span, setSpan] = useState<(typeof SPANS)[number]["id"]>("before");
  const data = perf.data;
  const points = data?.series ?? NONE;
  const ts = useMemo(() => points.map((p) => p.t), [points]);
  const series = useMemo<ChartSeries[]>(() => {
    const ids: readonly PhaseId[] = span === "whole" ? WHOLE_REQUEST : BEFORE_FIRST_TOKEN;
    const looks = phaseSegments({ admission_ms: null, slot_wait_ms: null, prompt_ms: null, generation_ms: null });
    return ids.map((id) => {
      const look = looks.find((s) => s.id === id)!;
      return { id, label: look.label, color: look.color, kind: "bar", data: points.map((p) => p.phases[`${id}_ms`]) };
    });
  }, [points, span]);
  const markers = useMemo(() => eventMarkers(data?.markers ?? [], { model: data?.model }), [data]);
  // Pire intervalle, parmi ceux qui portent assez de requêtes pour une moyenne.
  const worst = useMemo(() => {
    let best: { t: number; total: number; id: PhaseId; share: number } | null = null;
    for (const p of points) {
      if (p.requests < MIN_REQUESTS) continue;
      const top = dominantPhase(p.phases, BEFORE_FIRST_TOKEN);
      const total = top ? top.ms / top.share : 0;
      if (top && (!best || total > best.total)) best = { t: p.t, total, id: top.id, share: top.share };
    }
    return best;
  }, [points]);
  const step = (data?.bucket_seconds ?? 0) * 1000;
  return (
    <ChartCard
      title="Temps moyen au fil du temps"
      subtitle={
        worst && (
          <>
            Le plus long avant le premier token : {formatMs(worst.total)} en moyenne,{" "}
            <button type="button" onClick={() => openRequests(worst.t, worst.t + step, "ttft")} className="cursor-pointer font-medium text-[var(--accent-text)] underline decoration-transparent underline-offset-[3px] hover:decoration-current">
              {formatMoment(worst.t)}
            </button>
            , surtout {PHASE_NAME[worst.id]} ({roundShare(worst.share)}).
          </>
        )
      }
      definition="Même décomposition, par intervalle. Les intervalles sans requête restent vides."
      state={perf}
      legend={series}
      height="md"
      csvName="etapes"
      table={() => timeSeriesTable(ts, series, "ms")}
    >
      <div className="mb-2">
        <SegmentedControl options={SPANS} value={span} onChange={setSpan} />
      </div>
      <TimeSeriesChart
        ariaLabel="Temps moyen par étape"
        ts={ts}
        stepMs={step}
        series={series}
        unit="ms"
        syncGroup={SYNC}
        markers={markers}
        extraRows={(i) => [{ label: "Requêtes", value: formatDecimal(points[i]?.requests, 0) }]}
        onSelect={(from, to) => openRequests(from, to, "ttft")}
      />
    </ChartCard>
  );
}

const instant = new Intl.DateTimeFormat("fr-FR", { weekday: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const formatMoment = (t: number): string => instant.format(t);

// ── Au fil du temps ───────────────────────────────────────────────────────────

const previousLine = (value: number | null | undefined): Threshold[] =>
  isNumber(value) ? [{ value, label: "Période précédente" }] : [];

function LatencyOverTime({ perf, metric }: { perf: Perf; metric: Latency }) {
  const data = perf.data;
  const points = data?.series ?? NONE;
  const step = (data?.bucket_seconds ?? 0) * 1000;
  const ts = useMemo(() => points.map((p) => p.t), [points]);
  const typical = useMemo<ChartSeries[]>(
    () => [{ id: "p50", label: "Médiane", color: ROLE.primary, data: points.map((p) => (metric === "ttft" ? p.ttft_p50 : p.duration_p50)) }],
    [points, metric]
  );
  const slow = useMemo<ChartSeries[]>(
    () =>
      metric === "ttft"
        ? [
            { id: "p95", label: "p95 (une sur vingt)", color: "var(--series-1)", data: points.map((p) => p.ttft_p95) },
            { id: "p99", label: "p99 (une sur cent)", color: "var(--series-2)", data: points.map((p) => p.ttft_p99) },
          ]
        : [{ id: "p95", label: "p95 (une sur vingt)", color: "var(--series-1)", data: points.map((p) => p.duration_p95) }],
    [points, metric]
  );
  const legend = useMemo(() => [...typical, ...slow], [typical, slow]);
  const markers = useMemo(() => eventMarkers(data?.markers ?? [], { model: data?.model }), [data]);
  const before = metric === "ttft" ? data?.previous?.ttft_ms : data?.previous?.duration_ms;
  const typicalLine = useMemo(() => previousLine(before?.p50), [before]);
  const slowLine = useMemo(() => previousLine(before?.p95).map((t) => ({ ...t, label: "p95 précédent" })), [before]);
  const common = {
    ts,
    stepMs: step,
    unit: "ms",
    syncGroup: SYNC,
    markers,
    extraRows: (i: number) => [{ label: "Requêtes", value: formatDecimal(points[i]?.requests, 0) }],
    onSelect: (from: number, to: number) => openRequests(from, to, metric),
  } as const;
  const drift = changeText(data?.summary[metric === "ttft" ? "ttft_ms" : "duration_ms"].p95, before?.p95);
  return (
    <ChartCard
      title={LATENCY[metric].noun}
      subtitle={data && (drift ? `Le p95 ${drift} par rapport ${overPeriod(data)}.` : "Pas de période précédente à laquelle comparer.")}
      definition={`${LATENCY[metric].definition} Deux tracés, car les plus lentes attendent souvent dix fois plus que la médiane.`}
      state={perf}
      legend={legend}
      height="sm"
      csvName={metric === "ttft" ? "premier-token" : "duree"}
      table={() => timeSeriesTable(ts, legend, "ms")}
    >
      <PlotCaption>Requête typique</PlotCaption>
      <TimeSeriesChart ariaLabel={`${LATENCY[metric].noun}, médiane`} series={typical} thresholds={typicalLine} {...common} />
      <PlotCaption>Les plus lentes</PlotCaption>
      <TimeSeriesChart ariaLabel={`${LATENCY[metric].noun}, les plus lentes`} series={slow} thresholds={slowLine} {...common} />
    </ChartCard>
  );
}

/** « par rapport aux 7 jours précédents ». */
const overPeriod = (data: PerformanceInsights): string => PREVIOUS_PERIOD[data.period].replace(/^les /, "aux ");

/** « a augmenté de 12 % » ; null sans référence. */
function changeText(value: number | null | undefined, previous: number | null | undefined): string | null {
  if (!isNumber(value) || !isNumber(previous) || previous === 0) return null;
  const change = (value - previous) / previous;
  if (Math.abs(change) < 0.02) return "est stable";
  return `a ${change > 0 ? "augmenté" : "baissé"} de ${roundShare(Math.abs(change))}`;
}

function SpeedOverTime({ perf }: { perf: Perf }) {
  const data = perf.data;
  const points = data?.series ?? NONE;
  const step = (data?.bucket_seconds ?? 0) * 1000;
  const ts = useMemo(() => points.map((p) => p.t), [points]);
  const series = useMemo<ChartSeries[]>(
    () => [
      {
        id: "speed",
        label: "Médiane",
        color: ROLE.generation,
        data: points.map((p) => p.decode_tps_p50),
        band: { low: points.map((p) => p.decode_tps_p10), high: points.map((p) => p.decode_tps_p90), label: "8 requêtes sur 10" },
      },
    ],
    [points]
  );
  const markers = useMemo(() => eventMarkers(data?.markers ?? [], { model: data?.model }), [data]);
  const line = useMemo(() => previousLine(data?.previous?.decode_tps.p50), [data]);
  const speeds = points.filter((p) => p.requests >= MIN_REQUESTS && p.decode_tps_p50 !== null).map((p) => p.decode_tps_p50!);
  const mixed = data?.model === null && data.models.length > 1;
  return (
    <ChartCard
      title="Vitesse de génération par requête"
      subtitle={
        speeds.length > 1 &&
        `Selon le moment, la médiane va de ${roundTps(Math.min(...speeds))} à ${roundTps(Math.max(...speeds))}${mixed ? ", tous modèles mélangés" : ""}.`
      }
      definition="Tokens générés divisés par le temps de génération, pour chaque requête réussie d'au moins deux tokens. La bande va du p10 au p90."
      state={perf}
      empty={data?.summary.decode_tps.n === 0 && { title: "Aucune génération mesurée", detail: "Ce trafic ne produit pas de texte (embeddings), ou ses durées n'ont pas été renvoyées." }}
      legend={series}
      height="lg"
      csvName="vitesse"
      table={() => timeSeriesTable(ts, series, "tps")}
      footer={
        <>
          Le même modèle sert plusieurs requêtes à la fois : <TextLink href={routeHref("capacity")}>vitesse selon la simultanéité</TextLink>
        </>
      }
    >
      <TimeSeriesChart
        ariaLabel="Vitesse de génération par requête"
        ts={ts}
        stepMs={step}
        series={series}
        unit="tps"
        thresholds={line}
        markers={markers}
        syncGroup={SYNC}
        extraRows={(i) => [{ label: "Requêtes", value: formatDecimal(points[i]?.requests, 0) }]}
        onSelect={(from, to) => openRequests(from, to, "duration")}
      />
    </ChartCard>
  );
}

// ── Ce qui fait varier l'attente ──────────────────────────────────────────────

function PromptSize({ perf }: { perf: Perf }) {
  const steps = perf.data?.ttft_by_prompt ?? [];
  const solid = steps.filter((s) => s.requests >= MIN_REQUESTS && s.ttft_p50 !== null);
  const [small, large] = [solid[0], solid.at(-1)];
  return (
    <ChartCard
      title="Premier token selon le prompt à lire"
      subtitle={
        small && large && small !== large &&
        `${formatMs(large.ttft_p50)} d'attente médiane pour ${promptRange(large.from, large.to)} tokens, contre ${formatMs(small.ttft_p50)} pour ${promptRange(small.from, small.to)}.`
      }
      definition="Tokens réellement évalués, après déduction de ceux que le cache de prompt fournit. Point plein : médiane ; point creux : p95. Requêtes réussies en streaming."
      state={perf}
      empty={steps.length === 0 && { title: "Aucun premier token mesuré", detail: "Il faut des requêtes en streaming pour cette mesure." }}
      height="md"
      csvName="premier-token-par-prompt"
      table={() => promptTable(steps)}
      footer={
        isNumber(perf.data?.summary.prefill_tps.p50) &&
        `Vitesse de lecture du prompt : ${roundTps(perf.data.summary.prefill_tps.p50)} (médiane), hors cache.`
      }
    >
      <PromptLadder steps={steps} />
    </ChartCard>
  );
}

function Reuse({ perf }: { perf: Perf }) {
  const data = perf.data;
  const points = data?.series ?? NONE;
  const step = (data?.bucket_seconds ?? 0) * 1000;
  const cache = data?.summary.cache_hit_ratio ?? null;
  const accepted = data?.summary.acceptance_ratio ?? null;
  const ts = useMemo(() => points.map((p) => p.t), [points]);
  const series = useMemo<ChartSeries[]>(() => {
    const out: ChartSeries[] = [
      { id: "cache", label: "Prompt relu du cache", color: ROLE.cache, data: points.map((p) => p.cache_hit_ratio) },
    ];
    if (accepted !== null) {
      out.push({ id: "draft", label: "Tokens spéculatifs acceptés", color: "var(--series-2)", data: points.map((p) => p.acceptance_ratio) });
    }
    return out;
  }, [points, accepted]);
  const markers = useMemo(() => eventMarkers(data?.markers ?? [], { model: data?.model }), [data]);
  const lab = data?.model ? modelHref(data.model, data.period) : "#/models";
  return (
    <ChartCard
      title="Cache de prompt et décodage spéculatif"
      subtitle={
        cache !== null &&
        (cache > 0.005
          ? `${roundShare(cache)} des tokens de prompt viennent du cache. Les relire allongerait la lecture d'environ ${formatDecimal(1 / Math.max(1 - cache, 0.01), 1)} fois, à vitesse de lecture égale.`
          : "Aucun token de prompt ne vient du cache : chaque prompt est relu en entier.")
      }
      definition="Cache : part des tokens de prompt déjà évalués par une requête précédente, donc gratuits. Spéculatif : part des tokens proposés d'avance que le modèle a confirmés ; chaque token accepté épargne une étape de génération."
      state={perf}
      empty={cache === null && accepted === null && { title: "Aucune mesure de cache", detail: "Le modèle n'a pas indiqué combien de tokens venaient du cache." }}
      legend={series}
      height="md"
      csvName="cache-et-speculatif"
      table={() => timeSeriesTable(ts, series, "ratio")}
      footer={
        accepted !== null ? (
          <>
            {formatPct(accepted)} des tokens spéculatifs sont acceptés{data?.model === null && data.models.length > 1 ? ", tous modèles mélangés" : ""}. Ce taux ne dit pas le gain de vitesse, qui se mesure par un <TextLink href={lab}>essai avec et sans, dans le labo du modèle</TextLink>
          </>
        ) : (
          "Aucun décodage spéculatif mesuré sur ce trafic."
        )
      }
    >
      <TimeSeriesChart
        ariaLabel="Cache de prompt et acceptation spéculative"
        ts={ts}
        stepMs={step}
        series={series}
        unit="ratio"
        yMax={1}
        markers={markers}
        syncGroup={SYNC}
        onSelect={(from, to) => openRequests(from, to, "tokens")}
      />
    </ChartCard>
  );
}

// ── Répartition ───────────────────────────────────────────────────────────────

function LatencyHistogram({ perf, metric }: { perf: Perf; metric: Latency }) {
  const data = perf.data;
  const bins = data?.histograms[metric === "ttft" ? "ttft_ms" : "duration_ms"] ?? [];
  const p = data?.summary[metric === "ttft" ? "ttft_ms" : "duration_ms"];
  const limit = metric === "ttft" ? 1000 : 10_000;
  const under = shareBelow(bins, limit);
  return (
    <ChartCard
      title={metric === "ttft" ? "Répartition du premier token" : "Répartition de la durée totale"}
      subtitle={under !== null && `${roundShare(under)} des requêtes ${metric === "ttft" ? "commencent à répondre" : "sont terminées"} en moins de ${formatMs(limit)}.`}
      definition={`${LATENCY[metric].definition} Les classes s'élargissent vers la droite.`}
      state={perf}
      empty={bins.length === 0 && { title: "Aucune requête mesurée", detail: "La répartition apparaît avec les premières requêtes réussies." }}
      height="md"
      csvName={metric === "ttft" ? "repartition-premier-token" : "repartition-duree"}
      table={() => histogramTable(bins, "ms", LATENCY[metric].noun)}
    >
      <Histogram
        ariaLabel={`Répartition, ${LATENCY[metric].noun}`}
        bins={bins}
        unit="ms"
        marks={p ? [{ label: "p50", value: p.p50 }, { label: "p95", value: p.p95 }, { label: "p99", value: p.p99 }] : []}
      />
    </ChartCard>
  );
}

function SpeedHistogram({ perf }: { perf: Perf }) {
  const data = perf.data;
  const bins = data?.histograms.decode_tps ?? [];
  const p = data?.summary.decode_tps;
  const mixed = data?.model === null && data.models.length > 1;
  return (
    <ChartCard
      title="Répartition de la vitesse"
      subtitle={
        p && isNumber(p.p10) && isNumber(p.p90) &&
        `Huit requêtes sur dix sont générées entre ${roundTps(p.p10)} et ${roundTps(p.p90)}.${mixed ? " Filtrer un modèle sépare leurs vitesses." : ""}`
      }
      definition="Vitesse de génération de chaque requête réussie d'au moins deux tokens."
      state={perf}
      empty={bins.length === 0 && { title: "Aucune génération mesurée", detail: "Ce trafic ne produit pas de texte, ou ses durées n'ont pas été renvoyées." }}
      height="md"
      csvName="repartition-vitesse"
      table={() => histogramTable(bins, "tps", "Vitesse")}
    >
      <Histogram
        ariaLabel="Répartition de la vitesse de génération"
        bins={bins}
        unit="tps"
        color={ROLE.generation}
        marks={p ? [{ label: "p10", value: p.p10 }, { label: "p50", value: p.p50 }, { label: "p90", value: p.p90 }] : []}
      />
    </ChartCard>
  );
}
