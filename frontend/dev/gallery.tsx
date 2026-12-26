import { StrictMode, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./gallery.css";
import {
  ChartCard, countUnit, CurveChart, curveTable, eventMarkers, Heatmap, heatmapTable, Histogram, histogramTable, kpiProps, Meter, modelColor,
  OUTCOME, OUTCOME_ORDER, percentileMarks, PhaseBar, phaseSegments, RadialGauge, refusalColor, requestSteps, ROLE, SectionHeader, ShareBars, shareTable,
  Sparkline, StatStrip, StatTile, Swimlane, swimlaneTable, TimeSeriesChart, timeSeriesTable, topSeries, Waterfall, waterfallTable, type ChartSeries,
} from "../src/components/charts";
import { Button } from "../src/components/Button";
import { useInsight } from "../src/lib/insights";
import { formatCompactNumber, formatExactInt } from "../src/lib/format";
import { OUTCOME_LABELS, refusalLabel } from "../src/lib/labels";
import type { InsightPeriod } from "../src/types/insights";
import * as fx from "./fixtures";

const SLOTS = countUnit("slots");
const noop = () => {};
const failed = { data: null, error: "nvidia-smi introuvable sur le nœud local.", loading: false, stale: false, reload: noop };
const pending = { data: null, error: null, loading: true, stale: false, reload: noop };

function Gallery() {
  const query = useMemo(() => new URLSearchParams(window.location.search), []);
  const [dark, setDark] = useState(query.get("theme") === "dark");
  const period = (query.get("period") ?? "24h") as InsightPeriod;
  useEffect(() => void document.documentElement.classList.toggle("dark", dark), [dark]);

  const perf = useMemo(() => fx.performance(period, null), [period]);
  const cap = useMemo(() => fx.capacity(period, null), [period]);
  const rel = useMemo(() => fx.reliability(period, null), [period]);
  const traffic = useMemo(() => fx.traffic(period), [period]);
  const history = useInsight(async () => fx.history(query.get("dense") ? "1h" : "15m"), [], { pollMs: 5000 });
  const kpis = useMemo(() => fx.overview().kpis, []);
  const row = useMemo(() => ({ ...fx.requestRow(4), admission_ms: 2400, slot_wait_ms: 1300 }), []);

  const ts = perf.series.map((p) => p.t);
  const step = perf.bucket_seconds * 1000;
  const marks = useMemo(() => eventMarkers(fx.markers(perf.from, perf.to)), [perf]);
  const col = <K extends keyof (typeof perf.series)[number]>(k: K) => perf.series.map((p) => p[k]);

  const ttft = useMemo<ChartSeries[]>(() => [
    { id: "p50", label: "Médiane", color: ROLE.primary, data: col("ttft_p50"), band: { low: col("ttft_p50"), high: col("ttft_p95"), label: "p50 – p95" } },
  ], [perf]);
  const speed = useMemo<ChartSeries[]>(() => [
    { id: "p50", label: "Médiane", color: ROLE.generation, data: col("decode_tps_p50"), band: { low: col("decode_tps_p10"), high: col("decode_tps_p90"), label: "p10 – p90" } },
  ], [perf]);
  const outcomes = useMemo<ChartSeries[]>(() => OUTCOME_ORDER.map((k) => ({ id: k, label: OUTCOME_LABELS[k].label, color: OUTCOME[k], kind: "bar", data: rel.series.map((p) => p[k]) })), [rel]);
  const errors = useMemo(() => outcomes.slice(1), [outcomes]);
  const byModel = useMemo(() => topSeries(traffic.series.map((p) => p.by_model), { color: modelColor }), [traffic]);
  const phasesOverTime = useMemo<ChartSeries[]>(() => phaseSegments(perf.summary.phases).map((s) => ({
    id: s.id, label: s.label, color: s.color, kind: "area", data: perf.series.map((p) => p.phases[`${s.id}_ms` as keyof typeof p.phases]),
  })), [perf]);
  const levels = cap.speed_by_concurrency.map((p) => p.level);
  const curve = useMemo<ChartSeries[]>(() => [
    { id: "one", label: "Par requête (médiane)", color: ROLE.generation, data: cap.speed_by_concurrency.map((p) => p.decode_tps_p50), band: { low: cap.speed_by_concurrency.map((p) => p.decode_tps_p10), high: cap.speed_by_concurrency.map((p) => p.decode_tps_p90), label: "p10 – p90" } },
    { id: "all", label: "Débit total estimé", color: ROLE.neutral, dashed: true, data: cap.speed_by_concurrency.map((p) => p.total_tps) },
  ], [cap]);
  const live = history.data;
  const liveSeries = useMemo<ChartSeries[]>(() => live?.models.map((m) => ({ id: m.id, label: m.id, color: modelColor(m.id), kind: "area", data: m.metrics.decode_tps ?? [] })) ?? [], [live]);
  const power = useMemo<ChartSeries[]>(() => (live ? [{ id: "w", label: "Puissance", color: ROLE.primary, kind: "area", data: live.gpus[0]!.metrics.power_w ?? [] }] : []), [live]);
  const dense = useMemo<ChartSeries[]>(() => {
    const h = fx.history("1h");
    return Array.from({ length: 6 }, (_, i) => ({ id: `s${i}`, label: `Série ${i + 1}`, color: `var(--series-${i + 1})`, data: h.gateway.decode_tps!.map((v, j) => (v === null ? null : v * (0.4 + i * 0.25) + Math.sin(j / 30 + i) * 12)) }));
  }, []);
  const denseTs = useMemo(() => fx.history("1h").ts, []);
  const lanes = rel.residency.map((l, i) => ({ id: l.model, label: l.model, color: modelColor(l.model), segments: l.segments, markers: i === 1 ? marks.slice(1, 2) : [] }));
  const shares = traffic.models.map((m) => ({ id: m.model, label: m.model, value: m.tokens, color: modelColor(m.model), detail: `${formatExactInt(m.requests)} requêtes`, href: "#" }));
  const refusals = rel.refusals.map((x) => ({ id: x.reason, label: refusalLabel(x.reason).label, value: x.count, color: refusalColor(x.reason), detail: refusalLabel(x.reason).action }));
  const heat = traffic.heatmap.map((c) => ({ weekday: c.weekday, hour: c.hour, value: c.weekday === 6 && c.hour < 5 ? null : c.requests, detail: `${formatCompactNumber(c.tokens)} tokens` }));
  const phases = phaseSegments(perf.summary.phases);

  return (
    <main className="mx-auto max-w-[1440px] space-y-5 bg-[var(--bg-canvas)] p-4 lg:p-6">
      <SectionHeader title="Galerie des graphes" description="Données inventées. Chaque carte porte sa légende, son tableau et ses états." aside={<Button onClick={() => setDark((d) => !d)}>{dark ? "Thème clair" : "Thème sombre"}</Button>} />

      <StatStrip columns={6} label="Indicateurs">
        <StatTile label="Requêtes" definition="Requêtes arrivées à un modèle." unit="count" {...kpiProps(kpis.requests)} sparkKind="bar" />
        <StatTile label="Disponibilité" definition="Abouties / (abouties + erreurs serveur + refus de capacité)." unit="ratio" goodWhen="up" {...kpiProps(kpis.availability)} href="#/reliability" />
        <StatTile label="Premier token (p95)" definition="95 % des requêtes en streaming ont reçu leur premier token plus vite." unit="ms" goodWhen="down" {...kpiProps(kpis.ttft_p95_ms)} href="#/performance" />
        <StatTile label="Vitesse médiane" definition="Tokens générés par seconde, vus par une requête." unit="tps" goodWhen="up" {...kpiProps(kpis.decode_tps_p50)} />
        <StatTile label="Attente (p95)" unit="ms" goodWhen="down" {...kpiProps(kpis.wait_p95_ms)} />
        <StatTile label="Repris du cache" unit="ratio" goodWhen="up" {...kpiProps(kpis.cache_hit_ratio)} color={ROLE.cache} />
      </StatStrip>
      <StatStrip columns={4} label="Cas limites">
        <StatTile label="Tokens" unit="tokens" format={formatCompactNumber} value={10.4e6} previous={0} spark={[]} />
        <StatTile label="Non mesuré" unit="ms" value={null} previous={null} spark={[null, null]} detail="Aucune requête en streaming" />
        <StatTile label="Chargement" unit="ms" value={null} previous={null} spark={[]} loading />
        <StatTile label="Durée d'un libellé vraiment très long à lire" unit="ms" value={7_512_000} previous={3_000_000} goodWhen="down" spark={[1, null, null, 4, 2, 9]} />
      </StatStrip>

      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Attente avant le premier token" subtitle="Médiane 820 ms ; une requête sur vingt attend plus de 2,8 s aux heures de pointe." definition="De l'arrivée de la requête au premier token reçu, sur les requêtes réussies en streaming." legend={ttft} table={() => timeSeriesTable(ts, ttft, "ms")} csvName="premier-token" footer="Les pics suivent la saturation des slots, pas la longueur des prompts.">
          <TimeSeriesChart ariaLabel="Premier token" ts={ts} stepMs={step} series={ttft} unit="ms" syncGroup="perf" markers={marks} thresholds={[{ value: 5000, label: "Objectif" }]} extraRows={(i) => [{ label: "Requêtes", value: formatExactInt(perf.series[i]!.requests) }]} />
        </ChartCard>
        <ChartCard title="Vitesse de génération par requête" subtitle="41 tok/s en médiane, 24 tok/s quand la machine est pleine." definition="Tokens produits / temps de génération, requête par requête." legend={speed} table={() => timeSeriesTable(ts, speed, "tps")} csvName="vitesse">
          <TimeSeriesChart ariaLabel="Vitesse" ts={ts} stepMs={step} series={speed} unit="tps" syncGroup="perf" />
        </ChartCard>
        <ChartCard title="Issue des requêtes" subtitle="Les échecs restent rares ; masquer « Réussies » pour les voir de près." legend={outcomes} table={() => timeSeriesTable(ts, outcomes, "requests")} csvName="issues">
          <TimeSeriesChart ariaLabel="Issues" ts={ts} stepMs={step} series={outcomes} unit="requests" syncGroup="perf" onSelect={noop} />
        </ChartCard>
        <ChartCard title="Échecs, abandons et refus" legend={errors} table={() => timeSeriesTable(ts, errors, "requests")}>
          <TimeSeriesChart ariaLabel="Échecs" ts={ts} stepMs={step} series={errors} unit="requests" syncGroup="perf" />
        </ChartCard>
        <ChartCard title="Où passe le temps" subtitle="L'attente d'un slot double la durée ressentie entre 10 h et 12 h." legend={phasesOverTime} table={() => timeSeriesTable(ts, phasesOverTime, "ms")}>
          <TimeSeriesChart ariaLabel="Phases" ts={ts} stepMs={step} series={phasesOverTime} unit="ms" syncGroup="perf" totalLabel="Durée moyenne" />
        </ChartCard>
        <ChartCard title="Tokens par modèle" legend={byModel} table={() => timeSeriesTable(ts, byModel, "tokens")}>
          <TimeSeriesChart ariaLabel="Tokens" ts={ts} stepMs={step} series={byModel} unit="tokens" syncGroup="perf" />
        </ChartCard>
      </div>

      <SectionHeader title="Direct" description="Sondage toutes les 5 s, un trou de mesure pendant un redémarrage." />
      <div className="grid gap-4 lg:grid-cols-3">
        <ChartCard className="lg:col-span-2" title="Débit total par modèle" state={history} legend={liveSeries} table={live ? () => timeSeriesTable(live.ts, liveSeries, "tps") : undefined}>
          {live && <TimeSeriesChart ariaLabel="Débit" ts={live.ts} series={liveSeries} unit="tps" syncGroup="live" markers={eventMarkers(live.markers)} />}
        </ChartCard>
        <ChartCard title="Puissance du GPU" state={history} subtitle="Proche de sa limite de 140 W.">
          {live && <TimeSeriesChart ariaLabel="Puissance" ts={live.ts} series={power} unit="watts" syncGroup="live" thresholds={[{ value: 140, label: "Limite" }]} />}
        </ChartCard>
        <ChartCard className="lg:col-span-3" title="720 points × 6 séries" legend={dense} height="lg">
          <TimeSeriesChart ariaLabel="Dense" ts={denseTs} series={dense} unit="tps" thresholds={[{ value: 5000, label: "Plafond théorique" }]} />
        </ChartCard>
      </div>

      <SectionHeader title="Répartitions" />
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Vitesse selon la simultanéité" subtitle="Au-delà de 6 requêtes, elles attendent au lieu de ralentir." definition="Médiane par niveau de simultanéité observé." legend={curve} table={() => curveTable("Simultanéité", levels, curve, "tps")}>
          <CurveChart ariaLabel="Vitesse selon la simultanéité" x={levels} xLabel="Requêtes simultanées" unit="tps" series={curve} markers={[{ at: 6, label: "6 slots" }]} formatX={(n) => `${n} requête${n > 1 ? "s" : ""} simultanée${n > 1 ? "s" : ""}`} extraRows={(i) => [{ label: "Requêtes mesurées", value: formatExactInt(cap.speed_by_concurrency[i]!.requests) }]} />
        </ChartCard>
        <ChartCard title="Répartition du premier token" subtitle="La moitié des requêtes sous 820 ms." table={() => histogramTable(perf.histograms.ttft_ms, "ms", "Premier token")}>
          <Histogram ariaLabel="Premier token" bins={perf.histograms.ttft_ms} unit="ms" marks={[...percentileMarks(perf.summary.ttft_ms), { label: "p90", value: 2300 }]} />
        </ChartCard>
        <ChartCard title="Semaine type" subtitle="Heure locale. Les matinées de semaine concentrent la charge." table={() => heatmapTable(heat, "requests")}>
          <Heatmap ariaLabel="Requêtes par jour et heure" cells={heat} unit="requests" />
        </ChartCard>
        <ChartCard title="Présence en mémoire" height="sm" table={() => swimlaneTable(lanes)}>
          <Swimlane ariaLabel="Présence en mémoire" lanes={lanes} from={rel.from} to={rel.to} activeLabel="en mémoire" syncGroup="perf" />
        </ChartCard>
        <ChartCard title="Une requête moyenne, étape par étape" subtitle="8 % du temps se passe à attendre." height="sm">
          <PhaseBar ariaLabel="Étapes" segments={phases} />
          <div className="mt-4 space-y-2">
            <PhaseBar compact ariaLabel="qwen" segments={phases} max={14000} />
            <PhaseBar compact ariaLabel="gpt-oss" segments={phases.map((p) => ({ ...p, value: (p.value ?? 0) * 1.5 }))} max={14000} />
            <PhaseBar compact ariaLabel="vide" segments={phases.map((p) => ({ ...p, value: null }))} max={14000} />
          </div>
        </ChartCard>
        <ChartCard title={`Chronologie de ${row.request_id}`} height="sm" table={() => waterfallTable(requestSteps(row))}>
          <Waterfall ariaLabel="Chronologie" steps={requestSteps(row)} total={row.ended_at - row.started_at} marks={[{ at: 3700 + (row.prompt_ms ?? 0), label: "Premier token" }]} />
        </ChartCard>
        <ChartCard title="Tokens par modèle, au total" height="sm" table={() => shareTable("Modèle", shares, "tokens", "Tokens")}>
          <ShareBars items={shares} unit="tokens" mono />
        </ChartCard>
        <ChartCard title="Refus par raison" height="sm" table={() => shareTable("Raison", refusals, "requests")}>
          <ShareBars items={refusals} unit="count" maxRows={3} />
        </ChartCard>
      </div>

      <SectionHeader title="Jauges" />
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Ressources" height="sm">
          <div className="space-y-4">
            <Meter label="Mémoire unifiée" definition="Partagée entre CPU et GPU." value={107.9 * 2 ** 30} max={119.7 * 2 ** 30} unit="bytes" warn={105 * 2 ** 30} danger={115 * 2 ** 30} detail="11,8 Go encore disponibles." />
            <Meter label="Slots occupés" value={4} max={6} unit={SLOTS} />
            <Meter label="Disque de la base" value={98} max={100} unit="percent" hideMax warn={80} danger={95} />
            <Meter label="Ventilateur" value={null} max={100} unit="percent" hideMax detail="Non exposé par ce GPU." />
          </div>
        </ChartCard>
        <ChartCard title="GPU" height="sm">
          <div className="grid grid-cols-4 gap-2 max-sm:grid-cols-2">
            <RadialGauge label="Charge" value={88} max={100} unit="percent" />
            <RadialGauge label="Température" value={86} max={95} unit="celsius" warn={83} danger={92} />
            <RadialGauge label="Puissance" value={118} max={140} unit="watts" detail="limite 140 W" />
            <RadialGauge label="Ventilateur" value={null} max={100} unit="percent" detail="non exposé" />
          </div>
          <div className="mt-4 flex flex-wrap gap-4">
            <Sparkline data={[1, 4, 2, 0, 0, 6, 9, 3]} kind="bar" className="h-6 w-24" label="Requêtes" />
            <Sparkline data={[4, 4.2, null, null, 6, 5, 7]} className="h-6 w-24" color={ROLE.cache} label="Cache" />
            <Sparkline data={[3, 3, 3]} className="h-6 w-24" label="Constant" />
          </div>
        </ChartCard>
      </div>

      <SectionHeader title="États" />
      <div className="grid gap-4 lg:grid-cols-3">
        <ChartCard title="Chargement" state={pending} />
        <ChartCard title="Vide" empty={{ title: "Aucune requête en streaming", detail: "Le premier token se mesure sur les réponses en streaming : la courbe apparaîtra à la première." }} />
        <ChartCard title="Erreur" state={failed} />
        <ChartCard title="Rechargement échoué" state={{ ...failed, data: {} }} height="sm">
          <TimeSeriesChart ariaLabel="Vide" ts={ts} series={[{ id: "a", label: "A", color: ROLE.primary, data: ts.map(() => null) }]} unit="ms" />
        </ChartCard>
        <ChartCard title="Un seul point" height="sm">
          <TimeSeriesChart ariaLabel="Un point" ts={ts} series={[{ id: "a", label: "A", color: ROLE.primary, data: ts.map((_, i) => (i === 20 ? 420 : null)) }]} unit="ms" />
        </ChartCard>
        <ChartCard title="Valeurs extrêmes" height="sm">
          <TimeSeriesChart ariaLabel="Extrêmes" ts={ts} series={[{ id: "a", label: "A", color: ROLE.primary, kind: "bar", data: ts.map((_, i) => (i === 9 ? 48_000_000 : 1200)) }]} unit="tokens" />
        </ChartCard>
      </div>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><Gallery /></StrictMode>);
