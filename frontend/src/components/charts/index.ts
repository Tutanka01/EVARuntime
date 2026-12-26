/**
 * Bibliothèque de graphes de la console. Tout s'importe d'ici :
 * `import { ChartCard, TimeSeriesChart, ROLE } from "../components/charts"`.
 * Démonstration : `node_modules/.bin/vite --config dev/vite.config.ts`, puis /dev/gallery.html.
 *
 * ── Règles ───────────────────────────────────────────────────────────────────
 * - Tracé en SVG : les couleurs sont des variables CSS (`ChartColor`), le thème
 *   suit seul. Aucun composant n'a besoin de `theme`. Jamais d'attribut style.
 * - `null` = non mesuré : un trou, un tiret. Ne jamais le remplacer par 0.
 * - Un graphe = une unité = un axe. Deux grandeurs : deux graphes, même `syncGroup`.
 * - Couleur = sens. `ROLE` (étapes d'une requête), `OUTCOME` (issues, dans l'ordre
 *   `OUTCOME_ORDER`), `modelColor(id)` (un modèle, partout la même),
 *   `refusalColor(raison)`, `STATUS`
 *   (bon / à surveiller / critique, toujours avec un mot). `SERIES` pour le reste.
 *   Huit séries au plus : au-delà, regrouper (`topSeries`).
 * - Objets passés en props (séries, unités à soi) : les mémoriser (`useMemo`, ou
 *   constante de module), sinon le tracé est recalculé à chaque rendu.
 * - Titre = la grandeur ; sous-titre = la conclusion, calculée sur les données ;
 *   `definition` = comment c'est mesuré. Toujours fournir `table`.
 *
 * ── Unités ───────────────────────────────────────────────────────────────────
 * "ms" "seconds" "tps" "tokens" "requests" "count" "level" (moyenne d'un entier)
 * "ratio" (0–1) "percent" (0–100) "bytes" "byteRate" "megabytes" "watts" "celsius"
 * "mhz", ou `countUnit("slots")`. `formatUnit(unit, valeur)` rend « — » sur null.
 *
 * ── ChartCard ────────────────────────────────────────────────────────────────
 *   const perf = useInsight((s) => insights.performance({ period, model }, s), [period, model, refreshTick]);
 *   <ChartCard
 *     title="Attente avant le premier token" subtitle="Médiane 820 ms, stable sur la période."
 *     definition="De l'arrivée de la requête au premier token, sur les requêtes réussies en streaming."
 *     state={perf} legend={series} height="md" csvName="premier-token"
 *     table={() => timeSeriesTable(ts, series, "ms")}
 *     empty={perf.data?.summary.timed === 0 && { title: "Aucune requête mesurée", detail: "…" }}
 *   >
 *     <TimeSeriesChart ariaLabel="Premier token" ts={ts} series={series} unit="ms" syncGroup="perf" />
 *   </ChartCard>
 * `state` gère chargement, erreur, réessai et estompage ; `children` n'est évalué
 * qu'au rendu : protéger `perf.data` (`perf.data && …`). La légende masque (clic),
 * isole (double-clic) et met en avant (survol) sans câblage. `height` (xs sm md lg)
 * vaut pour les graphes contenus. Autres : `actions`, `footer`, `staticLegend`, `className`.
 *
 * ── TimeSeriesChart ──────────────────────────────────────────────────────────
 *   const series: ChartSeries[] = [
 *     { id: "p50", label: "Médiane", color: ROLE.primary, data: p50, band: { low: p50, high: p95, label: "p50 – p95" } },
 *     { id: "prev", label: "Période précédente", color: ROLE.neutral, data: prev, dashed: true },
 *   ];
 * `kind`: "line" (défaut), "area" ou "bar" (empilées dans l'ordre donné).
 * `ts` = débuts d'intervalle en epoch ms ; `stepMs` = bucket_seconds * 1000.
 * `thresholds={[{ value: 6, label: "Slots" }]}`, `markers={eventMarkers(data.markers, { model })}`,
 * `yMax`, `totalLabel`, `extraRows={(i) => [{ label: "Requêtes", value: "12" }]}`,
 * `onSelect={(from, to) => …}` (clic ou Entrée).
 *
 * ── Autres graphes ───────────────────────────────────────────────────────────
 *   <CurveChart ariaLabel x={niveaux} xLabel="Requêtes simultanées" unit="tps"
 *     series={[{ …, band: { low: p10, high: p90, label: "p10 – p90" } }]}
 *     markers={[{ at: 6, label: "6 slots" }]} formatX={(n) => `${n} requêtes simultanées`} />
 *   <Histogram ariaLabel bins={h.ttft_ms} unit="ms" marks={percentileMarks(summary.ttft_ms)} />
 *   <Heatmap ariaLabel cells={[{ weekday, hour, value, detail }]} unit="requests" max={slots} />
 *   <PhaseBar ariaLabel segments={phaseSegments(summary.phases)} />   // `compact` et `max` en tableau
 *   <ShareBars items={[{ id, label, value, color, detail, href }]} unit="tokens" mono />
 *   <Swimlane ariaLabel lanes={[{ id, label, color, segments, markers }]} from to activeLabel="en mémoire" />
 *   <Waterfall ariaLabel steps={requestSteps(row)} total={ended - started} marks={[{ at, label: "Premier token" }]} />
 *   <Meter label value max unit warn danger low definition detail />   // `low` : c'est le bas qui inquiète
 *   <RadialGauge label value max unit warn danger detail />
 *   <Sparkline data={trend} kind="bar" className="h-6 w-24" label="…" />
 * Tableaux : timeSeriesTable, curveTable, histogramTable, heatmapTable, shareTable, swimlaneTable, waterfallTable.
 *
 * ── Chiffres ─────────────────────────────────────────────────────────────────
 *   <StatStrip columns={4} label="Indicateurs">
 *     <StatTile label="Premier token (p95)" definition="…" unit="ms" goodWhen="down"
 *       {...kpiProps(kpis.ttft_p95_ms)} href={routeHref("performance")} loading={o.loading} />
 *   </StatStrip>
 * `goodWhen` dit si une hausse est bonne ; "neutral" pour un volume. Grands volumes :
 * `format={formatCompactNumber}`. Un taux se compare en points, pas en %.
 *   <SectionHeader title description aside id /> · <InfoHint label="…">définition</InfoHint>
 *
 * ── Hors de ce dossier ───────────────────────────────────────────────────────
 * lib/insights (client, useInsight), lib/urlState (usePeriod, useModelFilter,
 * useUrlParam, routeHref), lib/format, lib/labels (codes → texte humain),
 * components/AnalysisToolbar (période + modèle + bornes, une rangée en haut de vue).
 */

export { ChartCard, type ChartCardProps, type LegendItem } from "./ChartCard";
export type { PlotHeight } from "./context";
export type { ChartMarker, ChartSeries, Threshold } from "./Cartesian";
export type { TooltipRow } from "./ChartTooltip";
export { TimeSeriesChart, eventMarkers, timeSeriesTable, type TimeSeriesChartProps } from "./TimeSeriesChart";
export { CurveChart, curveTable, type CurveChartProps } from "./CurveChart";
export { Histogram, histogramTable, percentileMarks, type HistogramProps } from "./Histogram";
export { Heatmap, heatmapTable, WEEKDAYS, type HeatCell } from "./Heatmap";
export { PhaseBar, phaseSegments, type Segment } from "./PhaseBar";
export { ShareBars, shareTable, type ShareItem } from "./ShareBars";
export { Swimlane, swimlaneTable, type Lane } from "./Swimlane";
export { Waterfall, requestSteps, waterfallTable, type WaterfallStep } from "./Waterfall";
export { Meter, RadialGauge, gaugeLevel, type Level, type MeterProps, type RadialGaugeProps } from "./Meter";
export { Sparkline } from "./Sparkline";
export { StatStrip, StatTile, Delta, kpiProps, type GoodWhen, type StatTileProps } from "./StatTile";
export { SectionHeader } from "./SectionHeader";
export { InfoHint } from "./InfoHint";
export { Swatch, type SwatchShape } from "./Swatch";
export { TableView, exportTable, type Cell, type ChartColumn, type ChartTable } from "./table";
export { countUnit, formatUnit, UNITS, type Unit, type UnitName } from "./units";
export { topSeries } from "./topSeries";
export {
  modelColor,
  OUTCOME,
  OUTCOME_ORDER,
  refusalColor,
  registerModels,
  ROLE,
  SERIES,
  seriesColor,
  SEVERITY,
  STATUS,
  type ChartColor,
} from "./palette";
