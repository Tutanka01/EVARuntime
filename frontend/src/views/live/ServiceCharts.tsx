import { useMemo } from "react";
import { ChartCard, modelColor, ROLE, TimeSeriesChart, timeSeriesTable, UNITS, type ChartSeries, type Unit } from "../../components/charts";
import { formatDecimal, formatMs, formatPct, formatTps } from "../../lib/format";
import type { Num, TelemetryHistory } from "../../types/insights";
import { column, highest, measured, metricLine, peak, type Track } from "./useTelemetry";

export const SYNC = "live";

/** Moyenne d'un nombre entier : décimales à la lecture, graduations entières. */
export const WHOLE: Unit = { ...UNITS.level, integer: true };

const NO_HISTORY = {
  title: "Pas encore d'historique",
  detail: "Les courbes se remplissent au fil des relevés, un toutes les quelques secondes.",
};

type ModelHistory = TelemetryHistory["models"][number];

/** Le modèle le plus souvent plein : un total avec des slots libres peut cacher un modèle saturé. */
function fullest(models: readonly ModelHistory[], averaged: boolean): { id: string; ratio: number } | null {
  let worst: { id: string; ratio: number } | null = null;
  for (const m of models) {
    const busy = column(m.metrics, averaged ? "slots_busy_max" : "slots_busy");
    const total = column(m.metrics, averaged ? "slots_total_max" : "slots_total");
    let known = 0;
    let full = 0;
    busy.forEach((b, i) => {
      const t = total[i] ?? null;
      if (b === null || !t) return;
      known += 1;
      if (b >= t - 0.05) full += 1;
    });
    if (known > 0 && (worst === null || full / known > worst.ratio)) worst = { id: m.id, ratio: full / known };
  }
  return worst;
}

function fullText(worst: { id: string; ratio: number } | null, averaged: boolean): string | undefined {
  if (worst === null) return undefined;
  if (worst.ratio === 0) return "Aucun modèle n'a eu tous ses slots pris.";
  const share = worst.ratio < 0.01 ? "moins de 1\u00a0%" : formatPct(Math.round(worst.ratio * 100) / 100);
  return averaged ? `${worst.id} a fait le plein dans ${share} des tranches.` : `${worst.id} a eu tous ses slots pris ${share} du temps.`;
}

// Une vitesse par requête saute d'une réponse à l'autre : 60 tranches suffisent à en lire la tendance.
const SPEED_POINTS = 60;

/** Moyenne par groupes de `size` points consécutifs, calés sur la fin de la fenêtre. */
function coarsen(values: readonly Num[], size: number): Num[] {
  const out: Num[] = [];
  for (let end = values.length; end > 0; end -= size) {
    const part = values.slice(Math.max(0, end - size), end).filter((v): v is number => v !== null);
    out.unshift(part.length > 0 ? part.reduce((a, b) => a + b, 0) / part.length : null);
  }
  return out;
}

const median = (values: readonly Num[]): Num => {
  const sorted = values.filter((v): v is number => v !== null).sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] ?? null;
};

/** Combien de tokens sortent, à quelle vitesse pour chacun, et qui attend. */
export function ServiceCharts({ track }: { track: Track }) {
  const { history, state, ts, stepMs, markers, averaged } = track;
  const gateway = history?.gateway;

  const series = useMemo(() => {
    const models = history?.models ?? [];
    const cluster = new Set(models.map((m) => m.node)).size > 1;
    const label = (m: { id: string; node: string }) => (cluster ? `${m.id} (${m.node})` : m.id);
    // Un modèle d'embeddings ne génère rien : sa ligne à zéro encombrerait la légende.
    const generated = models.filter((m) => (highest(column(m.metrics, "decode_tps")) ?? 0) > 0);
    const throughput: ChartSeries[] =
      generated.length === 1
        ? [metricLine({ id: "decode", label: label(generated[0]!), color: modelColor(generated[0]!.id) }, generated[0]!.metrics, "decode_tps", averaged)]
        : generated.map((m) => ({ id: `${m.node}/${m.id}`, label: label(m), color: modelColor(m.id), kind: "area" as const, data: column(m.metrics, "decode_tps") }));
    const group = averaged ? Math.ceil(ts.length / SPEED_POINTS) : 1;
    const timed = models.filter((m) => measured(column(m.metrics, "per_request_tps")));
    const single: ChartSeries[] = timed.map((m) => ({
      id: `${m.node}/${m.id}`,
      label: label(m),
      color: modelColor(m.id),
      data: coarsen(column(m.metrics, "per_request_tps"), group),
    }));
    const singleTs = ts.filter((_, i) => (ts.length - 1 - i) % group === group - 1 || i === 0);
    // Le constat porte sur le modèle le plus sollicité : une médiane tous modèles mêlés ne décrirait aucun d'eux.
    const main = timed
      .map((m) => ({ id: m.id, values: column(m.metrics, "per_request_tps") }))
      .sort((a, b) => b.values.filter((v) => v !== null).length - a.values.filter((v) => v !== null).length)[0];
    const slots: ChartSeries[] = [
      averaged
        ? metricLine({ id: "busy", label: "Occupés", color: ROLE.generation }, gateway, "slots_busy", true)
        : { id: "busy", label: "Occupés", color: ROLE.generation, kind: "area", data: column(gateway, "slots_busy") },
      { id: "total", label: "En mémoire", color: ROLE.neutral, dashed: true, data: column(gateway, "slots_total") },
    ];
    // Sur les longues fenêtres la moyenne d'une attente brève est invisible : c'est le maximum qui informe.
    const suffix = averaged ? "_max" : "";
    const waits: ChartSeries[] = [
      { id: "slot", label: "Devant un slot", color: ROLE.wait, kind: "bar", data: column(gateway, `requests_deferred${suffix}`) },
      { id: "memory", label: "Devant la mémoire", color: ROLE.admission, kind: "bar", data: column(gateway, `queue_waiters${suffix}`) },
    ];
    return { throughput, single, singleTs, singleStep: group * stepMs, typical: main ? { id: main.id, tps: median(main.values) } : null, slots, waits, full: fullest(models, averaged) };
  }, [history, gateway, averaged, ts, stepMs]);

  const top = peak(gateway, "decode_tps");
  const worstWait = Math.max(highest(series.waits[0]!.data) ?? 0, highest(series.waits[1]!.data) ?? 0);
  const totals = column(gateway, "decode_tps_max");
  const nothing = history !== null && !measured(column(gateway, "slots_busy")) && !measured(column(gateway, "decode_tps"));

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <ChartCard
        title="Débit total"
        subtitle={
          top === null || top === 0
            ? undefined
            : averaged
              ? `Pointe à ${formatTps(top)}. La courbe montre la moyenne par tranche de ${formatMs(stepMs)}.`
              : `Jusqu'à ${formatTps(top)}, toutes réponses confondues.`
        }
        definition="Tokens générés par seconde, tous modèles et toutes requêtes confondus. C'est la production de la machine, pas ce que voit un utilisateur."
        state={state}
        empty={nothing ? NO_HISTORY : series.throughput.length === 0 && { title: "Aucun token généré", detail: "Aucune réponse n'a été produite sur cette période." }}
        legend={series.throughput}
        csvName="debit"
        table={() => timeSeriesTable(ts, series.throughput, "tps")}
      >
        <TimeSeriesChart
          ariaLabel="Débit total de génération"
          ts={ts}
          stepMs={stepMs}
          series={series.throughput}
          unit="tps"
          markers={markers}
          syncGroup={SYNC}
          extraRows={averaged && series.throughput.length > 1 ? (i) => [{ label: "Pointe de l'intervalle", value: formatTps(totals[i]) }] : undefined}
        />
      </ChartCard>

      <ChartCard
        title="Vitesse pour une requête"
        subtitle={series.typical ? `${series.typical.id} : ${formatTps(series.typical.tps)} par réponse, en médiane.` : undefined}
        definition="Vitesse moyenne d'une seule réponse, sur celles qui viennent de se terminer. Elle baisse quand plusieurs requêtes se partagent le GPU, même si le débit total monte."
        state={state}
        empty={nothing ? NO_HISTORY : series.single.length === 0 && { title: "Aucune réponse terminée", detail: "La vitesse se mesure quand une réponse se termine." }}
        legend={series.single}
        csvName="vitesse-par-requete"
        table={() => timeSeriesTable(series.singleTs, series.single, "tps")}
      >
        <TimeSeriesChart ariaLabel="Vitesse vue par une requête" ts={series.singleTs} stepMs={series.singleStep} series={series.single} unit="tps" syncGroup={SYNC} />
      </ChartCard>

      <ChartCard
        title="Slots occupés"
        height="sm"
        subtitle={fullText(series.full, averaged)}
        definition="Requêtes en cours de traitement, face au nombre de slots des modèles en mémoire. Un modèle peut être plein pendant qu'un autre a des slots libres."
        state={state}
        empty={nothing && NO_HISTORY}
        legend={series.slots}
        csvName="slots"
        table={() => timeSeriesTable(ts, series.slots, "level")}
      >
        <TimeSeriesChart ariaLabel="Slots occupés" ts={ts} stepMs={stepMs} series={series.slots} unit={WHOLE} syncGroup={SYNC} />
      </ChartCard>

      <ChartCard
        title="Requêtes en attente"
        height="sm"
        subtitle={nothing || !history ? undefined : worstWait === 0 ? "Aucune requête n'a attendu." : `Jusqu'à ${formatDecimal(worstWait, 0)} en même temps.`}
        definition={`Requêtes qui n'ont pas commencé : devant un slot (modèle plein) ou devant la mémoire (modèle à charger).${averaged ? " Chaque barre montre le maximum de l'intervalle." : ""}`}
        state={state}
        empty={nothing && NO_HISTORY}
        legend={series.waits}
        csvName="attente"
        table={() => timeSeriesTable(ts, series.waits, "level")}
      >
        <TimeSeriesChart ariaLabel="Requêtes en attente" ts={ts} stepMs={stepMs} series={series.waits} unit={WHOLE} syncGroup={SYNC} />
      </ChartCard>
    </div>
  );
}
