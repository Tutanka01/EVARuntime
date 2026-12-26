import { PeriodPicker } from "../../components/AnalysisToolbar";
import { ChartCard, SectionHeader, StatStrip, StatTile } from "../../components/charts";
import { formatExactInt } from "../../lib/format";
import { insights, useInsight } from "../../lib/insights";
import { routeHref, usePeriod } from "../../lib/urlState";
import { POLL_MS, PREVIOUS_PERIOD, TextLink } from "../performance/common";

/**
 * Ce que le modèle a réellement servi, avec un lien vers la vue qui l'explique.
 * Volumes, tailles, cache et attente sont déjà dans la carte « Trafic » de la fiche.
 */
export function MeasuredSummary({ modelId, refreshKey }: { modelId: string; refreshKey: number }) {
  const [period] = usePeriod();
  const deps = [modelId, period, refreshKey];
  const perf = useInsight((s) => insights.performance({ period, model: modelId }, s), deps, { pollMs: POLL_MS });
  const capacity = useInsight((s) => insights.capacity({ period, model: modelId }, s), deps, { pollMs: POLL_MS });
  const models = useInsight((s) => insights.models(period, s), deps, { pollMs: POLL_MS });

  const now = perf.data?.summary;
  const before = perf.data?.previous;
  const row = models.data?.models.find((m) => m.model === modelId);
  const slots = capacity.data?.per_model[0];
  // La période part toujours dans le lien : la vue visée garderait sinon la sienne.
  const link = { model: modelId, period };
  const to = {
    performance: routeHref("performance", link),
    capacity: routeHref("capacity", link),
    reliability: routeHref("reliability", link),
    requests: routeHref("usage", { ...link, sort: "recent" }),
  };
  const versus = PREVIOUS_PERIOD[period];
  const failed = perf.error !== null && perf.data === null;
  const empty = now?.requests === 0;
  const speech = now ? now.decode_tps.n > 0 : true;

  return (
    <section className="space-y-3">
      <SectionHeader
        title="Mesuré en service"
        description={now && !empty ? `Sur ${formatExactInt(now.requests)} requêtes réelles, comparées à ${versus.replace(/^les /, "celles des ")}.` : "Sur les requêtes réelles de la période."}
        aside={<PeriodPicker />}
      />
      {failed || empty ? (
        <ChartCard
          title="Aucune mesure"
          state={perf}
          height="xs"
          empty={empty && { title: "Aucune requête sur cette période", detail: "Essayer une période plus longue, ou mesurer le modèle avec le labo ci-dessous." }}
        />
      ) : (
        <div className={`transition-opacity duration-200 ${perf.stale ? "opacity-50" : ""}`}>
          <StatStrip columns={6} label={`Mesures de ${modelId}`}>
            {speech ? (
              <>
                <StatTile label="Premier token" definition="Attente médiane avant le premier token, requêtes réussies en streaming." unit="ms" goodWhen="down" value={now?.ttft_ms.p50 ?? null} previous={before?.ttft_ms.p50 ?? null} versus={versus} loading={perf.loading} href={to.performance} />
                <StatTile label="Premier token (p95)" definition="Une requête sur vingt attend plus longtemps que cela." unit="ms" goodWhen="down" value={now?.ttft_ms.p95 ?? null} previous={before?.ttft_ms.p95 ?? null} versus={versus} loading={perf.loading} href={to.performance} />
                <StatTile label="Vitesse par requête" definition="Vitesse de génération reçue par une requête, médiane. Le débit total du modèle est plus élevé quand il en sert plusieurs." unit="tps" goodWhen="up" value={now?.decode_tps.p50 ?? null} previous={before?.decode_tps.p50 ?? null} versus={versus} loading={perf.loading} href={to.performance} />
              </>
            ) : (
              <>
                <StatTile label="Durée" definition="Médiane, du modèle prêt à la réponse complète. Ce modèle ne génère pas de texte." unit="ms" goodWhen="down" value={now?.duration_ms.p50 ?? null} previous={before?.duration_ms.p50 ?? null} versus={versus} loading={perf.loading} href={to.performance} />
                <StatTile label="Durée (p95)" definition="Une requête sur vingt dure plus longtemps que cela." unit="ms" goodWhen="down" value={now?.duration_ms.p95 ?? null} previous={before?.duration_ms.p95 ?? null} versus={versus} loading={perf.loading} href={to.performance} />
                <StatTile label="Lecture du prompt" definition="Tokens évalués par seconde, hors cache, médiane." unit="tps" goodWhen="up" value={now?.prefill_tps.p50 ?? null} previous={before?.prefill_tps.p50 ?? null} versus={versus} loading={perf.loading} href={to.performance} />
              </>
            )}
            <StatTile label="Tous slots pris" definition="Part de son temps d'activité pendant laquelle le modèle n'avait plus de slot libre." unit="ratio" value={slots?.saturated_ratio ?? null} detail={slots?.slots ? `${slots.slots} slots` : undefined} loading={capacity.loading} href={to.capacity} />
            <StatTile label="Erreurs" definition="Part des requêtes en échec, abandons du client exclus." unit="ratio" value={row?.error_ratio ?? null} detail={row && row.crashes > 0 ? `${row.crashes} crash${row.crashes > 1 ? "s" : ""}` : undefined} loading={models.loading} href={to.reliability} />
            <StatTile label="Réponses tronquées" definition="Part des réponses coupées par la limite de tokens du client ou la fin du contexte." unit="ratio" value={row?.truncated_ratio ?? null} loading={models.loading} href={to.reliability} />
          </StatStrip>
          <p className="mt-2 text-xs">
            <TextLink href={to.requests}>Requêtes de ce modèle</TextLink>
          </p>
        </div>
      )}
    </section>
  );
}
