import { useMemo } from "react";
import type { OutcomeCounts, ReliabilityInsights } from "../types/insights";
import { formatExactInt, formatPct } from "../lib/format";
import { insights, useInsight } from "../lib/insights";
import { refusalLabel } from "../lib/labels";
import { routeHref, setUrlParams, useModelFilter, usePeriod } from "../lib/urlState";
import { Button } from "../components/Button";
import { ViewNotice } from "../components/ViewNotice";
import { AnalysisToolbar } from "../components/AnalysisToolbar";
import { SectionHeader, StatStrip, StatTile } from "../components/charts";
import type { ViewProps } from "./viewProps";
import { CodesCard, EndingsCard } from "./reliability/Answers";
import { IncidentLog } from "./reliability/IncidentLog";
import { ModelsTable } from "./reliability/ModelsTable";
import { FailuresChart, LossChart } from "./reliability/Outcomes";
import { RefusalsCard } from "./reliability/RefusalsCard";
import { ResidencyCard } from "./reliability/ResidencyCard";

const VERSUS = { "24h": "les 24 h précédentes", "7d": "les 7 jours précédents", "30d": "les 30 jours précédents" } as const;
const sum = (o: OutcomeCounts) => o.ok + o.client_error + o.server_error + o.aborted + o.refused;
const plural = (n: number, one: string, many: string) => `${formatExactInt(n)}\u00a0${n > 1 ? many : one}`;

/** La réponse en deux phrases : le service tient-il, et qu'est-ce qui pèse le plus. */
function conclusion(d: ReliabilityInsights): { title: string; text: string } | null {
  const { totals, availability, refusals, per_model } = d;
  if (sum(totals) === 0) return null;
  const parts: string[] = [];
  if (totals.server_error > 0) {
    const worst = [...per_model].sort((a, b) => b.totals.server_error - a.totals.server_error)[0];
    const share = worst ? worst.totals.server_error / totals.server_error : 0;
    parts.push(
      `${plural(totals.server_error, "erreur serveur", "erreurs serveur")}${!d.model && worst && per_model.length > 1 && share >= 0.5 ? `, dont ${formatExactInt(worst.totals.server_error)} sur ${worst.model}` : ""}`
    );
  }
  const first = refusals[0];
  if (first && totals.refused > 0) {
    parts.push(
      `${plural(totals.refused, "refus", "refus")} avant modèle, ${first.count / totals.refused > 0.5 ? "surtout" : "d'abord"} pour «\u00a0${refusalLabel(first.reason).label.toLowerCase()}\u00a0»`
    );
  }
  const crashes = per_model.reduce((acc, m) => acc + m.crashes + m.load_failures, 0);
  if (crashes > 0) parts.push(plural(crashes, "arrêt brutal ou chargement raté", "arrêts brutaux ou chargements ratés"));
  return {
    title:
      availability === null
        ? "Aucune demande que le service aurait pu honorer"
        : availability >= 0.99995
          ? "Le service a honoré toutes les demandes"
          : `Le service a honoré ${formatPct(availability)} des demandes`,
    text: parts.length > 0 ? `${parts.join(" ; ")}.` : "Aucun échec ni refus sur la période.",
  };
}

/** Qu'est-ce qui échoue, depuis quand, pour qui, et que faire ? */
export function ReliabilityView({ refreshTick, onNotify, status }: ViewProps) {
  const [period] = usePeriod();
  const [model] = useModelFilter();
  const state = useInsight((s) => insights.reliability({ period, model }, s), [period, model, refreshTick]);
  const d = state.data;
  const summary = useMemo(() => d && conclusion(d), [d]);
  const { loading } = state;
  const failed = d === null && state.error !== null && !loading;
  const quiet = d !== null && sum(d.totals) === 0;
  const versus = VERSUS[period];
  const tile = (key: keyof OutcomeCounts) => ({
    value: d?.totals[key] ?? null,
    previous: d?.previous?.[key] ?? null,
    unit: "count" as const,
    versus,
    loading,
  });

  return (
    <div className="space-y-5">
      <AnalysisToolbar models={d?.models ?? []} range={d} />

      {failed ? (
        <ViewNotice title="Analyse indisponible" detail={state.error} onRetry={state.reload} />
      ) : quiet ? (
        <>
          <ViewNotice
            title={model ? `Aucune requête pour ${model} sur la période` : "Aucune requête sur la période"}
            detail="Ni réussite, ni erreur, ni refus : il n'y a rien à juger. Les événements des modèles restent consultables ci-dessous."
            actions={
              <>
                {period !== "30d" && <Button size="xs" onClick={() => setUrlParams({ period: "30d" })}>Regarder 30 jours</Button>}
                {model && <Button size="xs" onClick={() => setUrlParams({ model: null })}>Tous les modèles</Button>}
              </>
            }
          />
          {d && d.residency.length > 0 && <ResidencyCard state={state} />}
        </>
      ) : (
        <>
          <div className="min-h-11">
            {summary && (
              <>
                <h2 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">{summary.title}</h2>
                <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">{summary.text}</p>
              </>
            )}
            {loading && <div className="eva-skeleton h-7 w-80 max-w-full" />}
          </div>

          <StatStrip columns={5} label="Issues de la période">
            <StatTile
              label="Disponibilité"
              definition="Requêtes abouties, rapportées aux requêtes abouties, aux erreurs serveur et aux refus dus au service (file pleine, mémoire, chargement raté). Une clé invalide, un débit dépassé ou un client parti ne comptent pas."
              value={d?.availability ?? null}
              previous={d?.previous_availability ?? null}
              unit="ratio"
              goodWhen="up"
              versus={versus}
              loading={loading}
            />
            <StatTile
              label="Erreurs serveur"
              definition="Réponses 5xx : le modèle ou la gateway a échoué pendant une requête acceptée."
              {...tile("server_error")}
              goodWhen="down"
              href={routeHref("usage", { status: "server_error" })}
            />
            <StatTile
              label="Refus avant modèle"
              definition="Requêtes arrêtées par la gateway : clé, débit, quota, capacité. Elles n'apparaissent pas dans le journal des requêtes."
              {...tile("refused")}
              goodWhen="down"
            />
            <StatTile
              label="Erreurs client"
              definition="Réponses 4xx du modèle : l'appel ne pouvait pas aboutir tel quel."
              {...tile("client_error")}
              goodWhen="down"
              href={routeHref("usage", { status: "client_error" })}
            />
            <StatTile
              label="Abandons"
              definition="Le client a fermé la connexion avant la fin (499). En nombre, c'est souvent le signe d'une attente trop longue ou d'un délai client trop court."
              {...tile("aborted")}
              goodWhen="down"
              href={routeHref("usage", { status: "aborted" })}
            />
          </StatStrip>

          <SectionHeader title="Depuis quand" />
          <div className="grid gap-4 lg:grid-cols-12">
            <FailuresChart state={state} onNotify={onNotify} className="lg:col-span-7" />
            <LossChart state={state} className="lg:col-span-5" />
          </div>

          <SectionHeader title="Pourquoi, et que faire" />
          <RefusalsCard state={state} />
          <div className="grid gap-4 lg:grid-cols-2">
            <CodesCard state={state} />
            <EndingsCard state={state} />
          </div>

          <SectionHeader title="Sur quels modèles" />
          <ModelsTable state={state} />
          <ResidencyCard state={state} />
        </>
      )}

      <IncidentLog model={model} refreshTick={refreshTick} onNotify={onNotify} status={status} />
    </div>
  );
}
