import { useCallback, useEffect, useRef } from "react";
import { formatCompactNumber, formatInstant, formatPct } from "../lib/format";
import { insights, useInsight } from "../lib/insights";
import { setUrlParams, useModelFilter, usePeriod } from "../lib/urlState";
import { Button } from "../components/Button";
import { ViewNotice } from "../components/ViewNotice";
import { AnalysisToolbar } from "../components/AnalysisToolbar";
import { SectionHeader, StatStrip, StatTile } from "../components/charts";
import { EXPLORER_PARAMS, RequestExplorer } from "../components/requests";
import type { ToastKind } from "../components/Toast";
import { CallersCard, ModelsCard, UsersCard } from "./usage/Consumers";
import { SizesCards, WeekCard } from "./usage/Shapes";
import { RequestsChart, TokensChart } from "./usage/Volumes";
import { UsageReport } from "./usage/UsageReport";

interface UsageViewProps {
  theme: "dark" | "light";
  refreshTick: number;
  onNotify: (kind: ToastKind, message: string) => void;
}

const VERSUS = { "24h": "les 24 h précédentes", "7d": "les 7 jours précédents", "30d": "les 30 jours précédents" } as const;

/** Un lien venu d'une autre vue vise une requête ou un intervalle, pas les volumes. */
const targetsJournal = () => {
  const params = new URLSearchParams(window.location.hash.split("?")[1] ?? "");
  return EXPLORER_PARAMS.some((name) => params.has(name));
};

/** Combien, quand, par qui et avec quoi la gateway est utilisée ; puis chaque requête. */
export function UsageView({ refreshTick, onNotify }: UsageViewProps) {
  const [period] = usePeriod();
  const [model] = useModelFilter();
  const state = useInsight((s) => insights.traffic(period, model, s), [period, model, refreshTick]);
  const t = state.data;

  const journal = useRef<HTMLDivElement | null>(null);
  const showJournal = useCallback(() => journal.current?.scrollIntoView({ block: "start" }), []);
  // Seulement à l'arrivée : ensuite, c'est l'utilisateur qui défile.
  const aimed = useRef(targetsJournal());
  const settled = !state.loading;
  useEffect(() => {
    if (!aimed.current) return;
    showJournal();
    // Les graphes chargés au-dessus décalent le journal : on revise une seule fois.
    if (settled) aimed.current = false;
  }, [settled, showJournal]);

  const openInterval = useCallback(
    (from: number, to: number) => {
      setUrlParams({ from: new Date(from).toISOString(), to: new Date(to).toISOString(), page: null });
      showJournal();
    },
    [showJournal]
  );
  const openModel = useCallback((id: string) => setUrlParams({ model: id, page: null }), []);

  const totals = t?.totals;
  const previous = t?.previous ?? null;
  const versus = VERSUS[period];
  const loading = state.loading;

  return (
    <div className="space-y-5">
      <AnalysisToolbar models={t?.models.map((m) => m.model) ?? []} range={t} />

      {t === null && state.error !== null && !loading ? (
        <ViewNotice title="Volumes indisponibles" detail={state.error} onRetry={state.reload} />
      ) : t?.totals.requests === 0 ? (
        <ViewNotice
          title="Aucune requête sur la période"
          detail="Les volumes apparaissent dès qu'un modèle a servi une requête."
          actions={period !== "30d" && <Button size="xs" onClick={() => setUrlParams({ period: "30d" })}>Regarder 30 jours</Button>}
        />
      ) : (
        <>
          <StatStrip columns={5} label="Volumes de la période">
            <StatTile
              label="Requêtes"
              definition="Requêtes parvenues à un modèle, quelle que soit leur issue. Celles que la gateway a refusées avant sont dans la vue Fiabilité."
              value={totals?.requests ?? null}
              previous={previous?.requests ?? null}
              unit="count"
              format={formatCompactNumber}
              versus={versus}
              loading={loading}
            />
            <StatTile
              label="Tokens en entrée"
              definition="Prompts reçus, y compris la part reprise du cache."
              value={totals?.prompt_tokens ?? null}
              previous={previous?.prompt_tokens ?? null}
              unit="count"
              format={formatCompactNumber}
              versus={versus}
              detail={totals && totals.prompt_tokens > 0 ? `dont ${formatPct(totals.cached_tokens / totals.prompt_tokens)} du cache` : undefined}
              loading={loading}
            />
            <StatTile
              label="Tokens générés"
              definition="Réponses produites. C'est la part qui occupe le plus longtemps le GPU."
              value={totals?.completion_tokens ?? null}
              previous={previous?.completion_tokens ?? null}
              unit="count"
              format={formatCompactNumber}
              versus={versus}
              loading={loading}
            />
            <StatTile
              label="Utilisateurs actifs"
              definition="Comptes ayant fait au moins une requête sur la période."
              value={totals?.active_users ?? null}
              previous={previous?.active_users ?? null}
              unit="count"
              versus={versus}
              loading={loading}
            />
            <StatTile
              label="Pic par minute"
              definition="Plus grand nombre de requêtes arrivées sur 60 secondes. À comparer aux limites par minute des utilisateurs."
              value={totals ? totals.peak_rpm : null}
              unit="requests"
              detail={
                totals?.peak_rpm_at ? (
                  <button
                    type="button"
                    title="Voir les requêtes de ce moment"
                    onClick={() => openInterval(totals.peak_rpm_at! - 60_000, totals.peak_rpm_at! + 120_000)}
                    className="cursor-pointer text-left text-[var(--accent-text)] underline-offset-2 hover:underline"
                  >
                    {formatInstant(totals.peak_rpm_at)}
                  </button>
                ) : undefined
              }
              loading={loading}
            />
          </StatStrip>

          <div className="grid gap-4 lg:grid-cols-12">
            <RequestsChart state={state} onSelect={openInterval} className="lg:col-span-5" />
            <TokensChart state={state} onSelect={openInterval} className="lg:col-span-7" />
          </div>

          <SectionHeader title="Qui consomme, et comment" />
          <div className="grid gap-4 lg:grid-cols-3">
            <UsersCard state={state} period={period} />
            <ModelsCard state={state} onSelect={openModel} />
            <CallersCard state={state} />
          </div>

          <SectionHeader title="Rythme et taille des échanges" />
          <div className="grid gap-4 lg:grid-cols-2">
            <WeekCard state={state} period={period} className="lg:col-span-2" />
            <SizesCards state={state} />
          </div>
        </>
      )}

      <div ref={journal} className="scroll-mt-16 space-y-3">
        <SectionHeader
          title="Journal des requêtes"
          description="Chaque requête passée par un modèle, avec ce qui l'a ralentie. Ouvrir une ligne donne sa chronologie complète."
        />
        <RequestExplorer period={period} model={null} refreshTick={refreshTick} onNotify={onNotify} />
      </div>

      <UsageReport refreshTick={refreshTick} onNotify={onNotify} />
    </div>
  );
}
