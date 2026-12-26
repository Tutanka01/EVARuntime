import type { ToastKind } from "../components/Toast";
import { insights, useInsight } from "../lib/insights";
import type { GatewayStatus } from "../types/api";
import { useLive } from "./live/useTelemetry";
import { ActivityCard } from "./overview/ActivityCard";
import { AttentionList } from "./overview/AttentionList";
import { EventsCard } from "./overview/EventsCard";
import { KpiStrip } from "./overview/KpiStrip";
import { ModelsCard } from "./overview/ModelsCard";
import { NowCard } from "./overview/NowCard";

interface OverviewViewProps {
  status: GatewayStatus | null;
  /** Avance à chaque « Actualiser » et à chaque sondage de l'état (15 s). */
  refreshTick: number;
  onRefreshStatus: () => void;
  onNotify: (kind: ToastKind, message: string) => void;
}

/** L'accueil, lisible en dix secondes : quoi faire, comment va le service, que fait-il. */
export function OverviewView({ status, refreshTick, onRefreshStatus, onNotify }: OverviewViewProps) {
  const overview = useInsight((s) => insights.overview(s), [refreshTick]);
  const live = useLive(refreshTick);
  return (
    <div className="space-y-4">
      <AttentionList overview={overview} />
      <section aria-labelledby="kpi-title">
        <h2 id="kpi-title" className="mb-2 text-[11px] text-[var(--text-muted)]">
          Dernières 24 heures, comparées aux 24 heures précédentes
        </h2>
        <KpiStrip overview={overview} />
      </section>
      <div className="grid gap-4 lg:grid-cols-3">
        <NowCard live={live} />
        <div className="min-w-0 lg:col-span-2 [&>section]:h-full">
          <ActivityCard refreshTick={refreshTick} />
        </div>
      </div>
      <div className="grid items-start gap-4 xl:grid-cols-3">
        <div className="min-w-0 xl:col-span-2">
          <ModelsCard status={status} live={live.data} refreshTick={refreshTick} onRefreshStatus={onRefreshStatus} onNotify={onNotify} />
        </div>
        <EventsCard refreshTick={refreshTick} />
      </div>
    </div>
  );
}
