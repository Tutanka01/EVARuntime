import { useState } from "react";
import { Pause, Play, RotateCw } from "lucide-react";
import { HistoryWindowPicker } from "../components/AnalysisToolbar";
import { Button } from "../components/Button";
import { SectionHeader } from "../components/charts";
import { formatHourMinuteSecond, formatInstant } from "../lib/format";
import { useHistoryWindow } from "../lib/urlState";
import type { Insight } from "../lib/insights";
import type { HistoryWindow, LiveSnapshot } from "../types/insights";
import { isCluster, plural } from "./live/diagnosis";
import { GatewaySection } from "./live/GatewaySection";
import { MachineSection } from "./live/MachineSection";
import { ModelPanel } from "./live/ModelPanel";
import { ServiceCharts } from "./live/ServiceCharts";
import { StateBanner } from "./live/StateBanner";
import { column, measured, useHistory, useLive, useTrack } from "./live/useTelemetry";
import type { ViewProps } from "./viewProps";

const SPAN: Record<HistoryWindow, string> = {
  "15m": "Les 15 dernières minutes",
  "1h": "La dernière heure",
  "6h": "Les 6 dernières heures",
  "24h": "Les dernières 24 heures",
  "7d": "Les 7 derniers jours",
  "30d": "Les 30 derniers jours",
};

/** Heure du relevé affiché : une horloge qui n'avance plus se remarque. */
function Freshness({ live, paused }: { live: Insight<LiveSnapshot>; paused: boolean }) {
  const { data, error } = live;
  const off = data !== null && !data.enabled;
  const late = error !== null || (data !== null && data.stale);
  const label = off ? "Désactivé" : paused ? "En pause" : late ? "Interrompu" : data === null ? "Connexion…" : "En direct";
  const dot = paused || off || (data === null && !late) ? "bg-[var(--text-faint)]" : late ? "bg-[var(--signal-warn)]" : "bg-[var(--signal-ok)]";
  return (
    <span className="inline-flex items-center gap-1.5 text-[11px] whitespace-nowrap text-[var(--text-secondary)]">
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} aria-hidden="true" />
      <span className="font-medium text-[var(--text-primary)]">{label}</span>
      {data?.ts && (
        <span className="tabular-nums" title={formatInstant(data.ts, true)}>
          <span className="max-sm:hidden">relevé de </span>
          {formatHourMinuteSecond(data.ts)}
        </span>
      )}
    </span>
  );
}

function Notice({ title, children, onRetry }: { title: string; children: string; onRetry?: () => void }) {
  return (
    <div role="status" className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-4 py-3">
      <p className="min-w-0 text-xs leading-relaxed text-[var(--text-secondary)]">
        <span className="font-medium text-[var(--signal-warn-text)]">{title}.</span> {children}
      </p>
      {onRetry && (
        <Button size="xs" onClick={onRetry}>
          <RotateCw className="h-3 w-3" aria-hidden="true" />
          Réessayer
        </Button>
      )}
    </div>
  );
}

function Loading() {
  return (
    <div role="status" className="space-y-4">
      <span className="sr-only">Chargement du relevé…</span>
      <div className="eva-skeleton h-36" />
      <div className="eva-skeleton h-72" />
    </div>
  );
}

/** Ce que fait la machine à l'instant, et ce qu'elle faisait juste avant. */
export function LiveView({ refreshTick }: ViewProps) {
  const [window] = useHistoryWindow();
  const [paused, setPaused] = useState(false);
  const live = useLive(refreshTick, !paused);
  const track = useTrack(useHistory(window, refreshTick, paused));
  const { data, error } = live;
  const cluster = data !== null && isCluster(data);
  // Télémétrie coupée et rien d'enregistré : des cadres vides n'apprendraient rien.
  const silent = data !== null && !data.enabled && (track.history === null || !measured(column(track.history.gateway, "in_flight")));

  const toolbar = (
    <div className="sticky top-12 z-20 -mx-4 flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 py-2.5 lg:-mx-6 lg:-mt-2 lg:px-6">
      <HistoryWindowPicker />
      <div className="flex items-center gap-3">
        <Freshness live={live} paused={paused} />
        <Button size="xs" aria-pressed={paused} onClick={() => setPaused((p) => !p)} title={paused ? "Reprendre les relevés" : "Figer la page pour la lire"}>
          {paused ? <Play className="h-3 w-3" aria-hidden="true" /> : <Pause className="h-3 w-3" aria-hidden="true" />}
          {paused ? "Reprendre" : "Pause"}
        </Button>
      </div>
    </div>
  );

  if (data === null) {
    return (
      <div className="space-y-5">
        {toolbar}
        {error !== null ? (
          <Notice title="Relevé indisponible" onRetry={live.reload}>
            {error}
          </Notice>
        ) : (
          <Loading />
        )}
      </div>
    );
  }

  const models = [...data.models].sort((a, b) => (b.slots_busy ?? 0) - (a.slots_busy ?? 0) || (b.slots_total ?? 0) - (a.slots_total ?? 0) || a.id.localeCompare(b.id));

  return (
    <div className="space-y-5">
      {toolbar}

      {!data.enabled ? (
        <Notice title="Télémétrie désactivée">
          Débit, slots, GPU et mémoire ne sont pas mesurés. Pour les suivre, mettre TELEMETRY_ENABLED=true dans le fichier .env de la gateway, puis la redémarrer.
        </Notice>
      ) : error !== null ? (
        <Notice title="La gateway ne répond plus" onRetry={live.reload}>
          {`${error} Cette page montre le dernier relevé reçu.`}
        </Notice>
      ) : data.stale ? (
        <Notice title="Relevés interrompus">
          {data.ts === null
            ? "Aucun relevé n'a abouti depuis le démarrage de la gateway : la cause est dans son journal."
            : `Le dernier date du ${formatInstant(data.ts, true)} : l'état actuel est peut-être différent. La cause est dans le journal de la gateway.`}
        </Notice>
      ) : null}

      {data.enabled && data.ts === null && !data.stale && <Loading />}

      {data.ts !== null && data.enabled && (
        <>
          <StateBanner live={data} past={data.stale || error !== null} />
          <SectionHeader
            title="Modèles en mémoire"
            description="Chaque case est un slot : une requête à la fois."
          />
          {models.length === 0 ? (
            <p className="rounded-lg border border-dashed border-[var(--border-strong)] px-4 py-8 text-center text-xs leading-relaxed text-[var(--text-secondary)]">
              Aucun modèle en mémoire. Le premier appel en chargera un, ou{" "}
              <a href="#/models" className="font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
                charger un modèle maintenant
              </a>
              .
            </p>
          ) : (
            <div className="space-y-4">
              {models.map((m) => (
                <ModelPanel key={`${m.node}/${m.id}`} model={m} showNode={cluster} />
              ))}
            </div>
          )}
        </>
      )}

      {!silent && (
        <>
          <SectionHeader title="Débit et attente" description={`${SPAN[window]}. Survoler une courbe lit le même instant sur toutes les autres.`} />
          <ServiceCharts track={track} />

          <SectionHeader title={cluster ? `Machines (${plural(data.hosts.length, "nœud")})` : "Machine"} description="De quoi tenir la charge : mémoire, GPU, processeur, disques." />
          <MachineSection live={data} track={track} />

          <SectionHeader title="Gateway" description="Le service qui reçoit les requêtes et relaie les réponses." />
          <GatewaySection gateway={data.gateway} track={track} />
        </>
      )}
    </div>
  );
}
