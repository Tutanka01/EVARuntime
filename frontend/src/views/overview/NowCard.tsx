import { ArrowRight } from "lucide-react";
import { formatUnit, Meter } from "../../components/charts";
import { formatHourMinuteSecond } from "../../lib/format";
import type { Insight } from "../../lib/insights";
import { throttleLabel } from "../../lib/labels";
import type { LiveGpu, LiveSnapshot } from "../../types/insights";
import { headline, isCluster, limits, MEMORY_DANGER, MEMORY_WARN, usedMemory } from "../live/diagnosis";
import { LimitLine } from "../live/StateBanner";

const MAX_LIMITS = 2;

/** Le plus chargé des GPU : sur l'accueil, un seul suffit à savoir si la machine peine. */
const busiest = (gpus: readonly LiveGpu[]) =>
  gpus.filter((g) => g.utilization_pct !== null).sort((a, b) => b.utilization_pct! - a.utilization_pct!)[0];

function Gauges({ live }: { live: LiveSnapshot }) {
  const gpu = busiest(live.gpus);
  const cluster = isCluster(live);
  // En cluster, la machine la plus remplie : c'est elle qui cédera la première.
  const host = live.hosts
    .filter((h) => usedMemory(h) !== null && h.memory_total_bytes)
    .sort((a, b) => usedMemory(b)! / b.memory_total_bytes! - usedMemory(a)! / a.memory_total_bytes!)[0];
  const total = host?.memory_total_bytes ?? null;
  const facts = gpu ? [gpu.temperature_c !== null && formatUnit("celsius", gpu.temperature_c), gpu.power_w !== null && formatUnit("watts", gpu.power_w), ...gpu.throttle_reasons.map((r) => throttleLabel(r).label)].filter(Boolean) : [];
  return (
    <div className="space-y-3">
      {gpu && (
        <Meter
          label={live.gpus.length > 1 ? `GPU le plus chargé${cluster ? ` (${gpu.node})` : ""}` : "GPU"}
          value={gpu.utilization_pct}
          max={100}
          unit="percent"
          hideMax
          detail={facts.join(" · ")}
        />
      )}
      {host && (
        <Meter
          label={cluster ? `Mémoire de ${host.node}` : host.unified_memory ? "Mémoire unifiée" : "Mémoire vive"}
          value={usedMemory(host)}
          max={total}
          unit="bytes"
          warn={total! * MEMORY_WARN}
          danger={total! * MEMORY_DANGER}
        />
      )}
    </div>
  );
}

/** L'état instantané, condensé ; le détail est dans « Direct ». */
export function NowCard({ live }: { live: Insight<LiveSnapshot> }) {
  const { data, error, loading } = live;
  const past = data !== null && (data.stale || error !== null);
  const known = data !== null && data.enabled && data.ts !== null;
  const found = known ? limits(data).filter((l) => !past || l.tone !== "ok") : [];
  return (
    <section aria-labelledby="now-title" className="flex min-w-0 flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4">
      <div className="flex items-baseline justify-between gap-3">
        <h2 id="now-title" className="text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">
          À l&apos;instant
        </h2>
        {known && (
          <span className={`text-[11px] tabular-nums ${past ? "text-[var(--signal-warn-text)]" : "text-[var(--text-muted)]"}`}>
            {past ? "interrompu à " : ""}
            {formatHourMinuteSecond(data.ts!)}
          </span>
        )}
      </div>
      {loading ? (
        <div className="eva-skeleton mt-3 h-40" role="status" aria-label="Chargement du relevé" />
      ) : known ? (
        <>
          <p className="mt-2 text-base leading-6 font-semibold tracking-tight text-balance tabular-nums text-[var(--text-primary)]">{headline(data)}</p>
          <ul className="mt-2 mb-4 space-y-1.5">
            {found.slice(0, MAX_LIMITS).map((l) => (
              <LimitLine key={l.id} limit={l} />
            ))}
            {found.length > MAX_LIMITS && <li className="pl-6 text-[11px] text-[var(--text-muted)]">et {found.length - MAX_LIMITS} autres dans Direct</li>}
          </ul>
          <Gauges live={data} />
        </>
      ) : (
        <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
          {data === null
            ? `Relevé indisponible : ${error}`
            : !data.enabled
              ? "Télémétrie désactivée : TELEMETRY_ENABLED=true dans le fichier .env de la gateway la rétablit."
              : "Premier relevé en cours…"}
        </p>
      )}
      <a href="#/live" className="mt-auto inline-flex items-center gap-1 self-start pt-4 text-xs font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
        Suivre en direct
        <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
      </a>
    </section>
  );
}
