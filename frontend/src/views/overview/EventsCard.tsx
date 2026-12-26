import { ArrowRight } from "lucide-react";
import { STATUS, type ChartColor } from "../../components/charts";
import type { BadgeTone } from "../../components/Badge";
import { EVENT_SOURCE_LABEL } from "../../lib/events";
import { formatAgo, formatInstant, formatSeconds, toEpoch } from "../../lib/format";
import { insights, useInsight } from "../../lib/insights";
import { eventLabel } from "../../lib/labels";
import type { FleetEvent } from "../../types/insights";
import { modelHref } from "../live/diagnosis";

const DOT: Record<BadgeTone, ChartColor> = {
  neutral: "var(--text-faint)",
  accent: "var(--accent)",
  ok: STATUS.ok,
  info: STATUS.info,
  warn: STATUS.warn,
  danger: STATUS.danger,
};

/** Le fait qui explique l'événement, en quelques mots. */
function fact(event: FleetEvent): string | null {
  const { data, detail, source } = event;
  if (event.kind === "load_ok" && typeof data.load_seconds === "number") {
    const by = EVENT_SOURCE_LABEL[source];
    return `en ${formatSeconds(data.load_seconds)}${by && by !== "—" ? `, ${by}` : ""}`;
  }
  if (event.kind === "evicted" && typeof data.evicted_for === "string") return `pour ${data.evicted_for}`;
  if (event.kind === "config_changed" && Array.isArray(data.changed_keys)) return data.changed_keys.join(", ");
  return detail;
}

/** Ce qui vient d'arriver aux modèles. */
export function EventsCard({ refreshTick }: { refreshTick: number }) {
  const { data, loading, error, reload } = useInsight((s) => insights.events({ limit: 6 }, s), [refreshTick]);
  const items = [...(data?.items ?? [])].sort((a, b) => (toEpoch(b.created_at) ?? 0) - (toEpoch(a.created_at) ?? 0));
  return (
    <section aria-labelledby="events-title" className="flex min-w-0 flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <h2 id="events-title" className="px-4 pt-3.5 text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">
        Derniers événements
      </h2>
      {loading ? (
        <div className="eva-skeleton m-4 h-44" role="status" aria-label="Chargement des événements" />
      ) : data === null ? (
        <p className="px-4 py-4 text-xs text-[var(--text-secondary)]">
          Journal indisponible : {error}{" "}
          <button type="button" onClick={reload} className="cursor-pointer font-medium text-[var(--accent-text)] hover:underline">
            Réessayer
          </button>
        </p>
      ) : items.length === 0 ? (
        <p className="px-4 py-4 text-xs leading-relaxed text-[var(--text-secondary)]">Aucun chargement, éviction ou incident enregistré.</p>
      ) : (
        <ul className="px-4 py-2">
          {items.map((e) => {
            const meta = eventLabel(e.kind, e.data);
            const why = fact(e);
            return (
              <li key={e.id} className="flex items-start gap-2.5 py-1.5 text-xs">
                <svg width="8" height="18" className="shrink-0" aria-hidden="true">
                  <circle cx="4" cy="9" r="3.5" fill={DOT[meta.tone]} />
                </svg>
                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="font-medium text-[var(--text-primary)]" title={meta.explain}>
                      {meta.label}
                    </span>
                    <time dateTime={e.created_at} title={formatInstant(toEpoch(e.created_at), true)} className="text-[11px] whitespace-nowrap text-[var(--text-muted)]">
                      {formatAgo(e.created_at)}
                    </time>
                  </div>
                  <p className="truncate text-[11px] leading-4 text-[var(--text-secondary)]" title={why ? `${e.model_id} · ${why}` : e.model_id}>
                    <a href={modelHref(e.model_id)} className="font-mono underline-offset-2 hover:underline">
                      {e.model_id}
                    </a>
                    {why && ` · ${why}`}
                  </p>
                </div>
              </li>
            );
          })}
        </ul>
      )}
      <a href="#/reliability" className="mt-auto inline-flex items-center gap-1 self-start px-4 pt-1 pb-4 text-xs font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
        Tout le journal
        <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
      </a>
    </section>
  );
}
