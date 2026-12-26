import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Loader2, RotateCw, TriangleAlert } from "lucide-react";
import type { ModelEvent, ModelEventKind } from "../../types/api";
import type { FleetEvent } from "../../types/insights";
import { api, ApiError } from "../../lib/api";
import { EVENT_KIND_META, EVENT_SOURCE_LABEL, eventFacts } from "../../lib/events";
import { formatAgo, formatDayShort, formatExactInt, formatHourMinute, toEpoch } from "../../lib/format";
import { insights, useInsight } from "../../lib/insights";
import { eventLabel } from "../../lib/labels";
import { routeHref, useUrlChoice } from "../../lib/urlState";
import { Badge } from "../../components/Badge";
import { Button } from "../../components/Button";
import { modelColor, Swatch } from "../../components/charts";
import type { ViewProps } from "../viewProps";

type Kind = "all" | ModelEventKind;
const KINDS: readonly Kind[] = ["all", ...(Object.keys(EVENT_KIND_META) as ModelEventKind[])];
const PAGE = 20;
const INCIDENTS = new Set(["crashed", "load_failed"]);

interface IncidentLogProps extends Pick<ViewProps, "refreshTick" | "onNotify" | "status"> {
  model: string | null;
}

/** Vie de tous les modèles, au-delà de la période : chargements, arrêts, évictions, réglages. */
export function IncidentLog({ model, refreshTick, onNotify, status }: IncidentLogProps) {
  const [kind, setKind] = useUrlChoice<Kind>("kind", KINDS, "all");
  const filter = { kind: kind === "all" ? null : kind, model };
  const first = useInsight((s) => insights.events({ ...filter, limit: PAGE }, s), [kind, model, refreshTick]);

  const [older, setOlder] = useState<{ items: FleetEvent[]; next: number | null } | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  // Une suite chargée pour d'anciens filtres, ou une page rechargée, ne se recolle pas.
  const generation = useRef(0);
  useEffect(() => {
    generation.current += 1;
    setOlder(null);
    setLoadingMore(false);
  }, [first.data, kind, model]);

  const items = [...(first.data?.items ?? []), ...(older?.items ?? [])];
  const next = older ? older.next : (first.data?.next_before ?? null);

  async function loadMore() {
    if (next === null) return;
    const mine = generation.current;
    setLoadingMore(true);
    try {
      const page = await insights.events({ ...filter, limit: PAGE, before: next });
      if (mine !== generation.current) return;
      setOlder((prev) => ({ items: [...(prev?.items ?? []), ...page.items], next: page.next_before }));
    } catch (err) {
      if (mine === generation.current) onNotify("error", err instanceof ApiError ? err.detail : "Suite du journal indisponible.");
    } finally {
      if (mine === generation.current) setLoadingMore(false);
    }
  }

  return (
    <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <header className="flex flex-wrap items-start justify-between gap-x-4 gap-y-3 px-4 py-3.5">
        <div className="min-w-0">
          <h2 className="text-[13px] leading-5 font-semibold tracking-tight text-[var(--text-primary)]">Journal des modèles</h2>
          <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">
            {model ? "Ce modèle" : "Tous les modèles"}, sans limite de période : les 200 derniers événements de chacun sont conservés 90 jours au plus.
          </p>
        </div>
        <select
          aria-label="Filtrer par événement"
          value={kind}
          onChange={(e) => setKind(e.target.value as Kind)}
          className={`h-8 cursor-pointer rounded-md border bg-[var(--bg-surface)] px-2 text-xs text-[var(--text-primary)] ${kind === "all" ? "border-[var(--border-subtle)]" : "border-[var(--accent-border)] font-medium"}`}
        >
          {KINDS.map((k) => (
            <option key={k} value={k}>{k === "all" ? "Tous les événements" : EVENT_KIND_META[k].label}</option>
          ))}
        </select>
      </header>

      <Unacknowledged status={status} model={model} onNotify={onNotify} onDone={first.reload} />

      <div className={`border-t border-[var(--border-subtle)] transition-opacity ${first.stale ? "opacity-50" : ""}`}>
        {first.loading ? (
          <div role="status" className="space-y-2 p-4">
            <span className="sr-only">Chargement…</span>
            {Array.from({ length: 5 }, (_, i) => (
              <div key={i} className="eva-skeleton h-8" />
            ))}
          </div>
        ) : !first.data ? (
          <div role="alert" className="flex flex-col items-center gap-2 py-10 text-center">
            <TriangleAlert className="h-4 w-4 text-[var(--signal-danger-text)]" aria-hidden="true" />
            <p className="text-xs text-[var(--text-primary)]">{first.error}</p>
            <Button size="xs" onClick={first.reload}>
              <RotateCw className="h-3 w-3" aria-hidden="true" />
              Réessayer
            </Button>
          </div>
        ) : items.length === 0 ? (
          <div className="flex flex-col items-center gap-2 px-4 py-10 text-center">
            <p className="text-xs font-medium text-[var(--text-primary)]">{kind === "all" ? "Aucun événement enregistré" : "Aucun événement de ce type"}</p>
            <p className="max-w-sm text-[11px] leading-relaxed text-[var(--text-muted)]">
              Un modèle chargé, évincé, arrêté ou reconfiguré laisse une ligne ici.
            </p>
            {kind !== "all" && <Button size="xs" onClick={() => setKind("all")}>Voir tous les événements</Button>}
          </div>
        ) : (
          <ul className="divide-y divide-[var(--border-subtle)]">
            {items.map((e) => (
              <EventRow key={e.id} event={e} showModel={!model} />
            ))}
          </ul>
        )}
      </div>

      {next !== null && first.data && (
        <footer className="border-t border-[var(--border-subtle)] px-4 py-2.5 text-center">
          <Button size="xs" onClick={loadMore} disabled={loadingMore}>
            {loadingMore && <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />}
            Événements plus anciens
          </Button>
        </footer>
      )}
    </section>
  );
}

function EventRow({ event, showModel }: { event: FleetEvent; showModel: boolean }) {
  const label = eventLabel(event.kind, event.data);
  const t = toEpoch(event.created_at);
  const data = event.data as NonNullable<ModelEvent["data"]>;
  const requestId = typeof data.request_id === "string" ? data.request_id : null;
  // Les faits techniques, sauf la requête : elle devient un lien.
  const facts = eventFacts({ ...event, data: { ...data, request_id: undefined } } as ModelEvent);
  const pending = INCIDENTS.has(event.kind) && !event.acknowledged_at;
  return (
    <li className="grid gap-x-4 gap-y-1 px-4 py-2.5 text-xs sm:grid-cols-[7.5rem_minmax(0,1fr)]">
      <time dateTime={event.created_at} title={t !== null ? formatAgo(t) : undefined} className="tabular-nums text-[var(--text-muted)] sm:pt-0.5">
        {t !== null ? `${formatDayShort(t)} ${formatHourMinute(t)}` : "—"}
      </time>
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
          <span title={label.explain}>
            <Badge tone={label.tone} dot={pending}>
              {label.label}
            </Badge>
          </span>
          {showModel && (
            <a href={`#/models/${encodeURIComponent(event.model_id)}`} className="inline-flex min-w-0 items-center gap-1.5 underline-offset-2 hover:underline">
              <Swatch color={modelColor(event.model_id)} />
              <span className="font-mono break-all text-[var(--text-primary)]">{event.model_id}</span>
            </a>
          )}
          {facts.length > 0 && <span className="text-[var(--text-secondary)]">{facts.join(" · ")}</span>}
          <span className="text-[11px] text-[var(--text-muted)]">
            par {EVENT_SOURCE_LABEL[event.source] ?? event.source}
            {INCIDENTS.has(event.kind) && (event.acknowledged_at ? " · acquitté" : " · à acquitter")}
          </span>
          {requestId && (
            <a
              href={routeHref("usage", { q: requestId, period: "30d", model: null })}
              className="text-[11px] font-medium text-[var(--accent-text)] underline-offset-2 hover:underline"
            >
              requête à l&apos;origine
            </a>
          )}
        </div>
        {event.detail && <p className="mt-1 leading-relaxed break-words text-[var(--text-secondary)]">{event.detail}</p>}
        {typeof data.exit_hint === "string" && <p className="mt-0.5 leading-relaxed text-[var(--text-secondary)]">Cause probable : {data.exit_hint}</p>}
        {INCIDENTS.has(event.kind) && label.action && <p className="mt-0.5 leading-relaxed text-[var(--text-primary)]">{label.action}</p>}
      </div>
    </li>
  );
}

interface UnacknowledgedProps extends Pick<ViewProps, "status" | "onNotify"> {
  model: string | null;
  onDone: () => void;
}

/** L'acquittement vaut pour tous les incidents d'un modèle : une action par modèle. */
function Unacknowledged({ status, model, onNotify, onDone }: UnacknowledgedProps) {
  const [busy, setBusy] = useState<string | null>(null);
  // `status` n'est relu que toutes les 15 s : l'incident acquitté disparaît tout de suite.
  const [done, setDone] = useState<Readonly<Record<string, string>>>({});
  const pending = (status?.models ?? []).filter(
    (m) => (m.unacked_incidents ?? 0) > 0 && (!model || m.id === model) && done[m.id] !== (m.last_incident?.created_at ?? "")
  );

  const acknowledge = useCallback(
    async (id: string, incident: string) => {
      setBusy(id);
      try {
        await api.acknowledgeModelEvents(id);
        setDone((prev) => ({ ...prev, [id]: incident }));
        onNotify("success", `Incidents de ${id} acquittés.`);
        onDone();
      } catch (err) {
        onNotify("error", err instanceof ApiError ? err.detail : "Acquittement impossible.");
      } finally {
        setBusy(null);
      }
    },
    [onNotify, onDone]
  );

  if (pending.length === 0) return null;
  return (
    <ul aria-label="Incidents à acquitter" className="space-y-2 px-4 pb-3.5">
      {pending.map((m) => {
        const n = m.unacked_incidents ?? 0;
        const last = m.last_incident;
        return (
          <li
            key={m.id}
            className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-md border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] px-3 py-2 text-xs"
          >
            <span className="flex min-w-0 items-start gap-2 text-[var(--text-primary)]">
              <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--signal-danger-text)]" aria-hidden="true" />
              <span className="min-w-0">
                <span className="font-mono font-medium break-all">{m.id}</span> : {formatExactInt(n)} incident{n > 1 ? "s" : ""} à acquitter
                {last && (
                  <span className="text-[var(--text-secondary)]">
                    , {n > 1 ? "le dernier " : ""}{`«\u00a0${eventLabel(last.kind).label.toLowerCase()}\u00a0»`} {formatAgo(last.created_at)}
                  </span>
                )}
              </span>
            </span>
            <Button size="xs" disabled={busy !== null} onClick={() => acknowledge(m.id, last?.created_at ?? "")} title="Marque comme vus tous les incidents de ce modèle, ici et dans sa fiche">
              {busy === m.id ? <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" /> : <Check className="h-3 w-3" aria-hidden="true" />}
              Acquitter
            </Button>
          </li>
        );
      })}
    </ul>
  );
}
