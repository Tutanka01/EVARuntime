import { useCallback, useEffect, useState } from "react";
import { Check, Loader2, RefreshCw } from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDateTime } from "../lib/format";
import { EVENT_SOURCE_LABEL, eventFacts, eventKindMeta, formatRelative } from "../lib/events";
import type { ModelEvent, ModelStatus } from "../types/api";
import { Badge } from "./Badge";
import { Button } from "./Button";

type Notify = (kind: "success" | "error" | "warning" | "info", msg: string) => void;

const VISIBLE = 8;

/**
 * Incidents récents d'un modèle : le journal persistant (chargements, échecs,
 * crashs, évictions…) reste lisible après coup, jusqu'à acquittement.
 */
export function ModelEventsCard({
  model,
  refreshKey = 0,
  onAcknowledged,
  onNotify,
}: {
  model: ModelStatus;
  /** Change quand la fiche est rechargée (correctif appliqué, mesure terminée…). */
  refreshKey?: number;
  onAcknowledged: () => void;
  onNotify: Notify;
}) {
  const [events, setEvents] = useState<ModelEvent[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [acking, setAcking] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const [nonce, setNonce] = useState(0);

  const unacked = model.unacked_incidents ?? 0;
  const lastIncidentAt = model.last_incident?.created_at ?? null;

  // Rechargé quand l'état du modèle change, qu'un nouvel incident arrive ou que
  // la fiche est rechargée (une modification de configuration est journalisée).
  useEffect(() => {
    let cancelled = false;
    api
      .listModelEvents(model.id, 50)
      .then((rows) => {
        if (cancelled) return;
        setEvents(rows);
        setError(null);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.detail : "Journal indisponible.");
      });
    return () => {
      cancelled = true;
    };
  }, [model.id, model.state, unacked, lastIncidentAt, nonce, refreshKey]);

  const acknowledge = useCallback(async () => {
    setAcking(true);
    try {
      const res = await api.acknowledgeModelEvents(model.id);
      onNotify("success", `${res.acknowledged} événement(s) acquitté(s).`);
      setNonce((n) => n + 1);
      onAcknowledged();
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Acquittement impossible.");
    } finally {
      setAcking(false);
    }
  }, [model.id, onAcknowledged, onNotify]);

  const pending = (events ?? []).filter((e) => !e.acknowledged_at).length;
  const visible = showAll ? events ?? [] : (events ?? []).slice(0, VISIBLE);

  return (
    <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <header className="flex items-center justify-between gap-2 px-4 py-2.5 border-b border-[var(--border-subtle)]">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
          Incidents récents
        </h2>
        <div className="flex items-center gap-1.5">
          {unacked > 0 && (
            <Badge tone="danger" dot>
              {unacked} non acquitté{unacked > 1 ? "s" : ""}
            </Badge>
          )}
          <Button
            size="xs"
            variant="ghost"
            onClick={() => setNonce((n) => n + 1)}
            title="Rafraîchir le journal"
          >
            <RefreshCw size={12} />
          </Button>
          <Button
            size="xs"
            variant="secondary"
            onClick={acknowledge}
            disabled={acking || pending === 0}
            title="Acquitter tous les événements de ce modèle"
          >
            {acking ? <Loader2 size={12} className="animate-spin" /> : <Check size={12} />}
            <span className="ml-1">Acquitter</span>
          </Button>
        </div>
      </header>
      <div className="px-4 py-3">
        {error && <p className="text-xs text-[var(--signal-danger-text)]">{error}</p>}
        {!error && events === null && (
          <p className="text-xs text-[var(--text-muted)]">Chargement du journal…</p>
        )}
        {!error && events !== null && events.length === 0 && (
          <p className="text-xs text-[var(--text-secondary)]">
            Aucun événement enregistré pour ce modèle.
          </p>
        )}
        {!error && events !== null && events.length > 0 && (
          <ul className="space-y-2">
            {visible.map((event) => {
              const meta = eventKindMeta(event.kind, event.data);
              const facts = eventFacts(event);
              return (
                <li
                  key={event.id}
                  className={`rounded-md border px-3 py-2 ${
                    event.acknowledged_at
                      ? "border-[var(--border-subtle)] opacity-70"
                      : "border-[var(--border-default,var(--border-subtle))]"
                  }`}
                >
                  <div className="flex flex-wrap items-center gap-2 text-[11.5px]">
                    <Badge tone={meta.tone} dot={!event.acknowledged_at}>
                      {meta.label}
                    </Badge>
                    <span
                      className="text-[var(--text-secondary)]"
                      title={formatDateTime(event.created_at)}
                    >
                      {formatRelative(event.created_at)}
                    </span>
                    <span className="text-[var(--text-faint)]">
                      · {EVENT_SOURCE_LABEL[event.source] ?? event.source}
                    </span>
                    {facts.length > 0 && (
                      <span
                        className="font-mono text-[10.5px] text-[var(--text-muted)] truncate"
                        title={facts.join(" · ")}
                      >
                        {facts.join(" · ")}
                      </span>
                    )}
                  </div>
                  {event.data?.exit_hint && (
                    <p className="mt-1 text-[11px] text-[var(--signal-warn-text)]">
                      Cause probable : {event.data.exit_hint}
                    </p>
                  )}
                  {event.detail && (
                    <p className="mt-1 font-mono text-[10.5px] leading-snug text-[var(--text-secondary)] break-words">
                      {event.detail}
                    </p>
                  )}
                </li>
              );
            })}
          </ul>
        )}
        {events !== null && events.length > VISIBLE && (
          <button
            type="button"
            className="mt-2 text-[11px] text-[var(--accent-text)] hover:underline"
            onClick={() => setShowAll((v) => !v)}
          >
            {showAll ? "Réduire" : `Afficher les ${events.length} événements`}
          </button>
        )}
      </div>
    </section>
  );
}
