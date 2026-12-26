import { useCallback, useState } from "react";
import { ArrowRight, Loader2, Power, TriangleAlert } from "lucide-react";
import { ModelStateBadge, SpeculativeBadge } from "../../components/Badge";
import { Button } from "../../components/Button";
import { InfoHint, modelColor, Sparkline, Swatch } from "../../components/charts";
import { BusyConflictDialog } from "../../components/Modal";
import type { ToastKind } from "../../components/Toast";
import { api, ApiError } from "../../lib/api";
import { formatCompactNumber, formatGb, formatTps } from "../../lib/format";
import { insights, useInsight } from "../../lib/insights";
import type { GatewayStatus, ModelStatus } from "../../types/api";
import type { LiveModel, LiveSnapshot } from "../../types/insights";
import { modelHref, plural } from "../live/diagnosis";
import { SlotDots } from "../live/SlotGrid";

interface ModelsCardProps {
  status: GatewayStatus | null;
  live: LiveSnapshot | null;
  refreshTick: number;
  onRefreshStatus: () => void;
  onNotify: (kind: ToastKind, message: string) => void;
}

/** Charger et décharger, avec la même confirmation que la vue Modèles si une requête est en cours. */
function useModelActions(onDone: () => void, onNotify: ModelsCardProps["onNotify"]) {
  const [busy, setBusy] = useState<ReadonlySet<string>>(new Set());
  const [conflict, setConflict] = useState<{ id: string; detail: string } | null>(null);

  const run = useCallback(
    async (id: string, action: () => Promise<{ message: string }>, failure: string) => {
      setBusy((s) => new Set(s).add(id));
      try {
        const { message } = await action();
        setConflict(null);
        onNotify("success", message);
        onDone();
      } catch (err) {
        if (err instanceof ApiError && err.isBusyConflict) setConflict({ id, detail: err.detail });
        else onNotify("error", err instanceof ApiError ? err.detail : failure);
      } finally {
        setBusy((s) => {
          const next = new Set(s);
          next.delete(id);
          return next;
        });
      }
    },
    [onDone, onNotify]
  );

  return {
    busy,
    conflict,
    dismiss: () => setConflict(null),
    load: (id: string) => run(id, () => api.loadModel(id), `Échec du chargement de ${id}.`),
    unload: (id: string, force = false) => run(id, () => api.unloadModel(id, force), `Échec du déchargement de ${id}.`),
  };
}

const RANK: Record<string, number> = { ready: 0, loading: 1, unloading: 1, unload_uncertain: 1 };

/** Un modèle présent sur plusieurs nœuds n'a qu'une ligne : ses copies s'additionnent. */
function merge(copies: LiveModel[]): LiveModel | null {
  const [first, ...rest] = copies;
  if (!first || rest.length === 0) return first ?? null;
  const sum = (pick: (m: LiveModel) => number | null) =>
    copies.reduce<number | null>((acc, m) => (pick(m) === null ? acc : (acc ?? 0) + pick(m)!), null);
  return {
    ...first,
    decode_tps: sum((m) => m.decode_tps),
    slots_busy: sum((m) => m.slots_busy),
    slots_total: sum((m) => m.slots_total),
    requests_deferred: sum((m) => m.requests_deferred),
    slots: copies.flatMap((m) => m.slots),
  };
}

const TH = "px-3 py-2 font-medium whitespace-nowrap first:pl-4 last:pr-4";
const TD = "px-3 py-2.5 align-middle first:pl-4 last:pr-4";

export function ModelsCard({ status, live, refreshTick, onRefreshStatus, onNotify }: ModelsCardProps) {
  const day = useInsight((s) => insights.models("24h", s), [refreshTick]);
  const actions = useModelActions(onRefreshStatus, onNotify);
  const stats = new Map(day.data?.models.map((m) => [m.model, m]));
  const usable = live !== null && live.enabled && !live.stale ? live : null;
  const models = [...(status?.models ?? [])].sort(
    (a, b) =>
      (RANK[a.state] ?? 2) - (RANK[b.state] ?? 2) ||
      Number(b.enabled) - Number(a.enabled) ||
      (stats.get(b.id)?.requests ?? 0) - (stats.get(a.id)?.requests ?? 0) ||
      a.id.localeCompare(b.id)
  );
  const budget = status?.vram_budget;
  const net = budget?.budget_net_gb ?? budget?.total_gb ?? 0;
  const drift = budget?.vram_drift_mb ?? null;
  const loaded = models.filter((m) => m.state === "ready").length;
  const transitions = status?.bootstrap_transitions ?? [];

  const button = (m: ModelStatus) => {
    const busy = actions.busy.has(m.id);
    const inMemory = m.state === "ready" || m.state === "unload_uncertain";
    const moving = m.state === "loading" || m.state === "unloading";
    return (
      <Button
        size="xs"
        variant={inMemory ? "ghost" : "secondary"}
        disabled={busy || moving || (!inMemory && !m.enabled)}
        aria-label={`${inMemory ? "Décharger" : "Charger"} ${m.id}`}
        title={!inMemory && !m.enabled ? "Modèle désactivé dans le registre" : undefined}
        onClick={() => void (inMemory ? actions.unload(m.id) : actions.load(m.id))}
      >
        {busy || moving ? <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" /> : <Power className="h-3 w-3" aria-hidden="true" />}
        {inMemory ? "Décharger" : "Charger"}
      </Button>
    );
  };

  return (
    <section aria-labelledby="models-title" className="min-w-0 overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1 px-4 pt-3.5 pb-3">
        <div className="min-w-0">
          <h2 id="models-title" className="text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">
            Modèles
          </h2>
          {status && (
            <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
              {plural(loaded, "chargé")} sur {models.length}
              {net > 0 && (
                <>
                  ,{" "}
                  <InfoHint label="Mémoire réservée" trigger={`${formatGb(budget?.used_gb)} réservés sur ${formatGb(net)}`}>
                    Somme des mémoires déclarées dans le registre pour les modèles chargés, face au budget de la gateway. C&apos;est une réservation, pas une mesure.
                  </InfoHint>
                </>
              )}
              {drift !== null && Math.abs(drift) > 1024 && (
                <span className="text-[var(--signal-warn-text)]">
                  , {formatGb(Math.abs(drift) / 1024)} de {drift > 0 ? "plus" : "moins"} mesurés sur le GPU
                </span>
              )}
            </p>
          )}
        </div>
        <a href="#/models" className="inline-flex items-center gap-1 text-xs font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
          Gérer les modèles
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </a>
      </div>

      {transitions.length > 0 && (
        <p className="flex items-start gap-2 border-t border-[var(--border-subtle)] bg-[var(--signal-warn-soft)] px-4 py-2 text-xs text-[var(--text-secondary)]">
          <TriangleAlert className="mt-px h-3.5 w-3.5 shrink-0 text-[var(--signal-warn-text)]" aria-hidden="true" />
          <span className="min-w-0">
            Synchronisation du registre en cours : <span className="font-mono break-words">{transitions.map((t) => `${t.model_id} (${t.phase})`).join(", ")}</span>
          </span>
        </p>
      )}

      {models.length === 0 ? (
        <p className="border-t border-[var(--border-subtle)] px-4 py-8 text-center text-xs text-[var(--text-secondary)]">
          {status === null ? (
            "Chargement des modèles…"
          ) : (
            <>
              Aucun modèle dans le registre.{" "}
              <a href="#/models" className="font-medium text-[var(--accent-text)] hover:underline">
                Ajouter le premier
              </a>
            </>
          )}
        </p>
      ) : (
        <table className="w-full text-xs">
          <thead>
            <tr className="border-y border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-left text-[11px] text-[var(--text-muted)]">
              <th scope="col" className={TH}>Modèle</th>
              <th scope="col" className={`${TH} max-sm:hidden`}>Slots occupés</th>
              <th scope="col" className={`${TH} text-right max-md:hidden`}>Débit total</th>
              <th scope="col" className={`${TH} text-right max-md:hidden`}>Requêtes en 24 h</th>
              <th scope="col" className={TH}>
                <span className="sr-only">Action</span>
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {models.map((m) => {
              const now = merge(usable?.models.filter((l) => l.id === m.id && l.state === "ready") ?? []);
              const s = stats.get(m.id);
              const incidents = m.unacked_incidents ?? 0;
              return (
                <tr key={m.id}>
                  <th scope="row" className={`${TD} w-full max-w-0 text-left font-normal`}>
                    <div className="flex min-w-0 items-center gap-2">
                      <Swatch color={modelColor(m.id)} />
                      <a href={modelHref(m.id)} title={m.id} className={`min-w-0 truncate font-mono font-medium underline-offset-[3px] hover:underline ${m.enabled ? "text-[var(--text-primary)]" : "text-[var(--text-muted)]"}`}>
                        {m.id}
                      </a>
                      <span className="shrink-0 max-md:hidden">
                        <SpeculativeBadge speculative={m.speculative} />
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 pl-5 text-[11px]">
                      <ModelStateBadge state={m.state} />
                      <span className="tabular-nums text-[var(--text-muted)]" title="Mémoire réservée quand il est chargé">
                        {formatGb(m.vram_gb)}
                      </span>
                      {!m.enabled && <span className="text-[var(--text-muted)]">désactivé</span>}
                      {m.reserved_by_lab && <span className="text-[var(--signal-info-text)]">réservé par le labo</span>}
                      {m.node && <span className="font-mono text-[var(--text-muted)]">{m.node}</span>}
                      {!m.node && m.port && m.state === "ready" && <span className="font-mono text-[var(--text-muted)] max-sm:hidden" title="Port local de llama-server">:{m.port}</span>}
                      {incidents > 0 && (
                        <a href={modelHref(m.id)} className="inline-flex items-center gap-1 font-medium text-[var(--signal-warn-text)] underline-offset-2 hover:underline">
                          <TriangleAlert className="h-3 w-3" aria-hidden="true" />
                          {plural(incidents, "incident")}
                        </a>
                      )}
                    </div>
                  </th>
                  <td className={`${TD} text-[var(--text-primary)] max-sm:hidden`}>
                    {now ? <SlotDots model={now} /> : <span className="text-[var(--text-faint)]">—</span>}
                    {now && (now.requests_deferred ?? 0) > 0 && <div className="mt-0.5 text-[11px] text-[var(--signal-warn-text)]">{now.requests_deferred} en attente</div>}
                  </td>
                  <td className={`${TD} text-right font-medium whitespace-nowrap tabular-nums text-[var(--text-primary)] max-md:hidden`}>
                    {now ? formatTps(now.decode_tps) : <span className="font-normal text-[var(--text-faint)]">—</span>}
                  </td>
                  <td className={`${TD} max-md:hidden`}>
                    <div className="flex items-center justify-end gap-3">
                      {s && s.requests > 0 && <Sparkline data={s.trend} kind="bar" className="h-5 w-20 max-lg:hidden xl:max-2xl:hidden" />}
                      <span className="w-12 text-right tabular-nums text-[var(--text-primary)]">{s ? formatCompactNumber(s.requests) : day.data ? "0" : "—"}</span>
                    </div>
                  </td>
                  <td className={`${TD} text-right`}>{button(m)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      <BusyConflictDialog
        open={actions.conflict !== null}
        title={`Décharger ${actions.conflict?.id ?? ""}`}
        detail={actions.conflict?.detail ?? ""}
        busy={actions.conflict !== null && actions.busy.has(actions.conflict.id)}
        onCancel={actions.dismiss}
        onRetry={() => actions.conflict && void actions.unload(actions.conflict.id)}
        onForce={() => actions.conflict && void actions.unload(actions.conflict.id, true)}
      />
    </section>
  );
}
