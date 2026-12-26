import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Download,
  Plus,
  Search,
  Play,
  Square,
  Sliders,
  Gauge,
  Trash2,
  Loader2,
  Stethoscope,
  AlertTriangle,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDecimal, formatSeconds, formatGb } from "../lib/format";
import { incidentBadgeText } from "../lib/events";
import type { GatewayStatus, LlamaMetricsMap, ModelStatus } from "../types/api";
import {
  CapabilityBadge,
  ModelStateBadge,
  SpeculativeBadge,
  TechTag,
} from "../components/Badge";
import { Button } from "../components/Button";
import { ProgressBar } from "../components/ProgressBar";
import { SegmentedControl } from "../components/SegmentedControl";
import { Switch } from "../components/Switch";
import { BusyConflictDialog, Modal } from "../components/Modal";
import { ModelTuningDrawer } from "../components/ModelTuningDrawer";
import { BenchmarkPanel } from "../components/BenchmarkPanel";
import { HubPullDialog } from "../components/HubPullDialog";
import { ModelWorkspace } from "./ModelWorkspace";
import { ModelComparison } from "./models/ModelComparison";

/** Modèle ouvert dans l'espace de travail : « #/models/<id> ». */
function focusedModelId(): string | null {
  const match = window.location.hash.match(/^#\/models\/([^?]+)/);
  if (!match?.[1]) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch {
    return null;
  }
}

/** La période choisie suit de la liste à la fiche, et retour. */
function openModel(id: string | null) {
  const query = window.location.hash.match(/\?.*$/)?.[0] ?? "";
  window.location.hash = `${id ? `#/models/${encodeURIComponent(id)}` : "#/models"}${query}`;
}

interface ModelsViewProps {
  status: GatewayStatus | null;
  refreshTick: number;
  onRefreshStatus: () => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

type PendingConflictAction =
  | { kind: "unload"; modelId: string; detail: string }
  | { kind: "disable"; modelId: string; detail: string }
  | { kind: "delete"; modelId: string; detail: string };

export function ModelsView({
  status,
  refreshTick,
  onRefreshStatus,
  onNotify,
}: ModelsViewProps) {
  const [models, setModels] = useState<ModelStatus[]>(status?.models ?? []);
  const [llamaMetrics, setLlamaMetrics] = useState<LlamaMetricsMap>({});
  const [query, setQuery] = useState("");
  const [stateFilter, setStateFilter] = useState<"all" | "ready" | "enabled" | "disabled">(
    "all"
  );
  // Un ensemble, pas un seul id : charger A puis B ne doit pas libérer A.
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(() => new Set());
  const setBusy = useCallback((modelId: string, on: boolean) => {
    setBusyIds((prev) => {
      const next = new Set(prev);
      if (on) next.add(modelId);
      else next.delete(modelId);
      return next;
    });
  }, []);

  // Drawer & Modals
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [editingModel, setEditingModel] = useState<ModelStatus | null>(null);
  const [benchmarkModel, setBenchmarkModel] = useState<ModelStatus | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ModelStatus | null>(null);
  const [hubOpen, setHubOpen] = useState(false);
  const [conflict, setConflict] = useState<PendingConflictAction | null>(null);
  const [focusId, setFocusId] = useState<string | null>(focusedModelId);

  useEffect(() => {
    const onHash = () => setFocusId(focusedModelId());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    if (status?.models) setModels(status.models);
  }, [status]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      api.listModels().catch(() => null),
      api.getLlamaMetrics().catch(() => ({})),
    ]).then(([mList, lm]) => {
      if (cancelled) return;
      if (mList) setModels(mList);
      setLlamaMetrics(lm);
    });
    return () => {
      cancelled = true;
    };
  }, [refreshTick]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return models.filter((m) => {
      if (stateFilter === "ready" && m.state !== "ready") return false;
      if (stateFilter === "enabled" && !m.enabled) return false;
      if (stateFilter === "disabled" && m.enabled) return false;
      if (!q) return true;
      return (
        m.id.toLowerCase().includes(q) ||
        m.description.toLowerCase().includes(q) ||
        m.path.toLowerCase().includes(q)
      );
    });
  }, [models, query, stateFilter]);

  async function handleLoad(modelId: string) {
    setBusy(modelId, true);
    try {
      const res = await api.loadModel(modelId);
      onNotify("success", res.message);
      onRefreshStatus();
    } catch (err) {
      onNotify(
        "error",
        err instanceof ApiError ? err.detail : `Échec du chargement de ${modelId}.`
      );
    } finally {
      setBusy(modelId, false);
    }
  }

  async function handleUnload(modelId: string, force = false) {
    setBusy(modelId, true);
    try {
      const res = await api.unloadModel(modelId, force);
      setConflict(null);
      onNotify("success", res.message);
      onRefreshStatus();
    } catch (err) {
      if (err instanceof ApiError && err.isBusyConflict) {
        setConflict({ kind: "unload", modelId, detail: err.detail });
      } else {
        onNotify(
          "error",
          err instanceof ApiError ? err.detail : `Échec du déchargement de ${modelId}.`
        );
      }
    } finally {
      setBusy(modelId, false);
    }
  }

  async function handleToggleEnabled(model: ModelStatus, force = false) {
    setBusy(model.id, true);
    try {
      const updated = await api.updateModel(
        model.id,
        { enabled: !model.enabled },
        force
      );
      setConflict(null);
      onNotify(
        "success",
        `Modèle « ${updated.id} » ${updated.enabled ? "activé" : "désactivé"}.`
      );
      onRefreshStatus();
    } catch (err) {
      if (err instanceof ApiError && err.isBusyConflict) {
        setConflict({ kind: "disable", modelId: model.id, detail: err.detail });
      } else {
        onNotify(
          "error",
          err instanceof ApiError ? err.detail : "Impossible de modifier le modèle."
        );
      }
    } finally {
      setBusy(model.id, false);
    }
  }

  async function handleDelete(modelId: string, force = false) {
    setBusy(modelId, true);
    try {
      const res = await api.deleteModel(modelId, force);
      setDeleteTarget(null);
      setConflict(null);
      onNotify("success", res.message);
      onRefreshStatus();
    } catch (err) {
      if (err instanceof ApiError && err.isBusyConflict) {
        setDeleteTarget(null);
        setConflict({ kind: "delete", modelId, detail: err.detail });
      } else {
        onNotify(
          "error",
          err instanceof ApiError ? err.detail : "Impossible de supprimer le modèle."
        );
      }
    } finally {
      setBusy(modelId, false);
    }
  }

  function handleRetryConflict(force: boolean) {
    if (!conflict) return;
    if (conflict.kind === "unload") {
      handleUnload(conflict.modelId, force);
    } else if (conflict.kind === "delete") {
      handleDelete(conflict.modelId, force);
    } else if (conflict.kind === "disable") {
      const target = models.find((m) => m.id === conflict.modelId);
      if (target) handleToggleEnabled(target, force);
    }
  }

  const budget = status?.vram_budget;
  const netBudget = budget?.budget_net_gb ?? budget?.total_gb ?? 0;
  const usedGb = budget?.used_gb ?? 0;
  const vramPct = netBudget > 0 ? Math.min(100, (usedGb / netBudget) * 100) : 0;
  const measuredGb =
    budget?.gpu_used_mb_measured !== null && budget?.gpu_used_mb_measured !== undefined
      ? budget.gpu_used_mb_measured / 1024
      : null;
  const driftMb = budget?.vram_drift_mb ?? null;

  const readyCount = models.filter((m) => m.state === "ready").length;
  const enabledCount = models.filter((m) => m.enabled).length;
  const disabledCount = models.length - enabledCount;

  const knownIds = useMemo(() => new Set(models.map((m) => m.id)), [models]);
  const focusModel = focusId ? models.find((m) => m.id === focusId) ?? null : null;

  return (
    <div className="space-y-4">
      {focusModel ? (
        <ModelWorkspace
          model={focusModel}
          key={focusModel.id}
          busy={busyIds.has(focusModel.id)}
          onBack={() => openModel(null)}
          onLoad={() => handleLoad(focusModel.id)}
          onUnload={() => handleUnload(focusModel.id, false)}
          onOpenTuning={() => {
            setEditingModel(focusModel);
            setDrawerOpen(true);
          }}
          onOpenBenchmark={() => setBenchmarkModel(focusModel)}
          onRefreshStatus={onRefreshStatus}
          onNotify={onNotify}
        />
      ) : (
      <>
      {focusId && models.length > 0 && (
        <div className="rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-4 py-2.5 text-xs text-[var(--signal-warn-text)]">
          Le modèle « {focusId} » n&apos;est pas dans le registre.
        </div>
      )}
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[260px]">
          <div className="relative flex-1 max-w-xs">
            <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filtrer par ID, description ou chemin…"
              className="w-full h-8 pl-8 pr-3 text-xs rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-primary)] placeholder:text-[var(--text-faint)] focus:border-[var(--border-focus)] focus:outline-none transition-colors"
            />
          </div>

          <SegmentedControl
            value={stateFilter}
            onChange={setStateFilter}
            options={[
              { id: "all", label: "Tous", count: models.length },
              { id: "ready", label: "Chargés", count: readyCount },
              { id: "enabled", label: "Activés", count: enabledCount },
              { id: "disabled", label: "Désactivés", count: disabledCount },
            ]}
          />
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            onClick={() => setHubOpen(true)}
            title="Estimer puis télécharger un modèle GGUF depuis Hugging Face"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Hugging Face</span>
          </Button>
          <Button
            variant="primary"
            size="sm"
            onClick={() => {
              setEditingModel(null);
              setDrawerOpen(true);
            }}
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Ajouter un modèle</span>
          </Button>
        </div>
      </div>

      {/* Main Catalog Panel with Integrated VRAM Budget Strip */}
      <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
        {budget && (
          <div className="px-4 py-3 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] flex flex-wrap items-center gap-4">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)] shrink-0">
              Budget VRAM
            </span>
            <div className="flex-1 min-w-[140px]">
              <ProgressBar
                value={vramPct}
                variant={vramPct > 90 ? "danger" : vramPct > 75 ? "warn" : "accent"}
                size="sm"
                label="Budget VRAM"
              />
            </div>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums">
              <span className="font-medium text-[var(--text-primary)]">
                {formatGb(usedGb)} / {formatGb(netBudget)} ({formatDecimal(vramPct, 0)} %)
              </span>
              <span className="text-[var(--text-muted)]">
                Total {formatGb(budget.total_gb)}
                {budget.overhead_gb ? ` · overhead ${formatGb(budget.overhead_gb)}` : ""}
                {budget.safety_margin
                  ? ` · marge ${Math.round(budget.safety_margin * 100)} %`
                  : ""}
                {measuredGb !== null ? ` · GPU ${formatDecimal(measuredGb, 1, 1)} Go` : ""}
                {driftMb !== null
                  ? ` (Δ ${driftMb > 0 ? "+" : ""}${Math.round(driftMb)} Mo)`
                  : ""}
              </span>
            </div>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                <th className="text-left px-3 py-2.5">Modèle</th>
                <th className="text-left px-3 py-2.5">État</th>
                <th className="text-right px-3 py-2.5">VRAM</th>
                <th className="text-left px-3 py-2.5">Télémétrie</th>
                <th className="text-center px-3 py-2.5">Actif</th>
                <th className="text-right px-3 py-2.5">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {filtered.length === 0 ? (
                <tr>
                  <td
                    colSpan={6}
                    className="px-3 py-12 text-center text-[var(--text-muted)]"
                  >
                    {models.length === 0 ? (
                      <div className="space-y-2.5">
                        <p className="text-xs text-[var(--text-secondary)]">
                          Aucun modèle enregistré dans <code className="font-mono">models.yaml</code>.
                        </p>
                        <div className="flex items-center justify-center gap-2">
                          <Button
                            variant="primary"
                            size="xs"
                            onClick={() => {
                              setEditingModel(null);
                              setDrawerOpen(true);
                            }}
                          >
                            <Plus className="w-3 h-3" />
                            <span>Ajouter un premier modèle</span>
                          </Button>
                          <Button variant="secondary" size="xs" onClick={() => setHubOpen(true)}>
                            <Download className="w-3 h-3" />
                            <span>Depuis Hugging Face</span>
                          </Button>
                        </div>
                      </div>
                    ) : (
                      "Aucun modèle ne correspond à ce filtre."
                    )}
                  </td>
                </tr>
              ) : (
                filtered.map((m) => {
                  const lm = llamaMetrics[m.id];
                  const tps =
                    lm?.decode_tokens_per_second ?? lm?.predicted_tokens_seconds ?? null;
                  // llama-server ne publie plus l'occupation du cache KV : celle des slots la remplace.
                  const slots = m.llama_params?.parallel ?? 1;
                  const busySlots = lm?.slots_busy ?? lm?.busy_slots_per_decode ?? null;
                  const slotPct = busySlots !== null && slots > 0 ? (busySlots / slots) * 100 : null;
                  const deferred = lm?.requests_deferred ?? 0;
                  const isBusy = busyIds.has(m.id);
                  const isLoaded = m.state === "ready" || m.state === "loading";

                  return (
                    <tr
                      key={m.id}
                      className={`hover:bg-[var(--bg-subtle)] transition-colors ${
                        !m.enabled ? "opacity-60" : ""
                      }`}
                    >
                      {/* Model identity & specs */}
                      <td className="px-3 py-3 max-w-md">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <button
                            type="button"
                            onClick={() => openModel(m.id)}
                            className="font-mono font-semibold text-[var(--text-primary)] hover:text-[var(--accent-text)] hover:underline underline-offset-2 cursor-pointer"
                            title="Ouvrir le diagnostic et les réglages de ce modèle"
                          >
                            {m.id}
                          </button>
                          <SpeculativeBadge speculative={m.speculative} />
                          {m.node && <TechTag>{m.node}</TechTag>}
                        </div>
                        {m.description && (
                          <p
                            className="text-[11px] text-[var(--text-muted)] mt-0.5 truncate"
                            title={m.description}
                          >
                            {m.description}
                          </p>
                        )}
                        <div className="flex flex-wrap items-center gap-1 mt-1.5">
                          {m.capabilities.map((c) => (
                            <CapabilityBadge key={c} cap={c} />
                          ))}
                          {m.llama_params?.ctx_size && (
                            <span className="text-[10px] font-mono text-[var(--text-muted)] ml-1 tabular-nums">
                              ctx {m.llama_params.ctx_size.toLocaleString("fr-FR")} ·{" "}
                              {m.llama_params.parallel ?? 1} slot
                              {(m.llama_params.parallel ?? 1) > 1 ? "s" : ""}
                            </span>
                          )}
                        </div>
                      </td>

                      {/* State */}
                      <td className="px-3 py-3 whitespace-nowrap">
                        <div className="space-y-1">
                          <ModelStateBadge state={m.state} />
                          {/* Incident non acquitté : reste visible jusqu'à acquittement dans le journal du modèle. */}
                          {m.last_incident && (m.unacked_incidents ?? 0) > 0 && (
                            <button
                              type="button"
                              onClick={() => openModel(m.id)}
                              className="flex items-center gap-1 text-[10px] font-medium text-[var(--signal-danger-text)] hover:underline underline-offset-2 cursor-pointer"
                              title="Ouvrir le journal des incidents de ce modèle"
                            >
                              <AlertTriangle className="w-3 h-3 shrink-0" />
                              {incidentBadgeText(m.last_incident, m.unacked_incidents ?? 1)}
                            </button>
                          )}
                          {m.state === "ready" && (
                            <div className="text-[10px] font-mono text-[var(--text-muted)] tabular-nums">
                              depuis {formatSeconds(m.uptime_seconds)}
                              {m.active_requests ? ` · ${m.active_requests} req` : ""}
                            </div>
                          )}
                        </div>
                      </td>

                      {/* VRAM */}
                      <td className="px-3 py-3 text-right font-mono tabular-nums whitespace-nowrap">
                        <div className="font-medium text-[var(--text-primary)]">
                          {formatGb(m.vram_gb)}
                        </div>
                        {m.last_load_seconds !== null &&
                          m.last_load_seconds !== undefined && (
                            <div className="text-[10px] text-[var(--text-muted)]">
                              chargé en {formatSeconds(m.last_load_seconds)}
                            </div>
                          )}
                      </td>

                      {/* Live Telemetry */}
                      <td className="px-3 py-3 whitespace-nowrap">
                        {m.state === "ready" && (tps !== null || slotPct !== null) ? (
                          <div className="space-y-1.5">
                            <div className="flex items-center justify-between gap-3 text-[11px] font-mono tabular-nums">
                              <span className="font-medium text-[var(--text-primary)]">
                                {tps !== null ? `${formatDecimal(tps, tps >= 100 ? 0 : 1)} tok/s` : "—"}
                              </span>
                              <span
                                className={
                                  deferred > 0
                                    ? "text-[var(--signal-warn-text)]"
                                    : "text-[var(--text-muted)]"
                                }
                                title="Slots occupés ; + requêtes en attente d'un slot"
                              >
                                {busySlots !== null ? `${formatDecimal(busySlots, 1)}/${slots} slots` : "—"}
                                {deferred > 0 ? ` +${deferred}` : ""}
                              </span>
                            </div>
                            {slotPct !== null && (
                              <ProgressBar
                                value={slotPct}
                                variant={deferred > 0 ? "warn" : "accent"}
                                size="xs"
                                label={`Slots ${m.id}`}
                              />
                            )}
                          </div>
                        ) : (
                          <span className="text-[11px] font-mono text-[var(--text-faint)]">
                            —
                          </span>
                        )}
                      </td>

                      {/* Inline Enable Switch */}
                      <td className="px-3 py-3 text-center">
                        <div className="inline-flex justify-center">
                          <Switch
                            size="sm"
                            checked={m.enabled}
                            disabled={isBusy}
                            ariaLabel={`${m.enabled ? "Désactiver" : "Activer"} ${m.id}`}
                            onChange={() => handleToggleEnabled(m, false)}
                          />
                        </div>
                      </td>

                      {/* Restrained Neutral Actions */}
                      <td className="px-3 py-3 whitespace-nowrap">
                        <div className="flex items-center justify-end gap-1">
                          {isLoaded ? (
                            <Button
                              variant="secondary"
                              size="xs"
                              disabled={isBusy}
                              onClick={() => handleUnload(m.id, false)}
                              title="Décharger de la VRAM"
                            >
                              {isBusy ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Square className="w-3 h-3" />
                              )}
                              <span>Décharger</span>
                            </Button>
                          ) : (
                            <Button
                              variant="secondary"
                              size="xs"
                              disabled={isBusy || !m.enabled}
                              onClick={() => handleLoad(m.id)}
                              title={m.enabled ? "Pré-charger le modèle en VRAM" : "Activez le modèle pour le charger"}
                            >
                              {isBusy ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Play className="w-3 h-3" />
                              )}
                              <span>Charger</span>
                            </Button>
                          )}

                          <Button
                            variant="secondary"
                            size="xs"
                            onClick={() => openModel(m.id)}
                            title="Diagnostic chiffré, correctifs applicables, drafts compatibles"
                          >
                            <Stethoscope className="w-3 h-3" />
                            <span>Diagnostic</span>
                          </Button>
                          <Button
                            variant="ghost"
                            size="xs"
                            onClick={() => {
                              setEditingModel(m);
                              setDrawerOpen(true);
                            }}
                            title="Éditer à la main les paramètres llama-server"
                            aria-label={`Réglage manuel de ${m.id}`}
                            className="px-1.5"
                          >
                            <Sliders className="w-3 h-3" />
                          </Button>

                          <Button
                            variant="ghost"
                            size="xs"
                            disabled={!m.enabled}
                            onClick={() => setBenchmarkModel(m)}
                            title={m.enabled ? "Benchmark 1-clic & calibration VRAM" : "Activez le modèle pour le mesurer"}
                          >
                            <Gauge className="w-3 h-3" />
                            <span>Bench</span>
                          </Button>

                          <Button
                            variant="danger-ghost"
                            size="xs"
                            disabled={isBusy}
                            onClick={() => setDeleteTarget(m)}
                            title="Supprimer du registre"
                            aria-label={`Supprimer ${m.id}`}
                            className="px-1.5"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
      {models.length > 0 && <ModelComparison refreshTick={refreshTick} known={knownIds} />}
      </>
      )}

      {/* Add / Optimize Drawer */}
      <ModelTuningDrawer
        open={drawerOpen}
        editingModel={editingModel}
        onClose={() => setDrawerOpen(false)}
        onSaved={() => onRefreshStatus()}
        onNotify={onNotify}
      />

      {/* Hugging Face : estimation par quantisation, téléchargement, enregistrement */}
      <HubPullDialog
        open={hubOpen}
        onClose={() => setHubOpen(false)}
        onRegistered={onRefreshStatus}
        onNotify={onNotify}
      />

      {/* Benchmark & Calibration Panel */}
      <BenchmarkPanel
        model={benchmarkModel}
        onClose={() => setBenchmarkModel(null)}
        onVramCalibrated={(updated) => {
          setBenchmarkModel(updated);
          onRefreshStatus();
        }}
        onNotify={onNotify}
      />

      {/* Delete Confirmation Modal */}
      <Modal
        open={deleteTarget !== null}
        onClose={() => setDeleteTarget(null)}
        title={`Supprimer « ${deleteTarget?.id ?? ""} » ?`}
        subtitle="Retire l'entrée de models.yaml — le fichier .gguf sur disque n'est jamais effacé."
        size="md"
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleteTarget(null)}>
              Annuler
            </Button>
            <Button
              variant="danger"
              disabled={deleteTarget !== null && busyIds.has(deleteTarget.id)}
              onClick={() => deleteTarget && handleDelete(deleteTarget.id, false)}
            >
              Supprimer du registre
            </Button>
          </>
        }
      >
        <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
          Si le modèle est chargé en mémoire, il sera d&apos;abord drainé puis déchargé.
          S&apos;il traite encore des requêtes actives, une confirmation de forçage vous sera
          demandée.
        </p>
      </Modal>

      {/* 409 Busy Conflict Dialog */}
      <BusyConflictDialog
        open={conflict !== null}
        title={`Modèle « ${conflict?.modelId ?? ""} » occupé`}
        detail={conflict?.detail ?? ""}
        busy={conflict !== null && busyIds.has(conflict.modelId)}
        onCancel={() => setConflict(null)}
        onRetry={() => handleRetryConflict(false)}
        onForce={() => handleRetryConflict(true)}
      />
    </div>
  );
}
