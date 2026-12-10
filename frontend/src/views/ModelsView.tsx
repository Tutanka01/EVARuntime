import { useEffect, useMemo, useState } from "react";
import {
  Plus,
  Search,
  Play,
  Square,
  Sliders,
  Gauge,
  Trash2,
  Power,
  Loader2,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDurationSeconds, formatGb } from "../lib/format";
import type { GatewayStatus, LlamaMetricsMap, ModelStatus } from "../types/api";
import {
  Badge,
  CapabilityBadge,
  ModelStateBadge,
  SpeculativeBadge,
} from "../components/Badge";
import { ProgressBar } from "../components/ProgressBar";
import { BusyConflictDialog, Modal } from "../components/Modal";
import { ModelTuningDrawer } from "../components/ModelTuningDrawer";
import { BenchmarkPanel } from "../components/BenchmarkPanel";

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
  const [stateFilter, setStateFilter] = useState<"all" | "ready" | "enabled" | "disabled">("all");
  const [busyModelId, setBusyModelId] = useState<string | null>(null);

  // Drawer & Modals
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [editingModel, setEditingModel] = useState<ModelStatus | null>(null);
  const [benchmarkModel, setBenchmarkModel] = useState<ModelStatus | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ModelStatus | null>(null);
  const [conflict, setConflict] = useState<PendingConflictAction | null>(null);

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
    setBusyModelId(modelId);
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
      setBusyModelId(null);
    }
  }

  async function handleUnload(modelId: string, force = false) {
    setBusyModelId(modelId);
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
      setBusyModelId(null);
    }
  }

  async function handleToggleEnabled(model: ModelStatus, force = false) {
    setBusyModelId(model.id);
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
      setBusyModelId(null);
    }
  }

  async function handleDelete(modelId: string, force = false) {
    setBusyModelId(modelId);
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
      setBusyModelId(null);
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

  return (
    <div className="space-y-5">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[260px]">
          <div className="relative flex-1 max-w-sm">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filtrer par ID, description ou chemin…"
              className="w-full pl-9 pr-3 py-2 text-xs rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]"
            />
          </div>

          <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-white dark:bg-[#0f1523]">
            {(
              [
                { id: "all", label: `Tous (${models.length})` },
                {
                  id: "ready",
                  label: `Chargés (${models.filter((m) => m.state === "ready").length})`,
                },
                { id: "enabled", label: "Activés" },
                { id: "disabled", label: "Désactivés" },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setStateFilter(f.id)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded-lg transition cursor-pointer ${
                  stateFilter === f.id
                    ? "bg-cyan-500/15 text-cyan-700 dark:text-cyan-300"
                    : "text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        <button
          type="button"
          onClick={() => {
            setEditingModel(null);
            setDrawerOpen(true);
          }}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white shadow-sm shadow-cyan-500/20 cursor-pointer"
        >
          <Plus className="w-4 h-4" />
          <span>Ajouter &amp; Optimiser un modèle</span>
        </button>
      </div>

      {/* Models Table */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-slate-50/90 dark:bg-slate-900/70 text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="text-left px-4 py-3 font-semibold">Modèle &amp; Capacités</th>
                <th className="text-left px-4 py-3 font-semibold">État</th>
                <th className="text-right px-4 py-3 font-semibold">VRAM</th>
                <th className="text-left px-4 py-3 font-semibold">Télémétrie Live</th>
                <th className="text-right px-4 py-3 font-semibold">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/80">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={5} className="px-4 py-10 text-center text-slate-500">
                    Aucun modèle ne correspond à ce filtre.
                  </td>
                </tr>
              ) : (
                filtered.map((m) => {
                  const lm = llamaMetrics[m.id];
                  const tps =
                    lm?.predicted_tokens_seconds ?? lm?.tokens_per_second ?? null;
                  const kvPct =
                    lm?.kv_cache_usage_ratio !== null &&
                    lm?.kv_cache_usage_ratio !== undefined
                      ? lm.kv_cache_usage_ratio * 100
                      : null;
                  const isBusy = busyModelId === m.id;
                  const isLoaded = m.state === "ready" || m.state === "loading";

                  return (
                    <tr
                      key={m.id}
                      className={`hover:bg-slate-50/70 dark:hover:bg-slate-800/30 transition-colors ${
                        !m.enabled ? "opacity-65" : ""
                      }`}
                    >
                      {/* Model Info */}
                      <td className="px-4 py-3.5 max-w-md">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-mono font-semibold text-slate-900 dark:text-white">
                            {m.id}
                          </span>
                          {!m.enabled && <Badge tone="slate">Désactivé</Badge>}
                          <SpeculativeBadge speculative={m.speculative} />
                          {m.node && <Badge tone="indigo">{m.node}</Badge>}
                        </div>
                        {m.description && (
                          <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5 truncate">
                            {m.description}
                          </p>
                        )}
                        <div className="flex flex-wrap items-center gap-1 mt-1.5">
                          {m.capabilities.map((c) => (
                            <CapabilityBadge key={c} cap={c} />
                          ))}
                          {m.llama_params?.ctx_size && (
                            <span className="text-[10px] font-mono text-slate-400 ml-1">
                              ctx {(m.llama_params.ctx_size).toLocaleString("fr-FR")} •{" "}
                              {m.llama_params.parallel ?? 1} slot(s)
                            </span>
                          )}
                        </div>
                      </td>

                      {/* State */}
                      <td className="px-4 py-3.5 whitespace-nowrap">
                        <div className="space-y-1">
                          <ModelStateBadge state={m.state} />
                          {m.state === "ready" && (
                            <div className="text-[10px] font-mono text-slate-500">
                              up {formatDurationSeconds(m.uptime_seconds)}
                              {m.active_requests ? ` • ${m.active_requests} req` : ""}
                            </div>
                          )}
                        </div>
                      </td>

                      {/* VRAM */}
                      <td className="px-4 py-3.5 text-right font-mono tabular-nums whitespace-nowrap">
                        <div className="font-semibold text-slate-800 dark:text-slate-200">
                          {formatGb(m.vram_gb)}
                        </div>
                        {m.last_load_seconds !== null &&
                          m.last_load_seconds !== undefined && (
                            <div className="text-[10px] text-slate-500">
                              boot {m.last_load_seconds.toFixed(1)}s
                            </div>
                          )}
                      </td>

                      {/* Live Metrics */}
                      <td className="px-4 py-3.5 min-w-[160px]">
                        {m.state === "ready" && (tps !== null || kvPct !== null) ? (
                          <div className="space-y-1.5 max-w-[180px]">
                            <div className="flex items-center justify-between text-[11px] font-mono">
                              <span className="text-cyan-600 dark:text-cyan-400 font-semibold">
                                {tps !== null ? `${tps.toFixed(1)} tok/s` : "—"}
                              </span>
                              <span className="text-slate-500">
                                KV {kvPct !== null ? `${kvPct.toFixed(0)}%` : "—"}
                              </span>
                            </div>
                            {kvPct !== null && (
                              <ProgressBar
                                value={kvPct}
                                variant={
                                  kvPct > 85 ? "rose" : kvPct > 65 ? "amber" : "cyan"
                                }
                                size="sm"
                                label={`KV ${m.id}`}
                              />
                            )}
                          </div>
                        ) : (
                          <span className="text-[11px] text-slate-400 font-mono">—</span>
                        )}
                      </td>

                      {/* Actions */}
                      <td className="px-4 py-3.5">
                        <div className="flex items-center justify-end gap-1.5 flex-wrap">
                          {isLoaded ? (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => handleUnload(m.id, false)}
                              title="Décharger de la VRAM"
                              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-medium border border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300 hover:bg-amber-500/20 cursor-pointer disabled:opacity-50"
                            >
                              {isBusy ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Square className="w-3 h-3" />
                              )}
                              <span>Unload</span>
                            </button>
                          ) : (
                            <button
                              type="button"
                              disabled={isBusy || !m.enabled}
                              onClick={() => handleLoad(m.id)}
                              title="Pré-charger le modèle en VRAM"
                              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-medium border border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/20 cursor-pointer disabled:opacity-40"
                            >
                              {isBusy ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Play className="w-3 h-3" />
                              )}
                              <span>Load</span>
                            </button>
                          )}

                          <button
                            type="button"
                            onClick={() => {
                              setEditingModel(m);
                              setDrawerOpen(true);
                            }}
                            title="Optimiser & Éditer les paramètres llama-server"
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-medium border border-cyan-500/30 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 hover:bg-cyan-500/20 cursor-pointer"
                          >
                            <Sliders className="w-3 h-3" />
                            <span>Optimiser</span>
                          </button>

                          <button
                            type="button"
                            disabled={!m.enabled}
                            onClick={() => setBenchmarkModel(m)}
                            title="Benchmark 1-clic & Calibration VRAM"
                            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-medium border border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300 hover:bg-indigo-500/20 cursor-pointer disabled:opacity-40"
                          >
                            <Gauge className="w-3 h-3" />
                            <span>Bench</span>
                          </button>

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => handleToggleEnabled(m, false)}
                            title={m.enabled ? "Désactiver le modèle" : "Activer le modèle"}
                            className="p-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer disabled:opacity-40"
                          >
                            <Power className="w-3.5 h-3.5" />
                          </button>

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => setDeleteTarget(m)}
                            title="Supprimer du registre"
                            className="p-1.5 rounded-lg border border-rose-500/25 text-rose-600 dark:text-rose-400 hover:bg-rose-500/15 cursor-pointer disabled:opacity-40"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Add / Optimize Drawer */}
      <ModelTuningDrawer
        open={drawerOpen}
        editingModel={editingModel}
        onClose={() => setDrawerOpen(false)}
        onSaved={() => onRefreshStatus()}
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
        subtitle="Retire l'entrée du fichier models.yaml (le fichier .gguf sur disque n'est jamais effacé)"
        size="md"
        footer={
          <>
            <button
              type="button"
              onClick={() => setDeleteTarget(null)}
              className="px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 cursor-pointer"
            >
              Annuler
            </button>
            <button
              type="button"
              disabled={busyModelId !== null}
              onClick={() => deleteTarget && handleDelete(deleteTarget.id, false)}
              className="px-3.5 py-2 text-xs font-semibold rounded-lg bg-rose-600 hover:bg-rose-500 text-white cursor-pointer disabled:opacity-50"
            >
              Supprimer du registre
            </button>
          </>
        }
      >
        <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
          Si le modèle est chargé en mémoire, il sera d&apos;abord drainé et déchargé.
          S&apos;il traite encore des requêtes actives, une confirmation de forçage vous sera
          demandée.
        </p>
      </Modal>

      {/* 409 Busy Conflict Dialog */}
      <BusyConflictDialog
        open={conflict !== null}
        title={`Modèle « ${conflict?.modelId ?? ""} » occupé`}
        detail={conflict?.detail ?? ""}
        busy={busyModelId !== null}
        onCancel={() => setConflict(null)}
        onRetry={() => handleRetryConflict(false)}
        onForce={() => handleRetryConflict(true)}
      />
    </div>
  );
}
