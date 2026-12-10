import { useEffect, useState } from "react";
import {
  Cpu,
  ShieldCheck,
  Server,
  HardDrive,
  AlertTriangle,
  PowerOff,
  CheckCircle2,
  XCircle,
  MinusCircle,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatGb } from "../lib/format";
import type {
  ClusterResponse,
  GatewayStatus,
  ReadinessResponse,
  SystemHardwareResponse,
} from "../types/api";
import { Badge } from "../components/Badge";
import { Modal } from "../components/Modal";
import { ProgressBar } from "../components/ProgressBar";

interface SystemViewProps {
  status: GatewayStatus | null;
  refreshTick: number;
  onRefreshStatus: () => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

function CheckIcon({ status }: { status: "pass" | "fail" | "warn" | "skip" }) {
  switch (status) {
    case "pass":
      return <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />;
    case "fail":
      return <XCircle className="w-4 h-4 text-rose-500 shrink-0" />;
    case "warn":
      return <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />;
    default:
      return <MinusCircle className="w-4 h-4 text-slate-400 shrink-0" />;
  }
}

export function SystemView({
  status,
  refreshTick,
  onRefreshStatus,
  onNotify,
}: SystemViewProps) {
  const [hw, setHw] = useState<SystemHardwareResponse | null>(null);
  const [ready, setReady] = useState<ReadinessResponse | null>(null);
  const [cluster, setCluster] = useState<ClusterResponse | null>(null);
  const [confirmUnloadAll, setConfirmUnloadAll] = useState(false);
  const [unloadingAll, setUnloadingAll] = useState(false);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      api.getSystemHardware().catch(() => null),
      api.getReady().catch(() => null),
      api.getCluster().catch(() => null),
    ]).then(([h, r, c]) => {
      if (cancelled) return;
      setHw(h);
      setReady(r);
      setCluster(c);
    });
    return () => {
      cancelled = true;
    };
  }, [refreshTick]);

  async function handleUnloadAll() {
    setUnloadingAll(true);
    try {
      const res = await api.unloadAllModels();
      setConfirmUnloadAll(false);
      onNotify("success", res.message);
      onRefreshStatus();
    } catch (err) {
      setConfirmUnloadAll(false);
      onNotify(
        "error",
        err instanceof ApiError
          ? err.detail
          : "Impossible de décharger tous les modèles."
      );
    } finally {
      setUnloadingAll(false);
    }
  }

  const budget = hw?.vram_budget ?? status?.vram_budget;
  const gpuMeasurement = budget?.gpu_measurement;
  const loadedCount = status?.models.filter((m) => m.state === "ready").length ?? 0;

  return (
    <div className="space-y-6">
      {/* Hardware & Runtime Card */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-cyan-500" />
              <h2 className="text-sm font-semibold">Matériel &amp; Runtime llama.cpp</h2>
            </div>
            <div className="flex items-center gap-1.5">
              {hw?.hardware.unified_memory && (
                <Badge tone="cyan">Mémoire Unifiée</Badge>
              )}
              <Badge tone="indigo">{hw?.cluster_mode ?? "local"}</Badge>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
            <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">GPU Principal</div>
              <div className="font-mono font-semibold mt-1 truncate">
                {hw?.hardware.gpu_name || hw?.hardware.platform_system || "—"}
              </div>
            </div>
            <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">Budget Net / Total</div>
              <div className="font-mono font-semibold mt-1">
                {formatGb(hw?.hardware.budget_net_gb)} / {formatGb(hw?.hardware.total_vram_gb)}
              </div>
            </div>
            <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">Cœurs CPU</div>
              <div className="font-mono font-semibold mt-1">
                {hw?.hardware.cpu_cores ?? "—"}
              </div>
            </div>
            <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">Build llama-server</div>
              <div className="font-mono font-semibold mt-1 text-cyan-600 dark:text-cyan-400">
                {hw?.llama_build ? `b${hw.llama_build}` : "—"}
              </div>
            </div>
            <div className="col-span-2 p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/50">
              <div className="text-[11px] text-slate-500">Version brute</div>
              <div className="font-mono text-[11px] mt-1 truncate">
                {hw?.llama_version_raw ?? "Non sondée (mode cluster ou indisponible)"}
              </div>
            </div>
          </div>

          {/* GPU Devices by UUID */}
          {gpuMeasurement && gpuMeasurement.devices.length > 0 && (
            <div className="space-y-2 pt-2 border-t border-slate-200 dark:border-slate-800">
              <div className="flex items-center justify-between text-[11px] text-slate-500">
                <span className="font-semibold uppercase tracking-wider">
                  Inventaire GPU (UUID)
                </span>
                <Badge tone={gpuMeasurement.status === "measured" ? "emerald" : "amber"}>
                  {gpuMeasurement.status}
                </Badge>
              </div>
              <div className="space-y-2">
                {gpuMeasurement.devices.map((d) => {
                  const usedMb = d.memory_used_mb ?? 0;
                  const totalMb = d.memory_total_mb ?? 0;
                  const pct = totalMb > 0 ? (usedMb / totalMb) * 100 : 0;
                  return (
                    <div
                      key={d.uuid}
                      className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 space-y-1.5 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="font-semibold flex items-center gap-2">
                          <span>{d.name || "GPU"}</span>
                          <Badge tone={d.visible ? "emerald" : "slate"}>
                            {d.visible ? "Visible" : "Hors CUDA_VISIBLE_DEVICES"}
                          </Badge>
                        </div>
                        <span className="font-mono text-[11px] text-slate-500">
                          {d.uuid}
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-slate-500">
                        <span>
                          Driver {d.driver_version || "—"} • CC {d.compute_capability || "—"}
                        </span>
                        <span>
                          {d.memory_used_mb !== null && d.memory_used_mb !== undefined
                            ? `${(d.memory_used_mb / 1024).toFixed(2)} Go`
                            : "—"}
                          {totalMb > 0 ? ` / ${(totalMb / 1024).toFixed(1)} Go` : ""}
                        </span>
                      </div>
                      {totalMb > 0 && (
                        <ProgressBar
                          value={pct}
                          variant={pct > 90 ? "rose" : pct > 75 ? "amber" : "cyan"}
                          size="sm"
                          label={d.uuid}
                        />
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Operations, Capacity Queue & Bootstrap Transitions */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <HardDrive className="w-4 h-4 text-indigo-500" />
                <h2 className="text-sm font-semibold">Contrôles &amp; Files d&apos;attente</h2>
              </div>
              <button
                type="button"
                disabled={loadedCount === 0}
                onClick={() => setConfirmUnloadAll(true)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300 hover:bg-rose-500/20 cursor-pointer disabled:opacity-40"
              >
                <PowerOff className="w-3.5 h-3.5" />
                <span>Tout décharger ({loadedCount})</span>
              </button>
            </div>

            {status?.capacity_queue ? (
              <div className="p-3.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/50 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold">File d&apos;admission VRAM</span>
                  <Badge tone={status.capacity_queue.enabled ? "emerald" : "slate"}>
                    {status.capacity_queue.enabled ? "Active" : "Désactivée"}
                  </Badge>
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
                  <div>
                    <span className="text-slate-500 block">En attente</span>
                    <span className="font-semibold">{status.capacity_queue.waiters}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Max waiters</span>
                    <span className="font-semibold">{status.capacity_queue.max_waiters}</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Timeout</span>
                    <span className="font-semibold">
                      {status.capacity_queue.timeout_seconds}s
                    </span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-500">
                Aucune file d&apos;admission locale exposée (mode cluster).
              </div>
            )}

            <div className="space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Transitions bootstrap-sync actives
              </div>
              {status?.bootstrap_transitions && status.bootstrap_transitions.length > 0 ? (
                <div className="space-y-2">
                  {status.bootstrap_transitions.map((b) => (
                    <div
                      key={b.model_id}
                      className="flex items-center justify-between p-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 text-xs"
                    >
                      <div>
                        <span className="font-mono font-semibold">{b.model_id}</span>
                        <span className="text-[11px] text-slate-500 ml-2">
                          tentatives rollback: {b.rollback_attempts}
                        </span>
                      </div>
                      <Badge tone={b.phase === "rolling_back" ? "rose" : "amber"}>
                        {b.phase}
                        {b.lease_expired ? " (expiré)" : ""}
                      </Badge>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-xs text-slate-500">
                  Aucune transition bootstrap provisoire en cours.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Live Readiness (/ready) */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-500" />
            <h2 className="text-sm font-semibold">
              Readiness structurelle &amp; de service (<code className="font-mono">/ready</code>)
            </h2>
          </div>
          {ready && (
            <div className="flex items-center gap-2">
              <Badge tone={ready.levels.liveness ? "emerald" : "rose"} dot>
                Liveness
              </Badge>
              <Badge tone={ready.levels.structural ? "emerald" : "rose"} dot>
                Structural
              </Badge>
              <Badge tone={ready.levels.serving ? "emerald" : "amber"} dot>
                Serving ({ready.models_ready.length})
              </Badge>
            </div>
          )}
        </div>

        {ready?.details ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {ready.details.map((c) => (
              <div
                key={c.name}
                className="flex items-start gap-2.5 p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/40 text-xs"
              >
                <CheckIcon status={c.status} />
                <div className="min-w-0 flex-1 space-y-0.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold">{c.name}</span>
                    <div className="flex items-center gap-1.5">
                      {!c.critical && <Badge tone="slate">non bloquant</Badge>}
                      <Badge
                        tone={
                          c.status === "pass"
                            ? "emerald"
                            : c.status === "fail"
                              ? "rose"
                              : c.status === "warn"
                                ? "amber"
                                : "slate"
                        }
                      >
                        {c.code}
                      </Badge>
                    </div>
                  </div>
                  <p className="text-[11px] text-slate-600 dark:text-slate-400 break-words">
                    {c.message}
                  </p>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-slate-500">
            Résultats de readiness indisponibles.
          </div>
        )}
      </div>

      {/* Cluster Nodes */}
      {cluster && cluster.cluster_mode === "cluster" && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Server className="w-4 h-4 text-indigo-500" />
              <h2 className="text-sm font-semibold">
                Nœuds du cluster ({cluster.nodes.length})
              </h2>
            </div>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 dark:bg-slate-900/70 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="text-left px-4 py-2.5 font-semibold">Nœud</th>
                  <th className="text-left px-4 py-2.5 font-semibold">Statut</th>
                  <th className="text-left px-4 py-2.5 font-semibold">VRAM</th>
                  <th className="text-right px-4 py-2.5 font-semibold">Ports libres</th>
                  <th className="text-left px-4 py-2.5 font-semibold">Modèles chargés</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/80">
                {cluster.nodes.map((n) => {
                  const total = n.total_vram_gb ?? 0;
                  const used = n.used_vram_gb ?? 0;
                  const pct = total > 0 ? (used / total) * 100 : 0;
                  return (
                    <tr key={n.node_id}>
                      <td className="px-4 py-3">
                        <div className="font-mono font-semibold">{n.node_id}</div>
                        <div className="text-[11px] font-mono text-slate-500">
                          {n.base_url}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        {n.online ? (
                          <Badge tone="emerald" dot>
                            ONLINE
                          </Badge>
                        ) : (
                          <Badge tone="rose" dot>
                            OFFLINE ({n.consecutive_failures} échecs)
                          </Badge>
                        )}
                      </td>
                      <td className="px-4 py-3 min-w-[170px]">
                        <div className="space-y-1">
                          <div className="text-[11px] font-mono">
                            {formatGb(used)} / {formatGb(total)}
                          </div>
                          <ProgressBar
                            value={pct}
                            variant={pct > 90 ? "rose" : pct > 75 ? "amber" : "indigo"}
                            size="sm"
                            label={n.node_id}
                          />
                        </div>
                      </td>
                      <td className="px-4 py-3 text-right font-mono">
                        {n.free_ports ?? "—"}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex flex-wrap gap-1">
                          {n.loaded_models.length === 0 ? (
                            <span className="text-slate-400">Aucun</span>
                          ) : (
                            n.loaded_models.map((lm) => (
                              <Badge key={lm.model_id} tone="cyan">
                                {lm.model_id} ({formatGb(lm.vram_gb)})
                              </Badge>
                            ))
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Unload All Confirmation Modal */}
      <Modal
        open={confirmUnloadAll}
        onClose={() => setConfirmUnloadAll(false)}
        title="Décharger tous les modèles ?"
        subtitle="POST /admin/unload — libère 100 % de la VRAM GPU"
        size="md"
        footer={
          <>
            <button
              type="button"
              onClick={() => setConfirmUnloadAll(false)}
              className="px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 cursor-pointer"
            >
              Annuler
            </button>
            <button
              type="button"
              disabled={unloadingAll}
              onClick={handleUnloadAll}
              className="px-4 py-2 text-xs font-semibold rounded-lg bg-rose-600 hover:bg-rose-500 text-white cursor-pointer disabled:opacity-50"
            >
              {unloadingAll ? "Déchargement…" : "Tout décharger"}
            </button>
          </>
        }
      >
        <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
          Tous les processus <code className="font-mono">llama-server</code> actifs seront
          drainés puis arrêtés. Si une génération est encore en vol après le délai de drain,
          l&apos;opération sera refusée en 409 sans interrompre aucun flux.
        </p>
      </Modal>
    </div>
  );
}
