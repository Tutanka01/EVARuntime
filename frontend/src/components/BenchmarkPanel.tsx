import { useEffect, useRef, useState } from "react";
import {
  Play,
  Gauge,
  CheckCircle2,
  XCircle,
  Loader2,
  TrendingUp,
  TrendingDown,
  HardDrive,
  Clock,
  Sparkles,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDateTime, formatGb, formatMs, formatPct } from "../lib/format";
import type { BenchmarkJob, ModelStatus } from "../types/api";
import { Badge } from "./Badge";
import { Modal } from "./Modal";
import { ProgressBar } from "./ProgressBar";

interface BenchmarkPanelProps {
  model: ModelStatus | null;
  onClose: () => void;
  onVramCalibrated: (updated: ModelStatus) => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

const PHASES = [
  { key: "loading", label: "Chargement" },
  { key: "short_pass", label: "Passe courte (Decode)" },
  { key: "long_pass", label: "Passe longue (Prefill)" },
  { key: "done", label: "Terminé" },
] as const;

function phaseProgressPct(job: BenchmarkJob | null): number {
  if (!job) return 0;
  if (job.status === "completed") return 100;
  if (job.status === "failed") return 100;
  switch (job.phase) {
    case "queued":
      return 10;
    case "loading":
      return 30;
    case "short_pass":
      return 60;
    case "long_pass":
      return 85;
    case "done":
      return 100;
    default:
      return 20;
  }
}

function DeltaPill({
  value,
  higherIsBetter = true,
}: {
  value: number | null | undefined;
  higherIsBetter?: boolean;
}) {
  if (value === null || value === undefined) return null;
  const good = higherIsBetter ? value >= 0 : value <= 0;
  const sign = value > 0 ? "+" : "";
  return (
    <span
      className={`inline-flex items-center gap-0.5 text-[11px] font-mono font-semibold px-1.5 py-0.5 rounded-md ${
        good
          ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
          : "bg-rose-500/15 text-rose-600 dark:text-rose-400"
      }`}
    >
      {value >= 0 ? (
        <TrendingUp className="w-3 h-3" />
      ) : (
        <TrendingDown className="w-3 h-3" />
      )}
      {sign}
      {value.toFixed(1)}%
    </span>
  );
}

export function BenchmarkPanel({
  model,
  onClose,
  onVramCalibrated,
  onNotify,
}: BenchmarkPanelProps) {
  const [history, setHistory] = useState<BenchmarkJob[]>([]);
  const [activeJob, setActiveJob] = useState<BenchmarkJob | null>(null);
  const [starting, setStarting] = useState(false);
  const [applyingVram, setApplyingVram] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  const modelId = model?.id ?? null;

  useEffect(() => {
    if (!modelId) {
      setHistory([]);
      setActiveJob(null);
      setError(null);
      return;
    }
    let cancelled = false;
    api
      .listModelBenchmarks(modelId)
      .then((list) => {
        if (cancelled) return;
        setHistory(list);
        const latest = list[0] ?? null;
        setActiveJob(latest);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.detail
              : "Impossible de charger l'historique des benchmarks."
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [modelId]);

  useEffect(() => {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
    if (
      !activeJob ||
      (activeJob.status !== "pending" && activeJob.status !== "running")
    ) {
      return;
    }

    const jobId = activeJob.job_id;
    pollRef.current = window.setInterval(() => {
      api
        .getBenchmarkJob(jobId)
        .then((updated) => {
          setActiveJob(updated);
          if (updated.status === "completed" || updated.status === "failed") {
            if (pollRef.current !== null) {
              window.clearInterval(pollRef.current);
              pollRef.current = null;
            }
            if (modelId) {
              api.listModelBenchmarks(modelId).then(setHistory).catch(() => {});
            }
            if (updated.status === "completed") {
              onNotify(
                "success",
                `Benchmark terminé : ${updated.decode_tokens_per_second ?? "—"} tok/s`
              );
            } else {
              onNotify("error", updated.error ?? "Benchmark échoué.");
            }
          }
        })
        .catch(() => {});
    }, 1000);

    return () => {
      if (pollRef.current !== null) {
        window.clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [activeJob?.job_id, activeJob?.status, modelId, onNotify]);

  async function handleStart() {
    if (!model) return;
    setStarting(true);
    setError(null);
    try {
      const job = await api.startBenchmark(model.id);
      setActiveJob(job);
      setHistory((prev) => [job, ...prev.filter((j) => j.job_id !== job.job_id)]);
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.detail : "Impossible de lancer le benchmark.";
      setError(msg);
      onNotify("error", msg);
    } finally {
      setStarting(false);
    }
  }

  async function handleApplyCalibratedVram(recommendedGb: number) {
    if (!model) return;
    setApplyingVram(true);
    try {
      const updated = await api.updateModel(model.id, { vram_gb: recommendedGb });
      onVramCalibrated(updated);
      onNotify(
        "success",
        `VRAM calibrée appliquée sur « ${model.id} » : ${recommendedGb.toFixed(1)} Go.`
      );
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.detail : "Échec de la mise à jour VRAM.";
      onNotify("error", msg);
    } finally {
      setApplyingVram(false);
    }
  }

  const isRunning =
    activeJob?.status === "pending" || activeJob?.status === "running";

  return (
    <Modal
      open={model !== null}
      onClose={onClose}
      title={`Benchmark & Calibration VRAM — ${model?.id ?? ""}`}
      subtitle="Passes synthétiques déterministes (aucune donnée utilisateur) + sonde GPU réelle"
      size="xl"
      footer={
        <div className="w-full flex items-center justify-between gap-3">
          <div className="text-[11px] text-slate-500">
            VRAM déclarée actuelle :{" "}
            <strong className="font-mono text-slate-700 dark:text-slate-200">
              {formatGb(model?.vram_gb)}
            </strong>
          </div>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={onClose}
              className="px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              Fermer
            </button>
            <button
              type="button"
              disabled={starting || isRunning || !model?.enabled}
              onClick={handleStart}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white cursor-pointer disabled:opacity-50"
            >
              {isRunning || starting ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Benchmark en cours…</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" />
                  <span>Lancer le benchmark</span>
                </>
              )}
            </button>
          </div>
        </div>
      }
    >
      <div className="space-y-5">
        {error && (
          <div className="flex items-start gap-2.5 p-3 rounded-xl border border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300 text-xs">
            <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {/* Active / Selected Job Progress */}
        {activeJob && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Gauge className="w-4 h-4 text-cyan-500" />
                <span className="text-xs font-semibold font-mono">{activeJob.job_id}</span>
                {activeJob.status === "completed" && (
                  <Badge tone="emerald" dot>
                    Terminé
                  </Badge>
                )}
                {activeJob.status === "failed" && (
                  <Badge tone="rose" dot>
                    Échec
                  </Badge>
                )}
                {isRunning && (
                  <Badge tone="cyan" dot pulse>
                    {activeJob.phase}
                  </Badge>
                )}
              </div>
              <span className="text-[11px] text-slate-500">
                Démarré : {formatDateTime(activeJob.started_at)}
              </span>
            </div>

            {/* Phase Stepper */}
            <div className="space-y-2">
              <ProgressBar
                value={phaseProgressPct(activeJob)}
                variant={
                  activeJob.status === "failed"
                    ? "rose"
                    : activeJob.status === "completed"
                      ? "emerald"
                      : "cyan"
                }
                size="md"
              />
              <div className="grid grid-cols-4 gap-2 text-[11px]">
                {PHASES.map((p, idx) => {
                  const order = ["queued", "loading", "short_pass", "long_pass", "done"];
                  const curIdx = order.indexOf(activeJob.phase);
                  const stepIdx = idx + 1;
                  const reached =
                    activeJob.status === "completed" || (curIdx >= stepIdx && curIdx !== -1);
                  const current = isRunning && activeJob.phase === p.key;
                  return (
                    <div
                      key={p.key}
                      className={`flex items-center gap-1.5 ${
                        current
                          ? "text-cyan-600 dark:text-cyan-400 font-semibold"
                          : reached
                            ? "text-emerald-600 dark:text-emerald-400"
                            : "text-slate-400"
                      }`}
                    >
                      {current ? (
                        <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                      ) : reached ? (
                        <CheckCircle2 className="w-3 h-3 shrink-0" />
                      ) : (
                        <span className="w-2 h-2 rounded-full bg-slate-300 dark:bg-slate-700 shrink-0" />
                      )}
                      <span className="truncate">{p.label}</span>
                    </div>
                  );
                })}
              </div>
            </div>

            {activeJob.status === "failed" && activeJob.error && (
              <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-700 dark:text-rose-300">
                {activeJob.error}
              </div>
            )}

            {/* KPI Results */}
            {activeJob.status === "completed" && (
              <>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]">
                    <div className="text-[11px] text-slate-500">Decode</div>
                    <div className="flex items-baseline gap-2 mt-1">
                      <span className="text-lg font-bold font-mono tabular-nums text-cyan-600 dark:text-cyan-400">
                        {activeJob.decode_tokens_per_second !== null &&
                        activeJob.decode_tokens_per_second !== undefined
                          ? `${activeJob.decode_tokens_per_second} tok/s`
                          : "—"}
                      </span>
                      <DeltaPill value={activeJob.delta_decode_pct} higherIsBetter />
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]">
                    <div className="text-[11px] text-slate-500">Prefill</div>
                    <div className="text-lg font-bold font-mono tabular-nums mt-1">
                      {activeJob.prefill_tokens_per_second !== null &&
                      activeJob.prefill_tokens_per_second !== undefined
                        ? `${activeJob.prefill_tokens_per_second} tok/s`
                        : "—"}
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]">
                    <div className="text-[11px] text-slate-500">Short TTFT</div>
                    <div className="flex items-baseline gap-2 mt-1">
                      <span className="text-lg font-bold font-mono tabular-nums">
                        {formatMs(activeJob.short_ttft_ms)}
                      </span>
                      <DeltaPill value={activeJob.delta_ttft_pct} higherIsBetter={false} />
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]">
                    <div className="text-[11px] text-slate-500">Long TTFT</div>
                    <div className="text-lg font-bold font-mono tabular-nums mt-1">
                      {formatMs(activeJob.long_ttft_ms)}
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]">
                    <div className="text-[11px] text-slate-500 flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-violet-500" />
                      Acceptation Speculative
                    </div>
                    <div className="text-base font-bold font-mono tabular-nums mt-1">
                      {formatPct(activeJob.speculative_acceptance_ratio)}
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]">
                    <div className="text-[11px] text-slate-500 flex items-center gap-1">
                      <Clock className="w-3 h-3 text-slate-400" />
                      Cold Start
                    </div>
                    <div className="text-base font-bold font-mono tabular-nums mt-1">
                      {activeJob.cold_start_seconds !== null &&
                      activeJob.cold_start_seconds !== undefined
                        ? `${activeJob.cold_start_seconds.toFixed(1)} s`
                        : "—"}
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523]">
                    <div className="text-[11px] text-slate-500 flex items-center gap-1">
                      <HardDrive className="w-3 h-3 text-amber-500" />
                      Pic VRAM mesuré
                    </div>
                    <div className="text-base font-bold font-mono tabular-nums mt-1">
                      {formatGb(activeJob.vram_peak_gb, 2)}
                    </div>
                  </div>

                  <div className="p-3 rounded-xl border border-emerald-500/30 bg-emerald-500/8">
                    <div className="text-[11px] text-emerald-700 dark:text-emerald-300 font-medium">
                      VRAM calibrée (+10%)
                    </div>
                    <div className="text-base font-bold font-mono tabular-nums text-emerald-700 dark:text-emerald-300 mt-1">
                      {formatGb(activeJob.recommended_vram_gb, 1)}
                    </div>
                  </div>
                </div>

                {activeJob.recommended_vram_gb !== null &&
                  activeJob.recommended_vram_gb !== undefined && (
                    <div className="flex flex-wrap items-center justify-between gap-3 p-3.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10">
                      <div className="text-xs text-emerald-900 dark:text-emerald-200">
                        Appliquer le budget VRAM calibré (
                        <strong className="font-mono">
                          {activeJob.recommended_vram_gb.toFixed(1)} Go
                        </strong>
                        ) dans <code className="font-mono">models.yaml</code> ?
                      </div>
                      <button
                        type="button"
                        disabled={applyingVram}
                        onClick={() =>
                          handleApplyCalibratedVram(activeJob.recommended_vram_gb!)
                        }
                        className="px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white cursor-pointer disabled:opacity-50"
                      >
                        {applyingVram
                          ? "Application…"
                          : `Appliquer VRAM calibrée (${activeJob.recommended_vram_gb.toFixed(1)} Go)`}
                      </button>
                    </div>
                  )}
              </>
            )}
          </div>
        )}

        {!activeJob && (
          <div className="text-center py-10 rounded-xl border border-dashed border-slate-300 dark:border-slate-700 text-slate-500 text-xs space-y-2">
            <Gauge className="w-7 h-7 mx-auto text-slate-400" />
            <p className="font-medium text-slate-700 dark:text-slate-300">
              Aucun benchmark enregistré pour ce modèle.
            </p>
            <p>
              Cliquez sur <strong>Lancer le benchmark</strong> pour mesurer Decode tok/s,
              Prefill tok/s, TTFT et calibrer la VRAM réelle.
            </p>
          </div>
        )}

        {/* History table */}
        {history.length > 0 && (
          <div className="space-y-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Historique récent ({history.length})
            </h3>
            <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 dark:bg-slate-900/70 text-slate-500 text-[11px] uppercase">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium">Date</th>
                    <th className="text-left px-3 py-2 font-medium">Statut</th>
                    <th className="text-right px-3 py-2 font-medium">Decode</th>
                    <th className="text-right px-3 py-2 font-medium">Prefill</th>
                    <th className="text-right px-3 py-2 font-medium">Short TTFT</th>
                    <th className="text-right px-3 py-2 font-medium">Pic VRAM</th>
                    <th className="text-right px-3 py-2 font-medium">Spec.</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/80">
                  {history.map((j) => (
                    <tr
                      key={j.job_id}
                      onClick={() => setActiveJob(j)}
                      className={`cursor-pointer hover:bg-slate-100/60 dark:hover:bg-slate-800/40 ${
                        activeJob?.job_id === j.job_id
                          ? "bg-cyan-500/8"
                          : ""
                      }`}
                    >
                      <td className="px-3 py-2 font-mono text-[11px] whitespace-nowrap">
                        {formatDateTime(j.started_at)}
                      </td>
                      <td className="px-3 py-2">
                        <Badge
                          tone={
                            j.status === "completed"
                              ? "emerald"
                              : j.status === "failed"
                                ? "rose"
                                : "cyan"
                          }
                        >
                          {j.status}
                        </Badge>
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums">
                        {j.decode_tokens_per_second !== null &&
                        j.decode_tokens_per_second !== undefined
                          ? `${j.decode_tokens_per_second} tok/s`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums">
                        {j.prefill_tokens_per_second !== null &&
                        j.prefill_tokens_per_second !== undefined
                          ? `${j.prefill_tokens_per_second} tok/s`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums">
                        {formatMs(j.short_ttft_ms)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums">
                        {formatGb(j.vram_peak_gb, 2)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums">
                        {formatPct(j.speculative_acceptance_ratio)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </Modal>
  );
}
