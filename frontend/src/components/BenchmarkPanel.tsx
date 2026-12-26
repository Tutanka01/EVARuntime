import { useEffect, useState } from "react";
import {
  Play,
  Gauge,
  CheckCircle2,
  XCircle,
  Loader2,
  TrendingUp,
  TrendingDown,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDateTime, formatDecimal, formatGb, formatMs, formatPct } from "../lib/format";
import type { BenchmarkJob, ModelStatus } from "../types/api";
import { Badge } from "./Badge";
import { Button } from "./Button";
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
  { key: "warmup", label: "Échauffement" },
  { key: "decode", label: "Génération" },
  { key: "prefill", label: "Prompt" },
  { key: "concurrency", label: "Concurrence" },
  { key: "done", label: "Terminé" },
] as const;

const PHASE_ORDER = ["queued", ...PHASES.map((p) => p.key)];

const PHASE_LABEL: Record<string, string> = {
  queued: "En file",
  resampling: "Seconde passe",
  conversation: "Conversation",
  fidelity: "Fidélité",
  ...Object.fromEntries(PHASES.map((p) => [p.key, p.label])),
};

const STATUS_LABEL: Record<string, string> = {
  pending: "En file",
  running: "En cours",
  completed: "Terminé",
  failed: "Échec",
};

function isLive(job: BenchmarkJob | null | undefined): boolean {
  return job?.status === "pending" || job?.status === "running";
}

function phaseProgressPct(job: BenchmarkJob | null): number {
  if (!job) return 0;
  if (job.status === "completed" || job.status === "failed") return 100;
  const idx = PHASE_ORDER.indexOf(job.phase);
  return idx < 0 ? 10 : Math.max(8, (idx / (PHASE_ORDER.length - 1)) * 100);
}

function DeltaTag({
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
      className={`inline-flex items-center gap-0.5 text-[10px] font-mono font-medium px-1.5 py-0.5 rounded-[4px] border ${
        good
          ? "bg-[var(--signal-ok-soft)] text-[var(--signal-ok-text)] border-[var(--signal-ok-border)]"
          : "bg-[var(--signal-danger-soft)] text-[var(--signal-danger-text)] border-[var(--signal-danger-border)]"
      }`}
    >
      {value >= 0 ? (
        <TrendingUp className="w-2.5 h-2.5" />
      ) : (
        <TrendingDown className="w-2.5 h-2.5" />
      )}
      {sign}
      {formatDecimal(value, 1, 1)} %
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
  const [loadingHistory, setLoadingHistory] = useState(false);
  // Mesure suivie, distincte de celle affichée : consulter une ligne de
  // l'historique ne doit pas interrompre le suivi d'une mesure en cours.
  const [runningId, setRunningId] = useState<string | null>(null);

  const modelId = model?.id ?? null;

  useEffect(() => {
    setHistory([]);
    setActiveJob(null);
    setRunningId(null);
    setError(null);
    if (!modelId) return;
    let cancelled = false;
    setLoadingHistory(true);
    api
      .listModelBenchmarks(modelId)
      .then((list) => {
        if (cancelled) return;
        setHistory(list);
        setActiveJob(list[0] ?? null);
        setRunningId(list.find(isLive)?.job_id ?? null);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.detail
              : "Impossible de charger l'historique des benchmarks."
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingHistory(false);
      });
    return () => {
      cancelled = true;
    };
  }, [modelId]);

  useEffect(() => {
    if (!runningId) return;
    const jobId = runningId;
    let inFlight = false;
    const timer = window.setInterval(() => {
      if (inFlight) return;
      inFlight = true;
      api
        .getBenchmarkJob(jobId)
        .then((updated) => {
          setHistory((prev) => prev.map((j) => (j.job_id === updated.job_id ? updated : j)));
          setActiveJob((prev) => (prev?.job_id === updated.job_id ? updated : prev));
          if (updated.status === "completed" || updated.status === "failed") {
            setRunningId(null);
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
        .catch(() => {})
        .finally(() => {
          inFlight = false;
        });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [runningId, modelId, onNotify]);

  async function handleStart() {
    if (!model) return;
    setStarting(true);
    setError(null);
    try {
      const job = await api.startBenchmark(model.id);
      setActiveJob(job);
      setRunningId(job.job_id);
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
        `VRAM calibrée appliquée sur « ${model.id} » : ${formatDecimal(recommendedGb, 1, 1)} Go.`
      );
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.detail : "Échec de la mise à jour VRAM.";
      onNotify("error", msg);
    } finally {
      setApplyingVram(false);
    }
  }

  // Bouton « Lancer » : bloqué tant qu'une mesure est suivie, quelle que soit
  // la ligne affichée. Étapes animées : seulement pour la mesure affichée.
  const isRunning = runningId !== null;
  const activeLive = isLive(activeJob);

  return (
    <Modal
      open={model !== null}
      onClose={onClose}
      title={`Benchmark & Calibration — ${model?.id ?? ""}`}
      subtitle="Charge synthétique déterministe (aucune donnée utilisateur), répétée, + sonde GPU réelle"
      size="xl"
      footer={
        <div className="w-full flex items-center justify-between gap-3">
          <div className="text-[11px] text-[var(--text-muted)]">
            VRAM déclarée :{" "}
            <strong className="font-mono text-[var(--text-primary)]">
              {formatGb(model?.vram_gb)}
            </strong>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="secondary" onClick={onClose}>
              Fermer
            </Button>
            <Button
              variant="primary"
              disabled={starting || isRunning || !model?.enabled}
              onClick={handleStart}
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
            </Button>
          </div>
        </div>
      }
    >
      <div className="space-y-4">
        {error && (
          <div className="flex items-start gap-2 p-3 rounded-lg border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] text-[var(--signal-danger-text)] text-xs">
            <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        {/* Active / Selected Job */}
        {activeJob && (
          <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] overflow-hidden">
            {/* Header + Phase Stepper */}
            <div className="p-4 space-y-3 border-b border-[var(--border-subtle)]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono font-medium text-[var(--text-primary)]">
                    {activeJob.job_id}
                  </span>
                  {activeJob.status === "completed" && (
                    <Badge tone="ok" dot>
                      Terminé
                    </Badge>
                  )}
                  {activeJob.status === "failed" && (
                    <Badge tone="danger" dot>
                      Échec
                    </Badge>
                  )}
                  {activeLive && (
                    <Badge tone="info" dot pulse>
                      {PHASE_LABEL[activeJob.phase] ?? activeJob.phase}
                    </Badge>
                  )}
                </div>
                <span className="text-[11px] font-mono text-[var(--text-muted)]">
                  {formatDateTime(activeJob.started_at)}
                </span>
              </div>

              <ProgressBar
                value={phaseProgressPct(activeJob)}
                variant={
                  activeJob.status === "failed"
                    ? "danger"
                    : activeJob.status === "completed"
                      ? "ok"
                      : "accent"
                }
                size="xs"
              />

              <div className="grid grid-cols-3 md:grid-cols-6 gap-2 text-[11px]">
                {PHASES.map((p, idx) => {
                  const curIdx = PHASE_ORDER.indexOf(activeJob.phase);
                  const stepIdx = idx + 1;
                  const reached =
                    activeJob.status === "completed" ||
                    (curIdx >= stepIdx && curIdx !== -1);
                  const current = activeLive && activeJob.phase === p.key;
                  return (
                    <div
                      key={p.key}
                      className={`flex items-center gap-1.5 ${
                        current
                          ? "text-[var(--text-primary)] font-medium"
                          : reached
                            ? "text-[var(--signal-ok-text)]"
                            : "text-[var(--text-faint)]"
                      }`}
                    >
                      {current ? (
                        <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                      ) : reached ? (
                        <CheckCircle2 className="w-3 h-3 shrink-0" />
                      ) : (
                        <span className="w-1.5 h-1.5 rounded-full bg-[var(--border-strong)] shrink-0" />
                      )}
                      <span className="truncate">{p.label}</span>
                    </div>
                  );
                })}
              </div>
            </div>

            {activeJob.status === "failed" && activeJob.error && (
              <div className="p-3.5 text-xs text-[var(--signal-danger-text)] bg-[var(--signal-danger-soft)]">
                {activeJob.error}
              </div>
            )}

            {/* Unified 4x2 KPI Results Grid */}
            {activeJob.status === "completed" && (
              <>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-px bg-[var(--border-subtle)]">
                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] text-[var(--text-muted)]">Génération</div>
                    <div className="flex items-baseline gap-2 mt-1 flex-wrap">
                      <span className="text-base font-semibold font-mono tabular-nums text-[var(--text-primary)]">
                        {activeJob.decode_tokens_per_second !== null &&
                        activeJob.decode_tokens_per_second !== undefined
                          ? `${activeJob.decode_tokens_per_second} tok/s`
                          : "—"}
                      </span>
                      <DeltaTag value={activeJob.delta_decode_pct} higherIsBetter />
                    </div>
                  </div>

                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] text-[var(--text-muted)]">Prompt</div>
                    <div className="text-base font-semibold font-mono tabular-nums text-[var(--text-primary)] mt-1">
                      {activeJob.prefill_tokens_per_second !== null &&
                      activeJob.prefill_tokens_per_second !== undefined
                        ? `${activeJob.prefill_tokens_per_second} tok/s`
                        : "—"}
                    </div>
                  </div>

                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] text-[var(--text-muted)]">Premier token (court)</div>
                    <div className="flex items-baseline gap-2 mt-1 flex-wrap">
                      <span className="text-base font-semibold font-mono tabular-nums text-[var(--text-primary)]">
                        {formatMs(activeJob.short_ttft_ms)}
                      </span>
                      <DeltaTag value={activeJob.delta_ttft_pct} higherIsBetter={false} />
                    </div>
                  </div>

                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] text-[var(--text-muted)]">Premier token (long)</div>
                    <div className="text-base font-semibold font-mono tabular-nums text-[var(--text-primary)] mt-1">
                      {formatMs(activeJob.long_ttft_ms)}
                    </div>
                  </div>

                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Acceptation draft
                    </div>
                    <div className="text-sm font-semibold font-mono tabular-nums text-[var(--text-primary)] mt-1">
                      {formatPct(activeJob.speculative_acceptance_ratio)}
                    </div>
                  </div>

                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] text-[var(--text-muted)]">Démarrage à froid</div>
                    <div className="text-sm font-semibold font-mono tabular-nums text-[var(--text-primary)] mt-1">
                      {activeJob.cold_start_seconds !== null &&
                      activeJob.cold_start_seconds !== undefined
                        ? `${formatDecimal(activeJob.cold_start_seconds, 1, 1)} s`
                        : "déjà chargé"}
                    </div>
                  </div>

                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Pic VRAM mesuré
                    </div>
                    <div className="text-sm font-semibold font-mono tabular-nums text-[var(--text-primary)] mt-1">
                      {formatGb(activeJob.vram_peak_gb, 2)}
                    </div>
                  </div>

                  <div className="p-3.5 bg-[var(--bg-surface)]">
                    <div className="text-[11px] font-medium text-[var(--signal-ok-text)]">
                      VRAM calibrée (+10%)
                    </div>
                    <div className="text-sm font-semibold font-mono tabular-nums text-[var(--signal-ok-text)] mt-1">
                      {formatGb(activeJob.recommended_vram_gb, 1)}
                    </div>
                  </div>
                </div>

                {((activeJob.notes ?? []).length > 0 ||
                  activeJob.aggregate_tokens_per_second != null) && (
                  <div className="px-4 py-2.5 border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] space-y-1 text-[11px]">
                    {activeJob.aggregate_tokens_per_second != null && (
                      <p className="text-[var(--text-secondary)]">
                        Débit agrégé sur {activeJob.concurrency_streams ?? "?"} flux simultanés :{" "}
                        <strong className="font-mono text-[var(--text-primary)]">
                          {activeJob.aggregate_tokens_per_second} tok/s
                        </strong>
                        {activeJob.decode_spread_pct != null &&
                          ` · écart entre passes de génération ${formatDecimal(activeJob.decode_spread_pct, 1, 1)} %`}
                      </p>
                    )}
                    {(activeJob.notes ?? []).map((n) => (
                      <p key={n} className="text-[var(--signal-warn-text)]">
                        {n}
                      </p>
                    ))}
                  </div>
                )}

                {activeJob.recommended_vram_gb !== null &&
                  activeJob.recommended_vram_gb !== undefined &&
                  // Déjà la valeur déclarée : rien à appliquer.
                  Math.abs(activeJob.recommended_vram_gb - (model?.vram_gb ?? 0)) >= 0.05 && (
                    <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
                      <div className="text-xs text-[var(--text-secondary)]">
                        Appliquer le budget VRAM calibré (
                        <strong className="font-mono text-[var(--text-primary)]">
                          {formatDecimal(activeJob.recommended_vram_gb, 1, 1)} Go
                        </strong>
                        ) dans <code className="font-mono">models.yaml</code> ?
                        <p className="mt-0.5 text-[10.5px] text-[var(--text-muted)]">
                          Pic mesuré sur toute la mémoire GPU : si d&apos;autres modèles étaient
                          chargés pendant la mesure, ils y sont comptés.
                        </p>
                      </div>
                      <Button
                        variant="primary"
                        size="xs"
                        disabled={applyingVram}
                        onClick={() =>
                          handleApplyCalibratedVram(activeJob.recommended_vram_gb!)
                        }
                      >
                        {applyingVram
                          ? "Application…"
                          : `Appliquer (${formatDecimal(activeJob.recommended_vram_gb, 1, 1)} Go)`}
                      </Button>
                    </div>
                  )}
              </>
            )}
          </div>
        )}

        {loadingHistory && !activeJob && (
          <div className="flex items-center justify-center gap-2 py-10 text-xs text-[var(--text-muted)]">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            Lecture de l&apos;historique…
          </div>
        )}

        {!activeJob && !loadingHistory && !error && (
          <div className="text-center py-10 rounded-lg border border-dashed border-[var(--border-strong)] text-[var(--text-muted)] text-xs space-y-1.5">
            <Gauge className="w-5 h-5 mx-auto text-[var(--text-faint)]" />
            <p className="font-medium text-[var(--text-primary)]">
              Aucun benchmark enregistré pour ce modèle.
            </p>
            <p>
              Lancez un benchmark pour mesurer la génération, le prompt, le premier token, le
              débit sur tous les slots et calibrer la VRAM réelle.
            </p>
          </div>
        )}

        {/* History table */}
        {history.length > 0 && (
          <div className="space-y-2">
            <div className="text-[11px] font-medium text-[var(--text-muted)]">
              Historique récent ({history.length})
            </div>
            <div className="overflow-x-auto rounded-lg border border-[var(--border-subtle)]">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                    <th className="text-left px-3 py-2">Date</th>
                    <th className="text-left px-3 py-2">Statut</th>
                    <th className="text-right px-3 py-2">Génération</th>
                    <th className="text-right px-3 py-2">Prompt</th>
                    <th className="text-right px-3 py-2">1er token</th>
                    <th className="text-right px-3 py-2">Débit agrégé</th>
                    <th className="text-right px-3 py-2">Pic VRAM</th>
                    <th className="text-right px-3 py-2">Spec.</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {history.map((j) => (
                    <tr
                      key={j.job_id}
                      onClick={() => setActiveJob(j)}
                      className={`cursor-pointer transition-colors hover:bg-[var(--bg-subtle)] ${
                        activeJob?.job_id === j.job_id ? "bg-[var(--bg-subtle)]" : ""
                      }`}
                    >
                      <td className="px-3 py-2 font-mono text-[11px] whitespace-nowrap text-[var(--text-secondary)]">
                        {formatDateTime(j.started_at)}
                      </td>
                      <td className="px-3 py-2">
                        <Badge
                          tone={
                            j.status === "completed"
                              ? "ok"
                              : j.status === "failed"
                                ? "danger"
                                : "info"
                          }
                          dot
                          pulse={isLive(j)}
                        >
                          {STATUS_LABEL[j.status] ?? j.status}
                        </Badge>
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums font-medium">
                        {j.decode_tokens_per_second !== null &&
                        j.decode_tokens_per_second !== undefined
                          ? `${j.decode_tokens_per_second} tok/s`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {j.prefill_tokens_per_second !== null &&
                        j.prefill_tokens_per_second !== undefined
                          ? `${j.prefill_tokens_per_second} tok/s`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {formatMs(j.short_ttft_ms)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {j.aggregate_tokens_per_second != null
                          ? `${j.aggregate_tokens_per_second} tok/s`
                          : "—"}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {formatGb(j.vram_peak_gb, 2)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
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
