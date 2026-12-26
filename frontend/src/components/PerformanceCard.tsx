import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Download,
  FlaskConical,
  Gauge,
  History,
  Loader2,
  Square,
  TrendingDown,
  TrendingUp,
  Upload,
  Wand2,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDateTime, formatDecimal, formatGb, formatMs, formatPct } from "../lib/format";
import { labRecommendationApplied } from "../lib/advice";
import type {
  AdvicePatch,
  BenchmarkJob,
  ConfigCard,
  Experiment,
  ExperimentKind,
  ExperimentObjectiveKey,
  ExperimentRequest,
  ExperimentTrial,
  ModelAdvice,
  ModelStatus,
  TrialVerdict,
} from "../types/api";
import { Badge } from "./Badge";
import { Button } from "./Button";
import { Modal } from "./Modal";
import { ProgressBar } from "./ProgressBar";
import { SegmentedControl } from "./SegmentedControl";

type Notify = (kind: "success" | "error" | "warning" | "info", msg: string) => void;

/** Demande venue d'un constat du diagnostic (`id` change à chaque clic). */
export type PerfRequest =
  | { id: number; kind: "benchmark" }
  | { id: number; kind: "baseline" }
  | { id: number; kind: "ab"; label: string; patch: AdvicePatch };

interface PerformanceCardProps {
  model: ModelStatus;
  request: PerfRequest | null;
  /** Configuration en service : une recommandation déjà appliquée n'est plus proposée. */
  config: ModelAdvice["config"] | null;
  onOpenHistory: () => void;
  onApplyRecommendation: (patch: AdvicePatch, label: string) => void;
  onFinished: () => void;
  onNotify: Notify;
}

type Objective = "auto" | ExperimentObjectiveKey;

interface PendingExperiment {
  kind: ExperimentKind;
  title: string;
  variants: { label: string; patch: AdvicePatch }[];
}

const POLL_MS = 1500;

const OBJECTIVES: { id: Objective; label: string }[] = [
  { id: "auto", label: "Auto" },
  { id: "latency", label: "Latence" },
  { id: "decode", label: "Génération" },
  { id: "prefill", label: "Prompt" },
  { id: "throughput", label: "Débit" },
];

const OBJECTIVE_HINT: Record<Objective, string> = {
  auto: "Débit agrégé si le trafic est réellement concurrent, sinon temps de réponse d'une requête type du trafic.",
  latency: "Temps de réponse d'une requête type : prompt médian du trafic, puis génération.",
  decode: "Vitesse de génération d'un flux (tokens/s).",
  prefill: "Vitesse de traitement des longs prompts (tokens/s).",
  throughput: "Débit agrégé de tous les slots en parallèle (tokens/s).",
};

const BUDGETS = [
  { id: "4", label: "4 essais" },
  { id: "6", label: "6 essais" },
  { id: "10", label: "10 essais" },
] as const;

const BENCH_PHASES: Record<string, string> = {
  queued: "En file",
  loading: "Chargement",
  warmup: "Échauffement",
  decode: "Génération",
  prefill: "Prompt",
  concurrency: "Concurrence",
  resampling: "Seconde passe (verdict serré)",
  conversation: "Conversation (cache de prompt)",
  fidelity: "Fidélité des réponses",
  done: "Terminé",
};

const BENCH_ORDER = ["queued", "loading", "warmup", "decode", "prefill", "concurrency", "done"];

const VERDICT: Record<TrialVerdict, { label: string; tone: "ok" | "danger" | "neutral" | "info" | "warn" }> = {
  baseline: { label: "référence", tone: "info" },
  control: { label: "contrôle", tone: "info" },
  faster: { label: "plus rapide", tone: "ok" },
  slower: { label: "plus lent", tone: "danger" },
  same: { label: "équivalent", tone: "neutral" },
  failed: { label: "échec", tone: "danger" },
  skipped: { label: "non lancé", tone: "warn" },
};

function running(status: string | undefined): boolean {
  return status === "pending" || status === "running";
}

function tps(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : `${formatDecimal(value, digits, digits)} tok/s`;
}

function Kpi({
  label,
  value,
  sub,
  hint,
}: {
  label: string;
  value: string;
  sub?: React.ReactNode;
  hint?: string;
}) {
  return (
    <div className="min-w-0" title={hint}>
      <div className="text-[10.5px] text-[var(--text-muted)] truncate">{label}</div>
      <div className="text-sm font-semibold font-mono tabular-nums text-[var(--text-primary)] truncate">
        {value}
      </div>
      {sub && <div className="text-[10px] text-[var(--text-faint)] truncate">{sub}</div>}
    </div>
  );
}

function Delta({ value }: { value: number | null | undefined }) {
  if (value === null || value === undefined) return <span className="text-[var(--text-faint)]">—</span>;
  const up = value >= 0;
  const Icon = up ? TrendingUp : TrendingDown;
  return (
    <span
      className={`inline-flex items-center gap-0.5 font-mono tabular-nums ${
        Math.abs(value) < 0.05
          ? "text-[var(--text-muted)]"
          : up
            ? "text-[var(--signal-ok-text)]"
            : "text-[var(--signal-danger-text)]"
      }`}
    >
      <Icon className="w-3 h-3" />
      {value > 0 ? "+" : ""}
      {formatDecimal(value, 1, 1)} %
    </span>
  );
}

function BenchmarkSummary({ job }: { job: BenchmarkJob }) {
  const w = job.workload;
  const prefill = w?.prefill ?? [];
  const largest = prefill[prefill.length - 1];
  return (
    <div className="space-y-2.5">
      <div className="grid grid-cols-3 gap-x-3 gap-y-3">
        <Kpi
          label="Génération"
          value={tps(job.decode_tokens_per_second)}
          sub={
            job.decode_spread_pct != null
              ? `écart ${formatDecimal(job.decode_spread_pct, 1, 1)} % sur ${w?.decode_tps?.n ?? "?"} passes`
              : undefined
          }
          hint="Médiane de passes répétées d'un flux seul"
        />
        <Kpi
          label="Prompt"
          value={tps(job.prefill_tokens_per_second, 0)}
          sub={largest ? `à ${largest.tokens.toLocaleString("fr-FR")} tokens` : undefined}
          hint="Traitement d'un prompt de taille exacte, sans cache"
        />
        <Kpi
          label="Premier token"
          value={formatMs(job.short_ttft_ms)}
          sub={job.long_ttft_ms != null ? `long prompt ${formatMs(job.long_ttft_ms)}` : undefined}
        />
        <Kpi
          label={`Débit ${job.concurrency_streams ? `× ${job.concurrency_streams} flux` : "agrégé"}`}
          value={tps(job.aggregate_tokens_per_second)}
          sub={
            w?.concurrency?.per_stream_tps
              ? `${formatDecimal(w.concurrency.per_stream_tps.median, 1, 1)} tok/s par flux`
              : "un seul slot"
          }
          hint="Tous les slots sollicités en même temps"
        />
        <Kpi
          label="Acceptation draft"
          value={formatPct(job.speculative_acceptance_ratio)}
          sub={w?.speculative ? `${w.speculative.accepted}/${w.speculative.drafted} tokens` : undefined}
        />
        <Kpi
          label="Démarrage à froid"
          value={job.cold_start_seconds != null ? `${formatDecimal(job.cold_start_seconds, 1, 1)} s` : "déjà chargé"}
          sub={job.memory?.device_total_mib != null ? `GPU ${formatGb(job.memory.device_total_mib / 1024)}` : undefined}
        />
      </div>
      {(job.notes ?? []).map((n) => (
        <p key={n} className="text-[10.5px] text-[var(--signal-warn-text)]">
          {n}
        </p>
      ))}
    </div>
  );
}

function trialMetric(t: ExperimentTrial, key: "decode" | "prefill" | "aggregate"): string {
  const w = t.workload;
  if (!w) return "—";
  if (key === "decode") return w.decode_tps ? formatDecimal(w.decode_tps.median, 1, 1) : "—";
  if (key === "aggregate") return w.concurrency ? formatDecimal(w.concurrency.aggregate_tps, 1, 1) : "—";
  const last = w.prefill[w.prefill.length - 1];
  return last?.tps ? formatDecimal(last.tps.median, 0) : "—";
}

function ExperimentView({
  exp,
  config,
  onApply,
  onCancel,
  onRetryForced,
  cancelling,
}: {
  exp: Experiment;
  config: ModelAdvice["config"] | null;
  onApply: (patch: AdvicePatch, label: string) => void;
  onCancel: () => void;
  onRetryForced: () => void;
  cancelling: boolean;
}) {
  const live = running(exp.status);
  const current = exp.trials.find((t) => t.status === "running");
  const done = exp.trials.filter((t) => t.status !== "pending" && t.status !== "running").length;
  // Auto-tune et A/B : max_trials (référence + variantes) plus le contrôle final.
  const total = exp.kind === "baseline" ? exp.trials.length : exp.max_trials + 1;
  const showAggregate = exp.workload_spec.concurrency > 1;
  const showCache = exp.trials.some((t) => t.warm_cached_share != null);
  // Même seuil que le labo : 10 points sous la configuration actuelle.
  const baseCache = exp.trials[0]?.warm_cached_share;
  const busyRefusal = exp.status === "failed" && /forcez/i.test(exp.error ?? "");
  const applied =
    exp.recommendation != null && config != null && labRecommendationApplied(exp.recommendation.patch, config);

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-[11px] text-[var(--text-secondary)] min-w-0">
          <span className="font-medium text-[var(--text-primary)]">
            {exp.kind === "autotune" ? "Optimisation" : exp.kind === "ab" ? "Comparaison A/B" : "Mesure de référence"}
          </span>{" "}
          · objectif : {exp.objective.description}
          {exp.objective.cache_ratio != null && (
            <span title="Part des tokens de prompt servie par le cache dans le trafic observé : seul le reste compte dans le temps de réponse">
              {" "}· cache de prompt du trafic {formatDecimal(exp.objective.cache_ratio * 100, 0)} %
            </span>
          )}
          {(showAggregate || exp.workload_spec.concurrency_source === "traffic") && (
            <span title="Flux simultanés de la passe de concurrence">
              {" "}· {exp.workload_spec.concurrency} flux
              {exp.workload_spec.concurrency_source === "traffic" ? " (p95 du trafic)" : " (tous les slots)"}
            </span>
          )}
          {exp.drift_pct != null && (
            <span title="Écart entre la première mesure de la configuration actuelle et le contrôle final">
              {" "}· dérive {formatDecimal(exp.drift_pct, 1, 1)} %
            </span>
          )}
          {exp.fidelity_floor_pct != null && (
            <span title="Accord de deux passes de fidélité de la configuration actuelle">
              {" "}· plancher de fidélité {formatDecimal(exp.fidelity_floor_pct, 1, 1)} %
            </span>
          )}
        </div>
        {live ? (
          <Button variant="secondary" size="xs" disabled={cancelling} onClick={onCancel}>
            {cancelling ? <Loader2 className="w-3 h-3 animate-spin" /> : <Square className="w-3 h-3" />}
            <span>Annuler</span>
          </Button>
        ) : (
          <span className="text-[10.5px] font-mono text-[var(--text-faint)]">
            {formatDateTime(exp.finished_at ?? exp.started_at)}
          </span>
        )}
      </div>

      {live && (
        <div className="space-y-1.5">
          <ProgressBar value={Math.min(95, (done / Math.max(1, total)) * 100 + 4)} size="xs" />
          <p className="text-[11px] text-[var(--text-secondary)]">
            <Loader2 className="inline w-3 h-3 mr-1 animate-spin align-[-2px]" />
            {exp.phase === "reserving"
              ? "Réservation du modèle : drain des requêtes en cours…"
              : exp.phase === "restoring"
                ? "Restauration de la configuration du registre…"
                : current
                  ? `Essai ${done + 1}/${total} — ${current.label} · ${BENCH_PHASES[current.phase ?? ""] ?? current.phase ?? "…"}`
                  : "Préparation…"}
          </p>
          <p className="text-[10.5px] text-[var(--text-muted)]">
            Le modèle est réservé : ses clients reçoivent 503 et réessaient (Retry-After).
          </p>
        </div>
      )}

      {exp.status === "failed" && exp.error && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] px-3 py-2 text-[11px] text-[var(--signal-danger-text)]">
          <span className="min-w-0">{exp.error}</span>
          {busyRefusal && (
            <Button variant="danger" size="xs" onClick={onRetryForced}>
              Relancer en forçant
            </Button>
          )}
        </div>
      )}

      {exp.trials.some((t) => t.status !== "pending") && (
        <div className="overflow-x-auto rounded-md border border-[var(--border-subtle)]">
          <table className="w-full text-[11px]">
            <thead>
              <tr className="bg-[var(--bg-canvas)] text-[10.5px] text-[var(--text-muted)] border-b border-[var(--border-subtle)]">
                <th className="text-left font-medium px-2.5 py-1.5">Variante</th>
                <th className="text-left font-medium px-2 py-1.5">Verdict</th>
                <th className="text-right font-medium px-2 py-1.5" title="Écart de score sur la configuration actuelle">
                  Δ objectif
                </th>
                <th className="text-right font-medium px-2 py-1.5" title="Accord des réponses gloutonnes avec la configuration actuelle">
                  Fidélité
                </th>
                {showCache && (
                  <th className="text-right font-medium px-2 py-1.5" title="Part des tokens resservis par le cache de prompt sur les tours d'une conversation">
                    Cache
                  </th>
                )}
                <th className="text-right font-medium px-2 py-1.5">Génér. tok/s</th>
                <th className="text-right font-medium px-2 py-1.5">Prompt tok/s</th>
                {showAggregate && <th className="text-right font-medium px-2 py-1.5">Débit tok/s</th>}
                <th className="text-right font-medium px-2.5 py-1.5">VRAM</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {exp.trials
                .filter((t) => t.status !== "pending")
                .map((t) => {
                  const verdict = t.status === "running" ? null : VERDICT[t.verdict ?? "skipped"];
                  const recommended = exp.recommendation?.trial_id === t.trial_id;
                  return (
                    <tr key={t.trial_id} className={recommended ? "bg-[var(--signal-ok-soft)]" : undefined}>
                      <td className="px-2.5 py-1.5 text-[var(--text-primary)] max-w-[220px]">
                        <div className="truncate" title={t.error ?? t.label}>
                          {t.label}
                        </div>
                        {t.error && t.status !== "completed" && (
                          <div className="truncate text-[10px] text-[var(--text-muted)]" title={t.error}>
                            {t.error}
                          </div>
                        )}
                      </td>
                      <td className="px-2 py-1.5">
                        {verdict ? (
                          <Badge tone={verdict.tone}>{verdict.label}</Badge>
                        ) : (
                          <Badge tone="info" dot pulse>
                            en cours
                          </Badge>
                        )}
                      </td>
                      <td className="px-2 py-1.5 text-right" title={t.noise_pct != null ? `bruit ±${t.noise_pct} %` : undefined}>
                        {t.verdict === "baseline" ? (
                          <span className="text-[var(--text-faint)]">—</span>
                        ) : (
                          <Delta value={t.delta_pct} />
                        )}
                      </td>
                      <td className="px-2 py-1.5 text-right font-mono tabular-nums">
                        {t.fidelity_pct == null ? (
                          <span className="text-[var(--text-faint)]">—</span>
                        ) : t.alters_output ? (
                          <span title="Réponses modifiées au-delà du plancher de fidélité">
                            <Badge tone="warn">{formatDecimal(t.fidelity_pct, 0)} % · réponses modifiées</Badge>
                          </span>
                        ) : (
                          `${formatDecimal(t.fidelity_pct, 0)} %`
                        )}
                      </td>
                      {showCache && (
                        <td className="px-2 py-1.5 text-right font-mono tabular-nums">
                          {t.warm_cached_share == null ? (
                            <span className="text-[var(--text-faint)]">—</span>
                          ) : baseCache != null && t.warm_cached_share < baseCache - 0.1 ? (
                            <span title="Cache de prompt dégradé par rapport à la configuration actuelle">
                              <Badge tone="warn">{formatDecimal(t.warm_cached_share * 100, 0)} % · cache dégradé</Badge>
                            </span>
                          ) : (
                            `${formatDecimal(t.warm_cached_share * 100, 0)} %`
                          )}
                        </td>
                      )}
                      <td className="px-2 py-1.5 text-right font-mono tabular-nums">{trialMetric(t, "decode")}</td>
                      <td className="px-2 py-1.5 text-right font-mono tabular-nums">{trialMetric(t, "prefill")}</td>
                      {showAggregate && (
                        <td className="px-2 py-1.5 text-right font-mono tabular-nums">{trialMetric(t, "aggregate")}</td>
                      )}
                      <td className="px-2.5 py-1.5 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {t.memory?.device_total_mib != null
                          ? formatGb(t.memory.device_total_mib / 1024)
                          : formatGb(t.estimated_vram_gb)}
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      )}

      {exp.recommendation && !live && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--signal-ok-border)] bg-[var(--signal-ok-soft)] px-3 py-2">
          <div className="text-[11.5px] text-[var(--text-primary)] min-w-0">
            <span className="font-semibold">{exp.recommendation.label}</span>
            {exp.recommendation.gain_pct != null && (
              <span className="text-[var(--signal-ok-text)]"> · +{formatDecimal(exp.recommendation.gain_pct, 1, 1)} % mesuré</span>
            )}
            {exp.recommendation.note && (
              <div className="text-[10.5px] text-[var(--signal-warn-text)]">{exp.recommendation.note}</div>
            )}
          </div>
          {applied ? (
            <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--signal-ok-text)]">
              <Check className="w-3 h-3" />
              Appliquée — en service
            </span>
          ) : (
            <Button
              variant="primary"
              size="xs"
              onClick={() => onApply(exp.recommendation!.patch, exp.recommendation!.label)}
            >
              <Check className="w-3 h-3" />
              <span>Appliquer</span>
            </Button>
          )}
        </div>
      )}

      {exp.notes.map((n) => (
        <p key={n} className="text-[10.5px] text-[var(--text-muted)]">
          {n}
        </p>
      ))}
    </div>
  );
}

export function PerformanceCard({
  model,
  request,
  config,
  onOpenHistory,
  onApplyRecommendation,
  onFinished,
  onNotify,
}: PerformanceCardProps) {
  const [bench, setBench] = useState<BenchmarkJob | null>(null);
  // Dernière mesure réussie : reste affichée quand une mesure suivante échoue.
  const [completed, setCompleted] = useState<BenchmarkJob | null>(null);
  const [exp, setExp] = useState<Experiment | null>(null);
  const [starting, setStarting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [pending, setPending] = useState<PendingExperiment | null>(null);
  const [objective, setObjective] = useState<Objective>("auto");
  const [budget, setBudget] = useState<(typeof BUDGETS)[number]["id"]>("6");
  const [loaded, setLoaded] = useState(false);
  const [listError, setListError] = useState(false);
  const lastRequest = useRef<number | null>(null);
  const inFlight = useRef(false);
  const lastBody = useRef<ExperimentRequest | null>(null);
  const cardInput = useRef<HTMLInputElement | null>(null);

  const modelId = model.id;
  const benchId = bench?.job_id ?? null;
  const expId = exp?.experiment_id ?? null;
  const benchRunning = running(bench?.status);
  const expRunning = running(exp?.status);
  const reserved = model.reserved_by_lab === true;
  const measuring = benchRunning || expRunning || starting || reserved;

  // Dernière mesure et dernière expérience, y compris celles d'avant un
  // redémarrage. Relu quand le labo prend ou rend le modèle : une expérience
  // lancée par l'ordonnanceur apparaît alors avec sa progression.
  useEffect(() => {
    setBench(null);
    setCompleted(null);
    setExp(null);
    setLoaded(false);
  }, [modelId]);

  useEffect(() => {
    let cancelled = false;
    let failed = false;
    Promise.all([
      api.listModelBenchmarks(modelId).catch(() => {
        failed = true;
        return null;
      }),
      api.listExperiments(modelId).catch(() => {
        failed = true;
        return null;
      }),
    ]).then(([benches, exps]) => {
      if (cancelled) return;
      if (benches) {
        setBench(benches.find((b) => running(b.status)) ?? benches[0] ?? null);
        setCompleted(benches.find((b) => b.status === "completed") ?? null);
      }
      if (exps) setExp(exps[0] ?? null);
      setListError(failed);
      setLoaded(true);
    });
    return () => {
      cancelled = true;
    };
  }, [modelId, reserved]);

  // Suivi d'une mesure en cours.
  useEffect(() => {
    if (!benchRunning || !benchId) return;
    const id = benchId;
    const timer = window.setInterval(() => {
      // Une réponse lente ne doit pas croiser la suivante (toast « terminé » en double).
      if (inFlight.current) return;
      inFlight.current = true;
      api
        .getBenchmarkJob(id)
        .then((job) => {
          setBench(job);
          if (job.status === "completed") {
            setCompleted(job);
            onNotify("success", `Mesure terminée : ${tps(job.decode_tokens_per_second)} en génération.`);
            onFinished();
          } else if (job.status === "failed") {
            onNotify("error", job.error ?? "Mesure échouée.");
          }
        })
        .catch(() => {})
        .finally(() => {
          inFlight.current = false;
        });
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [benchId, benchRunning, onFinished, onNotify]);

  useEffect(() => {
    if (!expRunning || !expId) return;
    const id = expId;
    const timer = window.setInterval(() => {
      if (inFlight.current) return;
      inFlight.current = true;
      api
        .getExperiment(id)
        .then((next) => {
          setExp(next);
          if (next.status === "completed") {
            onNotify(
              "success",
              next.recommendation
                ? `Expérience terminée : « ${next.recommendation.label} » est plus rapide.`
                : "Expérience terminée : la configuration actuelle reste la meilleure."
            );
            onFinished();
          } else if (next.status === "failed") {
            onNotify(next.phase === "cancelled" ? "info" : "error", next.error ?? "Expérience échouée.");
            onFinished();
          }
        })
        .catch(() => {})
        .finally(() => {
          inFlight.current = false;
        });
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [expId, expRunning, onFinished, onNotify]);

  const startBenchmark = useCallback(async () => {
    setStarting(true);
    try {
      setBench(await api.startBenchmark(modelId));
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Impossible de lancer la mesure.");
    } finally {
      setStarting(false);
    }
  }, [modelId, onNotify]);

  const startExperiment = useCallback(
    async (body: ExperimentRequest) => {
      setStarting(true);
      lastBody.current = body;
      try {
        setExp(await api.startExperiment(modelId, body));
        setPending(null);
        onFinished();
      } catch (err) {
        onNotify("error", err instanceof ApiError ? err.detail : "Impossible de lancer l'expérience.");
      } finally {
        setStarting(false);
      }
    },
    [modelId, onFinished, onNotify]
  );

  // Clic sur l'action d'un constat du diagnostic.
  useEffect(() => {
    if (!request || request.id === lastRequest.current) return;
    lastRequest.current = request.id;
    if (request.kind === "benchmark") {
      void startBenchmark();
    } else if (request.kind === "baseline") {
      setPending({ kind: "baseline", title: "Mesure de référence", variants: [] });
    } else {
      setPending({
        kind: "ab",
        title: `Mesurer le gain : ${request.label}`,
        variants: [{ label: request.label, patch: request.patch }],
      });
    }
  }, [request, startBenchmark]);

  // Fiche exportée : configuration et mesures de CE modèle, sans chemin ni identifiant.
  async function exportCard() {
    try {
      const card = await api.getConfigCard(modelId);
      const blob = new Blob([JSON.stringify(card, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "fiche-configuration.json";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Export de la fiche impossible.");
    }
  }

  // Fiche importée : simple variante à mesurer ici, ses chiffres ne sont pas repris.
  async function tryCard(file: File | undefined) {
    if (!file) return;
    setStarting(true);
    try {
      const card = JSON.parse(await file.text()) as ConfigCard;
      setExp(await api.trialConfigCard(modelId, card));
      onFinished();
    } catch (err) {
      onNotify(
        "error",
        err instanceof ApiError
          ? err.detail
          : err instanceof SyntaxError
            ? "Ce fichier n'est pas une fiche JSON valide."
            : "Impossible d'essayer la fiche."
      );
    } finally {
      setStarting(false);
    }
  }

  async function cancel() {
    if (!exp) return;
    setCancelling(true);
    try {
      setExp(await api.cancelExperiment(exp.experiment_id));
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Annulation refusée.");
    } finally {
      setCancelling(false);
    }
  }

  function confirmPending() {
    if (!pending) return;
    void startExperiment({
      kind: pending.kind,
      variants: pending.variants,
      objective,
      max_trials: pending.kind === "autotune" ? Number(budget) : undefined,
    });
  }

  const lastBench = completed;
  const failedBench = bench?.status === "failed" ? bench : null;
  const showExp = exp && (expRunning || !bench || exp.started_at > (bench.started_at ?? ""));
  const estimate = useMemo(() => {
    if (!pending) return 0;
    // Contrôle final compris : la configuration actuelle est remesurée en dernier.
    if (pending.kind === "baseline") return 1;
    return (pending.kind === "autotune" ? Number(budget) : 1 + pending.variants.length) + 1;
  }, [pending, budget]);

  return (
    <section
      id="performance"
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]"
    >
      <header className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-[var(--border-subtle)]">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
          Performance
        </h2>
        <div className="flex flex-wrap items-center gap-1.5">
          {benchRunning && (
            <Badge tone="info" dot pulse>
              {BENCH_PHASES[bench?.phase ?? ""] ?? bench?.phase}
            </Badge>
          )}
          <Button
            variant={lastBench ? "secondary" : "primary"}
            size="xs"
            disabled={measuring || !model.enabled}
            onClick={() => void startBenchmark()}
            title="Charge déterministe sur la configuration servie, sans couper le service"
          >
            {starting && !pending ? <Loader2 className="w-3 h-3 animate-spin" /> : <Gauge className="w-3 h-3" />}
            <span>Mesurer</span>
          </Button>
          <Button
            variant="secondary"
            size="xs"
            disabled={measuring || !model.enabled}
            onClick={() =>
              setPending({ kind: "autotune", title: `Optimiser ${model.id}`, variants: [] })
            }
            title="Cherche la configuration llama.cpp la plus rapide, essai par essai"
          >
            <Wand2 className="w-3 h-3" />
            <span>Optimiser</span>
          </Button>
          <Button
            variant="ghost"
            size="xs"
            disabled={measuring}
            onClick={() => void exportCard()}
            title="Exporter la fiche : configuration et mesures de ce modèle, sans chemin ni identifiant"
          >
            <Download className="w-3 h-3" />
            <span>Exporter la fiche</span>
          </Button>
          <Button
            variant="ghost"
            size="xs"
            disabled={measuring || !model.enabled}
            onClick={() => cardInput.current?.click()}
            title="Mesurer ici la configuration d'une fiche : ses chiffres ne sont pas repris"
          >
            <Upload className="w-3 h-3" />
            <span>Essayer une fiche</span>
          </Button>
          <input
            ref={cardInput}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={(e) => {
              void tryCard(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <Button variant="ghost" size="xs" onClick={onOpenHistory} title="Historique et calibration VRAM">
            <History className="w-3 h-3" />
          </Button>
        </div>
      </header>

      <div className="px-4 py-3 space-y-4">
        {benchRunning && bench && (
          <div className="space-y-1.5">
            <ProgressBar
              value={Math.max(8, (BENCH_ORDER.indexOf(bench.phase) / (BENCH_ORDER.length - 1)) * 100)}
              size="xs"
            />
            <p className="text-[11px] text-[var(--text-secondary)]">
              {bench.phase === "loading"
                ? "Chargement du modèle (démarrage à froid mesuré)…"
                : "Charge synthétique en cours — le modèle continue de servir ses clients."}
            </p>
          </div>
        )}

        {failedBench && (
          <p className="rounded-md border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] px-3 py-2 text-[11px] text-[var(--signal-danger-text)]">
            Dernière mesure échouée ({formatDateTime(failedBench.finished_at ?? failedBench.started_at)}) :{" "}
            {failedBench.error ?? "erreur inconnue."}
          </p>
        )}

        {lastBench && !benchRunning && (
          <div className="space-y-1.5">
            <BenchmarkSummary job={lastBench} />
            <p className="text-[10px] text-[var(--text-faint)]">
              Mesuré le {formatDateTime(lastBench.finished_at ?? lastBench.started_at)}
              {lastBench.delta_decode_pct != null && (
                <>
                  {" "}· génération <Delta value={lastBench.delta_decode_pct} /> sur la mesure précédente
                </>
              )}
            </p>
          </div>
        )}

        {!loaded && (
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            Lecture des mesures…
          </div>
        )}

        {loaded && listError && (
          <p className="text-[11px] text-[var(--signal-warn-text)]">
            Historique des mesures indisponible pour l&apos;instant.
          </p>
        )}

        {loaded && !listError && !lastBench && !failedBench && !benchRunning && !exp && (
          <div className="flex items-start gap-2.5 text-xs text-[var(--text-secondary)]">
            <Gauge className="w-4 h-4 mt-px shrink-0 text-[var(--text-faint)]" />
            <p className="leading-relaxed">
              Pas encore de mesure. <strong className="text-[var(--text-primary)]">Mesurer</strong> exécute une
              charge déterministe (génération, prompts à la taille du trafic, tous les slots) sans couper le
              service. <strong className="text-[var(--text-primary)]">Optimiser</strong> compare des réglages
              llama.cpp en exclusivité et propose le plus rapide.
            </p>
          </div>
        )}

        {exp && showExp && (
          <div className={lastBench || failedBench ? "pt-3 border-t border-[var(--border-subtle)]" : undefined}>
            <ExperimentView
              exp={exp}
              config={config}
              cancelling={cancelling}
              onCancel={() => void cancel()}
              onApply={onApplyRecommendation}
              onRetryForced={() => {
                if (lastBody.current) void startExperiment({ ...lastBody.current, force: true });
                else void startExperiment({ kind: exp.kind, objective: exp.objective.key, force: true });
              }}
            />
          </div>
        )}
      </div>

      <Modal
        open={pending !== null}
        onClose={() => setPending(null)}
        title={pending?.title ?? ""}
        subtitle="Labo de performance — mesure en exclusivité"
        size="md"
        footer={
          <>
            <Button variant="secondary" onClick={() => setPending(null)}>
              Annuler
            </Button>
            <Button variant="primary" disabled={starting} onClick={confirmPending}>
              {starting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FlaskConical className="w-3.5 h-3.5" />}
              <span>Lancer</span>
            </Button>
          </>
        }
      >
        <div className="space-y-3.5 text-xs text-[var(--text-secondary)]">
          <ul className="space-y-1.5 leading-relaxed list-disc pl-4">
            <li>
              Le modèle est <strong className="text-[var(--text-primary)]">réservé</strong> pendant la mesure : les
              requêtes en cours se terminent, les nouvelles reçoivent 503 avec Retry-After.
            </li>
            <li>
              Chaque essai relance llama-server avec sa variante, mesure la même charge, puis décharge.{" "}
              {estimate} essai{estimate > 1 ? "s" : ""}, comptez une à deux minutes chacun plus le chargement.
            </li>
            <li>
              Une variante ne gagne que si son gain dépasse le bruit mesuré (3 % au moins). Rien n&apos;est
              appliqué sans votre confirmation ; la configuration du registre est rechargée à la fin.
            </li>
          </ul>
          <div className="space-y-1.5">
            <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Objectif
            </div>
            <SegmentedControl options={OBJECTIVES} value={objective} onChange={setObjective} />
            <p className="text-[10.5px] text-[var(--text-muted)]">{OBJECTIVE_HINT[objective]}</p>
          </div>
          {pending?.kind === "autotune" && (
            <div className="space-y-1.5">
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Budget
              </div>
              <SegmentedControl options={BUDGETS} value={budget} onChange={setBudget} />
              <p className="text-[10.5px] text-[var(--text-muted)]">
                Speculative, experts MoE, cache KV, Flash Attention, batch, threads et slots, du levier le plus
                prometteur au moins prometteur.
              </p>
            </div>
          )}
        </div>
      </Modal>
    </section>
  );
}
