import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  Eye,
  Loader2,
  Search,
  XCircle,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDecimal, formatGb } from "../lib/format";
import type { HubProjector, HubPullJob, HubResolveResponse, HubVariant, HubVision } from "../types/api";
import { Badge, TechTag } from "./Badge";
import { Button } from "./Button";
import { Field, Input, Select } from "./Field";
import { Modal } from "./Modal";
import { ProgressBar } from "./ProgressBar";
import { Switch } from "./Switch";

interface HubPullDialogProps {
  open: boolean;
  onClose: () => void;
  onRegistered: () => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

const GIB = 1024 ** 3;
const POLL_MS = 1000;
const CTX_CHOICES = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

const PHASE_LABELS: Record<HubPullJob["phase"], string> = {
  queued: "En file",
  license: "Acceptation de la licence",
  downloading: "Téléchargement et vérification SHA-256",
  registering: "Enregistrement (désactivé)",
  done: "Terminé",
};

/**
 * Même formule que `hub.Sizing.estimate_gb` côté gateway, qui revalide au lancement.
 * `extraBytes` : le projecteur multimodal, chargé en mémoire GPU avec les poids.
 */
function estimateGb(info: HubResolveResponse, variant: HubVariant, ctx: number, extraBytes = 0): number {
  const kv = info.kv_bytes_per_token;
  if (!kv) {
    if (!extraBytes) return variant.estimated_gb;
    // `hub.rough_estimate_gb` : (poids × 1,1 + 1 Gio) × 1,2.
    return Math.ceil((((variant.size_bytes + extraBytes) * 1.1 + GIB) * 1.2) / GIB * 10) / 10;
  }
  const total =
    (variant.size_bytes + extraBytes + kv * ctx + info.runtime_overhead_bytes) * (1 + info.safety_margin);
  return Math.ceil((total / GIB) * 10) / 10;
}

/** Même choix que `hub.recommend_variant` : la plus fidèle qui tient, F16/BF16 en dernier recours. */
function recommend(info: HubResolveResponse, ctx: number, extraBytes = 0): HubVariant | null {
  const quantized = info.variants.filter((v) => !v.unquantized);
  const candidates = quantized.length > 0 ? quantized : info.variants;
  const fitting = candidates.filter((v) => estimateGb(info, v, ctx, extraBytes) <= info.budget_gb);
  if (fitting.length === 0) return null;
  return fitting.reduce((best, v) => (v.size_bytes > best.size_bytes ? v : best));
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes)) return "—";
  if (bytes >= GIB) return `${formatDecimal(bytes / GIB, 2, 2)} Gio`;
  return `${formatDecimal(bytes / 1024 ** 2, 1, 1)} Mio`;
}

function formatTokens(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return new Intl.NumberFormat("fr-FR").format(value);
}

function formatEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}

function isActive(job: HubPullJob | null): boolean {
  return job !== null && (job.status === "pending" || job.status === "running");
}

export function HubPullDialog({ open, onClose, onRegistered, onNotify }: HubPullDialogProps) {
  const [reference, setReference] = useState("");
  const [resolving, setResolving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [candidates, setCandidates] = useState<string[]>([]);
  const [info, setInfo] = useState<HubResolveResponse | null>(null);
  const [ctx, setCtx] = useState(8192);
  const [selected, setSelected] = useState<string | null>(null);
  const [accepted, setAccepted] = useState(false);
  const [starting, setStarting] = useState(false);
  const [job, setJob] = useState<HubPullJob | null>(null);
  const [rate, setRate] = useState<number | null>(null);
  const [enabling, setEnabling] = useState(false);
  const [vision, setVision] = useState(false);
  const [projector, setProjector] = useState<string | null>(null);
  const sample = useRef<{ t: number; bytes: number } | null>(null);
  const notified = useRef<string | null>(null);

  // À l'ouverture : reprendre l'affichage d'un téléchargement encore en cours.
  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    api
      .listHubPulls()
      .then((jobs) => {
        if (cancelled) return;
        const running = jobs.find((j) => isActive(j));
        if (running) setJob(running);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [open]);

  // Suivi du job : octets sur disque, débit lissé, fin. Continue fenêtre fermée
  // (la fenêtre l'annonce) : la fin est notifiée et le modèle apparaît aussitôt.
  useEffect(() => {
    if (!job || !isActive(job)) return;
    const timer = window.setInterval(async () => {
      try {
        const next = await api.getHubPull(job.job_id);
        const now = performance.now();
        const prev = sample.current;
        if (prev && next.downloaded_bytes >= prev.bytes && now > prev.t) {
          const instant = ((next.downloaded_bytes - prev.bytes) / (now - prev.t)) * 1000;
          setRate((r) => (r === null ? instant : r * 0.7 + instant * 0.3));
        }
        sample.current = { t: now, bytes: next.downloaded_bytes };
        setJob(next);
      } catch {
        // passager : le prochain tick réessaie
      }
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [job]);

  // Notifier une seule fois la fin d'un job.
  useEffect(() => {
    if (!job || isActive(job) || notified.current === job.job_id) return;
    notified.current = job.job_id;
    if (job.status === "completed") {
      onNotify("success", `${job.model_id} téléchargé, vérifié et enregistré (désactivé).`);
      onRegistered();
    } else if (job.status === "failed") {
      onNotify("error", job.error ?? `Échec du téléchargement de ${job.model_id}.`);
    }
  }, [job, onNotify, onRegistered]);

  const current = info?.variants.find((v) => v.label === selected) ?? null;
  const chosenProjector = info?.vision.projectors.find((p) => p.label === projector) ?? null;
  // La vision ne s'applique pas à une entrée revue du catalogue : elle fixe son contenu.
  const visionOn = vision && info !== null && info.vision.available && !current?.catalogued;
  const projectorBytes = visionOn && chosenProjector ? chosenProjector.size_bytes : 0;
  const recommended = useMemo(
    () => (info ? recommend(info, ctx, projectorBytes) : null),
    [info, ctx, projectorBytes],
  );
  const ctxChoices = useMemo(() => {
    const limit = info?.context_length ?? 131072;
    const choices = CTX_CHOICES.filter((c) => c <= limit);
    if (info?.context_length && !choices.includes(info.context_length)) {
      choices.push(info.context_length);
    }
    return choices.length > 0 ? choices : [ctx];
  }, [info, ctx]);
  const currentEstimate = info && current ? estimateGb(info, current, ctx, projectorBytes) : null;

  function reset() {
    setInfo(null);
    setSelected(null);
    setAccepted(false);
    setVision(false);
    setProjector(null);
    setError(null);
    setCandidates([]);
    setJob(null);
    setRate(null);
    sample.current = null;
  }

  async function resolve(ref: string) {
    const trimmed = ref.trim();
    if (!trimmed) return;
    setResolving(true);
    setError(null);
    setCandidates([]);
    setInfo(null);
    try {
      const result = await api.resolveHubModel(trimmed);
      setInfo(result);
      setCtx(result.ctx_size);
      setSelected(result.recommended ?? result.default_variant);
      setAccepted(false);
      setVision(result.vision.default_enabled);
      setProjector(result.vision.recommended ?? null);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.detail);
        const body = err.body as { candidates?: unknown } | null;
        if (body && Array.isArray(body.candidates)) {
          setCandidates(body.candidates.filter((c): c is string => typeof c === "string"));
        }
      } else {
        setError("Hugging Face injoignable depuis la gateway.");
      }
    } finally {
      setResolving(false);
    }
  }

  function changeCtx(value: number) {
    setCtx(value);
    if (info) {
      const best = recommend(info, value, projectorBytes);
      if (best) setSelected(best.label);
    }
  }

  function changeVision(on: boolean) {
    setVision(on);
    if (info) {
      const extra = on && chosenProjector ? chosenProjector.size_bytes : 0;
      const best = recommend(info, ctx, extra);
      if (best) setSelected(best.label);
    }
  }

  async function startPull() {
    if (!info || !current) return;
    setStarting(true);
    setError(null);
    try {
      const started = await api.startHubPull({
        reference: `${info.repo_id}:${current.label}`,
        revision: info.revision,
        ctx_size: ctx,
        accept_license: accepted,
        vision: visionOn,
        projector: visionOn ? projector : null,
      });
      sample.current = null;
      setRate(null);
      setJob(started);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Impossible de lancer le téléchargement.");
    } finally {
      setStarting(false);
    }
  }

  async function cancelPull() {
    if (!job) return;
    try {
      setJob(await api.cancelHubPull(job.job_id));
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Annulation impossible.");
    }
  }

  async function enableNow() {
    if (!job) return;
    setEnabling(true);
    try {
      await api.updateModel(job.model_id, { enabled: true });
      onNotify("success", `${job.model_id} activé : il sera chargé à la première requête.`);
      onRegistered();
      reset();
      onClose();
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Activation impossible.");
    } finally {
      setEnabling(false);
    }
  }

  // Un résultat terminé n'est montré qu'une fois : rouverte, la fenêtre repart de zéro.
  function close() {
    if (job && !isActive(job)) reset();
    onClose();
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    resolve(reference);
  }

  const licenseOk = !info?.license.acceptance_required || accepted;
  const canDownload =
    info !== null &&
    current !== null &&
    currentEstimate !== null &&
    currentEstimate <= info.budget_gb &&
    !current.registered &&
    !info.download_problem &&
    licenseOk &&
    !starting;

  const footer = job ? (
    isActive(job) ? (
      <Button variant="danger" onClick={cancelPull} disabled={job.cancel_requested}>
        {job.cancel_requested ? "Annulation…" : "Annuler le téléchargement"}
      </Button>
    ) : job.status === "completed" ? (
      <>
        <Button variant="secondary" onClick={close}>
          Fermer
        </Button>
        <Button variant="primary" onClick={enableNow} disabled={enabling}>
          {enabling ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
          <span>Activer {job.model_id}</span>
        </Button>
      </>
    ) : (
      <Button variant="secondary" onClick={() => setJob(null)}>
        Revenir à l&apos;estimation
      </Button>
    )
  ) : (
    <>
      <Button variant="secondary" onClick={close}>
        Fermer
      </Button>
      <Button variant="primary" onClick={startPull} disabled={!canDownload}>
        {starting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Download className="w-3.5 h-3.5" />}
        <span>{current ? `Télécharger ${current.label}${visionOn ? " + vision" : ""}` : "Télécharger"}</span>
      </Button>
    </>
  );

  return (
    <Modal
      open={open}
      onClose={close}
      title="Télécharger depuis Hugging Face"
      subtitle="Estimation par quantisation avant tout téléchargement · révision et SHA-256 épinglés · enregistré désactivé"
      size="xl"
      footer={footer}
    >
      {job ? (
        <JobView job={job} rate={rate} />
      ) : (
        <div className="space-y-4">
          <form onSubmit={onSubmit} className="flex items-end gap-2">
            <Field
              label="Dépôt Hugging Face"
              hint="org/nom (ex. Qwen/Qwen3-8B), org/nom:Q4_K_M ou l'URL du dépôt. Sans GGUF, la conversion de l'éditeur puis de ggml-org est retenue."
              className="flex-1"
            >
              <Input
                mono
                autoFocus
                value={reference}
                onChange={(e) => setReference(e.target.value)}
                placeholder="Qwen/Qwen3-8B"
              />
            </Field>
            <Button type="submit" variant="secondary" disabled={resolving || !reference.trim()} className="mb-[22px]">
              {resolving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
              <span>Estimer</span>
            </Button>
          </form>

          {error && (
            <div className="flex gap-2.5 p-3 rounded-lg border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] text-xs text-[var(--signal-danger-text)] leading-relaxed">
              <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <div className="space-y-2 min-w-0">
                <p className="break-words">{error}</p>
                {candidates.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[var(--text-secondary)]">
                      Conversions publiées par des tiers, non vérifiées par EVARuntime :
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {candidates.map((c) => (
                        <Button
                          key={c}
                          size="xs"
                          variant="secondary"
                          onClick={() => {
                            setReference(c);
                            resolve(c);
                          }}
                        >
                          <span className="font-mono">{c}</span>
                        </Button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {info && (
            <ResolvedView
              info={info}
              ctx={ctx}
              ctxChoices={ctxChoices}
              onCtx={changeCtx}
              selected={selected}
              onSelect={setSelected}
              recommended={recommended}
              accepted={accepted}
              onAccept={setAccepted}
              projectorBytes={projectorBytes}
              vision={visionOn}
              onVision={changeVision}
              projector={projector}
              onProjector={setProjector}
              catalogued={current?.catalogued ?? false}
            />
          )}
        </div>
      )}
    </Modal>
  );
}

interface ResolvedViewProps {
  info: HubResolveResponse;
  ctx: number;
  ctxChoices: number[];
  onCtx: (value: number) => void;
  selected: string | null;
  onSelect: (label: string) => void;
  recommended: HubVariant | null;
  accepted: boolean;
  onAccept: (value: boolean) => void;
  projectorBytes: number;
  vision: boolean;
  onVision: (value: boolean) => void;
  projector: string | null;
  onProjector: (label: string) => void;
  catalogued: boolean;
}

function ResolvedView({
  info,
  ctx,
  ctxChoices,
  onCtx,
  selected,
  onSelect,
  recommended,
  accepted,
  onAccept,
  projectorBytes,
  vision,
  onVision,
  projector,
  onProjector,
  catalogued,
}: ResolvedViewProps) {
  const lic = info.license;
  // Du plus léger au plus fidèle : la lecture suit le compromis taille/qualité.
  const variants = [...info.variants].sort((a, b) => a.size_bytes - b.size_bytes);
  return (
    <div className="space-y-4">
      {/* Dépôt retenu */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs">
        <a
          href={info.repo_url}
          target="_blank"
          rel="noreferrer noopener"
          className="inline-flex items-center gap-1 font-mono font-semibold text-[var(--text-primary)] hover:underline"
        >
          {info.repo_id}
          <ExternalLink className="w-3 h-3" />
        </a>
        {info.converted && <Badge tone="info">conversion de {info.requested_repo_id}</Badge>}
        <TechTag>rév. {info.revision.slice(0, 12)}</TechTag>
        {info.architecture && <TechTag>{info.architecture}</TechTag>}
        {info.is_moe && <Badge tone="warn">MoE</Badge>}
        {info.context_length && <TechTag>contexte max {formatTokens(info.context_length)}</TechTag>}
        {info.estimation_basis === "gguf_header" ? (
          <Badge tone="ok" dot>
            KV {formatBytes((info.kv_bytes_per_token ?? 0) * 1024)} / 1 k tokens
          </Badge>
        ) : (
          <Badge tone="warn" dot>
            estimation grossière (en-tête illisible)
          </Badge>
        )}
      </div>

      {/* Contexte et budget */}
      <div className="flex flex-wrap items-end gap-4">
        <Field label="Contexte servi (tokens)" className="w-48">
          <Select mono value={ctx} onChange={(e) => onCtx(Number(e.target.value))}>
            {ctxChoices.map((c) => (
              <option key={c} value={c}>
                {formatTokens(c)}
              </option>
            ))}
          </Select>
        </Field>
        <p className="text-[11px] text-[var(--text-muted)] leading-snug pb-1.5 max-w-md">
          Budget d&apos;un hôte : <strong className="text-[var(--text-primary)] font-mono">{formatGb(info.budget_gb)}</strong>.
          Estimation = (poids + cache KV f16 × contexte + 1 Gio) ×{"\u00a0"}
          {(1 + info.safety_margin).toLocaleString("fr-FR", { maximumFractionDigits: 2 })}.
          {info.estimation_basis !== "gguf_header" && " Sans en-tête, le contexte n'entre pas dans le calcul ; il est affiné après téléchargement."}
        </p>
      </div>

      {/* Quantisations */}
      <div className="rounded-lg border border-[var(--border-subtle)] overflow-hidden">
        <table className="w-full text-xs">
          <thead>
            <tr className="bg-[var(--bg-canvas)] border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
              <th className="w-8" />
              <th className="text-left px-3 py-2 font-medium">Quantisation</th>
              <th className="text-right px-3 py-2 font-medium">Taille</th>
              <th className="text-left px-3 py-2 font-medium w-[34%]">Mémoire estimée</th>
              <th className="text-right px-3 py-2 font-medium">Contexte max</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {variants.map((v) => {
              const est = estimateGb(info, v, ctx, projectorBytes);
              const fits = est <= info.budget_gb;
              const pct = info.budget_gb > 0 ? Math.min(100, (est / info.budget_gb) * 100) : 100;
              const isSel = v.label === selected;
              return (
                <tr
                  key={v.label}
                  onClick={() => onSelect(v.label)}
                  className={`cursor-pointer transition-colors ${
                    isSel ? "bg-[var(--accent-soft)]" : "hover:bg-[var(--bg-subtle)]"
                  } ${fits ? "" : "opacity-60"}`}
                >
                  <td className="pl-3">
                    <input
                      type="radio"
                      name="hub-variant"
                      checked={isSel}
                      onChange={() => onSelect(v.label)}
                      aria-label={v.label}
                    />
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-mono font-semibold text-[var(--text-primary)]">{v.label}</span>
                      {recommended?.label === v.label && <Badge tone="accent">★ conseillée</Badge>}
                      {!fits && <Badge tone="danger">ne tient pas</Badge>}
                      {v.degraded && <Badge tone="warn">qualité dégradée</Badge>}
                      {v.unquantized && <Badge>non quantisé</Badge>}
                      {v.catalogued && <Badge tone="ok">catalogue revu</Badge>}
                      {v.registered && <Badge tone="info">déjà installé</Badge>}
                      {v.file_count > 1 && <TechTag>{v.file_count} fichiers</TechTag>}
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums whitespace-nowrap">
                    {formatBytes(v.size_bytes)}
                  </td>
                  <td className="px-3 py-2">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 min-w-[60px]">
                        <ProgressBar
                          value={pct}
                          size="xs"
                          variant={!fits ? "danger" : pct > 85 ? "warn" : "accent"}
                          label={`Mémoire ${v.label}`}
                        />
                      </div>
                      <span className="font-mono tabular-nums whitespace-nowrap">~{formatGb(est)}</span>
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums whitespace-nowrap text-[var(--text-secondary)]">
                    {v.max_ctx_size === null ? "?" : v.max_ctx_size === 0 ? "—" : formatTokens(v.max_ctx_size)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="text-[11px] text-[var(--text-muted)] leading-snug">
        {recommended
          ? `★ ${recommended.label} : la plus fidèle qui tient dans ${formatGb(info.budget_gb)} à ${formatTokens(ctx)} tokens. Une quantisation plus petite répond plus vite et laisse de la place aux autres modèles.`
          : `Aucune quantisation ne tient dans ${formatGb(info.budget_gb)} à ${formatTokens(ctx)} tokens : réduisez le contexte${vision ? " ou retirez la vision" : ""}.`}
        {vision && projectorBytes > 0 && ` Projecteur vision compris (${formatBytes(projectorBytes)}).`}
      </p>

      <VisionPanel
        vision={info.vision}
        enabled={vision}
        onEnabled={onVision}
        projector={projector}
        onProjector={onProjector}
        catalogued={catalogued}
        ctx={ctx}
      />

      {/* Licence */}
      <div className="rounded-lg border border-[var(--border-subtle)] p-3 space-y-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-[var(--text-primary)]">Licence</span>
          {lic.permissive ? <Badge tone="ok">permissive</Badge> : <Badge tone="warn">NON permissive</Badge>}
        </div>
        <ul className="space-y-0.5 text-[var(--text-secondary)]">
          {(
            [
              ["modèle de base", lic.base_model],
              ["quantisation", lic.fine_tune],
            ] as const
          ).map(([label, ref]) => (
            <li key={label}>
              {label} : <span className="font-mono">{ref.id}</span>
              {ref.url && (
                <>
                  {" — "}
                  <a href={ref.url} target="_blank" rel="noreferrer noopener" className="underline">
                    {ref.repo_id ?? ref.url}
                  </a>
                </>
              )}
            </li>
          ))}
        </ul>
        {lic.usage_terms && <p className="text-[var(--signal-warn-text)]">{lic.usage_terms}</p>}
        {lic.notes && <p className="text-[11px] text-[var(--text-muted)]">{lic.notes}</p>}
        {lic.acceptance_required && (
          <label className="flex items-start gap-2 pt-1 cursor-pointer">
            <input type="checkbox" checked={accepted} onChange={(e) => onAccept(e.target.checked)} className="mt-0.5" />
            <span className="text-[var(--text-primary)]">
              J&apos;ai lu cette licence et je l&apos;accepte pour mon organisation
              {lic.permissive ? "." : " — usage et redistribution à valider en interne."}
            </span>
          </label>
        )}
      </div>

      {info.download_problem && (
        <div className="flex gap-2.5 p-3 rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] text-xs text-[var(--signal-warn-text)]">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <p>{info.download_problem}</p>
        </div>
      )}
      {info.download_dir && !info.download_problem && (
        <p className="text-[11px] text-[var(--text-muted)]">
          Destination : <span className="font-mono">{info.download_dir}</span> · le modèle est enregistré
          désactivé, à activer ensuite (aucune recette du premier token depuis la console).
        </p>
      )}
      <p className="text-[11px] text-[var(--text-muted)]">
        Réseau :{" "}
        {info.outbound_proxy ? (
          <>
            via le proxy <span className="font-mono">{info.outbound_proxy}</span>
          </>
        ) : (
          <>
            connexion directe — derrière un proxy d&apos;entreprise, renseignez{" "}
            <span className="font-mono">DOWNLOAD_PROXY</span> dans le fichier d&apos;environnement du service
            puis redémarrez-le.
          </>
        )}
      </p>
    </div>
  );
}

function JobView({ job, rate }: { job: HubPullJob; rate: number | null }) {
  const pct = job.total_bytes > 0 ? (job.downloaded_bytes / job.total_bytes) * 100 : 0;
  const remaining = rate && rate > 0 ? (job.total_bytes - job.downloaded_bytes) / rate : null;
  const active = isActive(job);
  return (
    <div className="space-y-4 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono font-semibold text-[var(--text-primary)]">{job.model_id}</span>
        <TechTag>{job.repo_id}</TechTag>
        <TechTag>{job.variant}</TechTag>
        {job.vision && <TechTag highlight>vision {job.projector}</TechTag>}
        <TechTag>ctx {formatTokens(job.ctx_size)}</TechTag>
        {job.status === "completed" && <Badge tone="ok" dot>terminé</Badge>}
        {job.status === "failed" && <Badge tone="danger" dot>échec</Badge>}
        {job.status === "cancelled" && <Badge tone="warn" dot>annulé</Badge>}
        {active && (
          <Badge tone="accent" dot pulse>
            {PHASE_LABELS[job.phase]}
          </Badge>
        )}
      </div>

      <div className="space-y-1.5">
        <ProgressBar
          value={job.status === "completed" ? 100 : pct}
          size="md"
          variant={job.status === "failed" ? "danger" : job.status === "cancelled" ? "warn" : "accent"}
          label="Avancement du téléchargement"
        />
        <div className="flex flex-wrap justify-between gap-2 font-mono tabular-nums text-[11px] text-[var(--text-muted)]">
          <span>
            {formatBytes(job.downloaded_bytes)} / {formatBytes(job.total_bytes)} ({formatDecimal(pct, 0)} %)
          </span>
          {active && job.phase === "downloading" && (
            <span>
              {rate ? `${formatBytes(rate)}/s` : "—"} · reste {formatEta(remaining)}
            </span>
          )}
        </div>
      </div>

      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-[11px]">
        <dt className="text-[var(--text-muted)]">Mémoire estimée</dt>
        <dd className="font-mono">
          ~{formatGb(job.vram_gb ?? job.estimated_gb)}
          {job.estimation_basis === "gguf_header" ? " (en-tête GGUF)" : " (taille des fichiers)"}
        </dd>
        <dt className="text-[var(--text-muted)]">Destination</dt>
        <dd className="font-mono break-all">{job.download_dir}</dd>
        <dt className="text-[var(--text-muted)]">Révision</dt>
        <dd className="font-mono">{job.revision.slice(0, 12)}</dd>
      </dl>

      {job.status === "completed" && (
        <div className="flex gap-2.5 p-3 rounded-lg border border-[var(--signal-ok-border)] bg-[var(--signal-ok-soft)] text-[var(--signal-ok-text)]">
          <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
          <p>
            Téléchargé, SHA-256 vérifié, enregistré <strong>désactivé</strong>. Activez-le, puis lancez
            un benchmark pour mesurer sa VRAM réelle.
          </p>
        </div>
      )}
      {job.error && job.status !== "completed" && (
        <div className="flex gap-2.5 p-3 rounded-lg border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] text-[var(--signal-danger-text)]">
          <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <p className="break-words">{job.error}</p>
        </div>
      )}
      {active && (
        <p className="text-[11px] text-[var(--text-muted)]">
          Vous pouvez fermer cette fenêtre : le téléchargement continue dans la gateway et reste visible
          en la rouvrant.
        </p>
      )}
    </div>
  );
}

const COMPAT_META: Record<HubProjector["compat"], { tone: "ok" | "danger" | "neutral"; label: string }> = {
  compatible: { tone: "ok", label: "compatible" },
  incompatible: { tone: "danger", label: "incompatible" },
  unknown: { tone: "neutral", label: "non vérifié" },
};

interface VisionPanelProps {
  vision: HubVision;
  enabled: boolean;
  onEnabled: (value: boolean) => void;
  projector: string | null;
  onProjector: (label: string) => void;
  catalogued: boolean;
  ctx: number;
}

/** La question de la vision : le projecteur multimodal (mmproj) du dépôt, son coût, sa compatibilité. */
function VisionPanel({ vision, enabled, onEnabled, projector, onProjector, catalogued, ctx }: VisionPanelProps) {
  const items = vision.projectors;
  if (items.length === 0) {
    return (
      <p className="flex items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
        <Eye className="w-3.5 h-3.5" />
        Vision : aucun projecteur (mmproj) publié dans ce dépôt — le modèle est servi en texte seul.
      </p>
    );
  }
  const chosen = items.find((p) => p.label === projector) ?? null;
  const usable = vision.available && !catalogued;
  return (
    <div className="rounded-lg border border-[var(--border-subtle)] p-3 space-y-2.5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Eye className="w-3.5 h-3.5 text-[var(--text-muted)]" />
          <span className="font-medium text-[var(--text-primary)]">Vision (images en entrée)</span>
          {vision.task && <TechTag>{vision.task}</TechTag>}
        </div>
        <Switch
          checked={enabled && usable}
          onChange={onEnabled}
          disabled={!usable}
          ariaLabel="Télécharger le projecteur et activer la vision"
          size="sm"
        />
      </div>
      {catalogued ? (
        <p className="text-[var(--text-muted)]">
          Entrée revue du catalogue : elle fixe elle-même son projecteur.
        </p>
      ) : !vision.available ? (
        <div className="space-y-1 text-[var(--signal-warn-text)]">
          <p>Aucun projecteur utilisable avec ce modèle :</p>
          <ul className="list-disc pl-4 space-y-0.5">
            {items.map((p) => (
              <li key={p.label}>
                <span className="font-mono">{p.file_name}</span> — {p.detail}
              </li>
            ))}
          </ul>
        </div>
      ) : (
        <>
          <p className="text-[var(--text-secondary)] leading-relaxed">
            Ce dépôt publie un projecteur multimodal. Activée, la vision le télécharge avec les poids (même
            révision, SHA-256 vérifié) ; il est chargé en mémoire GPU avec le modèle et compté dans
            l&apos;estimation ci-dessus.
          </p>
          {enabled && (
            <div className="flex flex-wrap gap-1.5" role="radiogroup" aria-label="Projecteur">
              {items.map((p) => {
                const disabled = p.compat === "incompatible";
                const selected = p.label === projector;
                return (
                  <button
                    key={p.label}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    disabled={disabled}
                    onClick={() => onProjector(p.label)}
                    title={p.detail}
                    className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-md border text-[11px] transition-colors ${
                      selected
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-subtle)] hover:bg-[var(--bg-subtle)]"
                    } ${disabled ? "opacity-50 cursor-not-allowed" : "cursor-pointer"}`}
                  >
                    <span className="font-mono font-semibold">{p.label}</span>
                    <span className="font-mono text-[var(--text-muted)]">{formatBytes(p.size_bytes)}</span>
                    {vision.recommended === p.label && <Badge tone="accent">★</Badge>}
                    <Badge tone={COMPAT_META[p.compat].tone}>{COMPAT_META[p.compat].label}</Badge>
                  </button>
                );
              })}
            </div>
          )}
          {enabled && chosen && (
            <p className="text-[11px] text-[var(--text-muted)] leading-snug">
              {chosen.detail}. Chaque image consomme des centaines de tokens de contexte : à{" "}
              {formatTokens(ctx)} tokens, prévoyez-en la place.
              {chosen.has_audio && " Ce projecteur encode aussi l'audio, que la gateway n'expose pas."}
            </p>
          )}
        </>
      )}
    </div>
  );
}
