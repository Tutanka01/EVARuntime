import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  Loader2,
  Play,
  RefreshCw,
  Sliders,
  Square,
  Terminal,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  SEVERITY_META,
  severityCount,
  SEVERITY_ORDER,
  buildUpdatePayload,
  formatParamValue,
} from "../lib/advice";
import { formatDateTime, formatDecimal, formatExactInt, formatGb, formatMs, formatPct, formatTps } from "../lib/format";
import { buildLlamaCommandPreview } from "../lib/llamaCmd";
import type {
  AdviceFinding,
  AdvicePatch,
  ClusterNodeStatus,
  ModelAdvice,
  ModelStatus,
  SpeculativeParams,
} from "../types/api";
import { Badge, ModelStateBadge, SpeculativeBadge, TechTag } from "../components/Badge";
import { Button } from "../components/Button";
import { Field, Select } from "../components/Field";
import { BusyConflictDialog } from "../components/Modal";
import { ApplyDialog, FindingCard } from "../components/FindingCard";
import { MemoryBar } from "../components/MemoryBar";
import { DraftFinder } from "../components/DraftFinder";
import { PerformanceCard, type PerfRequest } from "../components/PerformanceCard";
import { ModelEventsCard } from "../components/ModelEventsCard";
import { MeasuredSummary } from "./models/MeasuredSummary";

type Notify = (kind: "success" | "error" | "warning" | "info", msg: string) => void;

interface ModelWorkspaceProps {
  model: ModelStatus;
  busy: boolean;
  onBack: () => void;
  onLoad: () => void;
  onUnload: () => void;
  onOpenTuning: () => void;
  onOpenBenchmark: () => void;
  onRefreshStatus: () => void;
  onNotify: Notify;
}

function Card({
  title,
  aside,
  children,
}: {
  title: string;
  aside?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <header className="flex items-center justify-between gap-2 px-4 py-2.5 border-b border-[var(--border-subtle)]">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
          {title}
        </h2>
        {aside}
      </header>
      <div className="px-4 py-3">{children}</div>
    </section>
  );
}

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="min-w-0" title={hint}>
      <div className="text-[10.5px] text-[var(--text-muted)] truncate">{label}</div>
      <div className="text-sm font-semibold text-[var(--text-primary)] truncate">{value}</div>
    </div>
  );
}

function Row({ label, value, mono = true }: { label: string; value: React.ReactNode; mono?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-0.5 text-[11.5px]">
      <span className="text-[var(--text-muted)] min-w-0 truncate" title={label}>
        {label}
      </span>
      <span
        className={`text-right text-[var(--text-primary)] shrink-0 max-w-[60%] truncate ${mono ? "font-mono" : ""}`}
        title={typeof value === "string" ? value : undefined}
      >
        {value}
      </span>
    </div>
  );
}

const PARAM_ROWS: { key: string; label: string }[] = [
  { key: "ctx_size", label: "ctx_size" },
  { key: "parallel", label: "parallel" },
  { key: "kv_unified", label: "kv_unified" },
  { key: "cache_type_k", label: "cache_type_k" },
  { key: "cache_type_v", label: "cache_type_v" },
  { key: "n_gpu_layers", label: "n_gpu_layers" },
  { key: "cpu_moe", label: "cpu_moe" },
  { key: "n_cpu_moe", label: "n_cpu_moe" },
  { key: "batch_size", label: "batch_size" },
  { key: "ubatch_size", label: "ubatch_size" },
  { key: "reasoning_format", label: "reasoning_format" },
];

/**
 * Cluster : nœud imposé au modèle (`pin_to_node`), ou placement automatique.
 * Rien en mode local, où le champ est ignoré par la gateway.
 */
function PlacementCard({
  model,
  locked,
  onSaved,
  onNotify,
}: {
  model: ModelStatus;
  locked: boolean;
  onSaved: () => void;
  onNotify: Notify;
}) {
  const [nodes, setNodes] = useState<ClusterNodeStatus[] | null>(null);
  const current = model.pin_to_node ?? "";
  const [draft, setDraft] = useState(current);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    api
      .getCluster()
      .then((c) => {
        if (!cancelled) setNodes(c.cluster_mode === "cluster" ? c.nodes : null);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  // Valeur du registre rechargée (sauvegarde, CLI) : le brouillon la suit.
  useEffect(() => setDraft(current), [current]);

  if (nodes === null) return null;

  async function save() {
    setSaving(true);
    try {
      await api.updateModel(model.id, { pin_to_node: draft || null });
      onNotify(
        "success",
        draft
          ? `${model.id} épinglé sur le nœud « ${draft} ».`
          : `${model.id} : placement automatique rétabli.`
      );
      onSaved();
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Placement refusé par la gateway.");
    } finally {
      setSaving(false);
    }
  }

  const known = nodes.some((n) => n.node_id === current);
  return (
    <Card
      title="Placement"
      aside={
        current ? <Badge tone="accent">épinglé</Badge> : <Badge tone="neutral">automatique</Badge>
      }
    >
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Nœud imposé (pin_to_node)" htmlFor="pin-to-node" className="w-full max-w-xs">
          <Select
            id="pin-to-node"
            mono
            value={draft}
            disabled={locked || saving}
            onChange={(e) => setDraft(e.target.value)}
          >
            <option value="">Automatique</option>
            {nodes.map((n) => (
              <option key={n.node_id} value={n.node_id}>
                {n.node_id}
                {!n.online ? " (hors ligne)" : n.draining ? " (en drain)" : ""}
              </option>
            ))}
            {current && !known && <option value={current}>{current} (inconnu)</option>}
          </Select>
        </Field>
        <Button
          variant="primary"
          size="sm"
          disabled={locked || saving || draft === current}
          onClick={() => void save()}
        >
          {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
          <span>Enregistrer</span>
        </Button>
      </div>
      <div className="mt-2.5">
        <Row label="Chargé sur" value={model.node ?? "—"} />
      </div>
      <p className="mt-2 text-[10.5px] leading-snug text-[var(--text-muted)]">
        Automatique : la gateway choisit le nœud. Épinglé : le modèle n&apos;est placé et servi
        que sur ce nœud ; s&apos;il est hors ligne ou en drain, les requêtes sont refusées (503),
        sans repli ailleurs. Le changement ne décharge pas le modèle.
      </p>
    </Card>
  );
}

function synthesizedFinding(
  patch: AdvicePatch,
  title: string,
  id = "manual.draft",
): AdviceFinding {
  return {
    id,
    category: "acceleration",
    severity: "opportunity",
    title,
    detail: "",
    confidence: "computed",
    patch,
    action: null,
    evidence: {},
    docs: null,
    memory_delta_gb: null,
    fits_after: null,
  };
}

export function ModelWorkspace({
  model,
  busy,
  onBack,
  onLoad,
  onUnload,
  onOpenTuning,
  onOpenBenchmark,
  onRefreshStatus,
  onNotify,
}: ModelWorkspaceProps) {
  const [advice, setAdvice] = useState<ModelAdvice | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);
  const [applyTarget, setApplyTarget] = useState<AdviceFinding | null>(null);
  const [applying, setApplying] = useState(false);
  const [conflict, setConflict] = useState<string | null>(null);
  const [hubSearch, setHubSearch] = useState(0);
  const [showCmd, setShowCmd] = useState(false);
  const [perfRequest, setPerfRequest] = useState<PerfRequest | null>(null);

  const reload = useCallback(() => setNonce((n) => n + 1), []);
  const onAcknowledged = useCallback(() => {
    onRefreshStatus();
    reload();
  }, [onRefreshStatus, reload]);
  const onMeasured = useCallback(() => {
    onRefreshStatus();
    reload();
  }, [onRefreshStatus, reload]);

  // Configuration du registre : un réglage manuel, une calibration VRAM ou une
  // modification par la CLI change cette clé et relance le diagnostic. Sans
  // elle, « Appliquer » construirait llama_params depuis une config périmée et
  // écraserait le réglage manuel.
  const configSig = JSON.stringify([
    model.llama_params,
    model.speculative,
    model.vram_gb,
    model.idle_timeout_seconds,
    model.enabled,
  ]);

  // Recalcul à l'ouverture, sur demande, et quand l'état du modèle change
  // (un chargement terminé apporte les mesures réelles).
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .getModelAdvice(model.id)
      .then((res) => {
        if (cancelled) return;
        setAdvice(res);
        setError(null);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.detail : "Diagnostic indisponible.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [model.id, model.state, nonce, configSig]);

  const grouped = useMemo(() => {
    const out = new Map<string, AdviceFinding[]>();
    for (const f of advice?.findings ?? []) {
      out.set(f.severity, [...(out.get(f.severity) ?? []), f]);
    }
    return out;
  }, [advice]);

  async function confirmApply(force = false) {
    if (!applyTarget?.patch || !advice) return;
    setApplying(true);
    try {
      await api.updateModel(model.id, buildUpdatePayload(applyTarget.patch, advice.config), force);
      onNotify("success", `« ${applyTarget.title} » appliqué à ${model.id}.`);
      setApplyTarget(null);
      setConflict(null);
      onRefreshStatus();
      reload();
    } catch (err) {
      if (err instanceof ApiError && err.isBusyConflict) {
        setConflict(err.detail);
      } else {
        onNotify("error", err instanceof ApiError ? err.detail : "Correctif refusé par la gateway.");
      }
    } finally {
      setApplying(false);
    }
  }

  function handleAction(f: AdviceFinding) {
    const id = Date.now();
    switch (f.action?.kind) {
      case "benchmark":
        setPerfRequest({ id, kind: "benchmark" });
        document.getElementById("performance")?.scrollIntoView({ behavior: "smooth" });
        break;
      case "baseline":
        setPerfRequest({ id, kind: "baseline" });
        break;
      case "ab_test":
        if (f.patch) setPerfRequest({ id, kind: "ab", label: f.title, patch: f.patch });
        break;
      case "search_hub_drafts":
        setHubSearch((n) => n + 1);
        document.getElementById("acceleration")?.scrollIntoView({ behavior: "smooth" });
        break;
      default:
        break;
    }
  }

  const g = advice?.gguf ?? null;
  const live = advice?.live ?? null;
  const usage = advice?.usage ?? null;
  const memory = advice?.memory ?? null;
  const measured = advice?.measured ?? null;
  const params = advice?.config.llama_params;
  const isLoaded = model.state === "ready" || model.state === "loading";
  const reserved = model.reserved_by_lab === true;
  // Le labo tient le modèle : toute modification serait refusée (409).
  const locked = applying || busy || reserved;
  // Sans diagnostic possible (en-tête illisible), le journal est la seule piste : en tête aussi.
  // Diagnostic indisponible (erreur, mode cluster) : le journal reste affiché, en tête.
  const incidentsFirst =
    (model.unacked_incidents ?? 0) > 0 || advice?.header_readable === false || (error !== null && !advice);
  const eventsCard = (
    <ModelEventsCard
      model={model}
      refreshKey={nonce}
      onAcknowledged={onAcknowledged}
      onNotify={onNotify}
    />
  );

  const diagnosticCard = advice ? (
    <Card
      title="Diagnostic"
      aside={
        <div className="flex items-center gap-1.5">
          {SEVERITY_ORDER.filter((s) => advice.summary[s] > 0).map((s) => (
            <Badge key={s} tone={SEVERITY_META[s].tone} dot>
              {severityCount(s, advice.summary[s])}
            </Badge>
          ))}
        </div>
      }
    >
      {advice.findings.length === 0 ? (
        <p className="text-xs text-[var(--text-secondary)]">
          Rien à signaler : configuration cohérente avec le fichier, le matériel et le trafic.
        </p>
      ) : (
        <div className="space-y-4">
          {SEVERITY_ORDER.filter((s) => grouped.has(s)).map((s) => (
            <div key={s} className="space-y-2">
              <h3 className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--text-faint)]">
                {SEVERITY_META[s].label}
              </h3>
              {grouped.get(s)!.map((f) => (
                <FindingCard
                  key={f.id}
                  finding={f}
                  config={advice.config}
                  busy={locked}
                  onApply={setApplyTarget}
                  onAction={handleAction}
                />
              ))}
            </div>
          ))}
        </div>
      )}
      <p className="mt-3 text-[10.5px] text-[var(--text-faint)]">
        Diagnostic du {formatDateTime(advice.generated_at)} · trafic des{" "}
        {Math.round((usage?.window_hours ?? 168) / 24)} derniers jours ·{" "}
        {measured ? `mesures du ${formatDateTime(measured.measured_at)}` : "sans mesure de chargement"}
      </p>
    </Card>
  ) : null;

  const command = useMemo(() => {
    if (!advice) return "";
    return buildLlamaCommandPreview({
      id: model.id,
      path: model.path,
      capabilities: model.capabilities,
      mmproj_path: model.mmproj_path ?? null,
      llama_params: advice.config.llama_params,
      speculative: (advice.config.speculative as SpeculativeParams | null) ?? null,
    });
  }, [advice, model]);

  return (
    <div className="space-y-4">
      {/* En-tête */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <button
            type="button"
            onClick={onBack}
            className="inline-flex items-center gap-1 text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <ArrowLeft className="w-3 h-3" />
            Modèles
          </button>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <h1 className="font-mono text-base font-semibold text-[var(--text-primary)]">{model.id}</h1>
            <ModelStateBadge state={model.state} />
            <SpeculativeBadge speculative={model.speculative} />
            {!model.enabled && <Badge tone="neutral">désactivé</Badge>}
            {reserved && (
              <Badge tone="info" dot pulse>
                réservé par le labo
              </Badge>
            )}
          </div>
          {model.description && (
            <p className="mt-0.5 text-xs text-[var(--text-muted)]">{model.description}</p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {isLoaded ? (
            <Button variant="secondary" size="sm" disabled={busy || reserved} onClick={onUnload}>
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Square className="w-3.5 h-3.5" />}
              <span>Décharger</span>
            </Button>
          ) : (
            <Button
              variant="secondary"
              size="sm"
              disabled={busy || reserved || !model.enabled}
              onClick={onLoad}
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              <span>Charger</span>
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={onOpenTuning}>
            <Sliders className="w-3.5 h-3.5" />
            <span>Réglage manuel</span>
          </Button>
          <Button variant="ghost" size="sm" disabled={loading} onClick={reload} title="Relancer le diagnostic">
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          </Button>
        </div>
      </div>

      {/* Identité du fichier */}
      {g && (
        <div className="flex flex-wrap items-center gap-1.5">
          {g.architecture && <TechTag highlight>{g.architecture}</TechTag>}
          {g.size_label && <TechTag>{g.size_label}</TechTag>}
          {g.quantization_types.slice(0, 3).map((q) => (
            <TechTag key={q}>{q}</TechTag>
          ))}
          <TechTag>{formatGb(g.file_size_gb, 2)}</TechTag>
          {g.block_count && <TechTag>{g.block_count} couches</TechTag>}
          {g.context_length && <TechTag>ctx entraîné {formatExactInt(g.context_length)}</TechTag>}
          {g.is_moe && (
            <TechTag>
              MoE {g.expert_count}×{g.expert_used_count}
              {g.expert_gb ? ` · experts ${formatGb(g.expert_gb)}` : ""}
            </TechTag>
          )}
          {g.has_mtp && <TechTag highlight>MTP ×{g.nextn_predict_layers ?? 1}</TechTag>}
          {g.sliding_window && (
            <TechTag>
              SWA {formatExactInt(g.sliding_window)}
              {g.swa_layer_count ? ` · ${g.swa_layer_count} couches` : ""}
            </TechTag>
          )}
          {g.tokenizer && (
            <TechTag>
              vocab {formatExactInt(g.tokenizer.n_tokens)} · {g.tokenizer.model}
              {g.tokenizer.pre ? `/${g.tokenizer.pre}` : ""}
            </TechTag>
          )}
          {g.template?.thinking && <TechTag>raisonnement</TechTag>}
          {g.template?.tools && <TechTag>outils</TechTag>}
          {Object.keys(g.sampling).length > 0 && (
            <span title="Échantillonnage recommandé par l'éditeur, appliqué par défaut par llama-server">
              <TechTag>
                éditeur :{" "}
                {Object.entries(g.sampling)
                  .filter(([k]) => k !== "sequence")
                  .map(([k, v]) => `${k} ${v}`)
                  .join(" · ")}
              </TechTag>
            </span>
          )}
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] px-4 py-3 text-xs text-[var(--signal-danger-text)]">
          {error}
        </div>
      )}

      <MeasuredSummary modelId={model.id} refreshKey={nonce} />

      {/* Cluster seulement : rendu vide en mode local. */}
      <PlacementCard model={model} locked={locked} onSaved={onRefreshStatus} onNotify={onNotify} />

      {/* Journal des événements : un incident non acquitté reste en tête jusqu'à acquittement. */}
      {incidentsFirst && eventsCard}

      {advice && !advice.header_readable && (
        <>
          <div className="rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-4 py-3 text-xs text-[var(--signal-warn-text)]">
            L&apos;en-tête GGUF de ce modèle est illisible : seul le journal des événements peut
            être analysé.
          </div>
          {/* Les règles du journal (crashs, échecs de chargement…) restent évaluées. */}
          {advice.findings.length > 0 && diagnosticCard}
        </>
      )}

      {advice && advice.header_readable && (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
          {/* Colonne principale */}
          <div className="space-y-4 min-w-0">
            <PerformanceCard
              model={model}
              request={perfRequest}
              config={advice.config}
              onOpenHistory={onOpenBenchmark}
              onApplyRecommendation={(patch, label) =>
                setApplyTarget(synthesizedFinding(patch, `Recommandation du labo : ${label}`, "lab.recommendation"))
              }
              onFinished={onMeasured}
              onNotify={onNotify}
            />
            {diagnosticCard}

            <div id="acceleration">
              <Card
                title="Accélération — speculative decoding"
                aside={
                  advice.config.speculative ? (
                    <div className="flex items-center gap-1.5">
                      <SpeculativeBadge speculative={advice.config.speculative} />
                      {live?.speculative_acceptance_ratio != null && (
                        <Badge tone="ok">acceptation {formatPct(live.speculative_acceptance_ratio)}</Badge>
                      )}
                    </div>
                  ) : (
                    <Badge tone="neutral">inactif</Badge>
                  )
                }
              >
                <DraftFinder
                  modelId={model.id}
                  advice={advice}
                  busy={locked}
                  searchRequest={hubSearch}
                  onUseDraft={(patch, label) => {
                    const nextSpec = patch.speculative;
                    const title = !nextSpec
                      ? "Désactiver le speculative decoding"
                      : nextSpec.draft_path
                        ? nextSpec.type === "mtp"
                          ? `Utiliser ${label} comme tête MTP`
                          : `Utiliser ${label} comme draft`
                        : `Activer le speculative decoding ${label}`;
                    setApplyTarget(synthesizedFinding(patch, title));
                  }}
                  onDownloaded={reload}
                  onNotify={onNotify}
                />
              </Card>
            </div>
          </div>

          {/* Colonne latérale */}
          <div className="space-y-4 min-w-0">
            {!incidentsFirst && eventsCard}
            {memory && (
              <Card
                title="Mémoire"
                aside={
                  <Badge tone={memory.fits ? "ok" : "danger"} dot>
                    {memory.fits ? "tient" : "dépasse"}
                  </Badge>
                }
              >
                <MemoryBar plan={memory} />
                <div className="mt-3 pt-2.5 border-t border-[var(--border-subtle)]">
                  <Row
                    label="vram_gb déclaré / recommandé"
                    value={`${formatDecimal(advice.config.vram_gb)} / ${formatDecimal(memory.recommended_vram_gb)} Go`}
                  />
                  {memory.kv_bytes_per_token !== null && (
                    <Row
                      label={`Cache KV par token (${memory.kv_source === "measured" ? "mesuré" : "calculé"})`}
                      value={`${formatDecimal(memory.kv_bytes_per_token / 1024, 1, 1)} Kio`}
                    />
                  )}
                  <Row
                    label="Contexte max d'une requête"
                    value={`${formatExactInt(advice.config.per_request_ctx)} tokens`}
                  />
                  {measured?.target.layers_total != null && (
                    <Row
                      label="Couches sur GPU (mesuré)"
                      value={`${measured.target.layers_offloaded} / ${measured.target.layers_total}`}
                    />
                  )}
                  {memory.ram_total_gb !== null && (
                    <Row label="RAM de l'hôte" value={formatGb(memory.ram_total_gb)} />
                  )}
                  {memory.prompt_cache_mib != null && (
                    <Row
                      label="Cache de prompt (RAM hôte)"
                      value={
                        memory.prompt_cache_mib < 0
                          ? "sans limite"
                          : `jusqu'à ${(memory.prompt_cache_mib / 1024).toLocaleString("fr-FR", { maximumFractionDigits: 1 })} Gio`
                      }
                    />
                  )}
                  {memory.notes.map((n) => (
                    <p key={n} className="mt-1 text-[10.5px] text-[var(--text-muted)]">
                      {n}
                    </p>
                  ))}
                </div>
              </Card>
            )}

            <Card title="En service" aside={<ModelStateBadge state={model.state} />}>
              {live ? (
                <div className="grid grid-cols-3 gap-x-3 gap-y-3">
                  <Stat
                    label="Débit total"
                    value={formatTps(live.decode_tokens_per_second)}
                    hint="Tokens générés par seconde, toutes requêtes confondues"
                  />
                  <Stat
                    label="Par requête"
                    value={formatTps(live.predicted_tokens_seconds)}
                    hint="Vitesse perçue par une requête en cours de génération"
                  />
                  <Stat
                    label="Prompt"
                    value={formatTps(live.prefill_tokens_per_second)}
                    hint="Tokens de prompt lus par seconde, hors cache"
                  />
                  <Stat
                    label="En attente"
                    value={String(live.requests_deferred ?? 0)}
                    hint="Requêtes qui attendent un slot libre"
                  />
                  <Stat
                    label="Slots / décodage"
                    value={
                      live.busy_slots_per_decode != null
                        ? `${formatDecimal(live.busy_slots_per_decode, 1, 1)} / ${params?.parallel ?? "?"}`
                        : "—"
                    }
                    hint="Slots actifs en moyenne par passe de décodage"
                  />
                  <Stat
                    label="Cache de prompt"
                    value={formatPct(live.prompt_cache_hit_ratio)}
                    hint="Part des tokens de prompt servis depuis le cache"
                  />
                  <Stat
                    label="Acceptation draft"
                    value={formatPct(live.speculative_acceptance_ratio)}
                    hint="Tokens proposés acceptés par la cible"
                  />
                </div>
              ) : (
                <p className="text-xs text-[var(--text-muted)]">
                  Non chargé : les métriques live apparaissent dès que llama-server sert ce modèle.
                </p>
              )}
            </Card>

            <Card title={`Trafic · ${Math.round((usage?.window_hours ?? 168) / 24)} jours`}>
              {usage && usage.requests > 0 ? (
                <>
                  <div className="grid grid-cols-3 gap-x-3 gap-y-3">
                    <Stat label="Requêtes" value={formatExactInt(usage.requests)} />
                    <Stat
                      label="Simultanées (pic)"
                      value={String(usage.peak_concurrency)}
                      hint="Reconstruit depuis l'heure de fin et la durée de chaque requête"
                    />
                    <Stat label="Simultanées (p95)" value={formatDecimal(usage.p95_concurrency, 0)} />
                    <Stat label="Prompt médian" value={formatExactInt(usage.p50_prompt_tokens)} />
                    <Stat label="Prompt p95" value={formatExactInt(usage.p95_prompt_tokens)} />
                    <Stat label="Plus longue" value={formatExactInt(usage.max_total_tokens)} />
                    {usage.cache_hit_ratio !== null && (
                      <Stat
                        label="Cache de prompt"
                        value={formatPct(usage.cache_hit_ratio)}
                        hint="Part des tokens de prompt servis par le cache, sur les requêtes chronométrées par llama-server"
                      />
                    )}
                    {usage.p95_wait_ms !== null && (
                      <Stat
                        label="Attente (p95)"
                        value={formatMs(usage.p95_wait_ms)}
                        hint="Durée de la requête moins traitement du prompt et génération : attente d'un slot, réseau"
                      />
                    )}
                  </div>
                  {!usage.significant && (
                    <p className="mt-2 text-[10.5px] text-[var(--text-muted)]">
                      Trop peu de requêtes pour dimensionner slots et contexte sur ce trafic.
                    </p>
                  )}
                </>
              ) : (
                <p className="text-xs text-[var(--text-muted)]">Aucune requête sur la période.</p>
              )}
            </Card>

            {params && (
              <Card
                title="Configuration"
                aside={
                  <Button variant="ghost" size="xs" onClick={() => setShowCmd((v) => !v)}>
                    <Terminal className="w-3 h-3" />
                    <span>{showCmd ? "Masquer" : "Commande"}</span>
                  </Button>
                }
              >
                {PARAM_ROWS.map(({ key, label }) => (
                  <Row
                    key={key}
                    label={label}
                    value={formatParamValue((params as unknown as Record<string, unknown>)[key])}
                  />
                ))}
                <Row
                  label="speculative"
                  value={
                    advice.config.speculative
                      ? `${advice.config.speculative.type}${
                          advice.config.speculative.draft_max != null
                            ? ` · n-max ${advice.config.speculative.draft_max}`
                            : ""
                        }`
                      : "désactivé"
                  }
                />
                {advice.config.speculative?.draft_path && (
                  <Row
                    label="draft"
                    value={formatParamValue(advice.config.speculative.draft_path)}
                  />
                )}
                {showCmd && (
                  <pre className="mt-2.5 px-2.5 py-2 rounded-md bg-[var(--bg-terminal)] text-[10.5px] leading-relaxed font-mono text-zinc-200 whitespace-pre-wrap break-all">
                    {command}
                  </pre>
                )}
              </Card>
            )}
          </div>
        </div>
      )}

      {loading && !advice && (
        <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
          Lecture de l&apos;en-tête, des mesures et du trafic…
        </div>
      )}

      <ApplyDialog
        finding={conflict ? null : applyTarget}
        config={advice?.config ?? null}
        modelId={model.id}
        busy={applying}
        onCancel={() => setApplyTarget(null)}
        onConfirm={() => void confirmApply(false)}
      />
      <BusyConflictDialog
        open={conflict !== null}
        title={`Modèle « ${model.id} » occupé`}
        detail={conflict ?? ""}
        busy={applying}
        onCancel={() => {
          setConflict(null);
          setApplyTarget(null);
        }}
        onRetry={() => void confirmApply(false)}
        onForce={() => void confirmApply(true)}
      />
    </div>
  );
}
