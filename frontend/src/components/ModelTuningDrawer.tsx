import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  X,
  Search,
  AlertTriangle,
  Copy,
  Check,
  Terminal,
  Loader2,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  buildLlamaCommandPreview,
  mergeLlamaParams,
  SPEC_DRAFT_DEFAULTS,
  SPEC_TUNABLES,
  isDraftFileType,
} from "../lib/llamaCmd";
import { formatGb } from "../lib/format";
import {
  ALL_CAPABILITIES,
  KV_CACHE_TYPES,
  type KvCacheType,
  type LlamaParams,
  type ModelCapability,
  type ModelEntryCreatePayload,
  type ModelEntryUpdatePayload,
  type ModelFileEntry,
  type ModelInspectResponse,
  type ModelStatus,
  type ReasoningFormat,
  type SpeculativeParams,
  type SpeculativeType,
  type TuningPreset,
} from "../types/api";
import { Badge, TechTag } from "./Badge";
import { Button } from "./Button";
import { Field, Input, IntInput, Select } from "./Field";
import { Switch } from "./Switch";
import { BusyConflictDialog, useEscapeLayer } from "./Modal";

interface ModelTuningDrawerProps {
  open: boolean;
  editingModel: ModelStatus | null;
  onClose: () => void;
  onSaved: (model: ModelStatus) => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

type DrawerTab = "essential" | "performance" | "speculative";
type SpecMode = "disabled" | SpeculativeType;

function suggestModelId(filePath: string): string {
  const base = filePath.split("/").pop() ?? "";
  return base
    .replace(/\.gguf$/i, "")
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^[^a-z0-9]+/, "")
    .slice(0, 63);
}

function toIntOrNull(val: string): number | null {
  const trimmed = val.trim();
  if (!trimmed) return null;
  const n = Number.parseInt(trimmed, 10);
  return Number.isFinite(n) ? n : null;
}

function toFloatOrNull(val: string): number | null {
  const trimmed = val.trim();
  if (!trimmed) return null;
  const n = Number.parseFloat(trimmed);
  return Number.isFinite(n) ? n : null;
}

/** Paramètres llama normalisés tels qu'envoyés à la gateway. */
function sanitizeLlamaParams(p: LlamaParams): LlamaParams {
  return {
    ...p,
    n_gpu_layers: Math.max(0, Math.trunc(p.n_gpu_layers)),
    ctx_size: Math.max(512, Math.trunc(p.ctx_size)),
    parallel: Math.max(1, Math.trunc(p.parallel)),
    batch_size: Math.max(1, Math.trunc(p.batch_size)),
    ubatch_size: Math.max(1, Math.trunc(p.ubatch_size)),
    threads: Math.max(1, Math.trunc(p.threads)),
    threads_http: Math.max(1, Math.trunc(p.threads_http)),
    n_cpu_moe: p.cpu_moe
      ? null
      : p.n_cpu_moe !== null
        ? Math.max(1, Math.trunc(p.n_cpu_moe))
        : null,
    top_k: p.top_k !== null ? Math.max(0, Math.trunc(p.top_k)) : null,
  };
}

/** Sérialisation stable (clés triées) pour comparer deux configurations. */
function stableKey(value: unknown): string {
  return JSON.stringify(value ?? null, (_k, v) =>
    v && typeof v === "object" && !Array.isArray(v)
      ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, (v as Record<string, unknown>)[k] ?? null]))
      : v
  );
}

function cleanSpeculative(
  mode: SpecMode,
  raw: {
    draft_max: number;
    draft_min: number;
    draft_p_min: number;
    draft_path: string;
    draft_sha256: string;
    draft_gpu_layers: string;
    draft_cache_type_k: string;
    draft_cache_type_v: string;
    ngram_n: string;
    ngram_m: string;
  }
): SpeculativeParams | null {
  if (mode === "disabled") return null;
  // Seuls les réglages qui ont un effet pour ce type sont transmis ; les autres
  // repartent à leur défaut (la gateway refuse un réglage sans effet).
  const tunable = SPEC_TUNABLES[mode];
  const base: SpeculativeParams = {
    type: mode,
    draft_max: tunable.draft_max
      ? Math.max(1, Math.trunc(raw.draft_max))
      : SPEC_DRAFT_DEFAULTS.draft_max,
    draft_min: tunable.draft_min
      ? Math.max(0, Math.trunc(raw.draft_min))
      : SPEC_DRAFT_DEFAULTS.draft_min,
    draft_p_min: tunable.draft_p_min
      ? Math.min(1, Math.max(0, Number(raw.draft_p_min) || 0))
      : SPEC_DRAFT_DEFAULTS.draft_p_min,
  };
  const trimmedDraftPath = raw.draft_path.trim();
  if (isDraftFileType(mode) || (mode === "mtp" && trimmedDraftPath)) {
    base.draft_path = trimmedDraftPath || null;
    base.draft_sha256 = raw.draft_sha256.trim() || null;
    base.draft_gpu_layers = toIntOrNull(raw.draft_gpu_layers);
    // Vide : défaut llama.cpp (f16), quel que soit le cache de la cible.
    base.draft_cache_type_k = (raw.draft_cache_type_k || null) as KvCacheType | null;
    base.draft_cache_type_v = (raw.draft_cache_type_v || null) as KvCacheType | null;
  }
  if (tunable.ngram_n) base.ngram_n = toIntOrNull(raw.ngram_n);
  if (tunable.ngram_m) base.ngram_m = toIntOrNull(raw.ngram_m);
  return base;
}

export function ModelTuningDrawer({
  open,
  editingModel,
  onClose,
  onSaved,
  onNotify,
}: ModelTuningDrawerProps) {
  const isEdit = editingModel !== null;

  const [activeTab, setActiveTab] = useState<DrawerTab>("essential");
  const [files, setFiles] = useState<ModelFileEntry[]>([]);
  const [allowedDirs, setAllowedDirs] = useState<string[]>([]);
  const [loadingFiles, setLoadingFiles] = useState(false);

  // Inspection
  const [inspecting, setInspecting] = useState(false);
  const [inspectData, setInspectData] = useState<ModelInspectResponse | null>(null);
  const [selectedPresetId, setSelectedPresetId] = useState<string | null>(null);
  const [activeWarnings, setActiveWarnings] = useState<string[]>([]);

  // Essential fields
  const [id, setId] = useState("");
  const [path, setPath] = useState("");
  const [description, setDescription] = useState("");
  const [vramGb, setVramGb] = useState("8.0");
  const [enabled, setEnabled] = useState(true);
  const [capabilities, setCapabilities] = useState<ModelCapability[]>([
    "text_generation",
    "streaming",
  ]);
  const [mmprojPath, setMmprojPath] = useState("");
  const [mmprojSha256, setMmprojSha256] = useState("");
  const [sha256, setSha256] = useState("");
  const [loadTimeout, setLoadTimeout] = useState("");
  // Vide : IDLE_TIMEOUT_SECONDS global ; 0 : jamais déchargé pour inactivité.
  const [idleTimeout, setIdleTimeout] = useState("");

  // Llama params
  const [llamaParams, setLlamaParams] = useState<LlamaParams>(() => mergeLlamaParams());

  // Speculative
  const [specMode, setSpecMode] = useState<SpecMode>("disabled");
  const [specDraftMax, setSpecDraftMax] = useState(16);
  const [specDraftMin, setSpecDraftMin] = useState(0);
  const [specDraftPMin, setSpecDraftPMin] = useState("0.0");
  const [specDraftPath, setSpecDraftPath] = useState("");
  const [specDraftSha256, setSpecDraftSha256] = useState("");
  const [specDraftGpuLayers, setSpecDraftGpuLayers] = useState("");
  const [specDraftCacheK, setSpecDraftCacheK] = useState("");
  const [specDraftCacheV, setSpecDraftCacheV] = useState("");
  const [specNgramN, setSpecNgramN] = useState("");
  const [specNgramM, setSpecNgramM] = useState("");

  // Save state
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [busyConflict, setBusyConflict] = useState<string | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);
  // Configuration de lancement à l'ouverture : envoyer llama_params ou
  // speculative inchangés déchargerait le modèle pour rien (la gateway relance
  // llama-server dès que l'une de ces clés figure dans le PATCH).
  const [snapshotPending, setSnapshotPending] = useState(false);
  const pristine = useRef<{ llama: string; spec: string } | null>(null);

  useEffect(() => {
    if (!open) return;
    setActiveTab("essential");
    setFormError(null);
    setBusyConflict(null);
    setInspectData(null);
    setSelectedPresetId(null);
    setActiveWarnings([]);
    pristine.current = null;
    setSnapshotPending(true);

    if (editingModel) {
      setId(editingModel.id);
      setPath(editingModel.path);
      setDescription(editingModel.description ?? "");
      setVramGb(String(editingModel.vram_gb));
      setEnabled(editingModel.enabled);
      setCapabilities(
        editingModel.capabilities.length > 0
          ? [...editingModel.capabilities]
          : ["text_generation"]
      );
      setMmprojPath(editingModel.mmproj_path ?? "");
      setMmprojSha256("");
      setSha256("");
      setLoadTimeout(
        editingModel.load_timeout_seconds !== null &&
          editingModel.load_timeout_seconds !== undefined
          ? String(editingModel.load_timeout_seconds)
          : ""
      );
      setIdleTimeout(
        editingModel.idle_timeout_seconds !== null &&
          editingModel.idle_timeout_seconds !== undefined
          ? String(editingModel.idle_timeout_seconds)
          : ""
      );
      setLlamaParams(mergeLlamaParams(editingModel.llama_params));

      const sp = editingModel.speculative;
      if (sp && sp.type) {
        setSpecMode(sp.type);
        setSpecDraftMax(sp.draft_max ?? 16);
        setSpecDraftMin(sp.draft_min ?? 0);
        setSpecDraftPMin(String(sp.draft_p_min ?? 0));
        setSpecDraftPath(sp.draft_path ?? "");
        setSpecDraftSha256(sp.draft_sha256 ?? "");
        setSpecDraftGpuLayers(
          sp.draft_gpu_layers !== null && sp.draft_gpu_layers !== undefined
            ? String(sp.draft_gpu_layers)
            : ""
        );
        setSpecDraftCacheK(sp.draft_cache_type_k ?? "");
        setSpecDraftCacheV(sp.draft_cache_type_v ?? "");
        setSpecNgramN(
          sp.ngram_n !== null && sp.ngram_n !== undefined ? String(sp.ngram_n) : ""
        );
        setSpecNgramM(
          sp.ngram_m !== null && sp.ngram_m !== undefined ? String(sp.ngram_m) : ""
        );
      } else {
        setSpecMode("disabled");
        setSpecDraftMax(16);
        setSpecDraftMin(0);
        setSpecDraftPMin("0.0");
        setSpecDraftPath("");
        setSpecDraftSha256("");
        setSpecDraftGpuLayers("");
        setSpecDraftCacheK("");
        setSpecDraftCacheV("");
        setSpecNgramN("");
        setSpecNgramM("");
      }
    } else {
      setId("");
      setPath("");
      setDescription("");
      setVramGb("8.0");
      setEnabled(true);
      setCapabilities(["text_generation", "streaming", "tool_calls"]);
      setMmprojPath("");
      setMmprojSha256("");
      setSha256("");
      setLoadTimeout("");
      setIdleTimeout("");
      setLlamaParams(mergeLlamaParams());
      setSpecMode("disabled");
      setSpecDraftMax(16);
      setSpecDraftMin(0);
      setSpecDraftPMin("0.0");
      setSpecDraftPath("");
      setSpecDraftSha256("");
      setSpecDraftGpuLayers("");
      setSpecDraftCacheK("");
      setSpecDraftCacheV("");
      setSpecNgramN("");
      setSpecNgramM("");
    }

    setLoadingFiles(true);
    setScanError(null);
    api
      .listModelFiles()
      .then((res) => {
        setFiles(res.files);
        setAllowedDirs(res.allowed_dirs);
      })
      .catch((err) => {
        setFiles([]);
        setScanError(err instanceof ApiError ? err.detail : "Scan des répertoires de modèles impossible.");
      })
      .finally(() => setLoadingFiles(false));
  }, [open, editingModel]);

  // Pas de fermeture pendant l'enregistrement : la réponse (409 compris)
  // arriverait sur un tiroir fermé, sans dialogue ni message.
  const requestClose = useCallback(() => {
    if (!saving) onClose();
  }, [saving, onClose]);
  useEscapeLayer(open && !busyConflict, requestClose);

  const builtSpeculative = useMemo(
    () =>
      cleanSpeculative(specMode, {
        draft_max: specDraftMax,
        draft_min: specDraftMin,
        draft_p_min: Number.parseFloat(specDraftPMin) || 0,
        draft_path: specDraftPath,
        draft_sha256: specDraftSha256,
        draft_gpu_layers: specDraftGpuLayers,
        draft_cache_type_k: specDraftCacheK,
        draft_cache_type_v: specDraftCacheV,
        ngram_n: specNgramN,
        ngram_m: specNgramM,
      }),
    [
      specMode,
      specDraftMax,
      specDraftMin,
      specDraftPMin,
      specDraftPath,
      specDraftSha256,
      specDraftGpuLayers,
      specDraftCacheK,
      specDraftCacheV,
      specNgramN,
      specNgramM,
    ]
  );

  // Rendu suivant l'initialisation : l'état reflète le modèle ouvert.
  useEffect(() => {
    if (!snapshotPending) return;
    pristine.current = {
      llama: stableKey(sanitizeLlamaParams(llamaParams)),
      spec: stableKey(builtSpeculative),
    };
    setSnapshotPending(false);
  }, [snapshotPending, llamaParams, builtSpeculative]);

  const liveCommand = useMemo(
    () =>
      buildLlamaCommandPreview({
        id: id || "model",
        path,
        capabilities,
        mmproj_path: mmprojPath.trim() || null,
        llama_params: llamaParams,
        speculative: builtSpeculative,
      }),
    [id, path, capabilities, mmprojPath, llamaParams, builtSpeculative]
  );

  const commandTokens = useMemo(() => liveCommand.split(" "), [liveCommand]);
  const modelFiles = useMemo(() => files.filter((f) => !f.is_mmproj), [files]);
  const mmprojFiles = useMemo(() => files.filter((f) => f.is_mmproj), [files]);

  if (!open) return null;

  async function handleInspect() {
    const trimmed = path.trim();
    if (!trimmed) {
      setFormError("Sélectionnez ou saisissez un chemin .gguf avant d'inspecter.");
      return;
    }
    setInspecting(true);
    setFormError(null);
    try {
      const res = await api.inspectModelFile(trimmed);
      setInspectData(res);
      setSelectedPresetId(null);
      setActiveWarnings([]);
      if (!isEdit && !id.trim()) {
        setId(suggestModelId(trimmed));
      }
      if (!description.trim() && res.gguf.model_name) {
        setDescription(res.gguf.model_name.slice(0, 200));
      }
      onNotify(
        "info",
        `GGUF inspecté : ${res.gguf.architecture ?? "inconnu"} (${formatGb(res.gguf.file_size_gb)})`
      );
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : "Échec de l'inspection GGUF.";
      setFormError(msg);
      onNotify("error", msg);
    } finally {
      setInspecting(false);
    }
  }

  function applyPreset(preset: TuningPreset) {
    setSelectedPresetId(preset.id);
    setVramGb(String(preset.estimated_vram_gb));
    setLlamaParams(mergeLlamaParams(preset.llama_params));
    setActiveWarnings(preset.warnings ?? []);

    const sp = preset.speculative;
    if (sp && sp.type) {
      setSpecMode(sp.type);
      setSpecDraftMax(sp.draft_max ?? 16);
      setSpecDraftMin(sp.draft_min ?? 0);
      setSpecDraftPMin(String(sp.draft_p_min ?? 0));
      setSpecDraftPath(sp.draft_path ?? "");
      setSpecDraftSha256(sp.draft_sha256 ?? "");
      setSpecDraftGpuLayers(
        sp.draft_gpu_layers !== null && sp.draft_gpu_layers !== undefined
          ? String(sp.draft_gpu_layers)
          : ""
      );
      setSpecDraftCacheK(sp.draft_cache_type_k ?? "");
      setSpecDraftCacheV(sp.draft_cache_type_v ?? "");
      setSpecNgramN(
        sp.ngram_n !== null && sp.ngram_n !== undefined ? String(sp.ngram_n) : ""
      );
      setSpecNgramM(
        sp.ngram_m !== null && sp.ngram_m !== undefined ? String(sp.ngram_m) : ""
      );
    } else {
      setSpecMode("disabled");
    }
    onNotify("success", `Profil « ${preset.label} » appliqué.`);
  }

  function toggleCapability(cap: ModelCapability) {
    setCapabilities((prev) => {
      if (prev.includes(cap)) {
        if (prev.length === 1) return prev;
        return prev.filter((c) => c !== cap);
      }
      return [...prev, cap];
    });
  }

  // Une inspection ne vaut que pour le fichier inspecté : ses presets
  // appliqueraient sinon la VRAM et les paramètres d'un autre GGUF.
  function changePath(next: string) {
    setPath(next);
    setInspectData(null);
    setSelectedPresetId(null);
    setActiveWarnings([]);
  }

  function updateLlama<K extends keyof LlamaParams>(key: K, value: LlamaParams[K]) {
    setLlamaParams((prev) => ({ ...prev, [key]: value }));
  }

  async function submitSave(force = false) {
    setFormError(null);
    const parsedVram = Number.parseFloat(vramGb);
    if (!Number.isFinite(parsedVram) || parsedVram <= 0) {
      setFormError("vram_gb doit être un nombre strictement positif.");
      return;
    }
    if (llamaParams.ubatch_size > llamaParams.batch_size) {
      setFormError(
        `ubatch_size (${llamaParams.ubatch_size}) doit être ≤ batch_size (${llamaParams.batch_size}).`
      );
      return;
    }
    if (builtSpeculative && builtSpeculative.draft_min > builtSpeculative.draft_max) {
      setFormError("draft_min doit être ≤ draft_max.");
      return;
    }
    if (builtSpeculative && isDraftFileType(builtSpeculative.type) && !builtSpeculative.draft_path) {
      setFormError("draft_path est obligatoire pour le mode Modèle Draft.");
      return;
    }

    const sanitizedLlama = sanitizeLlamaParams(llamaParams);

    const parsedTimeout = toIntOrNull(loadTimeout);
    const parsedIdleTimeout = toIntOrNull(idleTimeout);
    if (
      idleTimeout.trim() &&
      (parsedIdleTimeout === null || parsedIdleTimeout < 0 || parsedIdleTimeout > 86400)
    ) {
      setFormError("Le délai d'inactivité doit être un entier entre 0 et 86400 s.");
      return;
    }
    const trimmedMmproj = mmprojPath.trim() || null;
    const trimmedMmprojSha = mmprojSha256.trim() || null;
    const trimmedSha = sha256.trim() || null;

    setSaving(true);
    try {
      let saved: ModelStatus;
      if (isEdit && editingModel) {
        const patch: ModelEntryUpdatePayload = {
          enabled,
          vram_gb: parsedVram,
          description: description.trim(),
          capabilities,
          load_timeout_seconds: parsedTimeout,
          idle_timeout_seconds: parsedIdleTimeout,
        };
        const base = pristine.current;
        if (!base || stableKey(sanitizedLlama) !== base.llama) patch.llama_params = sanitizedLlama;
        if (!base || stableKey(builtSpeculative) !== base.spec) patch.speculative = builtSpeculative;
        if (trimmedMmproj !== (editingModel.mmproj_path ?? null)) {
          patch.mmproj_path = trimmedMmproj;
        }
        if (trimmedMmprojSha) patch.mmproj_sha256 = trimmedMmprojSha;
        if (trimmedSha) patch.sha256 = trimmedSha;
        saved = await api.updateModel(editingModel.id, patch, force);
        onNotify("success", `Modèle « ${saved.id} » mis à jour.`);
      } else {
        if (!id.trim()) {
          setFormError("L'identifiant du modèle est requis.");
          setSaving(false);
          return;
        }
        if (!path.trim()) {
          setFormError("Le chemin absolu vers le fichier .gguf est requis.");
          setSaving(false);
          return;
        }
        const createPayload: ModelEntryCreatePayload = {
          id: id.trim(),
          path: path.trim(),
          description: description.trim(),
          vram_gb: parsedVram,
          enabled,
          capabilities,
          llama_params: sanitizedLlama,
          speculative: builtSpeculative,
          mmproj_path: trimmedMmproj,
          mmproj_sha256: trimmedMmprojSha,
          load_timeout_seconds: parsedTimeout,
          idle_timeout_seconds: parsedIdleTimeout,
          sha256: trimmedSha,
        };
        saved = await api.createModel(createPayload);
        onNotify("success", `Modèle « ${saved.id} » enregistré dans models.yaml.`);
      }
      setBusyConflict(null);
      onSaved(saved);
      onClose();
    } catch (err) {
      if (err instanceof ApiError && err.isBusyConflict && isEdit) {
        setBusyConflict(err.detail);
      } else {
        const msg =
          err instanceof ApiError ? err.detail : "Erreur lors de l'enregistrement.";
        setFormError(msg);
        onNotify("error", msg);
      }
    } finally {
      setSaving(false);
    }
  }

  function handleCopyCmd() {
    navigator.clipboard?.writeText(liveCommand).then(() => {
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 1800);
    });
  }

  const visionEnabled = capabilities.includes("vision");

  return (
    <>
      <div
        className="fixed inset-0 z-40 flex justify-end bg-black/50 backdrop-blur-[2px]"
        role="dialog"
        aria-modal="true"
        onClick={(e) => {
          if (e.target === e.currentTarget) requestClose();
        }}
      >
        <div className="w-full max-w-3xl h-full flex flex-col bg-[var(--bg-surface)] border-l border-[var(--border-strong)] eva-shadow-drawer">
          {/* Header */}
          <div className="flex items-start justify-between gap-4 px-6 py-4 border-b border-[var(--border-subtle)] shrink-0">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold tracking-tight text-[var(--text-primary)] truncate">
                  {isEdit ? `Tuning — ${editingModel.id}` : "Ajouter un modèle GGUF"}
                </h2>
                {isEdit && <TechTag>édition</TechTag>}
              </div>
              <p className="text-xs text-[var(--text-muted)] mt-0.5">
                Inspection GGUF, presets matériels automatiques et réglages{" "}
                <code className="font-mono">llama-server</code>
              </p>
            </div>
            <button
              type="button"
              onClick={requestClose}
              disabled={saving}
              aria-label="Fermer le tiroir"
              className="p-1.5 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Scrollable Body */}
          <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
            {/* GGUF Discovery & Inspection Bar */}
            <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] overflow-hidden">
              <div className="px-4 py-2.5 border-b border-[var(--border-subtle)] flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-[var(--text-primary)]">
                  Fichier GGUF &amp; Auto-Tuning
                </span>
                {allowedDirs.length > 0 && (
                  <span className="text-[10px] font-mono text-[var(--text-muted)] truncate max-w-xs">
                    allowlist : {allowedDirs.join(", ")}
                  </span>
                )}
              </div>

              <div className="p-4 space-y-3.5">
                {!isEdit && (scanError || (loadingFiles && modelFiles.length === 0)) && (
                  <p
                    className={`text-[11px] ${
                      scanError ? "text-[var(--signal-warn-text)]" : "text-[var(--text-muted)]"
                    }`}
                  >
                    {scanError
                      ? `${scanError} Saisissez le chemin absolu du fichier .gguf.`
                      : "Scan des répertoires de modèles…"}
                  </p>
                )}
                <div className="grid grid-cols-1 md:grid-cols-12 gap-2">
                  {!isEdit && modelFiles.length > 0 && (
                    <div className="md:col-span-5">
                      <Select
                        aria-label="Choisir un fichier GGUF découvert"
                        value={modelFiles.some((f) => f.path === path) ? path : ""}
                        onChange={(e) => {
                          const val = e.target.value;
                          if (val) {
                            changePath(val);
                            if (!id.trim()) setId(suggestModelId(val));
                          }
                        }}
                      >
                        <option value="">
                          {loadingFiles
                            ? "Scan des répertoires…"
                            : `GGUF détectés (${modelFiles.length})`}
                        </option>
                        {modelFiles.map((f) => (
                          <option key={f.path} value={f.path}>
                            {f.name} ({f.size_gb} Go)
                          </option>
                        ))}
                      </Select>
                    </div>
                  )}

                  <div
                    className={
                      !isEdit && modelFiles.length > 0 ? "md:col-span-5" : "md:col-span-9"
                    }
                  >
                    <Input
                      mono
                      type="text"
                      value={path}
                      disabled={isEdit}
                      onChange={(e) => changePath(e.target.value)}
                      placeholder="/models/mon-modele-Q4_K_M.gguf"
                    />
                  </div>

                  <div
                    className={
                      !isEdit && modelFiles.length > 0 ? "md:col-span-2" : "md:col-span-3"
                    }
                  >
                    <Button
                      variant="primary"
                      size="sm"
                      disabled={inspecting || !path.trim()}
                      onClick={handleInspect}
                      className="w-full"
                    >
                      {inspecting ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Search className="w-3.5 h-3.5" />
                      )}
                      <span>{inspecting ? "Analyse…" : "Inspecter"}</span>
                    </Button>
                  </div>
                </div>

                {/* Inspected Specs + Presets */}
                {inspectData && (
                  <div className="space-y-3.5 pt-3.5 border-t border-[var(--border-subtle)]">
                    {/* Unified key-value strip */}
                    <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--border-subtle)] overflow-hidden grid grid-cols-2 md:grid-cols-4 gap-px text-xs">
                      <div className="p-2.5 bg-[var(--bg-surface)]">
                        <div className="text-[10px] text-[var(--text-muted)]">
                          Architecture
                        </div>
                        <div className="font-mono font-medium mt-0.5 truncate">
                          {inspectData.gguf.architecture ?? "—"}
                        </div>
                      </div>
                      <div className="p-2.5 bg-[var(--bg-surface)]">
                        <div className="text-[10px] text-[var(--text-muted)]">
                          Taille · Couches
                        </div>
                        <div className="font-mono font-medium mt-0.5 tabular-nums">
                          {formatGb(inspectData.gguf.file_size_gb, 2)} ·{" "}
                          {inspectData.gguf.block_count ?? "—"}L
                        </div>
                      </div>
                      <div className="p-2.5 bg-[var(--bg-surface)]">
                        <div className="text-[10px] text-[var(--text-muted)]">
                          Contexte max
                        </div>
                        <div className="font-mono font-medium mt-0.5 tabular-nums">
                          {inspectData.gguf.context_length?.toLocaleString("fr-FR") ?? "—"}
                        </div>
                      </div>
                      <div className="p-2.5 bg-[var(--bg-surface)]">
                        <div className="text-[10px] text-[var(--text-muted)]">
                          Budget GPU net
                        </div>
                        <div className="font-mono font-semibold text-[var(--signal-ok-text)] mt-0.5 tabular-nums">
                          {formatGb(inspectData.hardware.budget_net_gb)}
                        </div>
                      </div>
                    </div>

                    {/* Metadata tags row */}
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <TechTag>
                        {inspectData.hardware.gpu_name ||
                          inspectData.hardware.platform_system ||
                          "Host"}
                      </TechTag>
                      <TechTag>{inspectData.hardware.cpu_cores} cœurs</TechTag>
                      {inspectData.hardware.unified_memory && (
                        <TechTag highlight>Mémoire unifiée</TechTag>
                      )}
                      {inspectData.gguf.is_moe && (
                        <TechTag highlight>
                          MoE {inspectData.gguf.expert_used_count ?? "?"}/
                          {inspectData.gguf.expert_count ?? "?"}
                        </TechTag>
                      )}
                      {inspectData.gguf.has_mtp && (
                        <TechTag highlight>
                          MTP
                          {inspectData.gguf.nextn_predict_layers
                            ? ` (${inspectData.gguf.nextn_predict_layers})`
                            : ""}
                        </TechTag>
                      )}
                      {inspectData.gguf.quantization_types.slice(0, 4).map((q) => (
                        <TechTag key={q}>{q}</TechTag>
                      ))}
                    </div>

                    {/* 3 Preset Cards */}
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
                      {inspectData.presets.map((preset) => {
                        const active = selectedPresetId === preset.id;
                        return (
                          <button
                            key={preset.id}
                            type="button"
                            onClick={() => applyPreset(preset)}
                            className={`text-left p-3 rounded-md border transition-colors cursor-pointer flex flex-col justify-between gap-2 ${
                              active
                                ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                                : "border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--border-strong)]"
                            }`}
                          >
                            <div className="space-y-1">
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-xs font-semibold text-[var(--text-primary)]">
                                  {preset.label}
                                </span>
                                <Badge
                                  tone={preset.fits_budget ? "ok" : "danger"}
                                  mono
                                >
                                  {formatGb(preset.estimated_vram_gb)}
                                </Badge>
                              </div>
                              <p className="text-[11px] text-[var(--text-muted)] leading-snug">
                                {preset.summary}
                              </p>
                            </div>
                            <div className="flex flex-wrap gap-1 pt-0.5">
                              <TechTag>
                                ctx{" "}
                                {(preset.llama_params.ctx_size ?? 0).toLocaleString("fr-FR")}
                              </TechTag>
                              <TechTag>slots {preset.llama_params.parallel ?? 1}</TechTag>
                              {preset.speculative?.type && (
                                <TechTag highlight>{preset.speculative.type}</TechTag>
                              )}
                            </div>
                          </button>
                        );
                      })}
                    </div>

                    {activeWarnings.length > 0 && (
                      <div className="rounded-md border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] p-3 space-y-1 text-xs text-[var(--signal-warn-text)]">
                        {activeWarnings.map((w, idx) => (
                          <div key={idx} className="flex items-start gap-2">
                            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                            <span>{w}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </section>

            {/* Clean Underline Tabs */}
            <div className="flex items-center gap-1 border-b border-[var(--border-subtle)]">
              {(
                [
                  { id: "essential", label: "Essentiel" },
                  { id: "performance", label: "Performance & Qualité" },
                  { id: "speculative", label: "Speculative Decoding" },
                ] as const
              ).map((t) => {
                const active = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setActiveTab(t.id)}
                    className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 -mb-px transition-colors cursor-pointer ${
                      active
                        ? "border-[var(--text-primary)] text-[var(--text-primary)]"
                        : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    <span>{t.label}</span>
                    {t.id === "speculative" && specMode !== "disabled" && (
                      <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)]" />
                    )}
                  </button>
                );
              })}
            </div>

            {/* Tab 1: Essentiel */}
            {activeTab === "essential" && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                  <Field
                    label="Identifiant (ID)"
                    required
                    hint="Minuscules, chiffres, tirets, points, underscores."
                  >
                    <Input
                      mono
                      type="text"
                      value={id}
                      disabled={isEdit}
                      onChange={(e) => setId(e.target.value)}
                      placeholder="qwen3-32b-q4km"
                    />
                  </Field>

                  <Field label="VRAM déclarée (Go)" required>
                    <Input
                      mono
                      type="number"
                      step="0.1"
                      min="0.1"
                      value={vramGb}
                      onChange={(e) => setVramGb(e.target.value)}
                    />
                  </Field>
                </div>

                <Field label="Description">
                  <Input
                    type="text"
                    maxLength={200}
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="Description opérationnelle du modèle…"
                  />
                </Field>

                {/* Capabilities selector */}
                <div>
                  <div className="text-[11px] font-medium text-[var(--text-secondary)] mb-1.5">
                    Capacités exposées
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {ALL_CAPABILITIES.map((cap) => {
                      const active = capabilities.includes(cap);
                      return (
                        <button
                          key={cap}
                          type="button"
                          onClick={() => toggleCapability(cap)}
                          className={`px-2.5 h-7 rounded-md text-xs font-mono border transition-colors cursor-pointer ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-text)] font-medium"
                              : "border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
                          }`}
                        >
                          {cap}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Vision multimodal projector */}
                {visionEnabled && (
                  <div className="rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)] p-3.5 space-y-3">
                    <div className="text-xs font-medium text-[var(--text-primary)]">
                      Projecteur multimodal (requis pour Vision)
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <Field label="mmproj_path" required>
                        {mmprojFiles.length > 0 && (
                          <Select
                            aria-label="Choisir un fichier mmproj"
                            value={
                              mmprojFiles.some((f) => f.path === mmprojPath)
                                ? mmprojPath
                                : ""
                            }
                            onChange={(e) => {
                              if (e.target.value) setMmprojPath(e.target.value);
                            }}
                            className="mb-1.5"
                          >
                            <option value="">— Choisir un mmproj détecté —</option>
                            {mmprojFiles.map((f) => (
                              <option key={f.path} value={f.path}>
                                {f.name} ({f.size_gb} Go)
                              </option>
                            ))}
                          </Select>
                        )}
                        <Input
                          mono
                          type="text"
                          value={mmprojPath}
                          onChange={(e) => setMmprojPath(e.target.value)}
                          placeholder="/models/mmproj-model-f16.gguf"
                        />
                      </Field>

                      <Field
                        label={
                          isEdit
                            ? "mmproj_sha256 (laisser vide pour conserver)"
                            : "mmproj_sha256"
                        }
                        required={!isEdit}
                      >
                        <Input
                          mono
                          type="text"
                          value={mmprojSha256}
                          onChange={(e) => setMmprojSha256(e.target.value)}
                          placeholder="64 caractères hexadécimaux SHA-256"
                        />
                      </Field>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
                  <Field
                    label={`SHA-256 GGUF (optionnel${
                      editingModel?.sha256_configured ? " — déjà configuré" : ""
                    })`}
                    className="md:col-span-2"
                  >
                    <Input
                      mono
                      type="text"
                      value={sha256}
                      onChange={(e) => setSha256(e.target.value)}
                      placeholder="64 caractères hex — attestation SEC-ART-001"
                    />
                  </Field>

                  <Field label="Timeout chargement (s, ≥ 30)">
                    <Input
                      mono
                      type="number"
                      min={30}
                      value={loadTimeout}
                      onChange={(e) => setLoadTimeout(e.target.value)}
                      placeholder="Défaut global"
                    />
                  </Field>

                  <Field
                    label="Inactivité avant déchargement (s)"
                    hint="Vide : réglage global. 0 : jamais déchargé pour inactivité (l'éviction LRU s'applique toujours). Pris en compte au prochain chargement."
                    className="md:col-span-3"
                  >
                    <Input
                      mono
                      type="number"
                      min={0}
                      max={86400}
                      value={idleTimeout}
                      onChange={(e) => setIdleTimeout(e.target.value)}
                      placeholder="Défaut global"
                    />
                  </Field>
                </div>

                <div className="pt-2 border-t border-[var(--border-subtle)]">
                  <Switch
                    checked={enabled}
                    onChange={setEnabled}
                    label="Modèle activé dans le catalogue"
                    description="Visible sur /v1/models et chargeable à la demande par les clés API."
                  />
                </div>
              </div>
            )}

            {/* Tab 2: Performance & Qualité */}
            {activeTab === "performance" && (
              <div className="space-y-5">
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <Field label="ctx_size (-c)">
                    <IntInput
                      mono
                      min={512}
                      step={512}
                      value={llamaParams.ctx_size}
                      onValue={(n) =>
                        updateLlama("ctx_size", n)
                      }
                    />
                  </Field>
                  <Field label="parallel (slots)">
                    <IntInput
                      mono
                      min={1}
                      value={llamaParams.parallel}
                      onValue={(n) =>
                        updateLlama("parallel", n)
                      }
                    />
                  </Field>
                  <Field label="batch_size (-b)">
                    <IntInput
                      mono
                      min={1}
                      value={llamaParams.batch_size}
                      onValue={(n) =>
                        updateLlama("batch_size", n)
                      }
                    />
                  </Field>
                  <Field label="ubatch_size (-ub)">
                    <IntInput
                      mono
                      min={1}
                      value={llamaParams.ubatch_size}
                      onValue={(n) =>
                        updateLlama("ubatch_size", n)
                      }
                    />
                  </Field>
                </div>

                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <Field label="cache_type_k (-ctk)">
                    <Select
                      mono
                      value={llamaParams.cache_type_k}
                      onChange={(e) =>
                        updateLlama("cache_type_k", e.target.value as KvCacheType)
                      }
                    >
                      {KV_CACHE_TYPES.map((ct) => (
                        <option key={ct} value={ct}>
                          {ct}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  <Field label="cache_type_v (-ctv)">
                    <Select
                      mono
                      value={llamaParams.cache_type_v}
                      onChange={(e) =>
                        updateLlama("cache_type_v", e.target.value as KvCacheType)
                      }
                    >
                      {KV_CACHE_TYPES.map((ct) => (
                        <option key={ct} value={ct}>
                          {ct}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  <Field label="n_gpu_layers (-ngl)">
                    <IntInput
                      mono
                      min={0}
                      value={llamaParams.n_gpu_layers}
                      onValue={(n) =>
                        updateLlama(
                          "n_gpu_layers",
                          Math.max(0, n)
                        )
                      }
                    />
                  </Field>
                  <Field label="reasoning_format">
                    <Select
                      mono
                      value={llamaParams.reasoning_format ?? ""}
                      onChange={(e) =>
                        updateLlama(
                          "reasoning_format",
                          (e.target.value || null) as ReasoningFormat | null
                        )
                      }
                    >
                      <option value="">(défaut)</option>
                      <option value="auto">auto</option>
                      <option value="deepseek">deepseek</option>
                      <option value="none">none</option>
                    </Select>
                  </Field>
                </div>

                {/* Feature switches */}
                <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--border-subtle)] overflow-hidden grid grid-cols-1 sm:grid-cols-2 gap-px">
                  <div className="p-3 bg-[var(--bg-canvas)]">
                    <Switch
                      size="sm"
                      checked={llamaParams.flash_attn}
                      onChange={(v) => updateLlama("flash_attn", v)}
                      label="flash_attn"
                      description="Active Flash Attention (-fa on)"
                    />
                  </div>
                  <div className="p-3 bg-[var(--bg-canvas)]">
                    <Switch
                      size="sm"
                      checked={llamaParams.kv_unified}
                      onChange={(v) => updateLlama("kv_unified", v)}
                      label="kv_unified"
                      description="Pool KV partagé entre slots (--kv-unified)"
                    />
                  </div>
                  <div className="p-3 bg-[var(--bg-canvas)]">
                    <Switch
                      size="sm"
                      checked={llamaParams.jinja}
                      onChange={(v) => updateLlama("jinja", v)}
                      label="jinja"
                      description="Force --jinja (déjà actif par défaut sur llama-server)"
                    />
                  </div>
                  <div className="p-3 bg-[var(--bg-canvas)]">
                    <Switch
                      size="sm"
                      checked={llamaParams.no_mmap}
                      onChange={(v) => updateLlama("no_mmap", v)}
                      label="no_mmap"
                      description="Chargement sans mmap (--load-mode none)"
                    />
                  </div>
                </div>

                {/* MoE Offload + Threads + Prompt Similarity */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
                  <div className="p-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
                    <Switch
                      size="sm"
                      checked={llamaParams.cpu_moe}
                      onChange={(checked) => {
                        setLlamaParams((prev) => ({
                          ...prev,
                          cpu_moe: checked,
                          n_cpu_moe: checked ? null : prev.n_cpu_moe,
                        }));
                      }}
                      label="cpu_moe"
                      description="Tous experts CPU"
                    />
                  </div>

                  <Field label="n_cpu_moe (partiel)">
                    <Input
                      mono
                      type="number"
                      min={1}
                      disabled={llamaParams.cpu_moe}
                      value={llamaParams.n_cpu_moe ?? ""}
                      onChange={(e) => {
                        const val = toIntOrNull(e.target.value);
                        setLlamaParams((prev) => ({
                          ...prev,
                          cpu_moe: val !== null ? false : prev.cpu_moe,
                          n_cpu_moe: val,
                        }));
                      }}
                      placeholder={llamaParams.cpu_moe ? "Inactif (cpu_moe)" : "Optionnel"}
                    />
                  </Field>

                  <Field label="slot_prompt_similarity">
                    <Input
                      mono
                      type="number"
                      step="0.05"
                      min={0}
                      max={1}
                      value={llamaParams.slot_prompt_similarity ?? ""}
                      onChange={(e) =>
                        updateLlama("slot_prompt_similarity", toFloatOrNull(e.target.value))
                      }
                      placeholder="0.5"
                    />
                  </Field>

                  <Field
                    label="cache_ram_mib"
                    hint="RAM de l'hôte (pas de VRAM) · 0 = désactivé, -1 = sans limite"
                  >
                    <Input
                      mono
                      type="number"
                      step="1"
                      min={-1}
                      max={1048576}
                      value={llamaParams.cache_ram_mib ?? ""}
                      onChange={(e) => updateLlama("cache_ram_mib", toIntOrNull(e.target.value))}
                      placeholder="défaut de llama-server (8192 Mio)"
                    />
                  </Field>

                  <div className="grid grid-cols-2 gap-2">
                    <Field label="threads">
                      <IntInput
                        mono
                        min={1}
                        value={llamaParams.threads}
                        onValue={(n) =>
                          updateLlama("threads", n)
                        }
                      />
                    </Field>
                    <Field label="http">
                      <IntInput
                        mono
                        min={1}
                        value={llamaParams.threads_http}
                        onValue={(n) =>
                          updateLlama(
                            "threads_http",
                            n
                          )
                        }
                      />
                    </Field>
                  </div>
                </div>

                {/* Sampling defaults */}
                <div className="pt-3 border-t border-[var(--border-subtle)] space-y-2.5">
                  <div className="text-[11px] font-medium text-[var(--text-secondary)]">
                    Paramètres de sampling par défaut (optionnels)
                  </div>
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-2.5">
                    <Field label="temp (≥ 0)">
                      <Input
                        mono
                        type="number"
                        step="0.05"
                        min={0}
                        value={llamaParams.temp ?? ""}
                        onChange={(e) => updateLlama("temp", toFloatOrNull(e.target.value))}
                        placeholder="—"
                      />
                    </Field>
                    <Field label="top_p (0–1]">
                      <Input
                        mono
                        type="number"
                        step="0.05"
                        min={0.01}
                        max={1}
                        value={llamaParams.top_p ?? ""}
                        onChange={(e) => updateLlama("top_p", toFloatOrNull(e.target.value))}
                        placeholder="—"
                      />
                    </Field>
                    <Field label="top_k (≥ 0)">
                      <Input
                        mono
                        type="number"
                        min={0}
                        value={llamaParams.top_k ?? ""}
                        onChange={(e) => updateLlama("top_k", toIntOrNull(e.target.value))}
                        placeholder="—"
                      />
                    </Field>
                    <Field label="min_p [0–1]">
                      <Input
                        mono
                        type="number"
                        step="0.01"
                        min={0}
                        max={1}
                        value={llamaParams.min_p ?? ""}
                        onChange={(e) => updateLlama("min_p", toFloatOrNull(e.target.value))}
                        placeholder="—"
                      />
                    </Field>
                    <Field label="presence_penalty">
                      <Input
                        mono
                        type="number"
                        step="0.1"
                        min={-2}
                        max={2}
                        value={llamaParams.presence_penalty ?? ""}
                        onChange={(e) =>
                          updateLlama("presence_penalty", toFloatOrNull(e.target.value))
                        }
                        placeholder="[-2, 2]"
                      />
                    </Field>
                  </div>
                </div>
              </div>
            )}

            {/* Tab 3: Speculative Decoding */}
            {activeTab === "speculative" && (
              <div className="space-y-4">
                <div>
                  <div className="text-[11px] font-medium text-[var(--text-secondary)] mb-2">
                    Stratégie de décodage spéculatif
                  </div>
                  <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
                    {(
                      [
                        { id: "disabled", label: "Désactivé", hint: "Décodage standard" },
                        { id: "mtp", label: "MTP", hint: "Intégré au GGUF ou fichier compagnon" },
                        { id: "draft", label: "Modèle Draft", hint: "Petit GGUF de la même famille" },
                        { id: "eagle3", label: "EAGLE-3", hint: "Tête convertie, GGUF séparé" },
                        { id: "dflash", label: "DFlash", hint: "Tête convertie, GGUF séparé" },
                        { id: "dflash2", label: "DFlash 2", hint: "Tête DFlash 2, GGUF séparé" },
                        { id: "ngram-mod", label: "N-gram Mod", hint: "Code & agents (réf. llama.cpp)" },
                        { id: "ngram-simple", label: "N-gram Simple", hint: "Prédiction contexte" },
                        { id: "ngram-cache", label: "N-gram Cache", hint: "Sans réglage, 8 tokens" },
                      ] as const
                    ).map((m) => {
                      const active = specMode === m.id;
                      return (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => setSpecMode(m.id)}
                          className={`text-left p-2.5 rounded-md border transition-colors cursor-pointer ${
                            active
                              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-canvas)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <div className="text-xs font-medium text-[var(--text-primary)]">
                            {m.label}
                          </div>
                          <div className="text-[11px] text-[var(--text-muted)] mt-0.5">
                            {m.hint}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {specMode !== "disabled" && (
                  <div className="space-y-4 pt-2">
                    {specMode === "ngram-cache" && (
                      <p className="text-[11px] text-[var(--text-muted)]">
                        Aucun réglage pour ce mode : llama-server drafte 8 tokens par étape à
                        partir d'un cache de n-grammes du contexte.
                      </p>
                    )}
                    {SPEC_TUNABLES[specMode].draft_max && (
                      <div className="grid grid-cols-3 gap-3">
                        <Field label="draft_max (≥ 1)" hint={SPEC_TUNABLES[specMode].draft_max}>
                          <IntInput
                            mono
                            min={1}
                            value={specDraftMax}
                            onValue={(n) =>
                              setSpecDraftMax(n)
                            }
                          />
                        </Field>
                        {SPEC_TUNABLES[specMode].draft_min && (
                          <Field label="draft_min (≥ 0)" hint={SPEC_TUNABLES[specMode].draft_min}>
                            <IntInput
                              mono
                              min={0}
                              value={specDraftMin}
                              onValue={(n) =>
                                setSpecDraftMin(n)
                              }
                            />
                          </Field>
                        )}
                        {SPEC_TUNABLES[specMode].draft_p_min && (
                          <Field label="draft_p_min [0–1]" hint={SPEC_TUNABLES[specMode].draft_p_min}>
                            <Input
                              mono
                              type="number"
                              step="0.05"
                              min={0}
                              max={1}
                              value={specDraftPMin}
                              onChange={(e) => setSpecDraftPMin(e.target.value)}
                            />
                          </Field>
                        )}
                      </div>
                    )}

                    {(isDraftFileType(specMode) || specMode === "mtp") && (
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 p-3.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-canvas)]">
                        <Field
                          label={specMode === "mtp" ? "draft_path (optionnel — MTP compagnon)" : "draft_path"}
                          required={isDraftFileType(specMode)}
                          className="md:col-span-2"
                        >
                          {modelFiles.length > 0 && (
                            <Select
                              aria-label="Choisir un fichier draft GGUF"
                              value={
                                modelFiles.some((f) => f.path === specDraftPath)
                                  ? specDraftPath
                                  : ""
                              }
                              onChange={(e) => {
                                if (e.target.value) setSpecDraftPath(e.target.value);
                              }}
                              className="mb-1.5"
                            >
                              <option value="">— Choisir un GGUF draft —</option>
                              {modelFiles.map((f) => (
                                <option key={f.path} value={f.path}>
                                  {f.name} ({f.size_gb} Go)
                                </option>
                              ))}
                            </Select>
                          )}
                          <Input
                            mono
                            type="text"
                            value={specDraftPath}
                            onChange={(e) => setSpecDraftPath(e.target.value)}
                            placeholder="/models/draft-0.5b-Q4_K_M.gguf"
                          />
                        </Field>

                        <Field label="draft_gpu_layers" hint="--spec-draft-ngl">
                          <Input
                            mono
                            type="number"
                            min={0}
                            value={specDraftGpuLayers}
                            onChange={(e) => setSpecDraftGpuLayers(e.target.value)}
                            placeholder="999"
                          />
                        </Field>

                        <Field
                          label="draft_cache_type_k / _v"
                          hint="--spec-draft-type-k/-v · vide = f16, quel que soit le cache de la cible"
                          className="md:col-span-3"
                        >
                          <div className="grid grid-cols-2 gap-2">
                            {(
                              [
                                [specDraftCacheK, setSpecDraftCacheK, "K"],
                                [specDraftCacheV, setSpecDraftCacheV, "V"],
                              ] as const
                            ).map(([value, setter, label]) => (
                              <Select
                                key={label}
                                mono
                                value={value}
                                aria-label={`Cache ${label} du draft`}
                                onChange={(e) => setter(e.target.value)}
                              >
                                <option value="">{label} : f16 (défaut llama.cpp)</option>
                                {KV_CACHE_TYPES.map((ct) => (
                                  <option key={ct} value={ct}>
                                    {label} : {ct}
                                  </option>
                                ))}
                              </Select>
                            ))}
                          </div>
                        </Field>

                        <Field label="draft_sha256 (optionnel)" className="md:col-span-3">
                          <Input
                            mono
                            type="text"
                            value={specDraftSha256}
                            onChange={(e) => setSpecDraftSha256(e.target.value)}
                            placeholder="64 caractères hexadécimaux SHA-256"
                          />
                        </Field>
                      </div>
                    )}

                    {(SPEC_TUNABLES[specMode].ngram_n || SPEC_TUNABLES[specMode].ngram_m) && (
                      <div className="grid grid-cols-2 gap-3 p-3.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
                        {SPEC_TUNABLES[specMode].ngram_n && (
                          <Field
                            label="ngram_n (taille du n-gramme cherché)"
                            hint={SPEC_TUNABLES[specMode].ngram_n}
                          >
                            <Input
                              mono
                              type="number"
                              min={1}
                              max={1024}
                              value={specNgramN}
                              onChange={(e) => setSpecNgramN(e.target.value)}
                              placeholder={specMode === "ngram-mod" ? "24" : "12"}
                            />
                          </Field>
                        )}
                        {SPEC_TUNABLES[specMode].ngram_m && (
                          <Field
                            label="ngram_m (tokens draftés)"
                            hint={SPEC_TUNABLES[specMode].ngram_m}
                          >
                            <Input
                              mono
                              type="number"
                              min={1}
                              max={1024}
                              value={specNgramM}
                              onChange={(e) => setSpecNgramM(e.target.value)}
                              placeholder="48"
                            />
                          </Field>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Live llama-server command preview */}
            <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-terminal)] text-zinc-200 overflow-hidden">
              <div className="flex items-center justify-between px-3.5 py-2 border-b border-white/10">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-zinc-400">
                  <Terminal className="w-3.5 h-3.5 text-zinc-400" />
                  llama-server (aperçu sans secrets)
                </span>
                <button
                  type="button"
                  onClick={handleCopyCmd}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-[4px] text-[11px] text-zinc-300 hover:bg-white/10 transition-colors cursor-pointer"
                >
                  {copiedCmd ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-400" />
                      <span>Copié</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3" />
                      <span>Copier</span>
                    </>
                  )}
                </button>
              </div>
              <pre className="p-3.5 text-[11px] font-mono whitespace-pre-wrap break-all leading-relaxed">
                {commandTokens.map((tok, i) => (
                  <span key={`${i}-${tok}`}>
                    {i > 0 ? " " : ""}
                    <span
                      className={
                        i === 0
                          ? "text-zinc-100 font-semibold"
                          : tok.startsWith("-")
                            ? "text-indigo-300"
                            : "text-zinc-300"
                      }
                    >
                      {tok}
                    </span>
                  </span>
                ))}
              </pre>
            </section>

            {formError && (
              <div className="flex items-start gap-2 p-3 rounded-md border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] text-[var(--signal-danger-text)] text-xs">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>{formError}</span>
              </div>
            )}
          </div>

          {/* Sticky Footer */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-3.5 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] shrink-0">
            <span className="text-[11px] text-[var(--text-muted)]">
              {isEdit
                ? "Un changement de paramètres de lancement déclenche le déchargement (hot-reload)."
                : "Écriture atomique dans models.yaml sans chargement immédiat."}
            </span>
            <div className="flex items-center gap-2">
              <Button variant="secondary" disabled={saving} onClick={onClose}>
                Annuler
              </Button>
              <Button
                variant="primary"
                disabled={saving}
                onClick={() => submitSave(false)}
              >
                {saving
                  ? "Enregistrement…"
                  : isEdit
                    ? "Enregistrer"
                    : "Ajouter le modèle"}
              </Button>
            </div>
          </div>
        </div>
      </div>

      <BusyConflictDialog
        open={busyConflict !== null}
        title={`Modèle « ${editingModel?.id ?? ""} » occupé`}
        detail={busyConflict ?? ""}
        busy={saving}
        onCancel={() => setBusyConflict(null)}
        onRetry={() => submitSave(false)}
        onForce={() => submitSave(true)}
      />
    </>
  );
}
