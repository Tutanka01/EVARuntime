import { useEffect, useMemo, useState } from "react";
import {
  X,
  Search,
  Sparkles,
  Zap,
  Shield,
  Sliders,
  Cpu,
  AlertTriangle,
  Copy,
  Check,
  Terminal,
  FileCode2,
  Layers,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  buildLlamaCommandPreview,
  mergeLlamaParams,
  SPEC_DRAFT_DEFAULTS,
  SPEC_TUNABLES,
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
import { Badge } from "./Badge";
import { BusyConflictDialog } from "./Modal";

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

function cleanSpeculative(
  mode: SpecMode,
  raw: {
    draft_max: number;
    draft_min: number;
    draft_p_min: number;
    draft_path: string;
    draft_sha256: string;
    draft_gpu_layers: string;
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
  if (mode === "draft") {
    base.draft_path = raw.draft_path.trim() || null;
    base.draft_sha256 = raw.draft_sha256.trim() || null;
    base.draft_gpu_layers = toIntOrNull(raw.draft_gpu_layers);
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
  const [specNgramN, setSpecNgramN] = useState("");
  const [specNgramM, setSpecNgramM] = useState("");

  // Save state
  const [saving, setSaving] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [busyConflict, setBusyConflict] = useState<string | null>(null);

  // Hydrate form when drawer opens
  useEffect(() => {
    if (!open) return;
    setActiveTab("essential");
    setFormError(null);
    setBusyConflict(null);
    setInspectData(null);
    setSelectedPresetId(null);
    setActiveWarnings([]);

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
      setLlamaParams(mergeLlamaParams());
      setSpecMode("disabled");
      setSpecDraftMax(16);
      setSpecDraftMin(0);
      setSpecDraftPMin("0.0");
      setSpecDraftPath("");
      setSpecDraftSha256("");
      setSpecDraftGpuLayers("");
      setSpecNgramN("");
      setSpecNgramM("");
    }

    setLoadingFiles(true);
    api
      .listModelFiles()
      .then((res) => {
        setFiles(res.files);
        setAllowedDirs(res.allowed_dirs);
      })
      .catch(() => {
        setFiles([]);
      })
      .finally(() => setLoadingFiles(false));
  }, [open, editingModel]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busyConflict) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, busyConflict, onClose]);

  const builtSpeculative = useMemo(
    () =>
      cleanSpeculative(specMode, {
        draft_max: specDraftMax,
        draft_min: specDraftMin,
        draft_p_min: Number.parseFloat(specDraftPMin) || 0,
        draft_path: specDraftPath,
        draft_sha256: specDraftSha256,
        draft_gpu_layers: specDraftGpuLayers,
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
      specNgramN,
      specNgramM,
    ]
  );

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
      onNotify("info", `GGUF inspecté : ${res.gguf.architecture ?? "inconnu"} (${formatGb(res.gguf.file_size_gb)})`);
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
      setSpecNgramN(sp.ngram_n !== null && sp.ngram_n !== undefined ? String(sp.ngram_n) : "");
      setSpecNgramM(sp.ngram_m !== null && sp.ngram_m !== undefined ? String(sp.ngram_m) : "");
    } else {
      setSpecMode("disabled");
    }
    onNotify("success", `Profil « ${preset.label} » appliqué.`);
  }

  function toggleCapability(cap: ModelCapability) {
    setCapabilities((prev) => {
      if (prev.includes(cap)) {
        if (prev.length === 1) return prev; // au moins une capability obligatoire
        return prev.filter((c) => c !== cap);
      }
      return [...prev, cap];
    });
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
    if (builtSpeculative?.type === "draft" && !builtSpeculative.draft_path) {
      setFormError("draft_path est obligatoire pour le mode Modèle Draft.");
      return;
    }

    const sanitizedLlama: LlamaParams = {
      ...llamaParams,
      n_gpu_layers: Math.max(0, Math.trunc(llamaParams.n_gpu_layers)),
      ctx_size: Math.max(512, Math.trunc(llamaParams.ctx_size)),
      parallel: Math.max(1, Math.trunc(llamaParams.parallel)),
      batch_size: Math.max(1, Math.trunc(llamaParams.batch_size)),
      ubatch_size: Math.max(1, Math.trunc(llamaParams.ubatch_size)),
      threads: Math.max(1, Math.trunc(llamaParams.threads)),
      threads_http: Math.max(1, Math.trunc(llamaParams.threads_http)),
      n_cpu_moe: llamaParams.cpu_moe
        ? null
        : llamaParams.n_cpu_moe !== null
          ? Math.max(1, Math.trunc(llamaParams.n_cpu_moe))
          : null,
      top_k:
        llamaParams.top_k !== null ? Math.max(0, Math.trunc(llamaParams.top_k)) : null,
    };

    const parsedTimeout = toIntOrNull(loadTimeout);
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
          llama_params: sanitizedLlama,
          speculative: builtSpeculative,
          load_timeout_seconds: parsedTimeout,
        };
        if (trimmedMmproj !== (editingModel.mmproj_path ?? null)) {
          patch.mmproj_path = trimmedMmproj;
        }
        if (trimmedMmprojSha) {
          patch.mmproj_sha256 = trimmedMmprojSha;
        }
        if (trimmedSha) {
          patch.sha256 = trimmedSha;
        }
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
        className="fixed inset-0 z-40 flex justify-end bg-slate-950/65 backdrop-blur-xs"
        role="dialog"
        aria-modal="true"
        onClick={(e) => {
          if (e.target === e.currentTarget) onClose();
        }}
      >
        <div className="w-full max-w-4xl h-full flex flex-col bg-white dark:bg-[#0d1321] border-l border-slate-200 dark:border-slate-800 shadow-2xl">
          {/* Header */}
          <div className="flex items-center justify-between gap-4 px-6 py-4 border-b border-slate-200 dark:border-slate-800">
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-9 h-9 rounded-xl bg-cyan-500/12 border border-cyan-500/25 flex items-center justify-center text-cyan-600 dark:text-cyan-400 shrink-0">
                <Sliders className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <h2 className="text-base font-semibold text-slate-900 dark:text-white truncate">
                  {isEdit
                    ? `Optimiser & Éditer — ${editingModel.id}`
                    : "Ajouter & Optimiser un modèle GGUF"}
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Inspection GGUF, presets matériels automatiques et réglages complets llama-server
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="Fermer le tiroir"
              className="p-2 rounded-lg text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Scrollable Body */}
          <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
            {/* GGUF Discovery & Inspection Bar */}
            <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50 p-4 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-300">
                  <FileCode2 className="w-4 h-4 text-cyan-500" />
                  <span>Fichier GGUF &amp; Auto-Tuning</span>
                </div>
                {allowedDirs.length > 0 && (
                  <span className="text-[11px] font-mono text-slate-500 truncate max-w-xs">
                    Allowlist: {allowedDirs.join(", ")}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
                {!isEdit && modelFiles.length > 0 && (
                  <div className="md:col-span-5">
                    <select
                      aria-label="Choisir un fichier GGUF découvert"
                      value={modelFiles.some((f) => f.path === path) ? path : ""}
                      onChange={(e) => {
                        const val = e.target.value;
                        if (val) {
                          setPath(val);
                          if (!id.trim()) setId(suggestModelId(val));
                        }
                      }}
                      className="w-full px-3 py-2 text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-800 dark:text-slate-200"
                    >
                      <option value="">
                        {loadingFiles
                          ? "Scan des répertoires…"
                          : `— Sélectionner un GGUF (${modelFiles.length}) —`}
                      </option>
                      {modelFiles.map((f) => (
                        <option key={f.path} value={f.path}>
                          {f.name} ({f.size_gb} Go)
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                <div className={!isEdit && modelFiles.length > 0 ? "md:col-span-5" : "md:col-span-9"}>
                  <input
                    type="text"
                    value={path}
                    disabled={isEdit}
                    onChange={(e) => setPath(e.target.value)}
                    placeholder="/models/mon-modele-Q4_K_M.gguf"
                    className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 disabled:opacity-60"
                  />
                </div>

                <div className={!isEdit && modelFiles.length > 0 ? "md:col-span-2" : "md:col-span-3"}>
                  <button
                    type="button"
                    disabled={inspecting || !path.trim()}
                    onClick={handleInspect}
                    className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition cursor-pointer disabled:opacity-50"
                  >
                    <Search className="w-3.5 h-3.5" />
                    <span>{inspecting ? "Analyse…" : "Inspecter GGUF"}</span>
                  </button>
                </div>
              </div>

              {/* Inspected Specs + Hardware */}
              {inspectData && (
                <div className="space-y-3 pt-2 border-t border-slate-200 dark:border-slate-800">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {/* GGUF Card */}
                    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950/70 p-3.5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                          Spécifications GGUF
                        </span>
                        <div className="flex items-center gap-1.5">
                          {inspectData.gguf.is_moe && (
                            <Badge tone="amber">
                              MoE {inspectData.gguf.expert_used_count ?? "?"}/{inspectData.gguf.expert_count ?? "?"}
                            </Badge>
                          )}
                          {inspectData.gguf.has_mtp && (
                            <Badge tone="violet">
                              MTP détecté
                              {inspectData.gguf.nextn_predict_layers
                                ? ` (${inspectData.gguf.nextn_predict_layers})`
                                : ""}
                            </Badge>
                          )}
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
                        <div className="flex justify-between">
                          <span className="text-slate-500">Architecture</span>
                          <span className="font-mono font-medium">
                            {inspectData.gguf.architecture ?? "—"}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">Taille fichier</span>
                          <span className="font-mono font-medium">
                            {formatGb(inspectData.gguf.file_size_gb, 2)}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">Couches</span>
                          <span className="font-mono font-medium">
                            {inspectData.gguf.block_count ?? "—"}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">Contexte max</span>
                          <span className="font-mono font-medium">
                            {inspectData.gguf.context_length?.toLocaleString("fr-FR") ?? "—"}
                          </span>
                        </div>
                      </div>
                      {inspectData.gguf.quantization_types.length > 0 && (
                        <div className="flex flex-wrap gap-1 pt-1">
                          {inspectData.gguf.quantization_types.slice(0, 6).map((q) => (
                            <Badge key={q} tone="slate">
                              {q}
                            </Badge>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Hardware Card */}
                    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950/70 p-3.5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                          <Cpu className="w-3.5 h-3.5 text-cyan-500" />
                          Profil Matériel
                        </span>
                        {inspectData.hardware.unified_memory && (
                          <Badge tone="cyan">Mémoire Unifiée</Badge>
                        )}
                      </div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
                        <div className="col-span-2 flex justify-between gap-2">
                          <span className="text-slate-500">GPU</span>
                          <span className="font-mono font-medium truncate">
                            {inspectData.hardware.gpu_name || inspectData.hardware.platform_system || "—"}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">Budget Net</span>
                          <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                            {formatGb(inspectData.hardware.budget_net_gb)}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-500">Cœurs CPU</span>
                          <span className="font-mono font-medium">
                            {inspectData.hardware.cpu_cores}
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* 3 Preset Cards */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                    {inspectData.presets.map((preset) => {
                      const active = selectedPresetId === preset.id;
                      const PresetIcon =
                        preset.id === "max_speed"
                          ? Zap
                          : preset.id === "max_quality"
                            ? Shield
                            : Sparkles;
                      return (
                        <button
                          key={preset.id}
                          type="button"
                          onClick={() => applyPreset(preset)}
                          className={`text-left p-3.5 rounded-xl border transition cursor-pointer flex flex-col justify-between gap-2 ${
                            active
                              ? "border-cyan-500 bg-cyan-500/10 ring-1 ring-cyan-500/40"
                              : "border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950/70 hover:border-cyan-500/50"
                          }`}
                        >
                          <div className="space-y-1">
                            <div className="flex items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900 dark:text-white">
                                <PresetIcon className="w-3.5 h-3.5 text-cyan-500" />
                                {preset.label}
                              </span>
                              <Badge tone={preset.fits_budget ? "emerald" : "rose"}>
                                {formatGb(preset.estimated_vram_gb)}
                              </Badge>
                            </div>
                            <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug">
                              {preset.summary}
                            </p>
                          </div>
                          <div className="flex flex-wrap gap-1 pt-1">
                            <Badge tone="slate">
                              ctx {(preset.llama_params.ctx_size ?? 0).toLocaleString("fr-FR")}
                            </Badge>
                            <Badge tone="slate">slots {preset.llama_params.parallel ?? 1}</Badge>
                            {preset.speculative?.type && (
                              <Badge tone="violet">{preset.speculative.type}</Badge>
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {activeWarnings.length > 0 && (
                    <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 space-y-1 text-xs text-amber-800 dark:text-amber-200">
                      {activeWarnings.map((w, idx) => (
                        <div key={idx} className="flex items-start gap-2">
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-500" />
                          <span>{w}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* Tabs */}
            <div className="flex items-center gap-1 border-b border-slate-200 dark:border-slate-800">
              {(
                [
                  { id: "essential", label: "1. Essentiel" },
                  { id: "performance", label: "2. Performance & Qualité" },
                  { id: "speculative", label: "3. Speculative Decoding" },
                ] as const
              ).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setActiveTab(t.id)}
                  className={`px-4 py-2.5 text-xs font-semibold border-b-2 transition cursor-pointer ${
                    activeTab === t.id
                      ? "border-cyan-500 text-cyan-600 dark:text-cyan-400"
                      : "border-transparent text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {/* Tab 1: Essentiel */}
            {activeTab === "essential" && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      Identifiant (ID) *
                    </label>
                    <input
                      type="text"
                      value={id}
                      disabled={isEdit}
                      onChange={(e) => setId(e.target.value)}
                      placeholder="qwen3-32b-q4km"
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 disabled:opacity-60"
                    />
                    <p className="text-[11px] text-slate-500 mt-1">
                      Minuscules, chiffres, tirets, points, underscores.
                    </p>
                  </div>

                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      VRAM déclarée (Go) *
                    </label>
                    <input
                      type="number"
                      step="0.1"
                      min="0.1"
                      value={vramGb}
                      onChange={(e) => setVramGb(e.target.value)}
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                    Description
                  </label>
                  <input
                    type="text"
                    maxLength={200}
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="Description opérationnelle du modèle…"
                    className="w-full px-3 py-2 text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                  />
                </div>

                {/* Capabilities chips */}
                <div>
                  <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
                    Capacités
                  </label>
                  <div className="flex flex-wrap gap-2">
                    {ALL_CAPABILITIES.map((cap) => {
                      const active = capabilities.includes(cap);
                      return (
                        <button
                          key={cap}
                          type="button"
                          onClick={() => toggleCapability(cap)}
                          className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition cursor-pointer ${
                            active
                              ? "border-cyan-500 bg-cyan-500/15 text-cyan-700 dark:text-cyan-300"
                              : "border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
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
                  <div className="rounded-xl border border-violet-500/30 bg-violet-500/5 p-4 space-y-3">
                    <div className="text-xs font-semibold text-violet-700 dark:text-violet-300 flex items-center gap-1.5">
                      <Layers className="w-3.5 h-3.5" />
                      Projecteur Multimodal (requis pour Vision)
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div>
                        <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                          mmproj_path *
                        </label>
                        {mmprojFiles.length > 0 && (
                          <select
                            aria-label="Choisir un fichier mmproj"
                            value={mmprojFiles.some((f) => f.path === mmprojPath) ? mmprojPath : ""}
                            onChange={(e) => {
                              if (e.target.value) setMmprojPath(e.target.value);
                            }}
                            className="w-full mb-1.5 px-3 py-1.5 text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                          >
                            <option value="">— Choisir un mmproj détecté —</option>
                            {mmprojFiles.map((f) => (
                              <option key={f.path} value={f.path}>
                                {f.name} ({f.size_gb} Go)
                              </option>
                            ))}
                          </select>
                        )}
                        <input
                          type="text"
                          value={mmprojPath}
                          onChange={(e) => setMmprojPath(e.target.value)}
                          placeholder="/models/mmproj-model-f16.gguf"
                          className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                        />
                      </div>
                      <div>
                        <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                          mmproj_sha256 {isEdit ? "(laisser vide pour conserver)" : "*"}
                        </label>
                        <input
                          type="text"
                          value={mmprojSha256}
                          onChange={(e) => setMmprojSha256(e.target.value)}
                          placeholder="64 caractères hexadécimaux SHA-256"
                          className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                        />
                      </div>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <div className="md:col-span-2">
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      SHA-256 GGUF (optionnel{editingModel?.sha256_configured ? " — déjà configuré" : ""})
                    </label>
                    <input
                      type="text"
                      value={sha256}
                      onChange={(e) => setSha256(e.target.value)}
                      placeholder="64 hex chars — attestation d'intégrité SEC-ART-001"
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      Timeout chargement (s, ≥ 30)
                    </label>
                    <input
                      type="number"
                      min={30}
                      value={loadTimeout}
                      onChange={(e) => setLoadTimeout(e.target.value)}
                      placeholder="Défaut global"
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                </div>

                <label className="inline-flex items-center gap-2.5 text-xs font-medium cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={enabled}
                    onChange={(e) => setEnabled(e.target.checked)}
                    className="rounded border-slate-400 text-cyan-600 focus:ring-cyan-500"
                  />
                  <span>Modèle activé dans le catalogue public (/v1/models)</span>
                </label>
              </div>
            )}

            {/* Tab 2: Performance & Qualité */}
            {activeTab === "performance" && (
              <div className="space-y-5">
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3.5">
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      ctx_size (-c)
                    </label>
                    <input
                      type="number"
                      min={512}
                      step={512}
                      value={llamaParams.ctx_size}
                      onChange={(e) =>
                        updateLlama("ctx_size", Number.parseInt(e.target.value, 10) || 512)
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      parallel (slots)
                    </label>
                    <input
                      type="number"
                      min={1}
                      value={llamaParams.parallel}
                      onChange={(e) =>
                        updateLlama("parallel", Number.parseInt(e.target.value, 10) || 1)
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      batch_size (-b)
                    </label>
                    <input
                      type="number"
                      min={1}
                      value={llamaParams.batch_size}
                      onChange={(e) =>
                        updateLlama("batch_size", Number.parseInt(e.target.value, 10) || 1)
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      ubatch_size (-ub)
                    </label>
                    <input
                      type="number"
                      min={1}
                      value={llamaParams.ubatch_size}
                      onChange={(e) =>
                        updateLlama("ubatch_size", Number.parseInt(e.target.value, 10) || 1)
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 md:grid-cols-4 gap-3.5">
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      cache_type_k (-ctk)
                    </label>
                    <select
                      value={llamaParams.cache_type_k}
                      onChange={(e) =>
                        updateLlama("cache_type_k", e.target.value as KvCacheType)
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    >
                      {KV_CACHE_TYPES.map((ct) => (
                        <option key={ct} value={ct}>
                          {ct}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      cache_type_v (-ctv)
                    </label>
                    <select
                      value={llamaParams.cache_type_v}
                      onChange={(e) =>
                        updateLlama("cache_type_v", e.target.value as KvCacheType)
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    >
                      {KV_CACHE_TYPES.map((ct) => (
                        <option key={ct} value={ct}>
                          {ct}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      n_gpu_layers (-ngl)
                    </label>
                    <input
                      type="number"
                      min={0}
                      value={llamaParams.n_gpu_layers}
                      onChange={(e) =>
                        updateLlama(
                          "n_gpu_layers",
                          Math.max(0, Number.parseInt(e.target.value, 10) || 0)
                        )
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      reasoning_format
                    </label>
                    <select
                      value={llamaParams.reasoning_format ?? ""}
                      onChange={(e) =>
                        updateLlama(
                          "reasoning_format",
                          (e.target.value || null) as ReasoningFormat | null
                        )
                      }
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    >
                      <option value="">(défaut llama.cpp)</option>
                      <option value="auto">auto</option>
                      <option value="deepseek">deepseek</option>
                      <option value="none">none</option>
                    </select>
                  </div>
                </div>

                {/* Feature flags */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3 p-3.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/50">
                  <label className="flex items-center gap-2 text-xs cursor-pointer">
                    <input
                      type="checkbox"
                      checked={llamaParams.flash_attn}
                      onChange={(e) => updateLlama("flash_attn", e.target.checked)}
                    />
                    <span>flash_attn (-fa on)</span>
                  </label>
                  <label className="flex items-center gap-2 text-xs cursor-pointer">
                    <input
                      type="checkbox"
                      checked={llamaParams.kv_unified}
                      onChange={(e) => updateLlama("kv_unified", e.target.checked)}
                    />
                    <span>kv_unified (--kv-unified)</span>
                  </label>
                  <label className="flex items-center gap-2 text-xs cursor-pointer">
                    <input
                      type="checkbox"
                      checked={llamaParams.jinja}
                      onChange={(e) => updateLlama("jinja", e.target.checked)}
                    />
                    <span>jinja (force --jinja, déjà actif par défaut)</span>
                  </label>
                  <label className="flex items-center gap-2 text-xs cursor-pointer">
                    <input
                      type="checkbox"
                      checked={llamaParams.no_mmap}
                      onChange={(e) => updateLlama("no_mmap", e.target.checked)}
                    />
                    <span>no_mmap (--load-mode none)</span>
                  </label>
                </div>

                {/* MoE Offload (mutually exclusive) + threads + prompt similarity */}
                <div className="grid grid-cols-1 md:grid-cols-4 gap-3.5 items-end">
                  <div className="p-3 rounded-xl border border-slate-200 dark:border-slate-800">
                    <label className="flex items-center gap-2 text-xs font-medium cursor-pointer">
                      <input
                        type="checkbox"
                        checked={llamaParams.cpu_moe}
                        onChange={(e) => {
                          const checked = e.target.checked;
                          setLlamaParams((prev) => ({
                            ...prev,
                            cpu_moe: checked,
                            n_cpu_moe: checked ? null : prev.n_cpu_moe,
                          }));
                        }}
                      />
                      <span>cpu_moe (tous experts CPU)</span>
                    </label>
                  </div>

                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      n_cpu_moe (couches partielles)
                    </label>
                    <input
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
                      placeholder={llamaParams.cpu_moe ? "Désactivé par cpu_moe" : "Optionnel"}
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 disabled:opacity-50"
                    />
                  </div>

                  <div>
                    <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                      slot_prompt_similarity (0–1)
                    </label>
                    <input
                      type="number"
                      step="0.05"
                      min={0}
                      max={1}
                      value={llamaParams.slot_prompt_similarity ?? ""}
                      onChange={(e) =>
                        updateLlama("slot_prompt_similarity", toFloatOrNull(e.target.value))
                      }
                      placeholder="ex: 0.5"
                      className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                        threads
                      </label>
                      <input
                        type="number"
                        min={1}
                        value={llamaParams.threads}
                        onChange={(e) =>
                          updateLlama("threads", Number.parseInt(e.target.value, 10) || 1)
                        }
                        className="w-full px-2.5 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                        http
                      </label>
                      <input
                        type="number"
                        min={1}
                        value={llamaParams.threads_http}
                        onChange={(e) =>
                          updateLlama(
                            "threads_http",
                            Number.parseInt(e.target.value, 10) || 1
                          )
                        }
                        className="w-full px-2.5 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                      />
                    </div>
                  </div>
                </div>

                {/* Sampling defaults */}
                <div className="space-y-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                    Paramètres de sampling par défaut (optionnels)
                  </div>
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                    <div>
                      <label className="block text-xs text-slate-500 mb-1">temp (≥ 0)</label>
                      <input
                        type="number"
                        step="0.05"
                        min={0}
                        value={llamaParams.temp ?? ""}
                        onChange={(e) => updateLlama("temp", toFloatOrNull(e.target.value))}
                        placeholder="—"
                        className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-500 mb-1">top_p (0–1]</label>
                      <input
                        type="number"
                        step="0.05"
                        min={0.01}
                        max={1}
                        value={llamaParams.top_p ?? ""}
                        onChange={(e) => updateLlama("top_p", toFloatOrNull(e.target.value))}
                        placeholder="—"
                        className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-500 mb-1">top_k (≥ 0)</label>
                      <input
                        type="number"
                        min={0}
                        value={llamaParams.top_k ?? ""}
                        onChange={(e) => updateLlama("top_k", toIntOrNull(e.target.value))}
                        placeholder="—"
                        className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-500 mb-1">min_p [0–1]</label>
                      <input
                        type="number"
                        step="0.01"
                        min={0}
                        max={1}
                        value={llamaParams.min_p ?? ""}
                        onChange={(e) => updateLlama("min_p", toFloatOrNull(e.target.value))}
                        placeholder="—"
                        className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-500 mb-1">
                        presence_penalty
                      </label>
                      <input
                        type="number"
                        step="0.1"
                        min={-2}
                        max={2}
                        value={llamaParams.presence_penalty ?? ""}
                        onChange={(e) =>
                          updateLlama("presence_penalty", toFloatOrNull(e.target.value))
                        }
                        placeholder="[-2, 2]"
                        className="w-full px-2.5 py-1.5 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                      />
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* Tab 3: Speculative Decoding */}
            {activeTab === "speculative" && (
              <div className="space-y-4">
                <div>
                  <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-2">
                    Mode Speculative Decoding
                  </label>
                  <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
                    {(
                      [
                        { id: "disabled", label: "Désactivé", hint: "Décodage standard" },
                        { id: "mtp", label: "MTP (intégré)", hint: "0 VRAM en plus, tête GGUF" },
                        { id: "draft", label: "Modèle Draft (GGUF)", hint: "Petit GGUF de la même famille" },
                        { id: "ngram-mod", label: "N-gram Mod", hint: "Code & agents (réf. llama.cpp)" },
                        { id: "ngram-simple", label: "N-gram Simple", hint: "Prédiction contexte" },
                        { id: "ngram-cache", label: "N-gram Cache", hint: "Sans réglage, 8 tokens" },
                      ] as const
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setSpecMode(m.id)}
                        className={`text-left p-3 rounded-xl border transition cursor-pointer ${
                          specMode === m.id
                            ? "border-cyan-500 bg-cyan-500/12"
                            : "border-slate-200 dark:border-slate-800 hover:border-slate-400 dark:hover:border-slate-600"
                        }`}
                      >
                        <div className="text-xs font-semibold">{m.label}</div>
                        <div className="text-[11px] text-slate-500">{m.hint}</div>
                      </button>
                    ))}
                  </div>
                </div>

                {specMode !== "disabled" && (
                  <div className="space-y-4 pt-2">
                    {specMode === "ngram-cache" && (
                      <p className="text-[11px] text-slate-500">
                        Aucun réglage pour ce mode : llama-server drafte 8 tokens par étape à
                        partir d'un cache de n-grammes du contexte.
                      </p>
                    )}
                    {SPEC_TUNABLES[specMode].draft_max && (
                      <div className="grid grid-cols-3 gap-3.5">
                        <div>
                          <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                            draft_max (≥ 1) · {SPEC_TUNABLES[specMode].draft_max}
                          </label>
                          <input
                            type="number"
                            min={1}
                            value={specDraftMax}
                            onChange={(e) =>
                              setSpecDraftMax(Number.parseInt(e.target.value, 10) || 1)
                            }
                            className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                          />
                        </div>
                        {SPEC_TUNABLES[specMode].draft_min && (
                          <div>
                            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                              draft_min (≥ 0) · {SPEC_TUNABLES[specMode].draft_min}
                            </label>
                            <input
                              type="number"
                              min={0}
                              value={specDraftMin}
                              onChange={(e) =>
                                setSpecDraftMin(Number.parseInt(e.target.value, 10) || 0)
                              }
                              className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                            />
                          </div>
                        )}
                        {SPEC_TUNABLES[specMode].draft_p_min && (
                          <div>
                            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                              draft_p_min [0–1] · {SPEC_TUNABLES[specMode].draft_p_min}
                            </label>
                            <input
                              type="number"
                              step="0.05"
                              min={0}
                              max={1}
                              value={specDraftPMin}
                              onChange={(e) => setSpecDraftPMin(e.target.value)}
                              className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                            />
                          </div>
                        )}
                      </div>
                    )}

                    {specMode === "draft" && (
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5 p-4 rounded-xl border border-indigo-500/30 bg-indigo-500/5">
                        <div className="md:col-span-2">
                          <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                            draft_path *
                          </label>
                          {modelFiles.length > 0 && (
                            <select
                              aria-label="Choisir un fichier draft GGUF"
                              value={
                                modelFiles.some((f) => f.path === specDraftPath)
                                  ? specDraftPath
                                  : ""
                              }
                              onChange={(e) => {
                                if (e.target.value) setSpecDraftPath(e.target.value);
                              }}
                              className="w-full mb-1.5 px-3 py-1.5 text-xs rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                            >
                              <option value="">— Choisir un GGUF draft —</option>
                              {modelFiles.map((f) => (
                                <option key={f.path} value={f.path}>
                                  {f.name} ({f.size_gb} Go)
                                </option>
                              ))}
                            </select>
                          )}
                          <input
                            type="text"
                            value={specDraftPath}
                            onChange={(e) => setSpecDraftPath(e.target.value)}
                            placeholder="/models/draft-0.5b-Q4_K_M.gguf"
                            className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                          />
                        </div>
                        <div>
                          <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                            draft_gpu_layers (--spec-draft-ngl)
                          </label>
                          <input
                            type="number"
                            min={0}
                            value={specDraftGpuLayers}
                            onChange={(e) => setSpecDraftGpuLayers(e.target.value)}
                            placeholder="999"
                            className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                          />
                        </div>
                        <div className="md:col-span-3">
                          <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                            draft_sha256 (optionnel)
                          </label>
                          <input
                            type="text"
                            value={specDraftSha256}
                            onChange={(e) => setSpecDraftSha256(e.target.value)}
                            placeholder="64 caractères hexadécimaux SHA-256"
                            className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                          />
                        </div>
                      </div>
                    )}

                    {(SPEC_TUNABLES[specMode].ngram_n || SPEC_TUNABLES[specMode].ngram_m) && (
                      <div className="grid grid-cols-2 gap-3.5 p-4 rounded-xl border border-cyan-500/30 bg-cyan-500/5">
                        {SPEC_TUNABLES[specMode].ngram_n && (
                          <div>
                            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                              ngram_n (n-gramme cherché) · {SPEC_TUNABLES[specMode].ngram_n}
                            </label>
                            <input
                              type="number"
                              min={1}
                              max={1024}
                              value={specNgramN}
                              onChange={(e) => setSpecNgramN(e.target.value)}
                              placeholder={specMode === "ngram-mod" ? "ex: 24" : "ex: 12"}
                              className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                            />
                          </div>
                        )}
                        {SPEC_TUNABLES[specMode].ngram_m && (
                          <div>
                            <label className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                              ngram_m (tokens draftés) · {SPEC_TUNABLES[specMode].ngram_m}
                            </label>
                            <input
                              type="number"
                              min={1}
                              max={1024}
                              value={specNgramM}
                              onChange={(e) => setSpecNgramM(e.target.value)}
                              placeholder="ex: 48"
                              className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                            />
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Live llama-server command preview */}
            <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-900 text-slate-100 p-3.5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  <Terminal className="w-3.5 h-3.5 text-cyan-400" />
                  Aperçu commande llama-server (sans secrets)
                </span>
                <button
                  type="button"
                  onClick={handleCopyCmd}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer"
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
              <pre className="text-[11px] font-mono text-cyan-200 whitespace-pre-wrap break-all leading-relaxed">
                {liveCommand}
              </pre>
            </section>

            {formError && (
              <div className="flex items-start gap-2.5 p-3 rounded-xl border border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300 text-xs">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{formError}</span>
              </div>
            )}
          </div>

          {/* Footer */}
          <div className="flex items-center justify-between gap-3 px-6 py-4 border-t border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/60">
            <span className="text-[11px] text-slate-500">
              {isEdit
                ? "Si un paramètre de lancement change, le modèle chargé sera déchargé pour hot-reload."
                : "Écriture atomique dans models.yaml (sans chargement automatique)."}
            </span>
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                disabled={saving}
                onClick={onClose}
                className="px-4 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
              >
                Annuler
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => submitSave(false)}
                className="px-4 py-2 text-xs font-semibold rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white shadow-sm cursor-pointer disabled:opacity-50"
              >
                {saving
                  ? "Enregistrement…"
                  : isEdit
                    ? "Enregistrer les réglages"
                    : "Enregistrer le modèle"}
              </button>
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
