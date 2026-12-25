import type {
  LlamaParams,
  ModelCapability,
  SpeculativeParams,
  SpeculativeType,
} from "../types/api";

export const DEFAULT_LLAMA_PARAMS: LlamaParams = {
  n_gpu_layers: 999,
  ctx_size: 32768,
  parallel: 4,
  batch_size: 4096,
  ubatch_size: 512,
  cache_type_k: "q8_0",
  cache_type_v: "q8_0",
  flash_attn: true,
  threads: 8,
  threads_http: 4,
  cpu_moe: false,
  n_cpu_moe: null,
  kv_unified: false,
  jinja: false,
  reasoning_format: null,
  slot_prompt_similarity: null,
  cache_ram_mib: null,
  no_mmap: false,
  temp: null,
  top_p: null,
  top_k: null,
  min_p: null,
  presence_penalty: null,
};

export function mergeLlamaParams(partial?: Partial<LlamaParams> | null): LlamaParams {
  return {
    ...DEFAULT_LLAMA_PARAMS,
    ...(partial ?? {}),
    n_cpu_moe: partial?.n_cpu_moe ?? null,
    reasoning_format: partial?.reasoning_format ?? null,
    slot_prompt_similarity: partial?.slot_prompt_similarity ?? null,
    cache_ram_mib: partial?.cache_ram_mib ?? null,
    temp: partial?.temp ?? null,
    top_p: partial?.top_p ?? null,
    top_k: partial?.top_k ?? null,
    min_p: partial?.min_p ?? null,
    presence_penalty: partial?.presence_penalty ?? null,
  };
}

/**
 * Threads HTTP réellement passés à llama-server : plancher `parallel + 4`
 * (model_registry.effective_threads_http, HTTP_THREADS_HEADROOM).
 */
export function effectiveThreadsHttp(p: Pick<LlamaParams, "threads_http" | "parallel">): number {
  return Math.max(p.threads_http, p.parallel + 4);
}

/**
 * Reproduit exactement ModelDefinition.build_llama_cmd() (sans secrets :
 * LLAMA_API_KEY est transmis par variable d'environnement, jamais en CLI).
 */
export function buildLlamaCommandPreview(opts: {
  id: string;
  path: string;
  capabilities: ModelCapability[];
  mmproj_path: string | null;
  llama_params: LlamaParams;
  speculative: SpeculativeParams | null;
}): string {
  const p = opts.llama_params;
  const args: string[] = [
    "llama-server",
    "-m",
    opts.path || "<chemin-modele.gguf>",
    "--alias",
    opts.id || "<id>",
    "--host",
    "127.0.0.1",
    "--port",
    "<auto>",
    "-ngl",
    String(p.n_gpu_layers),
    "-c",
    String(p.ctx_size),
    "--parallel",
    String(p.parallel),
    "-b",
    String(p.batch_size),
    "-ub",
    String(p.ubatch_size),
    "-ctk",
    p.cache_type_k,
    "-ctv",
    p.cache_type_v,
    "-t",
    String(p.threads),
    "--threads-http",
    String(effectiveThreadsHttp(p)),
    "--cont-batching",
    "--cache-prompt",
    "--metrics",
    "-lv",
    "4",
  ];

  if (p.flash_attn) args.push("-fa", "on");
  if (p.kv_unified) args.push("--kv-unified");
  if (p.jinja) args.push("--jinja");
  if (p.reasoning_format) args.push("--reasoning-format", p.reasoning_format);
  if (p.slot_prompt_similarity !== null) {
    args.push("--slot-prompt-similarity", String(p.slot_prompt_similarity));
  }
  if (p.cache_ram_mib !== null) args.push("--cache-ram", String(p.cache_ram_mib));
  if (p.cpu_moe) {
    args.push("--cpu-moe");
  } else if (p.n_cpu_moe !== null) {
    args.push("--n-cpu-moe", String(p.n_cpu_moe));
  }
  // --no-mmap a été retiré de llama.cpp : « none » charge sans mmap.
  if (p.no_mmap) args.push("--load-mode", "none");
  if (p.temp !== null) args.push("--temp", String(p.temp));
  if (p.top_p !== null) args.push("--top-p", String(p.top_p));
  if (p.top_k !== null) args.push("--top-k", String(p.top_k));
  if (p.min_p !== null) args.push("--min-p", String(p.min_p));
  if (p.presence_penalty !== null) {
    args.push("--presence-penalty", String(p.presence_penalty));
  }
  if (opts.mmproj_path && opts.capabilities.includes("vision")) {
    args.push("--mmproj", opts.mmproj_path);
  }
  if (opts.speculative) {
    args.push(...speculativeArgs(opts.speculative));
  }
  return args.join(" ");
}

export type SpecTunableField = "draft_max" | "draft_min" | "draft_p_min" | "ngram_n" | "ngram_m";

/**
 * Miroir de SPEC_TUNABLE_FIELDS (gateway/model_registry.py) : réglages qui ont
 * un effet pour chaque type, avec le flag llama-server correspondant. Un réglage
 * absent doit garder sa valeur par défaut, sinon la gateway refuse le bloc.
 */
export const SPEC_TUNABLES: Record<
  SpeculativeType,
  Partial<Record<SpecTunableField, string>>
> = {
  mtp: {
    draft_max: "--spec-draft-n-max",
    draft_min: "--spec-draft-n-min",
    draft_p_min: "--spec-draft-p-min",
  },
  draft: {
    draft_max: "--spec-draft-n-max",
    draft_min: "--spec-draft-n-min",
    draft_p_min: "--spec-draft-p-min",
  },
  eagle3: { draft_max: "--spec-draft-n-max" },
  dflash: { draft_max: "--spec-draft-n-max" },
  dflash2: { draft_max: "--spec-draft-n-max" },
  "ngram-simple": {
    ngram_n: "--spec-ngram-simple-size-n",
    ngram_m: "--spec-ngram-simple-size-m",
  },
  "ngram-mod": {
    draft_max: "--spec-ngram-mod-n-max",
    draft_min: "--spec-ngram-mod-n-min",
    ngram_n: "--spec-ngram-mod-n-match",
  },
  "ngram-cache": {},
};

/** Valeur de --spec-type des types à fichier GGUF séparé (_DRAFT_SPEC_TYPE_FLAGS côté gateway). */
const DRAFT_SPEC_TYPE_FLAGS = {
  draft: "draft-simple",
  eagle3: "draft-eagle3",
  dflash: "draft-dflash",
  dflash2: "draft-dflash2",
} as const;

/** Types qui exigent un fichier draft à part (DRAFT_MODEL_SPEC_TYPES côté gateway). */
export function isDraftFileType(t: SpeculativeType | "disabled"): boolean {
  return t === "draft" || t === "eagle3" || t === "dflash" || t === "dflash2";
}

/** Types qui acceptent un fichier draft GGUF (DRAFT_CAPABLE_SPEC_TYPES côté gateway). */
export function isDraftCapableType(t: SpeculativeType | "disabled"): boolean {
  return isDraftFileType(t) || t === "mtp";
}

/** Valeurs par défaut des réglages draft (SPEC_FIELD_DEFAULTS côté gateway). */
export const SPEC_DRAFT_DEFAULTS = { draft_max: 16, draft_min: 0, draft_p_min: 0 } as const;

/**
 * Reproduit _speculative_args() (gateway/model_registry.py) : chaque type a
 * ses propres flags dans le llama-server épinglé. --spec-draft-* ne règle que
 * les méthodes à modèle draft ; les anciens --draft-max/--draft-min et
 * --spec-ngram-size-n/-m ont été retirés de llama.cpp.
 */
function speculativeArgs(s: SpeculativeParams): string[] {
  switch (s.type) {
    case "mtp": {
      const args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", String(s.draft_max)];
      if (s.draft_path) {
        args.push(
          "--spec-draft-model",
          s.draft_path,
          "--spec-draft-ngl",
          String(s.draft_gpu_layers ?? 999),
        );
      }
      if (s.draft_min) args.push("--spec-draft-n-min", String(s.draft_min));
      if (s.draft_p_min) args.push("--spec-draft-p-min", String(s.draft_p_min));
      if (s.draft_path) {
        if (s.draft_cache_type_k) args.push("--spec-draft-type-k", s.draft_cache_type_k);
        if (s.draft_cache_type_v) args.push("--spec-draft-type-v", s.draft_cache_type_v);
      }
      return args;
    }
    case "draft":
    case "eagle3":
    case "dflash":
    case "dflash2": {
      // --spec-type est indispensable : sans lui, aucun draft.
      const args = [
        "--spec-type",
        DRAFT_SPEC_TYPE_FLAGS[s.type],
        "--spec-draft-model",
        s.draft_path || "<draft.gguf>",
        "--spec-draft-n-max",
        String(s.draft_max),
        "--spec-draft-ngl",
        String(s.draft_gpu_layers ?? 999),
      ];
      if (s.draft_min) args.push("--spec-draft-n-min", String(s.draft_min));
      if (s.draft_p_min) args.push("--spec-draft-p-min", String(s.draft_p_min));
      // Sans ces flags, le cache du draft reste en f16 quel que soit celui de la cible.
      if (s.draft_cache_type_k) args.push("--spec-draft-type-k", s.draft_cache_type_k);
      if (s.draft_cache_type_v) args.push("--spec-draft-type-v", s.draft_cache_type_v);
      return args;
    }
    case "ngram-simple": {
      const args = ["--spec-type", "ngram-simple"];
      if (s.ngram_n != null) args.push("--spec-ngram-simple-size-n", String(s.ngram_n));
      if (s.ngram_m != null) args.push("--spec-ngram-simple-size-m", String(s.ngram_m));
      return args;
    }
    case "ngram-mod": {
      const args = [
        "--spec-type",
        "ngram-mod",
        "--spec-ngram-mod-n-max",
        String(s.draft_max),
        "--spec-ngram-mod-n-min",
        String(s.draft_min),
      ];
      if (s.ngram_n != null) args.push("--spec-ngram-mod-n-match", String(s.ngram_n));
      return args;
    }
    case "ngram-cache":
      return ["--spec-type", "ngram-cache"];
  }
}
