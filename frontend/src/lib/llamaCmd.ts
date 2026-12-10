import type {
  LlamaParams,
  ModelCapability,
  SpeculativeParams,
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
    temp: partial?.temp ?? null,
    top_p: partial?.top_p ?? null,
    top_k: partial?.top_k ?? null,
    min_p: partial?.min_p ?? null,
    presence_penalty: partial?.presence_penalty ?? null,
  };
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
    String(p.threads_http),
    "--cont-batching",
    "--cache-prompt",
    "--metrics",
  ];

  if (p.flash_attn) args.push("-fa", "on");
  if (p.kv_unified) args.push("--kv-unified");
  if (p.jinja) args.push("--jinja");
  if (p.reasoning_format) args.push("--reasoning-format", p.reasoning_format);
  if (p.slot_prompt_similarity !== null) {
    args.push("--slot-prompt-similarity", String(p.slot_prompt_similarity));
  }
  if (p.cpu_moe) {
    args.push("--cpu-moe");
  } else if (p.n_cpu_moe !== null) {
    args.push("--n-cpu-moe", String(p.n_cpu_moe));
  }
  if (p.no_mmap) args.push("--no-mmap");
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
    const s = opts.speculative;
    if (s.type === "mtp") {
      args.push("--spec-type", "draft-mtp", "--spec-draft-n-max", String(s.draft_max));
      if (s.draft_min) args.push("--spec-draft-n-min", String(s.draft_min));
      if (s.draft_p_min) args.push("--spec-draft-p-min", String(s.draft_p_min));
    } else if (s.type === "draft") {
      args.push(
        "--model-draft",
        s.draft_path || "<draft.gguf>",
        "--draft-max",
        String(s.draft_max)
      );
      if (s.draft_min) args.push("--draft-min", String(s.draft_min));
      if (s.draft_p_min) args.push("--draft-p-min", String(s.draft_p_min));
      const ngld = s.draft_gpu_layers ?? 999;
      args.push("-ngld", String(ngld));
    } else {
      args.push("--spec-type", s.type, "--spec-draft-n-max", String(s.draft_max));
      if (s.draft_min) args.push("--spec-draft-n-min", String(s.draft_min));
      if (s.draft_p_min) args.push("--spec-draft-p-min", String(s.draft_p_min));
      if (s.ngram_n !== null && s.ngram_n !== undefined) {
        args.push("--spec-ngram-size-n", String(s.ngram_n));
      }
      if (s.ngram_m !== null && s.ngram_m !== undefined) {
        args.push("--spec-ngram-size-m", String(s.ngram_m));
      }
    }
  }
  return args.join(" ");
}
