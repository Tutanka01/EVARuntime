import { formatDecimal } from "./format";
import type {
  AdviceConfidence,
  AdvicePatch,
  AdviceSeverity,
  LlamaParams,
  MemorySource,
  ModelAdvice,
  ModelEntryUpdatePayload,
  SpeculativeParams,
} from "../types/api";
import type { BadgeTone } from "../components/Badge";

export const SEVERITY_META: Record<
  AdviceSeverity,
  { label: string; one: string; many: string; tone: BadgeTone }
> = {
  blocker: { label: "Bloquant", one: "bloquant", many: "bloquants", tone: "danger" },
  warning: { label: "À corriger", one: "à corriger", many: "à corriger", tone: "warn" },
  opportunity: { label: "Gain possible", one: "gain possible", many: "gains possibles", tone: "accent" },
  info: { label: "À savoir", one: "à savoir", many: "à savoir", tone: "neutral" },
};

/** « 1 gain possible », « 3 gains possibles ». */
export function severityCount(severity: AdviceSeverity, count: number): string {
  const meta = SEVERITY_META[severity];
  return `${count} ${count > 1 ? meta.many : meta.one}`;
}

export const SEVERITY_ORDER: AdviceSeverity[] = ["blocker", "warning", "opportunity", "info"];

export const CONFIDENCE_META: Record<
  AdviceConfidence,
  { label: string; tone: BadgeTone; hint: string }
> = {
  measured: {
    label: "Mesuré",
    tone: "ok",
    hint: "Relevé de llama-server : logs du dernier chargement ou /metrics.",
  },
  computed: {
    label: "Calculé",
    tone: "info",
    hint: "Déduit de l'en-tête GGUF avec les règles exactes de llama.cpp.",
  },
  heuristic: {
    label: "Heuristique",
    tone: "neutral",
    hint: "Bonne pratique : à confirmer par un benchmark sur votre trafic.",
  },
};

export const SOURCE_META: Record<MemorySource, { label: string; tone: BadgeTone }> = {
  measured: { label: "mesuré", tone: "ok" },
  computed: { label: "calculé", tone: "info" },
  estimated: { label: "estimé", tone: "neutral" },
};

/** Couleur par poste mémoire : fixe par entité (jamais par rang), palette validée CVD. */
export const COMPONENT_SLOT: Record<string, number> = {
  weights: 1,
  kv: 2,
  compute: 3,
  recurrent: 4,
  mtp_kv: 5,
  draft_weights: 6,
  draft_kv: 7,
  mmproj: 8,
};

// Classes statiques : Tailwind ne génère que ce qu'il voit écrit en entier.
export const SERIES_FILL: Record<number, string> = {
  1: "fill-[var(--series-1)]",
  2: "fill-[var(--series-2)]",
  3: "fill-[var(--series-3)]",
  4: "fill-[var(--series-4)]",
  5: "fill-[var(--series-5)]",
  6: "fill-[var(--series-6)]",
  7: "fill-[var(--series-7)]",
  8: "fill-[var(--series-8)]",
};
export const SERIES_BG: Record<number, string> = {
  1: "bg-[var(--series-1)]",
  2: "bg-[var(--series-2)]",
  3: "bg-[var(--series-3)]",
  4: "bg-[var(--series-4)]",
  5: "bg-[var(--series-5)]",
  6: "bg-[var(--series-6)]",
  7: "bg-[var(--series-7)]",
  8: "bg-[var(--series-8)]",
};

export function slotOf(key: string): number {
  return COMPONENT_SLOT[key] ?? 8;
}

const INT_FMT = new Intl.NumberFormat("fr-FR");

export function formatParamValue(value: unknown): string {
  if (value === null || value === undefined) return "défaut";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") {
    return Number.isInteger(value) && Math.abs(value) >= 1000 ? INT_FMT.format(value) : String(value);
  }
  if (typeof value === "string" && value.includes("/")) {
    return value.split("/").pop() ?? value;
  }
  return String(value);
}

export interface DiffRow {
  field: string;
  before: string;
  after: string;
}

function speculativeSummary(s: Partial<SpeculativeParams> | null | undefined): string {
  if (!s || !s.type) return "désactivé";
  if (
    s.type === "draft" ||
    s.type === "eagle3" ||
    s.type === "dflash" ||
    s.type === "dflash2" ||
    (s.type === "mtp" && s.draft_path)
  ) {
    return `${s.type} (${formatParamValue(s.draft_path ?? "?")})`;
  }
  return s.type;
}

// Défauts de SpeculativeParams (gateway/model_registry.py) : le registre les
// renvoie remplis, un patch les omet. Sans eux, « draft_min 0 → défaut »
// apparaîtrait après chaque application.
const SPEC_DEFAULTS: Record<string, unknown> = { draft_max: 16, draft_min: 0, draft_p_min: 0 };

/** Égalité de valeurs de configuration : absent et null signifient tous deux « défaut ». */
function sameValue(a: unknown, b: unknown): boolean {
  return (a ?? null) === (b ?? null);
}

/** Ce que le patch change, champ par champ, par rapport à la configuration courante. */
export function patchDiff(patch: AdvicePatch, config: ModelAdvice["config"]): DiffRow[] {
  const rows: DiffRow[] = [];
  if (patch.llama_params) {
    for (const [key, after] of Object.entries(patch.llama_params)) {
      const before = (config.llama_params as unknown as Record<string, unknown>)[key];
      if (sameValue(before, after)) continue;
      rows.push({ field: key, before: formatParamValue(before), after: formatParamValue(after) });
    }
  }
  if ("speculative" in patch) {
    const next = patch.speculative ?? null;
    const current = config.speculative ?? null;
    if (next === null || current === null || next.type !== current.type) {
      rows.push({
        field: "speculative",
        before: speculativeSummary(current),
        after: speculativeSummary(next),
      });
    }
    if (next !== null) {
      const keys = new Set([...Object.keys(next), ...Object.keys(current ?? {})]);
      keys.delete("type");
      // Le résumé « désactivé → draft/mtp (fichier) » nomme déjà le fichier.
      if (next.draft_path && current?.type !== next.type) {
        keys.delete("draft_path");
      }
      for (const key of keys) {
        const fallback = SPEC_DEFAULTS[key];
        const before = current ? ((current as Record<string, unknown>)[key] ?? fallback) : undefined;
        const after = (next as Record<string, unknown>)[key] ?? fallback;
        if (sameValue(before, after)) continue;
        rows.push({
          field: `speculative.${key}`,
          before: formatParamValue(before),
          after: formatParamValue(after),
        });
      }
    }
  }
  if (patch.vram_gb !== undefined && patch.vram_gb !== config.vram_gb) {
    rows.push({
      field: "vram_gb",
      before: `${config.vram_gb}`,
      after: `${patch.vram_gb}`,
    });
  }
  if (
    patch.idle_timeout_seconds !== undefined &&
    patch.idle_timeout_seconds !== config.idle_timeout_seconds
  ) {
    rows.push({
      field: "idle_timeout_seconds",
      before: config.idle_timeout_seconds == null ? "défaut" : `${config.idle_timeout_seconds} s`,
      after: `${patch.idle_timeout_seconds} s`,
    });
  }
  return rows;
}

/**
 * La configuration courante contient-elle déjà la recommandation du labo ? Un
 * vram_gb déclaré au moins égal suffit : le labo ne le fixe que comme plancher
 * (ne pas réutiliser pour un constat du diagnostic, qui peut baisser vram_gb).
 */
export function labRecommendationApplied(patch: AdvicePatch, config: ModelAdvice["config"]): boolean {
  return patchDiff(patch, config).every(
    (row) => row.field === "vram_gb" && patch.vram_gb !== undefined && config.vram_gb >= patch.vram_gb
  );
}

/** Le patch relance-t-il llama-server (déchargement puis rechargement à la demande) ? */
export function patchReloads(patch: AdvicePatch): boolean {
  return patch.llama_params !== undefined || "speculative" in patch;
}

/** Corps du PATCH /admin/models/{id} : llama_params est un remplacement complet. */
export function buildUpdatePayload(
  patch: AdvicePatch,
  config: ModelAdvice["config"]
): ModelEntryUpdatePayload {
  const payload: ModelEntryUpdatePayload = {};
  if (patch.llama_params) {
    payload.llama_params = { ...config.llama_params, ...patch.llama_params } as LlamaParams;
  }
  if ("speculative" in patch) {
    payload.speculative = (patch.speculative ?? null) as SpeculativeParams | null;
  }
  if (patch.vram_gb !== undefined) payload.vram_gb = patch.vram_gb;
  if (patch.idle_timeout_seconds !== undefined) {
    payload.idle_timeout_seconds = patch.idle_timeout_seconds;
  }
  return payload;
}

export function formatDeltaGb(delta: number | null | undefined): string | null {
  if (delta === null || delta === undefined || Math.abs(delta) < 0.05) return null;
  const sign = delta > 0 ? "+" : "−";
  return `${sign}${formatDecimal(Math.abs(delta), Math.abs(delta) < 1 ? 2 : 1, Math.abs(delta) < 1 ? 2 : 1)} Go`;
}
