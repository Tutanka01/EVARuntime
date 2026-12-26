import type { AttentionSeverity, OutcomeCounts } from "../../types/insights";

/**
 * Couleurs des graphes. Une couleur est toujours une variable CSS du thème
 * (« var(--role-prompt) ») : posée en attribut SVG `fill` ou `stroke`, elle suit
 * le thème clair ou sombre sans rendu. Le texte, lui, garde les encres du thème.
 */
export type ChartColor = `var(--${string})`;

/** Étapes d'une requête, dans l'ordre où elles se produisent et s'empilent. */
export const ROLE = {
  /** File de capacité et chargement du modèle. */
  admission: "var(--role-admission)",
  /** Attente d'un slot libre. */
  wait: "var(--role-wait)",
  prompt: "var(--role-prompt)",
  generation: "var(--role-generation)",
  /** Tokens relus du cache, donc non évalués. */
  cache: "var(--role-cache)",
  /** Mesure unique, sans rôle particulier. */
  primary: "var(--accent)",
  /** Contexte : période précédente, « Autres », médiane de la flotte. */
  neutral: "var(--series-neutral)",
} as const satisfies Record<string, ChartColor>;

/** Issues d'une requête, dans l'ordre d'empilement validé pour le daltonisme. */
export const OUTCOME_ORDER = ["ok", "aborted", "client_error", "refused", "server_error"] as const satisfies readonly (keyof OutcomeCounts)[];

export const OUTCOME: Record<keyof OutcomeCounts, ChartColor> = {
  ok: "var(--outcome-ok)",
  aborted: "var(--outcome-aborted)",
  client_error: "var(--outcome-client)",
  refused: "var(--outcome-refused)",
  server_error: "var(--outcome-server)",
};

/** États : réservés à bon / à surveiller / critique, toujours avec un mot ou une icône. */
export const STATUS = {
  ok: "var(--signal-ok)",
  info: "var(--signal-info)",
  warn: "var(--signal-warn)",
  danger: "var(--signal-danger)",
} as const satisfies Record<string, ChartColor>;

export const SEVERITY: Record<AttentionSeverity, ChartColor> = {
  critical: STATUS.danger,
  warning: STATUS.warn,
  info: STATUS.info,
};

/** Séries sans rôle ni identité de modèle (raisons de refus, tables…), dans cet ordre. */
export const SERIES = [1, 2, 3, 4, 5, 6, 7, 8].map((n) => `var(--series-${n})` as ChartColor);

export const seriesColor = (index: number): ChartColor => SERIES[index] ?? ROLE.neutral;

const REFUSAL_SLOTS = [
  "rate_limit", "quota", "auth_invalid", "queue_full", "queue_timeout", "no_capacity", "bad_request", "load_failed",
];

/** Couleur fixe d'une raison de refus ; les plus rares partagent le gris, leur nom les distingue. */
export const refusalColor = (reason: string): ChartColor => seriesColor(REFUSAL_SLOTS.indexOf(reason));

// ── Couleur par modèle ────────────────────────────────────────────────────────

const SLOTS_KEY = "eva_model_colors";
let slots: Record<string, number> | null = null;

function loadSlots(): Record<string, number> {
  if (slots) return slots;
  slots = {};
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(SLOTS_KEY) ?? "{}");
    if (saved && typeof saved === "object") {
      for (const [id, slot] of Object.entries(saved)) {
        if (Number.isInteger(slot) && slot >= 0 && slot < SERIES.length) slots[id] = slot as number;
      }
    }
  } catch {
    // Stockage indisponible : l'attribution vaut pour cette session.
  }
  return slots;
}

function assign(id: string): number | null {
  const known = loadSlots();
  if (known[id] !== undefined) return known[id];
  const taken = new Set(Object.values(known));
  const free = SERIES.findIndex((_, i) => !taken.has(i));
  if (free < 0) return null;
  known[id] = free;
  try {
    localStorage.setItem(SLOTS_KEY, JSON.stringify(known));
  } catch {
    // idem
  }
  return free;
}

/**
 * À appeler avec le catalogue (fait dans App) : fixe les couleurs dans l'ordre
 * du registre et ne rend une couleur que si toutes sont prises par des modèles
 * disparus.
 */
export function registerModels(ids: readonly string[]): void {
  const known = loadSlots();
  const missing = ids.filter((id) => known[id] === undefined).length;
  let free = SERIES.length - new Set(Object.values(known)).size;
  for (const id of Object.keys(known)) {
    if (free >= missing) break;
    if (ids.includes(id)) continue;
    delete known[id];
    free += 1;
  }
  ids.forEach(assign);
}

/**
 * Couleur d'un modèle, la même dans toutes les vues, quels que soient le tri et
 * le filtre. Au-delà de huit modèles, gris : le nom porte alors l'identité.
 */
export function modelColor(id: string): ChartColor {
  const slot = assign(id);
  return slot === null ? ROLE.neutral : SERIES[slot]!;
}
