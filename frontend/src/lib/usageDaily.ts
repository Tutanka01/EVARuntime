import type { UsageDailyEntry } from "../types/api";

export interface DayTotals {
  day: string;
  requests: number;
  errors: number;
  prompt: number;
  completion: number;
}

export interface ModelTotals {
  model: string;
  requests: number;
  errors: number;
  tokens: number;
}

const DAY_MS = 86_400_000;
// Garde-fou contre une date de début absurde (2000-01-01) qui ferait des
// milliers de barres vides : au-delà, la série part du premier jour actif.
const MAX_PADDED_DAYS = 731;

const dayMs = (day: string) => Date.parse(`${day.slice(0, 10)}T00:00:00Z`);

/**
 * Série quotidienne continue en jours UTC : l'API omet les jours sans requête,
 * qu'il faut afficher à zéro pour ne pas cacher un creux ou un arrêt.
 * Bornes : `fromDate` (sinon premier jour actif) → `toDate` (sinon aujourd'hui),
 * jamais au-delà d'aujourd'hui.
 */
export function dailySeries(
  rows: UsageDailyEntry[],
  fromDate: string,
  toDate: string,
  today: string = new Date().toISOString().slice(0, 10)
): DayTotals[] {
  const byDay = new Map<string, DayTotals>();
  for (const r of rows) {
    const d = byDay.get(r.day) ?? { day: r.day, requests: 0, errors: 0, prompt: 0, completion: 0 };
    d.requests += r.request_count;
    d.errors += r.error_count;
    d.prompt += r.prompt_tokens;
    d.completion += r.completion_tokens;
    byDay.set(r.day, d);
  }
  if (byDay.size === 0) return [];

  const days = [...byDay.keys()].sort();
  const firstMs = dayMs(days[0]!);
  const lastMs = dayMs(days[days.length - 1]!);

  let startMs = fromDate ? dayMs(fromDate) : firstMs;
  if (!Number.isFinite(startMs) || startMs > firstMs) startMs = firstMs;
  let endMs = Math.min(toDate ? dayMs(toDate) : dayMs(today), dayMs(today));
  if (!Number.isFinite(endMs) || endMs < lastMs) endMs = lastMs;
  if ((endMs - startMs) / DAY_MS + 1 > MAX_PADDED_DAYS) startMs = firstMs;

  const out: DayTotals[] = [];
  for (let t = startMs; t <= endMs; t += DAY_MS) {
    const day = new Date(t).toISOString().slice(0, 10);
    out.push(byDay.get(day) ?? { day, requests: 0, errors: 0, prompt: 0, completion: 0 });
  }
  return out;
}

/** Totaux par modèle, du plus gros consommateur de tokens au plus petit. */
export function totalsByModel(rows: UsageDailyEntry[]): ModelTotals[] {
  const byModel = new Map<string, ModelTotals>();
  for (const r of rows) {
    const m = byModel.get(r.model) ?? { model: r.model, requests: 0, errors: 0, tokens: 0 };
    m.requests += r.request_count;
    m.errors += r.error_count;
    m.tokens += r.total_tokens;
    byModel.set(r.model, m);
  }
  return [...byModel.values()].sort((a, b) => b.tokens - a.tokens || b.requests - a.requests);
}
