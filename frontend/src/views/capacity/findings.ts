import type { CapacityInsights, Num } from "../../types/insights";

export type CapacityModel = CapacityInsights["per_model"][number];
export type SpeedLevel = CapacityInsights["speed_by_concurrency"][number];

/** Part du temps d'activité, tous slots pris, à partir de laquelle un modèle est dit saturé. */
export const SATURATED = 0.05;
/** En dessous, un moment plein isolé ne mérite pas d'être signalé. */
export const OCCASIONAL = 0.005;
/** Part du contexte au-delà de laquelle une requête s'approche de la limite. */
export const NEAR_CONTEXT = 0.9;

export type Pressure = "high" | "some" | "none" | "unknown";

export function pressure(m: Pick<CapacityModel, "saturated_ratio">): Pressure {
  if (m.saturated_ratio === null) return "unknown";
  return m.saturated_ratio >= SATURATED ? "high" : m.saturated_ratio >= OCCASIONAL ? "some" : "none";
}

export const PRESSURE_META = {
  high: { label: "Saturé par moments", tone: "warn" },
  some: { label: "Rarement plein", tone: "info" },
  none: { label: "De la marge", tone: "ok" },
  unknown: { label: "Non mesurable", tone: "neutral" },
} as const;

/** Un seul modèle : les slots et la vitesse par niveau ont un sens commun. */
export const soloModel = (data: CapacityInsights): CapacityModel | null =>
  data.per_model.length === 1 ? data.per_model[0]! : null;

/** Niveaux qui portent assez de requêtes pour une vitesse. */
export const measuredLevels = (data: CapacityInsights): SpeedLevel[] =>
  data.speed_by_concurrency.filter((l) => l.decode_tps_p50 !== null);

export interface SpeedCost {
  /** Premier niveau mesuré, d'ordinaire une requête seule. */
  alone: SpeedLevel;
  crowded: SpeedLevel;
}

/** Vitesse seule, puis au niveau le plus chargé qui tient encore dans les slots. */
export function speedCost(data: CapacityInsights, slots: Num): SpeedCost | null {
  const levels = measuredLevels(data).filter((l) => slots === null || l.level <= slots);
  const alone = levels[0];
  const crowded = levels.at(-1);
  return alone && crowded && alone.level === 1 && crowded.level > 1 ? { alone, crowded } : null;
}

/** Progression du débit total estimé entre les deux derniers niveaux dans les slots. */
export function lastStepGain(data: CapacityInsights, slots: Num): { from: SpeedLevel; to: SpeedLevel; gain: number } | null {
  const levels = measuredLevels(data).filter((l) => slots === null || l.level <= slots);
  const to = levels.at(-1);
  const from = levels.at(-2);
  if (!from?.total_tps || !to?.total_tps || to.level !== from.level + 1) return null;
  return { from, to, gain: to.total_tps / from.total_tps - 1 };
}

export interface ContextUse {
  p95: Num;
  max: Num;
  /** Plus longue requête au-delà du contexte ACTUEL : réglage modifié depuis. */
  exceeded: boolean;
  near: boolean;
}

export function contextUse(m: CapacityModel): ContextUse {
  const ratio = (v: Num) => (v !== null && m.ctx_per_request ? v / m.ctx_per_request : null);
  const p95 = ratio(m.tokens_p95);
  const max = ratio(m.tokens_max);
  return { p95, max, exceeded: max !== null && max > 1, near: max !== null && max >= NEAR_CONTEXT };
}

export const totalRefused = (data: CapacityInsights): number => data.series.reduce((acc, p) => acc + p.refused, 0);

export const activeSeconds = (data: CapacityInsights): number =>
  data.occupancy.reduce((acc, o) => acc + (o.level > 0 ? o.seconds : 0), 0);

export const idleShare = (data: CapacityInsights): Num => {
  const active = activeSeconds(data);
  const idle = data.occupancy.find((o) => o.level === 0)?.seconds ?? 0;
  return active + idle > 0 ? idle / (active + idle) : null;
};
