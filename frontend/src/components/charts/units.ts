import {
  formatByteRate,
  formatBytes,
  formatCelsius,
  formatDecimal,
  formatExactInt,
  formatMhz,
  formatMs,
  formatPct,
  formatTps,
  formatWatts,
} from "../../lib/format";

/** Échelle d'affichage d'un axe : une seule unité, écrite une fois au-dessus. */
export interface AxisScale {
  /** Valeur brute = graduation × factor. */
  factor: number;
  label: string;
}

export interface Unit {
  /** Valeur complète avec son unité, pour infobulle, tableau et étiquettes. */
  format: (value: number) => string;
  axis: (max: number) => AxisScale;
  /** Graduations entières (on ne compte pas 2,5 requêtes). */
  integer?: boolean;
  /** Moyenne d'un nombre entier : graduations entières dès que l'échelle le permet. */
  countable?: boolean;
  /** Plafond naturel : un rapport ne dépasse pas 100 %. */
  ceiling?: number;
}

const fixed = (label: string, factor = 1) => () => ({ factor, label });

const thousands = (noun: string) => (max: number): AxisScale => {
  if (max >= 1e9) return { factor: 1e9, label: `Md ${noun}`.trim() };
  if (max >= 1e6) return { factor: 1e6, label: `M ${noun}`.trim() };
  if (max >= 1e4) return { factor: 1e3, label: `k ${noun}`.trim() };
  return { factor: 1, label: noun };
};

const bytes = (suffix: string) => (max: number): AxisScale => {
  const units = ["o", "Ko", "Mo", "Go", "To"];
  let power = 0;
  while (power < units.length - 1 && max >= 1024 ** (power + 1)) power += 1;
  return { factor: 1024 ** power, label: `${units[power]}${suffix}` };
};

const time = (max: number): AxisScale => {
  if (max >= 2 * 86_400_000) return { factor: 86_400_000, label: "jours" };
  if (max >= 2 * 3_600_000) return { factor: 3_600_000, label: "heures" };
  if (max >= 180_000) return { factor: 60_000, label: "min" };
  if (max >= 2000) return { factor: 1000, label: "s" };
  return { factor: 1, label: "ms" };
};

/** Quantité entière nommée : `countUnit("requêtes")`. À déclarer hors du rendu. */
export function countUnit(plural: string, singular = plural.replace(/s$/, "")): Unit {
  return {
    format: (v) => `${formatExactInt(v)}\u00a0${Math.abs(v) < 2 ? singular : plural}`,
    axis: thousands(""),
    integer: true,
  };
}

export const UNITS = {
  /** Durée en millisecondes. */
  ms: { format: formatMs, axis: time },
  /** Durée en secondes. */
  seconds: {
    format: (v) => formatMs(v * 1000),
    axis: (max) => {
      const scale = time(max * 1000);
      return { factor: scale.factor / 1000, label: scale.label };
    },
  },
  tps: { format: formatTps, axis: fixed("tok/s") },
  tokens: { ...countUnit("tokens"), axis: thousands("tokens") },
  requests: countUnit("requêtes"),
  count: { format: formatExactInt, axis: thousands(""), integer: true },
  /** Moyenne d'un nombre entier (simultanéité moyenne) : décimales permises. */
  level: { format: (v) => formatDecimal(v, 1), axis: fixed(""), countable: true },
  /** Rapport entre 0 et 1. */
  ratio: { format: formatPct, axis: fixed("%", 0.01), ceiling: 1 },
  /** Pourcentage déjà entre 0 et 100. */
  percent: { format: (v) => formatPct(v, true), axis: fixed("%"), ceiling: 100 },
  bytes: { format: formatBytes, axis: bytes("") },
  byteRate: { format: formatByteRate, axis: bytes("/s") },
  /** Mémoire en Mo (`*_mb` des sondes). */
  megabytes: {
    format: (v) => formatBytes(v * 1024 ** 2),
    axis: (max) => {
      if (!Number.isFinite(max) || max <= 0) return { factor: 1, label: "Mo" };
      const scale = bytes("")(max * 1024 ** 2);
      return { factor: scale.factor / 1024 ** 2, label: scale.label };
    },
  },
  watts: { format: formatWatts, axis: fixed("W") },
  celsius: { format: formatCelsius, axis: fixed("°C") },
  mhz: { format: formatMhz, axis: fixed("MHz") },
} satisfies Record<string, Unit>;

export type UnitName = keyof typeof UNITS;

export const resolveUnit = (unit: UnitName | Unit): Unit => (typeof unit === "string" ? UNITS[unit] : unit);

/** Valeur mesurée ou tiret : `null` n'est jamais zéro. */
export const formatUnit = (unit: UnitName | Unit, value: number | null | undefined): string =>
  value === null || value === undefined || !Number.isFinite(value) ? "—" : resolveUnit(unit).format(value);
