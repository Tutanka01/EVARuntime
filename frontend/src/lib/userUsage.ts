import type { UserUsage, UserUsagePoint } from "../types/api";
import type { ActivityPoint } from "../components/ActivityChart";

const DAY_MS = 86_400_000;
const HOUR_MS = 3_600_000;
// Au-delà, une barre par jour devient plus fine qu'un pixel : on agrège par semaine.
const MAX_DAILY_BARS = 120;

const DAY_RE = /^\d{4}-\d{2}-\d{2}$/;

/** Jour UTC : la gateway découpe tous ses rapports en jours UTC. */
export function utcToday(): string {
  return new Date().toISOString().slice(0, 10);
}

export function isValidDay(day: string | null): day is string {
  if (!day || !DAY_RE.test(day) || day < "2000-01-01") return false;
  const ms = Date.parse(`${day}T00:00:00Z`);
  return Number.isFinite(ms) && new Date(ms).toISOString().slice(0, 10) === day;
}

export function addDays(day: string, n: number): string {
  return new Date(Date.parse(`${day}T00:00:00Z`) + n * DAY_MS).toISOString().slice(0, 10);
}

function daysBetween(from: string, to: string): number {
  return Math.round((Date.parse(`${to}T00:00:00Z`) - Date.parse(`${from}T00:00:00Z`)) / DAY_MS);
}

// ── Période, portée par l'URL : lien partageable et bouton Précédent utilisable ─

export const PRESETS = [
  { id: "1", label: "Aujourd'hui", days: 1 },
  { id: "7", label: "7 j", days: 7 },
  { id: "30", label: "30 j", days: 30 },
  { id: "90", label: "90 j", days: 90 },
  { id: "365", label: "12 mois", days: 365 },
  { id: "all", label: "Tout", days: null },
] as const;

export type PresetId = (typeof PRESETS)[number]["id"];

export type Period = { preset: PresetId } | { from: string; to: string };

export const DEFAULT_PERIOD: Period = { preset: "30" };

/** Bornes envoyées à l'API ; `from` absent = tout l'historique. */
export function periodBounds(period: Period): { from?: string; to: string } {
  if ("from" in period) return period;
  const today = utcToday();
  const days = PRESETS.find((p) => p.id === period.preset)?.days ?? null;
  return days === null ? { to: today } : { from: addDays(today, 1 - days), to: today };
}

/** Même durée, décalée d'une période vers le passé (-1) ou le présent (+1). */
export function shiftPeriod(period: Period, direction: -1 | 1): Period | null {
  const { from, to } = periodBounds(period);
  const today = utcToday();
  if (!from || (direction === 1 && to >= today)) return null;
  const length = daysBetween(from, to) + 1;
  const next = { from: addDays(from, direction * length), to: addDays(to, direction * length) };
  if (next.to >= today) {
    // Revenu au présent : on retrouve le préréglage, qui suivra les jours suivants.
    const preset = PRESETS.find((p) => p.days === length);
    return preset ? { preset: preset.id } : { from: addDays(today, 1 - length), to: today };
  }
  return next;
}

export function userHref(username: string, period: Period = DEFAULT_PERIOD): string {
  const base = `#/users/${encodeURIComponent(username)}`;
  if ("from" in period) return `${base}?du=${period.from}&au=${period.to}`;
  return period.preset === "30" ? base : `${base}?p=${period.preset}`;
}

/** Lit « #/users/<nom>?p=7 » ou « ?du=…&au=… » ; null sur la liste. */
export function parseUserHash(hash: string): { username: string; period: Period } | null {
  const match = hash.match(/^#\/users\/([^?]+)(?:\?(.*))?$/);
  if (!match?.[1]) return null;
  let username: string;
  try {
    username = decodeURIComponent(match[1]);
  } catch {
    return null;
  }
  const qs = new URLSearchParams(match[2] ?? "");
  const from = qs.get("du");
  const to = qs.get("au");
  if (isValidDay(from) && isValidDay(to) && from <= to) return { username, period: { from, to } };
  const preset = PRESETS.find((p) => p.id === qs.get("p"));
  return { username, period: preset ? { preset: preset.id } : DEFAULT_PERIOD };
}

// ── Courbe ────────────────────────────────────────────────────────────────────

const LONG_DAY = new Intl.DateTimeFormat("fr-FR", {
  weekday: "short",
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});

export function formatDay(day: string): string {
  const parsed = new Date(`${day.slice(0, 10)}T00:00:00Z`);
  return Number.isNaN(parsed.getTime()) ? day : LONG_DAY.format(parsed);
}

/** « 2026-03-10 14:00 » → « mar. 10 mars 2026, 14 h – 15 h UTC ». */
export function formatBucket(bucket: string): string {
  const hour = bucket.slice(11, 13);
  if (!hour) return formatDay(bucket);
  return `${formatDay(bucket)}, ${Number(hour)} h – ${Number(hour) + 1} h UTC`;
}

const EMPTY = {
  request_count: 0,
  error_count: 0,
  prompt_tokens: 0,
  completion_tokens: 0,
  total_tokens: 0,
  peak_rpm: 0,
};

const shortDay = (day: string) => `${day.slice(8, 10)}/${day.slice(5, 7)}`;

function toPoint(p: UserUsagePoint, hourly: boolean, multiDay: boolean): ActivityPoint {
  const day = p.bucket.slice(0, 10);
  const hour = p.bucket.slice(11, 13);
  return {
    key: p.bucket,
    label: hourly ? (multiDay && hour === "00" ? shortDay(day) : `${Number(hour)} h`) : shortDay(day),
    title: formatBucket(p.bucket),
    from: day,
    to: day,
    requests: p.request_count,
    errors: p.error_count,
    prompt: p.prompt_tokens,
    completion: p.completion_tokens,
    peakRpm: p.peak_rpm,
  };
}

function weekly(points: ActivityPoint[]): ActivityPoint[] {
  const weeks: ActivityPoint[] = [];
  for (const p of points) {
    const weekday = (new Date(`${p.from}T00:00:00Z`).getUTCDay() + 6) % 7;
    const current = weeks.at(-1);
    if (!current || weekday === 0) {
      weeks.push({ ...p });
      continue;
    }
    current.to = p.to;
    current.requests += p.requests;
    current.errors += p.errors;
    current.prompt += p.prompt;
    current.completion += p.completion;
    current.peakRpm = Math.max(current.peakRpm ?? 0, p.peakRpm ?? 0);
  }
  return weeks.map((w) => ({ ...w, title: `${formatDay(w.from)} – ${formatDay(w.to)}` }));
}

export type Granularity = "hour" | "day" | "week";

/**
 * Courbe continue : l'API omet les tranches sans requête, affichées ici à zéro
 * pour ne pas masquer un creux. Jamais au-delà de l'heure courante.
 */
export function activityPoints(usage: UserUsage): { points: ActivityPoint[]; granularity: Granularity } {
  const hourly = usage.bucket === "hour";
  const first = usage.from_date ?? usage.series[0]?.bucket.slice(0, 10);
  if (!first || usage.series.length === 0) return { points: [], granularity: usage.bucket };

  const byBucket = new Map(usage.series.map((p) => [p.bucket, p]));
  const step = hourly ? HOUR_MS : DAY_MS;
  const start = Date.parse(`${first}T00:00:00Z`);
  const lastKnown = usage.series.at(-1)!.bucket;
  const end = Math.max(
    Math.min(Date.parse(`${usage.to_date}T00:00:00Z`) + DAY_MS - step, Date.now()),
    Date.parse(`${lastKnown.slice(0, 10)}T${lastKnown.slice(11) || "00:00"}:00Z`)
  );
  const multiDay = first !== usage.to_date;

  const points: ActivityPoint[] = [];
  for (let t = start; t <= end; t += step) {
    const iso = new Date(t).toISOString();
    const bucket = hourly ? `${iso.slice(0, 10)} ${iso.slice(11, 13)}:00` : iso.slice(0, 10);
    points.push(toPoint(byBucket.get(bucket) ?? { bucket, ...EMPTY }, hourly, multiDay));
  }
  if (!hourly && points.length > MAX_DAILY_BARS) {
    return { points: weekly(points), granularity: "week" };
  }
  return { points, granularity: usage.bucket };
}

// ── Libellés ──────────────────────────────────────────────────────────────────

const STATUS_LABELS: Record<number, string> = {
  200: "Réussie",
  400: "Requête invalide",
  403: "Accès refusé",
  404: "Modèle inconnu",
  413: "Requête trop volumineuse",
  422: "Paramètres invalides",
  429: "Quota ou capacité atteints",
  499: "Client déconnecté avant la fin",
  500: "Erreur interne",
  502: "Erreur du backend llama.cpp",
  503: "Modèle indisponible",
  504: "Délai dépassé",
};

export function statusLabel(code: number | null): string {
  if (code === null) return "Statut non enregistré";
  return STATUS_LABELS[code] ?? (code < 300 ? "Réussie" : code < 500 ? "Erreur côté client" : "Erreur côté serveur");
}

/** Écart relatif signé, ou null quand la période de référence est vide. */
export function relativeChange(current: number, previous: number): number | null {
  return previous > 0 ? (current - previous) / previous : null;
}
