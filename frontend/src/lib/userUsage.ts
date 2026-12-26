import type { KeyRecord, UsageDailyEntry, UserUsage } from "../types/api";
import type { InsightPeriod, Num } from "../types/insights";
import { toEpoch } from "./format";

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

// ── Onglets de la fiche ───────────────────────────────────────────────────────

export const USER_TABS = ["synthese", "experience", "echecs", "usage", "quota", "requetes"] as const;
export type UserTab = (typeof USER_TABS)[number];

/** `extra` : filtres du journal des requêtes (status, finish, from, to…), portés par la même URL. */
export function userHref(
  username: string,
  period: Period = DEFAULT_PERIOD,
  tab: UserTab = "synthese",
  extra: Record<string, string> = {}
): string {
  const qs = new URLSearchParams(extra);
  if ("from" in period) {
    qs.set("du", period.from);
    qs.set("au", period.to);
  } else if (period.preset !== "30") {
    qs.set("p", period.preset);
  }
  if (tab !== "synthese") qs.set("onglet", tab);
  const query = qs.toString();
  return `#/users/${encodeURIComponent(username)}${query ? `?${query}` : ""}`;
}

/** Lit « #/users/<nom>?p=7&onglet=quota » ou « ?du=…&au=… » ; null sur la liste. */
export function parseUserHash(hash: string): { username: string; period: Period; tab: UserTab } | null {
  const match = hash.match(/^#\/users\/([^?]+)(?:\?(.*))?$/);
  if (!match?.[1]) return null;
  let username: string;
  try {
    username = decodeURIComponent(match[1]);
  } catch {
    return null;
  }
  const qs = new URLSearchParams(match[2] ?? "");
  const tab = USER_TABS.find((t) => t === qs.get("onglet")) ?? "synthese";
  const from = qs.get("du");
  const to = qs.get("au");
  if (isValidDay(from) && isValidDay(to) && from <= to) return { username, period: { from, to }, tab };
  const preset = PRESETS.find((p) => p.id === qs.get("p"));
  return { username, period: preset ? { preset: preset.id } : DEFAULT_PERIOD, tab };
}

const JOURNAL_PERIOD: Partial<Record<PresetId, InsightPeriod>> = { "1": "24h", "7": "7d", "30": "30d" };

/** Période du journal des requêtes ; 30 jours quand `journalRange` donne des bornes précises. */
export function journalPeriod(period: Period): InsightPeriod {
  return ("preset" in period ? JOURNAL_PERIOD[period.preset] : undefined) ?? "30d";
}

/**
 * Bornes `from`/`to` (epoch ms) du journal : la fiche compte en jours UTC
 * entiers, le journal en heures glissantes ; sans bornes, leurs totaux diffèrent.
 */
export function journalRange(period: Period): Record<string, string> {
  const { from, to } = periodBounds(period);
  const range: Record<string, string> = { from: String(Date.parse(`${from ?? "2000-01-01"}T00:00:00Z`)) };
  if (to < utcToday()) range.to = String(Date.parse(`${addDays(to, 1)}T00:00:00Z`));
  return range;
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

const PLAIN_DAY = new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "long", timeZone: "UTC" });

/** « 3 janvier », dans une phrase. */
export function formatPlainDay(day: string): string {
  return PLAIN_DAY.format(new Date(`${day.slice(0, 10)}T00:00:00Z`));
}

/** « 2026-03-10 14:00 » → « mar. 10 mars 2026, 14 h – 15 h UTC ». */
export function formatBucket(bucket: string): string {
  const hour = bucket.slice(11, 13);
  if (!hour) return formatDay(bucket);
  return `${formatDay(bucket)}, ${Number(hour)} h – ${Number(hour) + 1} h UTC`;
}

/** Un intervalle de la fiche : volumes et mesures vécues réunis. */
export interface UserPoint {
  /** Début, epoch ms : heure réelle, ou minuit local de la date UTC pour un jour. */
  t: number;
  /** Jours UTC couverts. */
  from: string;
  to: string;
  requests: number;
  errors: number;
  refused: number;
  prompt: number;
  completion: number;
  peakRpm: number;
  ttftP50: Num;
  ttftP95: Num;
  decodeP50: Num;
  waitP95: Num;
  cache: Num;
}

export type Granularity = "hour" | "day" | "week";

export interface UserSeries {
  points: UserPoint[];
  ts: number[];
  stepMs: number;
  granularity: Granularity;
}

/** Minuit local de la date : un jour UTC s'affiche ainsi sous son propre nom. */
export function dayStart(day: string): number {
  return new Date(Number(day.slice(0, 4)), Number(day.slice(5, 7)) - 1, Number(day.slice(8, 10))).getTime();
}

const toSeries = (points: UserPoint[], granularity: Granularity): UserSeries => ({
  points,
  ts: points.map((p) => p.t),
  stepMs: granularity === "hour" ? HOUR_MS : granularity === "day" ? DAY_MS : 7 * DAY_MS,
  granularity,
});

/**
 * Série continue : l'API omet les tranches sans activité, présentes ici à zéro
 * (volumes) ou non mesurées (durées). Jamais au-delà de l'heure courante.
 */
export function userSeries(usage: UserUsage): UserSeries {
  const hourly = usage.bucket === "hour";
  const volumes = new Map(usage.series.map((p) => [p.bucket, p]));
  const measures = new Map(usage.insights.series.map((p) => [p.bucket, p]));
  const known = [...volumes.keys(), ...measures.keys()].sort();
  const first = usage.from_date ?? known[0]?.slice(0, 10);
  const last = known.at(-1);
  if (!first || !last) return toSeries([], usage.bucket);

  const step = hourly ? HOUR_MS : DAY_MS;
  const end = Math.max(
    Math.min(Date.parse(`${usage.to_date}T00:00:00Z`) + DAY_MS - step, Date.now()),
    Date.parse(`${last.slice(0, 10)}T${last.slice(11) || "00:00"}:00Z`)
  );
  const points: UserPoint[] = [];
  for (let t = Date.parse(`${first}T00:00:00Z`); t <= end; t += step) {
    const iso = new Date(t).toISOString();
    const day = iso.slice(0, 10);
    const bucket = hourly ? `${day} ${iso.slice(11, 13)}:00` : day;
    const v = volumes.get(bucket);
    const m = measures.get(bucket);
    points.push({
      t: hourly ? t : dayStart(day),
      from: day,
      to: day,
      requests: v?.request_count ?? 0,
      errors: v?.error_count ?? 0,
      refused: m?.refused ?? 0,
      prompt: v?.prompt_tokens ?? 0,
      completion: v?.completion_tokens ?? 0,
      peakRpm: v?.peak_rpm ?? 0,
      ttftP50: m?.ttft_p50 ?? null,
      ttftP95: m?.ttft_p95 ?? null,
      decodeP50: m?.decode_tps_p50 ?? null,
      waitP95: m?.wait_p95 ?? null,
      cache: m?.cache_hit_ratio ?? null,
    });
  }
  return toSeries(points, usage.bucket);
}

/** Volumes par semaine (du lundi) au-delà de MAX_DAILY_BARS jours. Un percentile, lui, ne s'additionne pas. */
export function volumeSeries(series: UserSeries): UserSeries {
  if (series.granularity !== "day" || series.points.length <= MAX_DAILY_BARS) return series;
  const weeks: UserPoint[] = [];
  for (const p of series.points) {
    const weekday = (new Date(`${p.from}T00:00:00Z`).getUTCDay() + 6) % 7;
    const week = weeks.at(-1);
    if (!week || weekday === 0) {
      weeks.push({
        ...p, t: dayStart(addDays(p.from, -weekday)),
        ttftP50: null, ttftP95: null, decodeP50: null, waitP95: null, cache: null,
      });
      continue;
    }
    week.to = p.to;
    week.requests += p.requests;
    week.errors += p.errors;
    week.refused += p.refused;
    week.prompt += p.prompt;
    week.completion += p.completion;
    week.peakRpm = Math.max(week.peakRpm, p.peakRpm);
  }
  return toSeries(weeks, "week");
}

// ── Semaine type ──────────────────────────────────────────────────────────────

/**
 * L'API découpe la semaine en UTC ; décalée ici à l'heure locale quand le fuseau
 * est à l'heure pleine. `local: false` : laissée en UTC.
 */
export function localWeek<T extends { weekday: number; hour: number }>(cells: readonly T[]): { cells: T[]; local: boolean } {
  const offset = -new Date().getTimezoneOffset();
  if (offset % 60 !== 0) return { cells: [...cells], local: false };
  return {
    local: true,
    cells: cells.map((c) => {
      const slot = (c.weekday * 24 + c.hour + offset / 60 + 168) % 168;
      return { ...c, weekday: Math.floor(slot / 24), hour: slot % 24 };
    }),
  };
}

// ── Quota : 30 jours glissants ────────────────────────────────────────────────

export const QUOTA_DAYS = 30;
/** Jours d'historique à demander : la fenêtre glissante de chacun des 30 derniers jours. */
export const QUOTA_HISTORY_DAYS = 2 * QUOTA_DAYS;

export interface QuotaForecast {
  /** Rythme des 7 derniers jours, en tokens par jour ; null = moins de 7 jours d'historique. */
  perDay: Num;
  /** Où mène ce rythme tenu 30 jours. */
  projected: Num;
  /** Premier jour où la limite serait atteinte ; null = pas dans les 30 jours, ou déjà dépassée. */
  exhaustedOn: string | null;
  /** Limite dépassée : jour où la fenêtre repasse dessous si plus rien n'est servi. */
  recoversOn: string | null;
  /** 30 jours passés puis 30 à venir. */
  days: { day: string; used: Num; projected: Num }[];
}

/**
 * Chaque jour ajoute sa consommation et retire celle du même jour un mois plus
 * tôt : la simulation rejoue ce glissement au lieu de prolonger une droite.
 */
export function quotaForecast(
  history: readonly Pick<UsageDailyEntry, "day" | "total_tokens">[],
  quota: UserUsage["quota"],
  now = Date.now()
): QuotaForecast {
  const today = new Date(now).toISOString().slice(0, 10);
  const byDay = new Map<string, number>();
  for (const row of history) byDay.set(row.day, (byDay.get(row.day) ?? 0) + row.total_tokens);
  const on = (offset: number) => byDay.get(addDays(today, offset)) ?? 0;
  const first = [...byDay.keys()].sort()[0];

  const limit = quota.monthly_token_limit;
  const used = quota.used_30d + quota.in_flight_tokens;
  const perDay = first !== undefined && first <= addDays(today, -7) ? quota.used_7d / 7 : null;
  // Part de la journée écoulée : le jour le plus ancien n'est plus compté qu'en partie.
  const elapsed = (now % DAY_MS) / DAY_MS;

  const freed: number[] = [0];
  let whole = (1 - elapsed) * on(-QUOTA_DAYS);
  for (let d = 1; d <= QUOTA_DAYS; d += 1) {
    // Au 30e jour, ce qui a été consommé aujourd'hui est entièrement sorti.
    freed.push(whole + (d === QUOTA_DAYS ? 1 : elapsed) * on(d - QUOTA_DAYS));
    whole += on(d - QUOTA_DAYS);
  }
  const after = (d: number, rate: number) => Math.max(0, used - (freed[d] ?? 0)) + rate * d;

  const over = limit > 0 && used >= limit;
  let exhaustedOn: string | null = null;
  let recoversOn: string | null = null;
  const days: QuotaForecast["days"] = [];
  for (let d = 1 - QUOTA_DAYS; d <= 0; d += 1) {
    let sum = 0;
    for (let k = 0; k < QUOTA_DAYS; k += 1) sum += on(d - k);
    days.push({ day: addDays(today, d), used: d === 0 ? used : sum, projected: d === 0 ? used : null });
  }
  for (let d = 1; d <= QUOTA_DAYS; d += 1) {
    const day = addDays(today, d);
    const projected = perDay === null ? null : after(d, perDay);
    days.push({ day, used: null, projected });
    if (limit <= 0) continue;
    if (over && recoversOn === null && after(d, 0) < limit) recoversOn = day;
    if (!over && exhaustedOn === null && projected !== null && projected >= limit) exhaustedOn = day;
  }
  return { perDay, projected: perDay === null ? null : perDay * QUOTA_DAYS, exhaustedOn, recoversOn, days };
}

// ── Santé des clés ────────────────────────────────────────────────────────────

/** Mêmes seuils que `/admin/insights/posture`. */
export const KEY_THRESHOLDS = { expiresSoonDays: 30, neverUsedDays: 7, dormantDays: 90 } as const;

export type KeyCondition = "revoked" | "expired" | "expires_soon" | "never_used" | "dormant" | "new" | "ok";

export function keyCondition(key: Pick<KeyRecord, "is_active" | "expires_at" | "last_used" | "created_at">, now = Date.now()): KeyCondition {
  if (!key.is_active) return "revoked";
  if (key.expires_at) {
    // Date illisible : l'authentification refuse déjà cette clé.
    const expires = toEpoch(key.expires_at);
    if (expires === null || expires < now) return "expired";
    if (expires < now + KEY_THRESHOLDS.expiresSoonDays * DAY_MS) return "expires_soon";
  }
  if (!key.last_used) {
    return (toEpoch(key.created_at) ?? now) < now - KEY_THRESHOLDS.neverUsedDays * DAY_MS ? "never_used" : "new";
  }
  return (toEpoch(key.last_used) ?? now) < now - KEY_THRESHOLDS.dormantDays * DAY_MS ? "dormant" : "ok";
}

// ── Écarts ────────────────────────────────────────────────────────────────────

/** Écart relatif signé, ou null quand la période de référence est vide. */
export function relativeChange(current: number, previous: number): number | null {
  return previous > 0 ? (current - previous) / previous : null;
}
