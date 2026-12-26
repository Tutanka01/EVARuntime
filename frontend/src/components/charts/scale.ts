import type { Num } from "../../types/insights";
import { formatDecimal, formatHourMinute, formatHourMinuteSecond } from "../../lib/format";
import type { Unit } from "./units";

// ── Axe des valeurs ───────────────────────────────────────────────────────────

const STEPS = [1, 2, 2.5, 5, 10];

function niceStep(rough: number, integer: boolean): number {
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = (STEPS.find((s) => s * power >= rough * 0.999) ?? 10) * power;
  return integer ? Math.max(1, Math.ceil(step)) : step;
}

export interface ValueScale {
  max: number;
  /** Unité commune à toutes les graduations. */
  label: string;
  ticks: { value: number; text: string }[];
}

/** Nombre de décimales nécessaires pour un pas (y compris en notation scientifique < 1e-6). */
function stepDigits(step: number): number {
  if (!Number.isFinite(step) || step <= 0) return 0;
  const exp = Math.floor(Math.log10(step));
  const mantissa = Number((step / 10 ** exp).toPrecision(3));
  const extra = (String(mantissa).split(".")[1] ?? "").length;
  return Math.min(20, Math.max(0, -exp + extra));
}

/** Échelle partant de zéro, aux graduations rondes dans l'unité affichée. */
export function valueScale(rawMax: number, unit: Unit, count = 4): ValueScale {
  const wanted = Number.isFinite(rawMax) && rawMax > 0 ? rawMax : 0;
  const { factor, label } = unit.axis(wanted);
  // Dès quatre unités, des graduations entières suffisent aussi à une moyenne.
  const integer = factor === 1 && (unit.integer === true || (unit.countable === true && wanted >= 4));
  const scaled = wanted > 0 ? wanted / factor : 1;
  const step = niceStep(scaled / count, integer);
  let last = Math.ceil(scaled / step - 1e-9);
  if (unit.ceiling !== undefined && wanted <= unit.ceiling) {
    last = Math.min(last, Math.max(1, Math.floor(unit.ceiling / factor / step + 1e-9)));
  }
  const digits = stepDigits(step);
  const ticks = Array.from({ length: last + 1 }, (_, i) => ({
    value: i * step * factor,
    text: formatDecimal(i * step, digits),
  }));
  return { max: Math.max(last * step * factor, wanted), label, ticks };
}

// ── Axe du temps, en heure locale ─────────────────────────────────────────────

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
const TIME_STEPS = [
  5_000, 10_000, 15_000, 30_000, MINUTE, 2 * MINUTE, 5 * MINUTE, 10 * MINUTE, 15 * MINUTE, 30 * MINUTE,
  HOUR, 2 * HOUR, 3 * HOUR, 4 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 3 * DAY, 7 * DAY, 14 * DAY,
];

export interface TimeTick {
  t: number;
  text: string;
  /** Changement de jour sur un axe en heures. */
  major: boolean;
}

const dayMonth = new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "short" });
const weekdayDay = new Intl.DateTimeFormat("fr-FR", { weekday: "short", day: "numeric" });

/** Graduations calées sur minuit local, y compris un jour de changement d'heure. */
export function timeTicks(from: number, to: number, maxCount: number): TimeTick[] {
  const step = TIME_STEPS.find((s) => (to - from) / s <= Math.max(1, maxCount)) ?? 30 * DAY;
  const start = new Date(from);
  const out: TimeTick[] = [];
  if (step >= DAY) {
    const days = Math.round(step / DAY);
    for (let i = 0; i < 400; i++) {
      const t = new Date(start.getFullYear(), start.getMonth(), start.getDate() + i * days).getTime();
      if (t > to) break;
      if (t >= from) out.push({ t, text: dayMonth.format(t), major: false });
    }
    return out;
  }
  for (let day = 0; day < 40; day++) {
    const midnight = new Date(start.getFullYear(), start.getMonth(), start.getDate() + day);
    if (midnight.getTime() > to) break;
    const skipped = Math.max(0, Math.floor((from - midnight.getTime()) / step) - Math.ceil(HOUR / step));
    for (let ms = skipped * step; ms < DAY; ms += step) {
      const t = new Date(
        midnight.getFullYear(), midnight.getMonth(), midnight.getDate(), 0, 0, ms / 1000
      ).getTime();
      if (t > to) break;
      if (t < from || t === out.at(-1)?.t) continue;
      const major = ms === 0;
      out.push({ t, major, text: major ? weekdayDay.format(t) : step < MINUTE ? formatHourMinuteSecond(t) : formatHourMinute(t) });
    }
  }
  return out;
}

/** Durée d'un intervalle, déduite des horodatages quand elle n'est pas donnée. */
export function inferStep(ts: readonly number[]): number {
  let step = Infinity;
  for (let i = 1; i < ts.length; i++) step = Math.min(step, ts[i]! - ts[i - 1]!);
  return Number.isFinite(step) && step > 0 ? step : MINUTE;
}

/** Dernier indice dont la valeur est ≤ x (-1 : avant le début). */
export function lastIndexBefore(sorted: readonly number[], x: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid]! <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

export function nearestIndex(sorted: readonly number[], x: number): number {
  const i = lastIndexBefore(sorted, x);
  if (i < 0) return 0;
  if (i >= sorted.length - 1) return sorted.length - 1;
  return x - sorted[i]! <= sorted[i + 1]! - x ? i : i + 1;
}

// ── Tracés ────────────────────────────────────────────────────────────────────

export interface Point {
  x: number;
  y: number;
}

const r = (v: number) => Math.round(v * 10) / 10;

/** Suites de points mesurés ; un `null` coupe le tracé au lieu d'être relié. */
export function segments(values: readonly Num[], point: (i: number, value: number) => Point): Point[][] {
  const out: Point[][] = [];
  let current: Point[] = [];
  values.forEach((value, i) => {
    if (value === null || !Number.isFinite(value)) {
      if (current.length) out.push(current);
      current = [];
    } else {
      current.push(point(i, value));
    }
  });
  if (current.length) out.push(current);
  return out;
}

// Au-delà, les segments font quelques pixels : le lissage ne se verrait plus.
const SMOOTH_MAX = 200;

/** Courbe passant par chaque point, sans jamais dépasser les valeurs voisines. */
function curve(points: readonly Point[]): string {
  const n = points.length;
  if (n < 3 || n > SMOOTH_MAX) return points.slice(1).map((p) => `L${r(p.x)} ${r(p.y)}`).join("");
  const slope: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    slope.push((points[i + 1]!.y - points[i]!.y) / (points[i + 1]!.x - points[i]!.x || 1));
  }
  const tangent = points.map((_, i) => {
    if (i === 0) return slope[0]!;
    if (i === n - 1) return slope[n - 2]!;
    const a = slope[i - 1]!;
    const b = slope[i]!;
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
  });
  let d = "";
  for (let i = 0; i < n - 1; i++) {
    const p = points[i]!;
    const q = points[i + 1]!;
    const dx = (q.x - p.x) / 3;
    d += `C${r(p.x + dx)} ${r(p.y + dx * tangent[i]!)} ${r(q.x - dx)} ${r(q.y - dx * tangent[i + 1]!)} ${r(q.x)} ${r(q.y)}`;
  }
  return d;
}

const start = (p: Point, command: "M" | "L") => `${command}${r(p.x)} ${r(p.y)}`;

export function linePath(segs: readonly Point[][]): string {
  return segs.filter((s) => s.length > 1).map((s) => start(s[0]!, "M") + curve(s)).join("");
}

/** Mesures isolées entre deux trous : sans segment, elles seraient invisibles. */
export function isolatedPoints(segs: readonly Point[][]): Point[] {
  return segs.filter((s) => s.length === 1).map((s) => s[0]!);
}

/** Surface entre deux tracés découpés aux mêmes endroits. */
export function areaPath(upper: readonly Point[][], lower: readonly Point[][]): string {
  return upper
    .map((up, i) => {
      const low = lower[i];
      if (!low || up.length < 2) return "";
      const back = [...low].reverse();
      return `${start(up[0]!, "M")}${curve(up)}${start(back[0]!, "L")}${curve(back)}Z`;
    })
    .join("");
}

/** Barre ancrée en bas, coins hauts arrondis quand elle termine la pile. */
export function barPath(x: number, y: number, width: number, height: number, rounded: boolean): string {
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(width) || !Number.isFinite(height) || height <= 0 || width <= 0) {
    return "";
  }
  const radius = rounded ? Math.min(3, width / 2, height) : 0;
  const right = x + width;
  const bottom = y + height;
  if (radius < 0.5) return `M${r(x)} ${r(bottom)}V${r(y)}H${r(right)}V${r(bottom)}Z`;
  return `M${r(x)} ${r(bottom)}V${r(y + radius)}Q${r(x)} ${r(y)} ${r(x + radius)} ${r(y)}H${r(right - radius)}Q${r(right)} ${r(y)} ${r(right)} ${r(y + radius)}V${r(bottom)}Z`;
}
