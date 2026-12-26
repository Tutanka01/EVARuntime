// Espaces insécables : une valeur ne se sépare jamais de son unité en fin de ligne.
const NBSP = "\u00a0";
const DASH = "—";

type Maybe = number | null | undefined;

const isNum = (v: Maybe): v is number => typeof v === "number" && Number.isFinite(v);

const decimalFormats = new Map<string, Intl.NumberFormat>();

/** Nombre à la française : virgule décimale, milliers séparés. */
export function formatDecimal(value: Maybe, maxDigits = 1, minDigits = 0): string {
  if (!isNum(value)) return DASH;
  const key = `${maxDigits}|${minDigits}`;
  let format = decimalFormats.get(key);
  if (!format) {
    format = new Intl.NumberFormat("fr-FR", {
      maximumFractionDigits: maxDigits,
      minimumFractionDigits: minDigits,
    });
    decimalFormats.set(key, format);
  }
  // « -0 » après arrondi se lit comme une baisse.
  const text = format.format(value);
  return /^-0(,0*)?$/.test(text) ? text.slice(1) : text;
}

/** « 12,3 k », « 1,20 M », « 2,50 Md » ; exact sous 10 000. */
export function formatCompactNumber(value: Maybe): string {
  if (!isNum(value)) return DASH;
  const abs = Math.abs(value);
  // Seuils sur la valeur arrondie : 999 950 s'affiche « 1,00 M », pas « 1 000,0 k ».
  if (abs >= 999_995_000) return `${formatDecimal(value / 1_000_000_000, 2, 2)}${NBSP}Md`;
  if (abs >= 999_950) return `${formatDecimal(value / 1_000_000, 2, 2)}${NBSP}M`;
  if (abs >= 10_000) return `${formatDecimal(value / 1_000, 1, 1)}${NBSP}k`;
  return formatDecimal(value, 0);
}

export function formatExactInt(value: Maybe): string {
  return formatDecimal(value, 0);
}

export function formatGb(value: Maybe, digits = 1): string {
  return isNum(value) ? `${formatDecimal(value, digits, digits)}${NBSP}Go` : DASH;
}

/** Durée en ms, lisible d'un coup d'œil : « 820 ms », « 1,8 s », « 3 min 12 s », « 2 h 05 ». */
export function formatMs(value: Maybe): string {
  if (!isNum(value)) return DASH;
  const ms = Math.max(0, value);
  if (ms > 0 && ms < 1) return `<${NBSP}1${NBSP}ms`;
  if (ms < 999.5) return `${Math.round(ms)}${NBSP}ms`;
  if (ms < 59_950) return `${formatDecimal(ms / 1000, 1)}${NBSP}s`;
  const seconds = Math.round(ms / 1000);
  if (seconds < 3600) {
    const rest = seconds % 60;
    return `${Math.floor(seconds / 60)}${NBSP}min${rest ? `${NBSP}${rest}${NBSP}s` : ""}`;
  }
  const minutes = Math.round(seconds / 60);
  if (minutes < 1440) return `${Math.floor(minutes / 60)}${NBSP}h${NBSP}${String(minutes % 60).padStart(2, "0")}`;
  const hours = Math.round(minutes / 60);
  return `${Math.floor(hours / 24)}${NBSP}j${hours % 24 ? `${NBSP}${hours % 24}${NBSP}h` : ""}`;
}

/** Même lecture que `formatMs`, à partir de secondes. */
export function formatSeconds(value: Maybe): string {
  return isNum(value) ? formatMs(value * 1000) : DASH;
}

/** Débit de tokens : « 34,2 tok/s », « 155 tok/s ». */
export function formatTps(value: Maybe): string {
  return isNum(value) ? `${formatDecimal(value, Math.abs(value) >= 99.95 ? 0 : 1)}${NBSP}tok/s` : DASH;
}

const BYTE_UNITS = ["o", "Ko", "Mo", "Go", "To", "Po"];

/** Octets en puissances de 1024, comme le reste de la console : « 96,2 Go ». */
export function formatBytes(value: Maybe): string {
  if (!isNum(value)) return DASH;
  let scaled = Math.abs(value);
  let unit = 0;
  while (scaled >= 1023.5 && unit < BYTE_UNITS.length - 1) {
    scaled /= 1024;
    unit += 1;
  }
  const digits = unit === 0 || scaled >= 99.95 ? 0 : 1;
  return `${value < 0 ? "-" : ""}${formatDecimal(scaled, digits)}${NBSP}${BYTE_UNITS[unit]}`;
}

/** Mémoire rapportée en Mo par les sondes (`*_mb`). */
export function formatMb(value: Maybe): string {
  return isNum(value) ? formatBytes(value * 1024 * 1024) : DASH;
}

/** Débit réseau ou disque, en octets par seconde : « 12,4 Mo/s ». */
export function formatByteRate(value: Maybe): string {
  return isNum(value) ? `${formatBytes(value)}/s` : DASH;
}

export function formatWatts(value: Maybe): string {
  return isNum(value) ? `${formatDecimal(value, Math.abs(value) < 10 ? 1 : 0)}${NBSP}W` : DASH;
}

export function formatCelsius(value: Maybe): string {
  return isNum(value) ? `${formatDecimal(value, 0)}${NBSP}°C` : DASH;
}

export function formatMhz(value: Maybe): string {
  if (!isNum(value)) return DASH;
  return value >= 1000 ? `${formatDecimal(value / 1000, 2)}${NBSP}GHz` : `${formatDecimal(value, 0)}${NBSP}MHz`;
}

/** Variation signée d'un rapport : 0.124 → « +12 % ». */
export function formatDelta(ratio: Maybe): string {
  if (!isNum(ratio)) return DASH;
  const pct = ratio * 100;
  const text = formatDecimal(Math.abs(pct), Math.abs(pct) < 9.95 ? 1 : 0);
  if (text === "0") return `0${NBSP}%`;
  return `${pct > 0 ? "+" : "−"}${text}${NBSP}%`;
}

// ── Instants (epoch ms), en heure locale du navigateur ────────────────────────

const dateFormat = (options: Intl.DateTimeFormatOptions) => {
  const format = new Intl.DateTimeFormat("fr-FR", options);
  return (t: number) => format.format(t);
};

const HM: Intl.DateTimeFormatOptions = { hour: "2-digit", minute: "2-digit" };
const DAY: Intl.DateTimeFormatOptions = { weekday: "short", day: "numeric", month: "short" };

export const formatHourMinute = dateFormat(HM);
export const formatHourMinuteSecond = dateFormat({ ...HM, second: "2-digit" });
/** « sam. 26 déc. » */
export const formatDayShort = dateFormat(DAY);
/** « sam. 26 déc. 14:05 » */
export function formatInstant(t: Maybe, seconds = false): string {
  if (!isNum(t)) return DASH;
  return `${formatDayShort(t)} ${(seconds ? formatHourMinuteSecond : formatHourMinute)(t)}`;
}

/** Intervalle [début, fin[ : « sam. 26 déc. 14:00 – 15:00 ». */
export function formatInterval(from: number, to: number): string {
  if (to - from < 60_000) return formatInstant(from, true);
  const start = new Date(from);
  const midnight = (d: Date) => d.getHours() === 0 && d.getMinutes() === 0;
  if (midnight(start) && midnight(new Date(to))) {
    const last = to - 1;
    const sameDay = start.toDateString() === new Date(last).toDateString();
    return sameDay ? formatDayShort(from) : `${formatDayShort(from)} – ${formatDayShort(last)}`;
  }
  const sameDay = start.toDateString() === new Date(to - 1).toDateString();
  return `${formatInstant(from)} – ${sameDay ? formatHourMinute(to) : formatInstant(to)}`;
}

/** Epoch ms d'un horodatage de l'API ; les dates SQLite sans fuseau sont en UTC. */
export function toEpoch(value: string | number | null | undefined): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (!value) return null;
  const zoned = value.length <= 10 || /(Z|[+-]\d\d:?\d\d)$/.test(value);
  const t = Date.parse(zoned ? value : `${value.replace(" ", "T")}Z`);
  return Number.isNaN(t) ? null : t;
}

/** « à l'instant », « il y a 12 min », « il y a 3 j », « dans 5 j ». */
export function formatAgo(value: string | number | null | undefined, now = Date.now()): string {
  const t = toEpoch(value);
  if (t === null) return DASH;
  const seconds = Math.round(Math.abs(now - t) / 1000);
  if (seconds < 45) return "à l'instant";
  const minutes = Math.round(seconds / 60);
  const hours = Math.round(minutes / 60);
  const days = Math.round(hours / 24);
  const text =
    minutes < 60 ? `${minutes}${NBSP}min` : hours < 24 ? `${hours}${NBSP}h` : days < 60 ? `${days}${NBSP}j` : `${Math.round(days / 30)}${NBSP}mois`;
  return `${t <= now ? "il y a" : "dans"}${NBSP}${text}`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const parsed = new Date(iso.includes("T") ? iso : iso.replace(" ", "T") + "Z");
  if (Number.isNaN(parsed.getTime())) return iso;
  return new Intl.DateTimeFormat("fr-FR", {
    day: "2-digit",
    month: "2-digit",
    year: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(parsed);
}

export function formatShortDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const parsed = new Date(iso.includes("T") ? iso : iso.replace(" ", "T") + "Z");
  if (Number.isNaN(parsed.getTime())) return iso;
  return new Intl.DateTimeFormat("fr-FR", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  }).format(parsed);
}

export function formatPct(ratio: number | null | undefined, isAlreadyPct = false): string {
  if (!isNum(ratio)) return DASH;
  const pct = isAlreadyPct ? ratio : ratio * 100;
  // 99,96 % n'est pas 100 % : un arrondi ne doit pas effacer les derniers échecs.
  if (pct < 100 && pct > 99.9) return `${formatDecimal(Math.min(pct, 99.99), 2)}${NBSP}%`;
  return `${formatDecimal(pct, 1)}${NBSP}%`;
}

export function clampPct(val: number): number {
  if (!Number.isFinite(val)) return 0;
  return Math.max(0, Math.min(100, val));
}

function escapeCsvCell(val: unknown): string {
  if (typeof val === "number") return Number.isFinite(val) ? String(val) : "";
  const str = val === null || val === undefined ? "" : String(val);
  // Neutralize spreadsheet formula injection while preserving clean values
  const safe = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function downloadCsv(
  filename: string,
  headers: string[],
  rows: unknown[][]
): void {
  const lines = [
    headers.map(escapeCsvCell).join(","),
    ...rows.map((row) => row.map(escapeCsvCell).join(",")),
  ];
  const blob = new Blob(["\uFEFF" + lines.join("\r\n")], {
    type: "text/csv;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
