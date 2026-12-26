import type { ReactNode } from "react";
import { AlertTriangle, CircleAlert } from "lucide-react";
import type { Num } from "../../types/insights";
import { InfoHint } from "./InfoHint";
import { ROLE, STATUS, type ChartColor } from "./palette";
import { formatUnit, type Unit, type UnitName } from "./units";

export type Level = "normal" | "warn" | "danger";

export interface GaugeLimits {
  warn?: number;
  danger?: number;
  /** true : c'est une valeur BASSE qui inquiète (espace libre, disponibilité). */
  low?: boolean;
}

export function gaugeLevel(value: Num, { warn, danger, low = false }: GaugeLimits): Level {
  if (value === null) return "normal";
  const beyond = (limit: number | undefined) => limit !== undefined && (low ? value <= limit : value >= limit);
  return beyond(danger) ? "danger" : beyond(warn) ? "warn" : "normal";
}

const LEVEL_COLOR: Record<Level, ChartColor> = { normal: ROLE.primary, warn: STATUS.warn, danger: STATUS.danger };
const LEVEL_WORD: Record<Level, string> = { normal: "", warn: "à surveiller", danger: "critique" };

/** Mot et icône : le niveau reste lisible sans la couleur. */
function LevelMark({ level }: { level: Level }) {
  if (level === "normal") return null;
  const Icon = level === "warn" ? AlertTriangle : CircleAlert;
  const tone = level === "warn" ? "text-[var(--signal-warn-text)]" : "text-[var(--signal-danger-text)]";
  return (
    <span className={`inline-flex items-center gap-1 text-[10px] font-medium whitespace-nowrap ${tone}`}>
      <Icon className="h-3 w-3" aria-hidden="true" />
      {LEVEL_WORD[level]}
    </span>
  );
}

export interface MeterProps extends GaugeLimits {
  label: string;
  value: Num;
  max: Num;
  unit: UnitName | Unit;
  /** Couleur au niveau normal ; l'accent par défaut. */
  color?: ChartColor;
  definition?: ReactNode;
  /** Ligne d'aide sous la jauge. */
  detail?: ReactNode;
  /** Masque « / max » quand il va de soi (pourcentages). */
  hideMax?: boolean;
}

/** Jauge horizontale : une valeur face à sa limite, seuils marqués sur la piste. */
export function Meter({ label, value, max, unit, color, definition, detail, hideMax = false, warn, danger, low }: MeterProps) {
  const level = gaugeLevel(value, { warn, danger, low });
  const ratio = value !== null && max ? Math.min(1, Math.max(0, value / max)) : 0;
  const pct = (v: number) => `${Math.min(100, Math.max(0, (v / (max || 1)) * 100)).toFixed(2)}%`;
  const fill = level === "normal" ? (color ?? ROLE.primary) : LEVEL_COLOR[level];
  const shownMax = !hideMax && max ? formatUnit(unit, max) : null;
  // « 108 / 120 Go » : l'unité commune ne s'écrit qu'une fois.
  const suffix = shownMax?.slice(shownMax.lastIndexOf("\u00a0")) ?? "";
  const shown = formatUnit(unit, value);
  const shortValue = suffix.startsWith("\u00a0") && shown.endsWith(suffix) ? shown.slice(0, -suffix.length) : shown;
  const text = `${formatUnit(unit, value)}${!hideMax && max ? ` sur ${formatUnit(unit, max)}` : ""}`;

  return (
    <div className="min-w-0 space-y-1.5">
      <div className="flex items-baseline justify-between gap-3 text-xs">
        <span className="min-w-0 truncate text-[var(--text-secondary)]">
          {definition ? (
            <InfoHint label={label} trigger={label}>
              {definition}
            </InfoHint>
          ) : (
            label
          )}
        </span>
        <span className="flex items-baseline gap-2 whitespace-nowrap">
          <LevelMark level={level} />
          <span className="font-medium tabular-nums text-[var(--text-primary)]">
            {shortValue}
            {shownMax && <span className="font-normal text-[var(--text-muted)]"> / {shownMax}</span>}
          </span>
        </span>
      </div>
      <div
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={max ?? 0}
        aria-valuenow={value ?? 0}
        aria-valuetext={value === null ? "non mesuré" : `${text}${level === "normal" ? "" : `, ${LEVEL_WORD[level]}`}`}
      >
        <svg width="100%" height="8" className="block overflow-visible" aria-hidden="true">
          <rect width="100%" height="8" rx="4" fill="var(--series-track)" />
          {ratio > 0 && <rect width={`${Math.max(1, ratio * 100).toFixed(2)}%`} height="8" rx="4" fill={fill} />}
          {max
            ? [warn, danger].map((limit, i) =>
                limit !== undefined && Number.isFinite(limit) && limit > 0 && limit < max ? (
                  <rect key={i} x={pct(limit)} y="-2" width="1.5" height="12" fill="var(--text-muted)" />
                ) : null
              )
            : null}
        </svg>
      </div>
      {detail && <div className="text-[11px] leading-snug text-[var(--text-muted)]">{detail}</div>}
    </div>
  );
}

export interface RadialGaugeProps extends GaugeLimits {
  label: string;
  value: Num;
  max: number;
  unit: UnitName | Unit;
  /** Sous la valeur : « limite 90 °C ». */
  detail?: string;
  color?: ChartColor;
}

const R = 42;
const SWEEP = 270;

function arc(fromDeg: number, toDeg: number): string {
  const at = (deg: number) => {
    const rad = ((deg + 135) * Math.PI) / 180;
    return `${(50 + R * Math.cos(rad)).toFixed(2)} ${(50 + R * Math.sin(rad)).toFixed(2)}`;
  };
  return `M${at(fromDeg)}A${R} ${R} 0 ${toDeg - fromDeg > 180 ? 1 : 0} 1 ${at(toDeg)}`;
}

/** Cadran sobre pour une mesure instantanée (température, charge) ; un par grandeur. */
export function RadialGauge({ label, value, max, unit, detail, color, warn, danger, low }: RadialGaugeProps) {
  const level = gaugeLevel(value, { warn, danger, low });
  const ratio = value === null ? 0 : Math.min(1, Math.max(0, value / (max || 1)));
  const fill = level === "normal" ? (color ?? ROLE.primary) : LEVEL_COLOR[level];
  const tick = (limit: number) => {
    const deg = Math.min(1, limit / (max || 1)) * SWEEP;
    return arc(Math.max(0, deg - 0.9), deg + 0.9);
  };
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={max}
      aria-valuenow={value ?? 0}
      aria-valuetext={value === null ? "non mesuré" : `${formatUnit(unit, value)}${level === "normal" ? "" : `, ${LEVEL_WORD[level]}`}`}
      className="flex min-w-0 flex-col items-center gap-0.5 text-center"
    >
      <div className="relative w-full max-w-28">
        <svg viewBox="0 0 100 88" className="block w-full" aria-hidden="true">
          <path d={arc(0, SWEEP)} fill="none" stroke="var(--series-track)" strokeWidth="7" strokeLinecap="round" />
          {ratio > 0.005 && <path d={arc(0, ratio * SWEEP)} fill="none" stroke={fill} strokeWidth="7" strokeLinecap="round" />}
          {[warn, danger].map((limit, i) =>
            limit !== undefined && Number.isFinite(limit) && limit > 0 && limit < max ? (
              <path key={i} d={tick(limit)} fill="none" stroke="var(--text-muted)" strokeWidth="11" />
            ) : null
          )}
        </svg>
        <div className="absolute inset-x-0 top-[43%] text-base leading-tight font-semibold tracking-tight text-[var(--text-primary)]">
          {formatUnit(unit, value)}
        </div>
      </div>
      <div className="text-[11px] font-medium text-[var(--text-secondary)]">{label}</div>
      {level !== "normal" ? <LevelMark level={level} /> : detail ? <div className="text-[10px] text-[var(--text-muted)]">{detail}</div> : null}
    </div>
  );
}
