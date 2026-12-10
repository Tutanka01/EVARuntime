import { clampPct } from "../lib/format";

export type ProgressVariant =
  | "accent"
  | "neutral"
  | "ok"
  | "warn"
  | "danger"
  | "muted";

interface ProgressBarProps {
  value: number;
  variant?: ProgressVariant;
  size?: "xs" | "sm" | "md" | "lg";
  label?: string;
}

const VARIANT_CLASS: Record<ProgressVariant, string> = {
  accent: "eva-progress-accent",
  neutral: "eva-progress-neutral",
  ok: "eva-progress-ok",
  warn: "eva-progress-warn",
  danger: "eva-progress-danger",
  muted: "eva-progress-muted",
};

const SIZE_CLASS: Record<"xs" | "sm" | "md" | "lg", string> = {
  xs: "eva-progress-xs",
  sm: "eva-progress-sm",
  md: "eva-progress-md",
  lg: "eva-progress-lg",
};

export function ProgressBar({
  value,
  variant = "accent",
  size = "sm",
  label,
}: ProgressBarProps) {
  const clamped = Math.round(clampPct(value) * 10) / 10;
  return (
    <progress
      max={100}
      value={clamped}
      aria-label={label ?? `${clamped}%`}
      className={`eva-progress ${SIZE_CLASS[size]} ${VARIANT_CLASS[variant]}`}
    />
  );
}
