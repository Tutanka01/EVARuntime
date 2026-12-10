import { clampPct } from "../lib/format";

export type ProgressVariant =
  | "cyan"
  | "emerald"
  | "indigo"
  | "amber"
  | "rose"
  | "slate";

interface ProgressBarProps {
  value: number;
  variant?: ProgressVariant;
  size?: "sm" | "md" | "lg";
  label?: string;
}

const VARIANT_CLASS: Record<ProgressVariant, string> = {
  cyan: "eva-progress-cyan",
  emerald: "eva-progress-emerald",
  indigo: "eva-progress-indigo",
  amber: "eva-progress-amber",
  rose: "eva-progress-rose",
  slate: "eva-progress-slate",
};

const SIZE_CLASS: Record<"sm" | "md" | "lg", string> = {
  sm: "eva-progress-sm",
  md: "",
  lg: "eva-progress-lg",
};

export function ProgressBar({
  value,
  variant = "cyan",
  size = "md",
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
