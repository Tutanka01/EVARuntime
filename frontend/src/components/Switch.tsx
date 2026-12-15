interface SwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  label?: string;
  description?: string;
  ariaLabel?: string;
  size?: "sm" | "md";
}

export function Switch({
  checked,
  onChange,
  disabled = false,
  label,
  description,
  ariaLabel,
  size = "md",
}: SwitchProps) {
  const trackSize = size === "sm" ? "w-7 h-4" : "w-8 h-[18px]";
  const thumbSize = size === "sm" ? "w-3 h-3" : "w-3.5 h-3.5";
  const thumbTranslate =
    size === "sm"
      ? checked
        ? "translate-x-3.5"
        : "translate-x-0.5"
      : checked
        ? "translate-x-[15px]"
        : "translate-x-0.5";

  const control = (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel ?? label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex shrink-0 items-center rounded-full transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${trackSize} ${
        checked
          ? "bg-[var(--accent)]"
          : "bg-[var(--border-strong)]"
      }`}
    >
      <span
        className={`pointer-events-none inline-block rounded-full bg-white shadow-xs transition-transform duration-150 ${thumbSize} ${thumbTranslate}`}
      />
    </button>
  );

  if (!label && !description) return control;

  return (
    <div className="flex items-start justify-between gap-3">
      <div className="min-w-0">
        {label && (
          <div className="text-xs font-medium text-[var(--text-primary)] leading-snug">
            {label}
          </div>
        )}
        {description && (
          <div className="text-[11px] text-[var(--text-muted)] leading-snug mt-0.5">
            {description}
          </div>
        )}
      </div>
      <div className="pt-0.5 shrink-0">{control}</div>
    </div>
  );
}
