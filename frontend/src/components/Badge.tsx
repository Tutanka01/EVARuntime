import type { ReactNode } from "react";
import type { ModelCapability, SpeculativeParams } from "../types/api";

export type BadgeTone = "neutral" | "accent" | "ok" | "info" | "warn" | "danger";

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral:
    "bg-[var(--bg-subtle)] text-[var(--text-secondary)] border-[var(--border-subtle)]",
  accent:
    "bg-[var(--accent-soft)] text-[var(--accent-text)] border-[var(--accent-border)]",
  ok: "bg-[var(--signal-ok-soft)] text-[var(--signal-ok-text)] border-[var(--signal-ok-border)]",
  info:
    "bg-[var(--signal-info-soft)] text-[var(--signal-info-text)] border-[var(--signal-info-border)]",
  warn:
    "bg-[var(--signal-warn-soft)] text-[var(--signal-warn-text)] border-[var(--signal-warn-border)]",
  danger:
    "bg-[var(--signal-danger-soft)] text-[var(--signal-danger-text)] border-[var(--signal-danger-border)]",
};

const DOT_CLASSES: Record<BadgeTone, string> = {
  neutral: "bg-[var(--text-faint)]",
  accent: "bg-[var(--accent)]",
  ok: "bg-[var(--signal-ok)]",
  info: "bg-[var(--signal-info)]",
  warn: "bg-[var(--signal-warn)]",
  danger: "bg-[var(--signal-danger)]",
};

interface BadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  dot?: boolean;
  pulse?: boolean;
  mono?: boolean;
}

export function Badge({
  tone = "neutral",
  children,
  dot = false,
  pulse = false,
  mono = false,
}: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-1.5 py-0.5 text-[11px] leading-4 font-medium rounded-[5px] border whitespace-nowrap ${
        mono ? "font-mono" : ""
      } ${TONE_CLASSES[tone]}`}
    >
      {dot && (
        <span
          className={`w-1.5 h-1.5 rounded-full shrink-0 ${DOT_CLASSES[tone]} ${
            pulse ? "animate-pulse" : ""
          }`}
        />
      )}
      {children}
    </span>
  );
}

/** Quiet monochrome technical tag for capabilities, quantizations, ports, etc. */
export function TechTag({
  children,
  highlight = false,
}: {
  children: ReactNode;
  highlight?: boolean;
}) {
  return (
    <span
      className={`inline-flex items-center px-1.5 py-px text-[10px] leading-4 font-mono font-medium rounded-[4px] border whitespace-nowrap ${
        highlight
          ? "bg-[var(--accent-soft)] text-[var(--accent-text)] border-[var(--accent-border)]"
          : "bg-[var(--bg-subtle)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
      }`}
    >
      {children}
    </span>
  );
}

const MODEL_STATE: Record<string, { label: string; tone: BadgeTone; pulse?: boolean; hint: string }> = {
  ready: { label: "En service", tone: "ok", hint: "llama-server répond (ready)" },
  loading: { label: "Chargement", tone: "info", pulse: true, hint: "Démarrage de llama-server (loading)" },
  unloading: { label: "Déchargement", tone: "warn", pulse: true, hint: "Drain puis arrêt (unloading)" },
  unload_uncertain: {
    label: "Arrêt incertain",
    tone: "danger",
    hint: "Le backend n'a pas confirmé l'arrêt : VRAM peut-être encore occupée (unload_uncertain)",
  },
};

export function ModelStateBadge({ state }: { state: string }) {
  const meta = MODEL_STATE[state.toLowerCase()] ?? {
    label: "Non chargé",
    tone: "neutral" as BadgeTone,
    hint: "Chargé à la première requête (unloaded)",
  };
  return (
    <span title={meta.hint} className="inline-flex">
      <Badge tone={meta.tone} dot pulse={meta.pulse}>
        {meta.label}
      </Badge>
    </span>
  );
}

const CAP_LABELS: Record<ModelCapability, string> = {
  text_generation: "text",
  streaming: "stream",
  tool_calls: "tools",
  vision: "vision",
  embeddings: "embed",
};

export function CapabilityBadge({ cap }: { cap: string }) {
  const label = CAP_LABELS[cap as ModelCapability] ?? cap;
  return <TechTag>{label}</TechTag>;
}

export function SpeculativeBadge({
  speculative,
}: {
  speculative?: Partial<SpeculativeParams> | null;
}) {
  if (!speculative || !speculative.type) return null;
  const label =
    speculative.type === "mtp"
      ? "MTP"
      : speculative.type === "draft"
        ? "Draft"
        : speculative.type === "eagle3"
          ? "EAGLE-3"
          : speculative.type === "dflash"
            ? "DFlash"
            : speculative.type === "dflash2"
              ? "DFlash 2"
              : "N-gram";
  return <TechTag highlight>{label}</TechTag>;
}
