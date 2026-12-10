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

export function ModelStateBadge({ state }: { state: string }) {
  const s = state.toLowerCase();
  if (s === "ready") {
    return (
      <Badge tone="ok" dot mono>
        READY
      </Badge>
    );
  }
  if (s === "loading") {
    return (
      <Badge tone="info" dot pulse mono>
        LOADING
      </Badge>
    );
  }
  if (s === "unloading") {
    return (
      <Badge tone="warn" dot pulse mono>
        UNLOADING
      </Badge>
    );
  }
  if (s === "unload_uncertain") {
    return (
      <Badge tone="danger" dot mono>
        UNCERTAIN
      </Badge>
    );
  }
  return (
    <Badge tone="neutral" dot mono>
      UNLOADED
    </Badge>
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
        : "N-gram";
  return <TechTag highlight>{label}</TechTag>;
}
