import type { ReactNode } from "react";
import type { ModelCapability, SpeculativeParams } from "../types/api";

export type BadgeTone =
  | "emerald"
  | "cyan"
  | "indigo"
  | "amber"
  | "rose"
  | "slate"
  | "violet";

const TONE_CLASSES: Record<BadgeTone, string> = {
  emerald:
    "bg-emerald-500/12 text-emerald-700 border-emerald-500/25 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-500/30",
  cyan:
    "bg-cyan-500/12 text-cyan-700 border-cyan-500/25 dark:bg-cyan-500/15 dark:text-cyan-300 dark:border-cyan-500/30",
  indigo:
    "bg-indigo-500/12 text-indigo-700 border-indigo-500/25 dark:bg-indigo-500/15 dark:text-indigo-300 dark:border-indigo-500/30",
  amber:
    "bg-amber-500/12 text-amber-700 border-amber-500/25 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-500/30",
  rose:
    "bg-rose-500/12 text-rose-700 border-rose-500/25 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-500/30",
  violet:
    "bg-violet-500/12 text-violet-700 border-violet-500/25 dark:bg-violet-500/15 dark:text-violet-300 dark:border-violet-500/30",
  slate:
    "bg-slate-500/10 text-slate-600 border-slate-500/20 dark:bg-slate-700/40 dark:text-slate-300 dark:border-slate-600/50",
};

interface BadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  dot?: boolean;
  pulse?: boolean;
}

export function Badge({ tone = "slate", children, dot = false, pulse = false }: BadgeProps) {
  const dotColor: Record<BadgeTone, string> = {
    emerald: "bg-emerald-500",
    cyan: "bg-cyan-500",
    indigo: "bg-indigo-500",
    amber: "bg-amber-500",
    rose: "bg-rose-500",
    violet: "bg-violet-500",
    slate: "bg-slate-400",
  };

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[11px] font-medium rounded-full border whitespace-nowrap ${TONE_CLASSES[tone]}`}
    >
      {dot && (
        <span
          className={`w-1.5 h-1.5 rounded-full ${dotColor[tone]} ${pulse ? "animate-pulse" : ""}`}
        />
      )}
      {children}
    </span>
  );
}

export function ModelStateBadge({ state }: { state: string }) {
  const s = state.toLowerCase();
  if (s === "ready") {
    return (
      <Badge tone="emerald" dot>
        READY
      </Badge>
    );
  }
  if (s === "loading") {
    return (
      <Badge tone="cyan" dot pulse>
        LOADING
      </Badge>
    );
  }
  if (s === "unloading") {
    return (
      <Badge tone="amber" dot pulse>
        UNLOADING
      </Badge>
    );
  }
  if (s === "unload_uncertain") {
    return (
      <Badge tone="rose" dot>
        UNCERTAIN
      </Badge>
    );
  }
  return (
    <Badge tone="slate" dot>
      UNLOADED
    </Badge>
  );
}

const CAP_LABELS: Record<ModelCapability, { label: string; tone: BadgeTone }> = {
  text_generation: { label: "Text", tone: "slate" },
  streaming: { label: "Stream", tone: "cyan" },
  tool_calls: { label: "Tools", tone: "indigo" },
  vision: { label: "Vision", tone: "violet" },
  embeddings: { label: "Embed", tone: "amber" },
};

export function CapabilityBadge({ cap }: { cap: string }) {
  const meta = CAP_LABELS[cap as ModelCapability] ?? { label: cap, tone: "slate" as BadgeTone };
  return <Badge tone={meta.tone}>{meta.label}</Badge>;
}

export function SpeculativeBadge({
  speculative,
}: {
  speculative?: Partial<SpeculativeParams> | null;
}) {
  if (!speculative || !speculative.type) return null;
  if (speculative.type === "mtp") {
    return <Badge tone="violet">MTP</Badge>;
  }
  if (speculative.type === "draft") {
    return <Badge tone="indigo">Draft</Badge>;
  }
  return <Badge tone="cyan">N-gram</Badge>;
}
