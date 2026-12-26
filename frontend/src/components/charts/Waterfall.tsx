import type { RequestRow } from "../../types/insights";
import { ROLE, type ChartColor } from "./palette";
import type { ChartTable } from "./table";
import { formatUnit } from "./units";

export interface WaterfallStep {
  id: string;
  label: string;
  color: ChartColor;
  /** ms depuis l'arrivée de la requête. */
  start: number;
  duration: number;
  /** « 1 240 tokens lus, 8 000 du cache ». */
  detail?: string;
}

interface WaterfallProps {
  steps: readonly WaterfallStep[];
  /** Durée totale, en ms. */
  total: number;
  /** Instants nommés, en ms depuis l'arrivée : « premier token ». */
  marks?: readonly { at: number; label: string }[];
  ariaLabel: string;
}

/** Étapes mesurées d'une requête, posées à leur place dans le temps ; une étape non mesurée est omise. */
export function requestSteps(r: RequestRow): WaterfallStep[] {
  const steps: WaterfallStep[] = [];
  let at = 0;
  const push = (id: string, label: string, color: ChartColor, duration: number | null, detail?: string) => {
    if (duration === null || !Number.isFinite(duration)) return;
    const d = Math.max(0, duration);
    steps.push({ id, label, color, start: at, duration: d, detail });
    at += d;
  };
  const read = r.cached_tokens === null ? r.prompt_tokens : Math.max(0, r.prompt_tokens - r.cached_tokens);
  push("admission", "File et chargement", ROLE.admission, r.admission_ms, "Avant que le modèle soit prêt");
  push("slot_wait", "Attente d'un slot", ROLE.wait, r.slot_wait_ms, "Modèle prêt mais occupé");
  push(
    "prompt",
    "Lecture du prompt",
    ROLE.prompt,
    r.prompt_ms,
    `${formatUnit("tokens", read)} lus${r.cached_tokens ? `, ${formatUnit("tokens", r.cached_tokens)} repris du cache` : ""}`
  );
  push(
    "generation",
    "Génération",
    ROLE.generation,
    r.generation_ms,
    `${formatUnit("tokens", r.completion_tokens)}${r.decode_tps !== null ? ` à ${formatUnit("tps", r.decode_tps)}` : ""}`
  );
  return steps;
}

/** Chronologie d'une requête, de son arrivée au dernier token. */
export function Waterfall({ steps, total, marks = [], ariaLabel }: WaterfallProps) {
  const safeTotal = Number.isFinite(total) && total > 0 ? total : 0;
  const safeMarks = marks.filter((m) => Number.isFinite(m.at));
  const safeEnds = steps.map((s) => (Number.isFinite(s.start) && Number.isFinite(s.duration) ? Math.max(0, s.start) + Math.max(0, s.duration) : 0));
  const span = Math.max(safeTotal, ...safeEnds, 1);
  const pct = (v: number) => `${(Number.isFinite(v) ? Math.min(100, Math.max(0, (v / span) * 100)) : 0).toFixed(2)}%`;
  if (steps.length === 0) {
    return <p className="py-6 text-center text-xs text-[var(--text-muted)]">Chronologie non mesurée pour cette requête.</p>;
  }
  return (
    <div>
      {safeMarks.length > 0 && (
        <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[var(--text-secondary)]">
          {safeMarks.map((m, i) => (
            <li key={`${m.label}-${i}`} className="inline-flex items-center gap-1.5">
              <svg width="8" height="12" aria-hidden="true">
                <path d="M4 0V12" stroke="var(--text-primary)" strokeWidth="1.5" strokeDasharray="3 2" />
              </svg>
              {m.label}
              <span className="font-semibold tabular-nums text-[var(--text-primary)]">{formatUnit("ms", m.at)}</span>
            </li>
          ))}
        </ul>
      )}
      <ol aria-label={ariaLabel} className="space-y-2.5">
        {steps.map((s) => {
          const duration = Number.isFinite(s.duration) ? Math.max(0, s.duration) : 0;
          return (
            <li key={s.id}>
              <div className="flex items-baseline justify-between gap-3 text-xs">
                <span className="min-w-0">
                  <span className="font-medium text-[var(--text-primary)]">{s.label}</span>
                  {s.detail && <span className="ml-2 text-[11px] text-[var(--text-muted)]">{s.detail}</span>}
                </span>
                <span className="font-semibold whitespace-nowrap tabular-nums text-[var(--text-primary)]">{formatUnit("ms", s.duration)}</span>
              </div>
              <svg width="100%" height="14" className="mt-1 block overflow-visible" aria-hidden="true">
                <rect y="1" width="100%" height="12" rx="3" fill="var(--series-track)" fillOpacity="0.6" />
                <rect x={pct(s.start)} y="1" width={pct(Math.max(duration, span * 0.004))} height="12" rx="3" fill={s.color} />
                {safeMarks.map((m, i) => (
                  <line key={`${m.label}-${i}`} x1={pct(m.at)} x2={pct(m.at)} y1="-2" y2="16" stroke="var(--text-primary)" strokeWidth="1.5" strokeDasharray="3 2" />
                ))}
              </svg>
            </li>
          );
        })}
      </ol>
      <div className="mt-1.5 flex justify-between text-[10px] tabular-nums text-[var(--text-muted)]" aria-hidden="true">
        <span>arrivée</span>
        <span>{formatUnit("ms", span / 2)}</span>
        <span>{formatUnit("ms", span)}</span>
      </div>
    </div>
  );
}

export function waterfallTable(steps: readonly WaterfallStep[]): ChartTable {
  return {
    columns: [{ label: "Étape" }, { label: "Début", unit: "ms" }, { label: "Durée", unit: "ms" }],
    rows: steps.map((s) => [s.label, s.start, s.duration]),
  };
}
