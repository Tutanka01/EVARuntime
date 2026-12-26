import type { ReactNode } from "react";
import { Boxes, ChevronDown, X } from "lucide-react";
import type { WindowMeta } from "../types/insights";
import { formatInstant } from "../lib/format";
import { HISTORY_WINDOWS, INSIGHT_PERIODS, useHistoryWindow, useModelFilter, usePeriod } from "../lib/urlState";
import { SegmentedControl } from "./SegmentedControl";

const PERIOD_LABEL = { "15m": "15 min", "1h": "1 h", "6h": "6 h", "24h": "24 h", "7d": "7 j", "30d": "30 j" } as const;

/** Période commune aux vues d'analyse, portée par l'URL. */
export function PeriodPicker() {
  const [period, setPeriod] = usePeriod();
  return (
    <SegmentedControl
      value={period}
      onChange={setPeriod}
      options={INSIGHT_PERIODS.map((id) => ({ id, label: PERIOD_LABEL[id] }))}
    />
  );
}

/** Fenêtre d'historique de la télémétrie, portée par l'URL. */
export function HistoryWindowPicker() {
  const [value, setValue] = useHistoryWindow();
  return (
    <SegmentedControl
      value={value}
      onChange={setValue}
      options={HISTORY_WINDOWS.map((id) => ({ id, label: PERIOD_LABEL[id] }))}
    />
  );
}

/** Filtre modèle commun aux vues d'analyse, porté par l'URL. */
export function ModelFilter({ models }: { models: readonly string[] }) {
  const [model, setModel] = useModelFilter();
  // Un lien peut nommer un modèle sans trafic : il reste visible, donc retirable.
  const options = model && !models.includes(model) ? [model, ...models] : models;
  return (
    <div className="inline-flex min-w-0 items-center gap-1">
      <span className="relative inline-flex min-w-0 items-center">
        <Boxes className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-[var(--text-muted)]" aria-hidden="true" />
        <select
          aria-label="Filtrer par modèle"
          value={model ?? ""}
          onChange={(e) => setModel(e.target.value || null)}
          className={`h-8 max-w-56 min-w-0 cursor-pointer appearance-none truncate rounded-md border bg-[var(--bg-surface)] pr-7 pl-7.5 text-xs text-[var(--text-primary)] ${
            model ? "border-[var(--accent-border)] font-medium" : "border-[var(--border-subtle)]"
          }`}
        >
          <option value="">Tous les modèles</option>
          {options.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
        <ChevronDown className="pointer-events-none absolute right-2 h-3.5 w-3.5 text-[var(--text-muted)]" aria-hidden="true" />
      </span>
      {model && (
        <button
          type="button"
          aria-label="Retirer le filtre modèle"
          title="Retirer le filtre"
          onClick={() => setModel(null)}
          className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-md text-[var(--text-muted)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
        >
          <X className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

interface AnalysisToolbarProps {
  /** Modèles proposés ; absent = pas de filtre modèle dans cette vue. */
  models?: readonly string[];
  /** Bornes réellement analysées, renvoyées par l'API. */
  range?: Pick<WindowMeta, "from" | "to"> | null;
  /** Filtres propres à la vue, à la suite des filtres communs. */
  children?: ReactNode;
}

/** Une seule rangée de filtres, au-dessus de tout ce qu'elle filtre. */
export function AnalysisToolbar({ models, range, children }: AnalysisToolbarProps) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
      <PeriodPicker />
      {models && <ModelFilter models={models} />}
      {children}
      {range && (
        <span className="ml-auto text-[11px] tabular-nums text-[var(--text-muted)] max-sm:hidden">
          {formatInstant(range.from)} – {formatInstant(range.to)}
        </span>
      )}
    </div>
  );
}
