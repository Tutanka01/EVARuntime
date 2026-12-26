import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { Button } from "../../components/Button";
import { INPUT_BASE } from "../../components/Field";
import { SegmentedControl } from "../../components/SegmentedControl";
import { addDays, isValidDay, periodBounds, PRESETS, shiftPeriod, utcToday, type Period } from "../../lib/userUsage";

/**
 * Champ date appliqué une fois la saisie posée. À la frappe, le navigateur émet
 * une date valide mais intermédiaire à chaque chiffre : l'appliquer aussitôt
 * chargerait autant de périodes et réécrirait le champ sous les doigts.
 */
function DayInput({ value, max, label, onDay }: { value: string; max: string; label: string; onDay: (day: string) => void }) {
  const [draft, setDraft] = useState(value);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    setDraft(value);
    return () => window.clearTimeout(timer.current);
  }, [value]);

  function commit(day: string) {
    window.clearTimeout(timer.current);
    if (day !== value && isValidDay(day) && day <= max) onDay(day);
  }

  return (
    <input
      type="date"
      aria-label={label}
      value={draft}
      max={max}
      onChange={(e) => {
        const day = e.target.value;
        setDraft(day);
        window.clearTimeout(timer.current);
        timer.current = window.setTimeout(() => commit(day), 700);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit(draft);
      }}
      onBlur={() => {
        commit(draft);
        // Une date incomplète ou future revient à la période affichée.
        if (!isValidDay(draft) || draft > max) setDraft(value);
      }}
      className={`${INPUT_BASE} !w-0 min-w-0 flex-1 !px-1.5 font-mono sm:!px-2.5 sm:!w-[8.75rem] sm:flex-none`}
    />
  );
}

/** Préréglages, dates libres et pas à pas, en jours UTC comme les rapports de la gateway. */
export function PeriodBar({ period, onPeriod }: { period: Period; onPeriod: (next: Period) => void }) {
  const today = utcToday();
  const { from, to } = periodBounds(period);
  const previous = shiftPeriod(period, -1);
  const next = shiftPeriod(period, 1);
  return (
    <div className="flex flex-wrap items-center gap-2.5">
      <div className="max-w-full overflow-x-auto">
        <SegmentedControl
          value={"preset" in period ? period.preset : ""}
          onChange={(id) => {
            const preset = PRESETS.find((p) => p.id === id);
            if (preset) onPeriod({ preset: preset.id });
          }}
          options={PRESETS}
        />
      </div>
      <div className="flex w-full items-center gap-1 sm:w-auto sm:gap-1.5">
        <Button variant="ghost" className="px-1.5" disabled={!previous} onClick={() => previous && onPeriod(previous)} title="Période précédente" aria-label="Période précédente">
          <ChevronLeft className="h-4 w-4" />
        </Button>
        <DayInput label="Premier jour (UTC)" value={from ?? ""} max={today} onDay={(day) => onPeriod({ from: day, to: day > to ? day : to })} />
        <span className="text-[11px] text-[var(--text-muted)]">au</span>
        <DayInput
          label="Dernier jour inclus (UTC)"
          value={to}
          max={today}
          onDay={(day) => onPeriod({ from: from && from <= day ? from : from ? day : addDays(day, -29), to: day })}
        />
        <Button variant="ghost" className="px-1.5" disabled={!next} onClick={() => next && onPeriod(next)} title="Période suivante" aria-label="Période suivante">
          <ChevronRight className="h-4 w-4" />
        </Button>
      </div>
    </div>
  );
}
