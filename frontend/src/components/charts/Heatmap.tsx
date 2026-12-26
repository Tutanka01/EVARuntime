import { useMemo, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { Num } from "../../types/insights";
import type { ChartTable } from "./table";
import { formatUnit, type Unit, type UnitName } from "./units";

export const WEEKDAYS = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"] as const;
const HOURS = Array.from({ length: 24 }, (_, h) => h);

const LEVELS = [
  "bg-[var(--series-track)]",
  "bg-[var(--heat-1)]",
  "bg-[var(--heat-2)]",
  "bg-[var(--heat-3)]",
  "bg-[var(--heat-4)]",
  "bg-[var(--heat-5)]",
];

export interface HeatCell {
  /** Lundi = 0. */
  weekday: number;
  hour: number;
  value: Num;
  /** Précision lue avec la case : « pic 6, 1,2 M tokens ». */
  detail?: string;
}

interface HeatmapProps {
  /** Cases absentes = zéro ; `value: null` = non mesuré. */
  cells: readonly HeatCell[];
  unit: UnitName | Unit;
  ariaLabel: string;
  /** Haut de l'échelle imposé (nombre de slots) ; le maximum observé sinon. */
  max?: number;
  /** Écrit devant la case la plus forte au repos : « Pic d'activité ». */
  peakLabel?: string;
}

/** Semaine type : jour × heure, une seule teinte qui fonce avec la valeur. */
export function Heatmap({ cells, unit, ariaLabel, max: forced, peakLabel = "Moment le plus chargé" }: HeatmapProps) {
  const [active, setActive] = useState<{ day: number; hour: number } | null>(null);
  const bySlot = useMemo(() => new Map(cells.map((c) => [c.weekday * 24 + c.hour, c])), [cells]);
  const peak = useMemo(
    () => cells.reduce<HeatCell | null>((best, c) => ((c.value ?? 0) > (best?.value ?? 0) ? c : best), null),
    [cells]
  );
  const top = forced && forced > 0 ? forced : (peak?.value ?? 0);

  const describe = (day: number, hour: number): string => {
    const cell = bySlot.get(day * 24 + hour);
    const when = `${WEEKDAYS[day]}. ${hour} h – ${hour + 1} h`;
    if (cell?.value === null) return `${when} : non mesuré`;
    return `${when} : ${formatUnit(unit, cell?.value ?? 0)}${cell?.detail ? ` · ${cell.detail}` : ""}`;
  };

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Escape" && active) {
      setActive(null);
      return;
    }
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    const move = moves[e.key];
    if (!move) return;
    e.preventDefault();
    const from = active ?? { day: peak?.weekday ?? 0, hour: peak?.hour ?? 0 };
    setActive({
      day: Math.min(6, Math.max(0, from.day + move[0])),
      hour: Math.min(23, Math.max(0, from.hour + move[1])),
    });
  }

  // La grille entière écoute : au doigt, on glisse d'une case à l'autre.
  function onPointer(e: PointerEvent<HTMLDivElement>) {
    const hit = document.elementFromPoint(e.clientX, e.clientY)?.closest<HTMLElement>("[data-slot]");
    if (!hit || !e.currentTarget.contains(hit)) return;
    const slot = Number(hit.dataset.slot);
    if (Number.isNaN(slot)) return;
    const day = Math.floor(slot / 24);
    const hour = slot % 24;
    setActive((a) => (a?.day === day && a.hour === hour ? a : { day, hour }));
  }

  const readout = active
    ? describe(active.day, active.hour)
    : peak
      ? `${peakLabel} : ${describe(peak.weekday, peak.hour)}`
      : "Aucune activité sur la période";

  return (
    <div className="space-y-2.5">
      <div
        role="application"
        tabIndex={0}
        aria-label={`${ariaLabel}, flèches du clavier pour parcourir`}
        onKeyDown={onKeyDown}
        onFocus={(e) => e.currentTarget.matches(":focus-visible") && setActive((a) => a ?? { day: peak?.weekday ?? 0, hour: peak?.hour ?? 0 })}
        onBlur={() => setActive(null)}
        onPointerMove={onPointer}
        onPointerDown={onPointer}
        onPointerLeave={(e) => e.pointerType === "mouse" && setActive(null)}
        className="eva-plot rounded-md"
      >
        {WEEKDAYS.map((label, day) => (
          <div key={label} className="flex items-center">
            <span className="w-7 shrink-0 text-[10px] text-[var(--text-muted)] sm:w-9">{label}</span>
            {HOURS.map((hour) => {
              const value = bySlot.get(day * 24 + hour)?.value;
              const level =
                value === undefined || value === null || !Number.isFinite(value) || value <= 0 || top <= 0
                  ? 0
                  : Math.min(5, Math.max(1, Math.ceil((value / top) * 5 - 1e-9)));
              const on = active?.day === day && active.hour === hour;
              return (
                // La zone de survol inclut l'espace entre les cases.
                <div key={hour} data-slot={day * 24 + hour} className="flex-1 p-px">
                  <div
                    className={`h-5 rounded-[3px] ${value === null ? "border border-dashed border-[var(--border-strong)]" : LEVELS[level]} ${
                      on ? "ring-2 ring-[var(--text-primary)]" : ""
                    }`}
                  />
                </div>
              );
            })}
          </div>
        ))}
        <div className="flex pt-1" aria-hidden="true">
          <span className="w-7 shrink-0 sm:w-9" />
          {HOURS.map((hour) => (
            <span key={hour} className="w-0 flex-1 text-center text-[10px] tabular-nums whitespace-nowrap text-[var(--text-muted)]">
              {hour % 3 === 0 ? hour : ""}
            </span>
          ))}
        </div>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 text-[11px] text-[var(--text-muted)]">
        <span aria-live="polite" className="tabular-nums text-[var(--text-secondary)]">
          {readout}
        </span>
        {top > 0 && (
          <span className="inline-flex items-center gap-1 tabular-nums" aria-hidden="true">
            <span className="mr-0.5">0</span>
            {LEVELS.map((cls) => (
              <span key={cls} className={`h-3 w-3 rounded-[3px] ${cls}`} />
            ))}
            <span className="ml-0.5">{formatUnit(unit, top)}</span>
          </span>
        )}
      </div>
    </div>
  );
}

export function heatmapTable(cells: readonly HeatCell[], unit: UnitName | Unit): ChartTable {
  const bySlot = new Map(cells.map((c) => [c.weekday * 24 + c.hour, c.value]));
  return {
    columns: [{ label: "Heure" }, ...WEEKDAYS.map((label) => ({ label, unit }))],
    rows: HOURS.map((h) => [
      `${h} h`,
      ...WEEKDAYS.map((_, d) => {
        const value = bySlot.get(d * 24 + h);
        return value === undefined ? 0 : value;
      }),
    ]),
  };
}
