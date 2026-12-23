import { useMemo, useState, type KeyboardEvent } from "react";
import { formatCompactNumber, formatExactInt } from "../lib/format";
import type { UserUsageHeatCell } from "../types/api";

const DAYS = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"];
const HOURS = Array.from({ length: 24 }, (_, h) => h);

const LEVELS = [
  "bg-[var(--bg-subtle)]",
  "bg-[var(--heat-1)]",
  "bg-[var(--heat-2)]",
  "bg-[var(--heat-3)]",
  "bg-[var(--heat-4)]",
  "bg-[var(--heat-5)]",
];

function describe(day: number, hour: number, cell: UserUsageHeatCell | undefined): string {
  const slot = `${DAYS[day]}. ${hour} h – ${hour + 1} h`;
  if (!cell) return `${slot} : aucune requête`;
  return `${slot} : ${formatExactInt(cell.request_count)} req. · ${formatCompactNumber(cell.total_tokens)} tokens`;
}

/** Requêtes par jour de semaine et heure (UTC). Flèches du clavier pour parcourir. */
export function UsageHeatmap({ cells }: { cells: UserUsageHeatCell[] }) {
  const [active, setActive] = useState<{ day: number; hour: number } | null>(null);
  const byslot = useMemo(() => new Map(cells.map((c) => [c.weekday * 24 + c.hour, c])), [cells]);
  const max = useMemo(() => Math.max(0, ...cells.map((c) => c.request_count)), [cells]);
  const busiest = cells.find((c) => c.request_count === max);

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    const move = moves[e.key];
    if (!move) return;
    e.preventDefault();
    const from = active ?? { day: 0, hour: 0 };
    const day = Math.min(6, Math.max(0, from.day + move[0]));
    const hour = Math.min(23, Math.max(0, from.hour + move[1]));
    setActive({ day, hour });
  }

  const readout = active
    ? describe(active.day, active.hour, byslot.get(active.day * 24 + active.hour))
    : busiest
      ? `Pic d'activité — ${describe(busiest.weekday, busiest.hour, busiest)}`
      : "";

  return (
    <div className="space-y-2.5">
      <div className="overflow-x-auto">
        <div
          role="application"
          tabIndex={0}
          aria-label="Requêtes par jour de semaine et heure UTC, flèches du clavier pour parcourir"
          onKeyDown={onKeyDown}
          onFocus={() => setActive((a) => a ?? { day: busiest?.weekday ?? 0, hour: busiest?.hour ?? 0 })}
          onBlur={() => setActive(null)}
          onMouseLeave={() => setActive(null)}
          className="min-w-[520px] rounded-md focus-visible:outline-2 focus-visible:outline-[var(--accent)] focus-visible:outline-offset-4"
        >
          {DAYS.map((label, day) => (
            <div key={label} className="flex items-center">
              <span className="w-9 shrink-0 text-[10px] font-mono text-[var(--text-muted)]">{label}</span>
              {HOURS.map((hour) => {
                const count = byslot.get(day * 24 + hour)?.request_count ?? 0;
                const level = count === 0 ? 0 : Math.max(1, Math.ceil((count / max) * 5));
                const on = active?.day === day && active.hour === hour;
                return (
                  // La zone de survol inclut l'espace entre les cases.
                  <div key={hour} className="flex-1 p-px" onMouseEnter={() => setActive({ day, hour })}>
                    <div
                      className={`h-5 rounded-[3px] ${LEVELS[level]} ${
                        on ? "ring-2 ring-[var(--text-primary)]" : ""
                      }`}
                    />
                  </div>
                );
              })}
            </div>
          ))}
          <div className="flex pt-1">
            <span className="w-9 shrink-0" />
            {HOURS.map((hour) => (
              <span
                key={hour}
                className="flex-1 text-center text-[10px] font-mono tabular-nums text-[var(--text-muted)]"
              >
                {hour % 3 === 0 ? hour : ""}
              </span>
            ))}
          </div>
        </div>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
        <span aria-live="polite" className="font-mono tabular-nums text-[var(--text-secondary)]">
          {readout}
        </span>
        <span className="inline-flex items-center gap-1 font-mono" aria-hidden="true">
          0
          {LEVELS.map((cls) => (
            <span key={cls} className={`w-3 h-3 rounded-[3px] ${cls}`} />
          ))}
          {formatCompactNumber(max)} req.
        </span>
      </div>
    </div>
  );
}
