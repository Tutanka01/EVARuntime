import type { CapacityInsights, Num } from "../../types/insights";
import { formatUnit, ROLE, STATUS, type ChartTable } from "../../components/charts";
import { formatDecimal } from "../../lib/format";

interface Row {
  label: string;
  seconds: number;
  share: number;
  full: boolean;
}

const MAX_ROWS = 9;

function levelRows(occupancy: CapacityInsights["occupancy"], slots: Num): Row[] {
  const levels = occupancy.filter((o) => o.level > 0 && o.seconds >= 1);
  const active = levels.reduce((acc, o) => acc + o.seconds, 0);
  const row = (label: string, seconds: number, level: number): Row => ({
    label,
    seconds,
    share: active > 0 ? seconds / active : 0,
    full: slots !== null && level >= slots,
  });
  if (levels.length <= MAX_ROWS) return levels.map((o) => row(String(o.level), o.seconds, o.level));
  const tail = levels.slice(MAX_ROWS - 1);
  return [
    ...levels.slice(0, MAX_ROWS - 1).map((o) => row(String(o.level), o.seconds, o.level)),
    row(`${tail[0]!.level} et plus`, tail.reduce((acc, o) => acc + o.seconds, 0), tail[0]!.level),
  ];
}

/** Temps d'activité passé à chaque niveau, du plus calme au plus chargé. */
export function LevelBars({ occupancy, slots }: { occupancy: CapacityInsights["occupancy"]; slots: Num }) {
  const rows = levelRows(occupancy, slots);
  const top = Math.max(...rows.map((r) => r.share), 0);
  const firstFull = rows.findIndex((r) => r.full);
  return (
    <div className="text-[11px]">
      <div className="grid grid-cols-[3.75rem_minmax(0,1fr)_6.25rem] gap-x-3 pb-1.5 text-[10px] text-[var(--text-muted)]">
        <span>Simultanées</span>
        <span />
        <span className="text-right">part · durée</span>
      </div>
      <ul className="space-y-0.5">
        {rows.map((r, i) => (
          <li key={r.label}>
            {i === firstFull && (
              <p className="mt-1.5 mb-1 border-t border-dashed border-[var(--border-strong)] pt-1.5 text-[10px] font-medium text-[var(--signal-warn-text)]">
                Tous les slots pris
              </p>
            )}
            <div className="grid grid-cols-[3.75rem_minmax(0,1fr)_6.25rem] items-center gap-x-3 py-0.5">
              <span className="tabular-nums text-[var(--text-primary)]">{r.label}</span>
              <svg width="100%" height="10" className="block" aria-hidden="true">
                <rect width="100%" height="10" rx="3" fill="var(--series-track)" />
                <rect width={`${top > 0 ? Math.max(0.6, (r.share / top) * 100).toFixed(2) : 0}%`} height="10" rx="3" fill={r.full ? STATUS.warn : ROLE.primary} />
              </svg>
              <span className="text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]">
                <span className="font-medium text-[var(--text-primary)]">
                  {r.share > 0 && r.share < 0.01 ? "<\u00a01" : formatDecimal(r.share * 100, 0)}&nbsp;%
                </span>{" "}
                · {formatUnit("seconds", r.seconds < 60 ? Math.round(r.seconds) : Math.round(r.seconds / 60) * 60)}
              </span>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

export const levelTable = (occupancy: CapacityInsights["occupancy"]): ChartTable => ({
  columns: [{ label: "Requêtes simultanées" }, { label: "Temps passé", unit: "seconds" }],
  rows: occupancy.map((o) => [o.level === 0 ? "0 (inactif)" : o.level, o.seconds]),
});
