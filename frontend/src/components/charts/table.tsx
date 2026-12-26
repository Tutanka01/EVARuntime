import { downloadCsv, formatExactInt } from "../../lib/format";
import type { PlotHeight } from "./context";
import { formatUnit, resolveUnit, type Unit, type UnitName } from "./units";

export type Cell = string | number | null;

export interface ChartColumn {
  label: string;
  /** Unité d'une colonne chiffrée : affichage avec unité, export en valeur brute. */
  unit?: UnitName | Unit;
  format?: (value: string | number) => string;
  /** Valeur exportée quand la valeur brute n'est pas lisible (dates). */
  csv?: (value: string | number) => string | number;
}

/** Données d'un graphe, telles qu'affichées en tableau et exportées en CSV. */
export interface ChartTable {
  columns: readonly ChartColumn[];
  rows: readonly (readonly Cell[])[];
}

const show = (column: ChartColumn, cell: Cell): string => {
  if (cell === null) return "—";
  if (column.format) return column.format(cell);
  if (typeof cell !== "number" || !column.unit) return String(cell);
  // L'en-tête nomme déjà ce qu'on compte : « 12 », pas « 12 requêtes » à chaque ligne.
  return resolveUnit(column.unit).integer ? formatExactInt(cell) : formatUnit(column.unit, cell);
};

export function exportTable(name: string, table: ChartTable): void {
  downloadCsv(
    `evaruntime-${name}-${new Date().toISOString().slice(0, 10)}.csv`,
    table.columns.map((c) => c.label),
    table.rows.map((row) =>
      row.map((cell, i) => (cell === null ? null : (table.columns[i]?.csv?.(cell) ?? cell)))
    )
  );
}

// Hauteur du tracé et de sa légende : basculer ne déplace pas la page.
const MAX_HEIGHT: Record<PlotHeight, string> = { xs: "max-h-40", sm: "max-h-44", md: "max-h-64", lg: "max-h-80" };

export function TableView({ table, caption, height = "md" }: { table: ChartTable; caption: string; height?: PlotHeight }) {
  return (
    <div
      tabIndex={0}
      role="region"
      aria-label={`${caption}, tableau`}
      className={`${MAX_HEIGHT[height]} overflow-auto rounded-md border border-[var(--border-subtle)] focus-visible:outline-2 focus-visible:outline-[var(--accent)]`}
    >
      <table className="w-full text-[11px]">
        <caption className="sr-only">{caption}</caption>
        <thead className="sticky top-0 bg-[var(--bg-subtle)]">
          <tr>
            {table.columns.map((c, i) => (
              <th
                key={i}
                scope="col"
                className={`px-3 py-1.5 font-medium whitespace-nowrap text-[var(--text-secondary)] ${i === 0 ? "text-left" : "text-right"}`}
              >
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)]">
          {table.rows.map((row, r) => (
            <tr key={r}>
              {table.columns.map((column, i) => {
                const text = show(column, row[i] ?? null);
                return i === 0 ? (
                  <th key={i} scope="row" className="px-3 py-1.5 text-left font-normal whitespace-nowrap text-[var(--text-primary)]">
                    {text}
                  </th>
                ) : (
                  <td key={i} className="px-3 py-1.5 text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]">
                    {text}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
