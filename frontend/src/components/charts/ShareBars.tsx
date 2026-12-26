import type { ReactNode } from "react";
import { formatDecimal } from "../../lib/format";
import { ROLE, type ChartColor } from "./palette";
import type { ChartTable } from "./table";
import { formatUnit, type Unit, type UnitName } from "./units";

export interface ShareItem {
  id: string;
  label: string;
  value: number;
  /** Couleur d'entité (modelColor) ou de rôle ; une seule couleur sinon. */
  color?: ChartColor;
  /** Seconde ligne : explication, effectif, dernière occurrence. */
  detail?: ReactNode;
  /** Lien vers ce qui explique la ligne. */
  href?: string;
  /** Reste déjà regroupé (« Autres ») : toujours en dernier, quel que soit son total. */
  last?: boolean;
}

interface ShareBarsProps {
  items: readonly ShareItem[];
  unit: UnitName | Unit;
  /** Au-delà, les derniers sont regroupés en « Autres (n) ». */
  maxRows?: number;
  /** `total` : part de l'ensemble (défaut). `max` : rapportée au premier. */
  relativeTo?: "total" | "max";
  /** Noms techniques (modèles) en chasse fixe. */
  mono?: boolean;
}

/** Classement du plus grand au plus petit, avec valeur et part. */
export function ShareBars({ items, unit, maxRows = 8, relativeTo = "total", mono = false }: ShareBarsProps) {
  const sorted = [...items].sort((a, b) => Number(a.last ?? false) - Number(b.last ?? false) || b.value - a.value);
  const total = sorted.reduce((acc, i) => acc + i.value, 0);
  // Regrouper une seule ligne ne gagnerait pas de place.
  const cut = sorted.length > maxRows + 1 ? maxRows : sorted.length;
  const rest = sorted.slice(cut);
  const rows: (ShareItem & { other?: boolean })[] = sorted.slice(0, cut);
  if (rest.length > 0) {
    rows.push({
      id: "__others__",
      label: `Autres (${rest.length})`,
      value: rest.reduce((acc, i) => acc + i.value, 0),
      color: ROLE.neutral,
      other: true,
    });
  }
  const base = relativeTo === "max" ? Math.max(0, ...rows.map((r) => r.value)) : total;

  return (
    <ul className="space-y-3">
      {rows.map((item) => {
        const share = total > 0 ? (item.value / total) * 100 : 0;
        const width = base > 0 ? (item.value / base) * 100 : 0;
        const name = (
          <span className={`${mono && !item.other ? "font-mono" : ""} ${item.other ? "text-[var(--text-muted)]" : "font-medium text-[var(--text-primary)]"}`}>
            {item.label}
          </span>
        );
        return (
          <li key={item.id} className="min-w-0">
            <div className="flex items-baseline justify-between gap-3 text-xs">
              <span className="min-w-0 truncate" title={item.label}>
                {item.href ? (
                  <a href={item.href} className="rounded-sm underline decoration-transparent underline-offset-[3px] hover:decoration-[var(--text-muted)]">
                    {name}
                  </a>
                ) : (
                  name
                )}
              </span>
              <span className="whitespace-nowrap tabular-nums text-[var(--text-primary)]">
                {formatUnit(unit, item.value)}
                <span className="ml-2 inline-block w-9 text-right text-[11px] text-[var(--text-muted)]">
                  {share > 0 && share < 1 ? "<\u00a01" : formatDecimal(share, 0)}&nbsp;%
                </span>
              </span>
            </div>
            <svg width="100%" height="6" className="mt-1.5 block" aria-hidden="true">
              <rect width="100%" height="6" rx="3" fill="var(--series-track)" />
              {item.value > 0 && <rect width={`${Math.min(100, Math.max(0.8, width)).toFixed(2)}%`} height="6" rx="3" fill={item.color ?? ROLE.primary} />}
            </svg>
            {item.detail && <div className="mt-1 text-[11px] leading-snug text-[var(--text-muted)]">{item.detail}</div>}
          </li>
        );
      })}
    </ul>
  );
}

export function shareTable(label: string, items: readonly ShareItem[], unit: UnitName | Unit, valueLabel = "Valeur"): ChartTable {
  const total = items.reduce((acc, i) => acc + i.value, 0);
  return {
    columns: [{ label }, { label: valueLabel, unit }, { label: "Part", unit: "ratio" }],
    rows: [...items]
      .sort((a, b) => Number(a.last ?? false) - Number(b.last ?? false) || b.value - a.value)
      .map((i) => [i.label, i.value, total > 0 ? i.value / total : null]),
  };
}
