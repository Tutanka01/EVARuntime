import { useLayoutEffect, useRef, type ReactNode } from "react";
import type { ChartColor } from "./palette";
import { Swatch, type SwatchShape } from "./Swatch";

export interface TooltipRow {
  label: string;
  value: string;
  color?: ChartColor;
  shape?: SwatchShape;
  /** Contexte (total, seuil, effectif) : sous un filet, en retrait. */
  secondary?: boolean;
}

interface ChartTooltipProps {
  /** Point visé, en pixels dans le conteneur positionné parent. */
  x: number;
  y: number;
  title: string;
  rows: readonly TooltipRow[];
  note?: ReactNode;
}

const GAP = 14;

/**
 * Infobulle d'un graphe, à côté du point et toujours dans son conteneur. Elle
 * répète ce que disent déjà l'attribut `aria-valuetext` et le tableau.
 */
export function ChartTooltip({ x, y, title, rows, note }: ChartTooltipProps) {
  const ref = useRef<HTMLDivElement | null>(null);

  useLayoutEffect(() => {
    const el = ref.current;
    const parent = el?.offsetParent;
    if (!el || !parent) return;
    const { offsetWidth: w, offsetHeight: h } = el;
    const roomRight = parent.clientWidth - x - GAP;
    const left = roomRight >= w || roomRight >= x - GAP ? x + GAP : x - GAP - w;
    const top = Math.min(y - h / 2, parent.clientHeight - h);
    const clampedLeft = Math.min(Math.max(0, left), Math.max(0, parent.clientWidth - w));
    // CSSOM, pas un attribut style : autorisé par la CSP de la console.
    el.style.transform = `translate(${Math.round(clampedLeft)}px, ${Math.round(Math.max(-8, top))}px)`;
  });

  const main = rows.filter((r) => !r.secondary);
  const context = rows.filter((r) => r.secondary);
  const line = (row: TooltipRow, index: number) => (
    <div key={`${row.label}-${index}`} className="flex items-center gap-2 text-[11px] leading-[1.15rem]">
      {row.color ? <Swatch color={row.color} shape={row.shape ?? "line"} /> : null}
      <span className="min-w-0 flex-1 truncate text-[var(--text-secondary)]">{row.label}</span>
      <span
        className={`pl-3 whitespace-nowrap tabular-nums ${
          row.secondary ? "text-[var(--text-secondary)]" : "font-semibold text-[var(--text-primary)]"
        }`}
      >
        {row.value}
      </span>
    </div>
  );

  return (
    <div
      ref={ref}
      aria-hidden="true"
      className="eva-popover eva-shadow-float pointer-events-none absolute left-0 top-0 z-20 w-max max-w-[min(18rem,100%)] rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-2.5 py-2"
    >
      <div className="mb-1 text-[11px] font-medium text-[var(--text-primary)]">{title}</div>
      {main.map(line)}
      {context.length > 0 && (
        <div className={main.length > 0 ? "mt-1 border-t border-[var(--border-subtle)] pt-1" : ""}>{context.map(line)}</div>
      )}
      {note && <div className="mt-1 text-[11px] leading-snug text-[var(--text-muted)]">{note}</div>}
    </div>
  );
}
