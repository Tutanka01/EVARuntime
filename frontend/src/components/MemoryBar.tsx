import { useId, useState } from "react";
import type { MemoryComponent, MemoryPlan } from "../types/api";
import { SERIES_BG, SERIES_FILL, SOURCE_META, slotOf } from "../lib/advice";
import { formatDecimal, formatGb } from "../lib/format";
import { Badge } from "./Badge";

/**
 * Empreinte d'un modèle, poste par poste, face au budget.
 *
 * Barre segmentée fine (une part par poste, couleur fixe par poste), budget en
 * ligne de référence pointillée nommée ; un poste estimé porte une hachure.
 * Le tableau dessous est la vue table : chaque nombre y figure, et le survol
 * d'une part ou d'une ligne met l'autre en évidence. SVG en attributs :
 * aucun style inline (CSP `style-src 'self'`).
 */
export function MemoryBar({ plan }: { plan: MemoryPlan }) {
  const hatchId = useId().replace(/:/g, "");
  const clipId = `${hatchId}-clip`;
  const [focus, setFocus] = useState<string | null>(null);

  // En VRAM dédiée, seul ce qui vit sur le GPU compte contre le budget.
  const amount = (c: MemoryComponent) => (plan.unified ? c.device_gb + c.host_gb : c.device_gb);
  const parts = plan.components.filter((c) => amount(c) > 0.005);
  const scale = Math.max(plan.budget_gb, plan.footprint_gb) || 1;
  const pct = (gb: number) => (gb / scale) * 100;
  const budgetPct = pct(plan.budget_gb);

  let cursor = 0;
  const segments = parts.map((c) => {
    const start = cursor;
    cursor += pct(amount(c));
    return { c, start, width: pct(amount(c)) };
  });
  const focused = parts.find((c) => c.key === focus) ?? null;
  const hostOnly = !plan.unified && plan.host_gb > 0.005;

  return (
    <div className="space-y-2.5">
      <div className="flex items-baseline justify-between gap-3 text-[11px]">
        <span className="text-[var(--text-secondary)]">
          {focused ? (
            <>
              <span className="font-medium text-[var(--text-primary)]">{focused.label}</span>
              {" · "}
              <span className="font-mono">{formatGb(amount(focused), 2)}</span>
              {" · "}
              {Math.round((amount(focused) / (plan.footprint_gb || 1)) * 100)} % de l&apos;empreinte
              {" · "}
              {SOURCE_META[focused.source].label}
            </>
          ) : (
            <>
              <span className="font-mono font-medium text-[var(--text-primary)]">
                {formatGb(plan.footprint_gb)}
              </span>{" "}
              sur {formatGb(plan.budget_gb)} {plan.unified ? "de mémoire unifiée" : "de VRAM"}
            </>
          )}
        </span>
        <span
          className={`font-mono shrink-0 ${
            plan.fits ? "text-[var(--text-muted)]" : "text-[var(--signal-danger-text)]"
          }`}
        >
          {plan.fits
            ? `marge ${formatGb(plan.headroom_gb)}`
            : `dépasse de ${formatGb(-plan.headroom_gb)}`}
        </span>
      </div>

      <svg
        width="100%"
        height="26"
        role="img"
        aria-label={`Empreinte ${formatDecimal(plan.footprint_gb, 1, 1)} Go sur un budget de ${formatDecimal(plan.budget_gb, 1, 1)} Go : ${parts
          .map((c) => `${c.label} ${formatDecimal(amount(c), 2, 2)} Go`)
          .join(", ")}`}
        className="block overflow-visible"
      >
        <defs>
          <pattern
            id={hatchId}
            width="5"
            height="5"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <rect width="2" height="5" className="fill-[var(--bg-surface)] opacity-60" />
          </pattern>
          <clipPath id={clipId}>
            <rect y="6" width="100%" height="10" rx="5" />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clipId})`}>
          <rect y="6" width="100%" height="10" className="fill-[var(--series-track)]" />
          {segments.map(({ c, start, width }) => (
            <g key={c.key}>
              <rect
                x={`${start}%`}
                y="6"
                width={`${width}%`}
                height="10"
                className={`${SERIES_FILL[slotOf(c.key)]} transition-opacity ${
                  focus && focus !== c.key ? "opacity-35" : ""
                }`}
                onMouseEnter={() => setFocus(c.key)}
                onMouseLeave={() => setFocus(null)}
              >
                <title>{`${c.label} : ${formatDecimal(amount(c), 2, 2)} Go (${SOURCE_META[c.source].label})`}</title>
              </rect>
              {c.source === "estimated" && (
                <rect
                  x={`${start}%`}
                  y="6"
                  width={`${width}%`}
                  height="10"
                  fill={`url(#${hatchId})`}
                  pointerEvents="none"
                />
              )}
            </g>
          ))}
          {/* Intervalle de 2px couleur surface entre deux parts. */}
          {segments.slice(1).map(({ c, start }) => (
            <rect
              key={`gap-${c.key}`}
              x={`${start}%`}
              y="6"
              width="2"
              height="10"
              transform="translate(-1,0)"
              className="fill-[var(--bg-surface)]"
              pointerEvents="none"
            />
          ))}
        </g>
        {/* Budget : ligne de référence pointillée, nommée et chiffrée. */}
        <line
          x1={`${budgetPct}%`}
          x2={`${budgetPct}%`}
          y1="1"
          y2="21"
          strokeWidth="1.5"
          strokeDasharray="3 2"
          className="stroke-[var(--text-secondary)]"
        />
      </svg>

      <table className="w-full text-[11px]">
        <thead className="sr-only">
          <tr>
            <th>Poste</th>
            <th>GPU</th>
            <th>RAM</th>
            <th>Source</th>
          </tr>
        </thead>
        <tbody>
          {parts.map((c) => (
            <tr
              key={c.key}
              tabIndex={0}
              onMouseEnter={() => setFocus(c.key)}
              onMouseLeave={() => setFocus(null)}
              onFocus={() => setFocus(c.key)}
              onBlur={() => setFocus(null)}
              className={`align-top outline-none ${
                focus === c.key ? "bg-[var(--bg-subtle)]" : ""
              } focus-visible:bg-[var(--bg-subtle)]`}
            >
              <td className="py-1 pr-2 pl-1 rounded-l">
                <div className="flex items-center gap-2">
                  <span className={`w-2.5 h-2.5 rounded-sm shrink-0 ${SERIES_BG[slotOf(c.key)]}`} />
                  <span className="text-[var(--text-primary)]">{c.label}</span>
                </div>
                {c.note && (
                  <p className="ml-[18px] mt-0.5 text-[10px] leading-snug text-[var(--text-muted)]">
                    {c.note}
                  </p>
                )}
              </td>
              <td className="py-1 px-2 text-right font-mono tabular-nums text-[var(--text-primary)] whitespace-nowrap">
                {c.device_gb > 0.005 ? formatGb(c.device_gb, 2) : "—"}
              </td>
              {hostOnly && (
                <td className="py-1 px-2 text-right font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                  {c.host_gb > 0.005 ? `${formatGb(c.host_gb, 2)} RAM` : ""}
                </td>
              )}
              <td className="py-1 pl-2 pr-1 text-right rounded-r">
                <Badge tone={SOURCE_META[c.source].tone}>{SOURCE_META[c.source].label}</Badge>
              </td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr className="border-t border-[var(--border-subtle)]">
            <td className="pt-1.5 pl-1 text-[var(--text-secondary)]">
              Budget{" "}
              <span className="inline-block align-middle w-3 border-t-[1.5px] border-dashed border-[var(--text-secondary)]" />{" "}
              <span className="font-mono">{formatGb(plan.budget_gb)}</span>
            </td>
            <td className="pt-1.5 px-2 text-right font-mono tabular-nums font-medium text-[var(--text-primary)]">
              {formatGb(plan.device_gb, 2)}
            </td>
            {hostOnly && (
              <td className="pt-1.5 px-2 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                {formatGb(plan.host_gb, 2)} RAM
              </td>
            )}
            <td className="pt-1.5 pr-1 text-right text-[10px] text-[var(--text-muted)]">
              {Math.round(plan.measured_share * 100)} % mesuré
            </td>
          </tr>
        </tfoot>
      </table>
    </div>
  );
}
