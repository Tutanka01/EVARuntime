import { useState } from "react";
import type { Num, PhaseBreakdown } from "../../types/insights";
import { formatDecimal } from "../../lib/format";
import { ROLE, type ChartColor } from "./palette";
import { Swatch } from "./Swatch";
import { formatUnit, type Unit, type UnitName } from "./units";
import { useSize } from "./useSize";

export interface Segment {
  id: string;
  label: string;
  value: Num;
  color: ChartColor;
  /** Ce que cette part veut dire, ou comment la réduire. */
  hint?: string;
}

/** Étapes d'une requête, dans l'ordre chronologique. */
export function phaseSegments(p: PhaseBreakdown): Segment[] {
  return [
    { id: "admission", label: "File et chargement", value: p.admission_ms, color: ROLE.admission, hint: "Avant que le modèle soit prêt" },
    { id: "slot_wait", label: "Attente d'un slot", value: p.slot_wait_ms, color: ROLE.wait, hint: "Modèle prêt mais occupé" },
    { id: "prompt", label: "Lecture du prompt", value: p.prompt_ms, color: ROLE.prompt, hint: "Évaluation de l'entrée, hors cache" },
    { id: "generation", label: "Génération", value: p.generation_ms, color: ROLE.generation, hint: "Production de la réponse" },
  ];
}

interface PhaseBarProps {
  segments: readonly Segment[];
  unit?: UnitName | Unit;
  ariaLabel: string;
  /** Fin de l'axe commun quand plusieurs barres se comparent. */
  max?: number;
  /** Barre fine sans légende, pour une ligne de tableau. */
  compact?: boolean;
}

/** Un tout découpé en parts : largeurs proportionnelles, valeurs en légende. */
export function PhaseBar({ segments, unit = "ms", ariaLabel, max, compact = false }: PhaseBarProps) {
  const [ref, { width }] = useSize<HTMLDivElement>();
  const [active, setActive] = useState<string | null>(null);
  const known = segments.filter((s): s is Segment & { value: number } => s.value !== null && Number.isFinite(s.value) && s.value > 0);
  const total = known.reduce((acc, s) => acc + s.value, 0);
  const share = (v: number) => (total > 0 ? v / total : 0);
  const pct = (v: number) => {
    const p = share(v) * 100;
    return p > 0 && p < 1 ? "<\u00a01\u00a0%" : `${formatDecimal(p, 0)}\u00a0%`;
  };
  const scale = max !== undefined && Number.isFinite(max) && max > 0 ? Math.max(max, total) : total;
  const height = compact ? 8 : 28;

  let x = 0;
  const blocks =
    width > 0
      ? known.map((s) => {
          const w = scale > 0 ? (s.value / scale) * width : 0;
          const block = { ...s, x, w: Math.max(1.5, w - 2) };
          x += w;
          return block;
        })
      : [];

  return (
    <div className="@container min-w-0 space-y-3">
      <div
        ref={ref}
        role="img"
        aria-label={`${ariaLabel} : ${known.map((s) => `${s.label} ${formatUnit(unit, s.value)} (${pct(s.value)})`).join(", ") || "non mesuré"}`}
      >
        <svg width="100%" height={height} className="block overflow-visible" aria-hidden="true">
          {(known.length === 0 || max) && <rect width="100%" height={height} rx="4" fill="var(--series-track)" />}
          {blocks.map((b) => {
            const text = pct(b.value);
            const ink = b.color.replace(")", "-ink, #ffffff)");
            return (
              <g key={b.id} opacity={active && active !== b.id ? 0.35 : 1} onPointerEnter={() => setActive(b.id)} onPointerLeave={() => setActive(null)}>
                <title>{`${b.label} : ${formatUnit(unit, b.value)} (${text})`}</title>
                <rect x={b.x} width={b.w} height={height} rx={Math.min(4, b.w / 2)} fill={b.color} />
                {!compact && b.w > text.length * 6.5 + 14 && (
                  <text x={b.x + 8} y={height / 2} dy="0.34em" fill={ink} className="text-[11px] font-medium">
                    {text}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
      {!compact && (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 @lg:grid-cols-4">
          {segments.map((s) => (
            <div
              key={s.id}
              onPointerEnter={() => setActive(s.id)}
              onPointerLeave={() => setActive(null)}
              className={`min-w-0 transition-opacity ${active && active !== s.id ? "opacity-50" : ""}`}
            >
              <dt className="flex items-center gap-1.5 text-[11px] text-[var(--text-secondary)]">
                <Swatch color={s.color} />
                <span className="truncate">{s.label}</span>
              </dt>
              <dd className="mt-0.5 text-sm font-semibold tabular-nums text-[var(--text-primary)]">
                {formatUnit(unit, s.value)}
                {s.value !== null && Number.isFinite(s.value) && total > 0 && (
                  <span className="ml-1.5 text-[11px] font-normal text-[var(--text-muted)]">{pct(s.value)}</span>
                )}
              </dd>
              {s.hint && <dd className="text-[10px] leading-snug text-[var(--text-muted)]">{s.hint}</dd>}
            </div>
          ))}
        </dl>
      )}
    </div>
  );
}
