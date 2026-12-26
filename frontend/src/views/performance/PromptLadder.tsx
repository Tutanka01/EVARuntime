import type { Num, PerformanceInsights } from "../../types/insights";
import { ROLE, type ChartTable } from "../../components/charts";
import { formatExactInt, formatMs } from "../../lib/format";

type Step = PerformanceInsights["ttft_by_prompt"][number];

const size = (tokens: number): string => (tokens >= 1024 ? `${formatExactInt(tokens / 1024)}\u00a0k` : formatExactInt(tokens));

/** Les tranches doublent plusieurs fois : « 4 k – 16 k » se lit mieux que des bornes exactes. */
export const promptRange = (from: number, to: Num): string =>
  to === null ? `plus de ${size(from)}` : from === 0 ? `moins de ${size(to)}` : `${size(from)}\u00a0–\u00a0${size(to)}`;

// Carte étroite : le tracé passe sous les valeurs, sur toute la largeur.
const GRID = "grid grid-cols-[minmax(0,1fr)_9rem] items-center gap-x-3 @md:grid-cols-[4.75rem_minmax(0,1fr)_9rem]";
const PLOT = "order-last col-span-2 @md:order-none @md:col-span-1";

/** Graduation : « 100 s » reste une puissance de dix, « 1 min 40 s » non. */
const decade = (ms: number): string => (ms >= 1000 ? `${formatExactInt(ms / 1000)}\u00a0s` : `${ms}\u00a0ms`);

/**
 * Médiane et p95 par taille de prompt. Échelle logarithmique : d'une tranche à
 * l'autre l'attente est multipliée, et un axe linéaire effacerait les premières.
 */
export function PromptLadder({ steps }: { steps: readonly Step[] }) {
  const values = steps
    .flatMap((s) => [s.ttft_p50, s.ttft_p95])
    .filter((v): v is number => v !== null && Number.isFinite(v) && v > 0);
  if (values.length === 0) {
    return (
      <p className="flex flex-1 items-center justify-center py-6 text-center text-xs text-[var(--text-muted)]">
        Attente nulle ou non mesurée sur ces tranches.
      </p>
    );
  }
  const low = Math.floor(Math.log10(Math.min(...values)));
  const high = Math.max(low + 1, Math.ceil(Math.log10(Math.max(...values))));
  const x = (ms: number) => `${(((Math.log10(ms) - low) / (high - low)) * 100).toFixed(2)}%`;
  const decades = Array.from({ length: high - low + 1 }, (_, i) => 10 ** (low + i));

  return (
    <div className="@container flex flex-1 flex-col justify-between text-[11px]">
      <div className={`${GRID} pb-1 text-[10px] text-[var(--text-muted)]`}>
        <span>Tokens à lire</span>
        <span className={`${PLOT} pt-1 @md:pt-0 @md:text-center`}>Attente, échelle logarithmique</span>
        <span className="grid grid-cols-2 gap-x-2 text-right">
          <span>médiane</span>
          <span>p95</span>
        </span>
      </div>
      <ul>
        {steps.map((s) => (
          <li key={s.from} className={`${GRID} rounded-sm hover:bg-[var(--bg-canvas)]`}>
            <span className="min-w-0 py-1.5 leading-tight">
              <span className="block whitespace-nowrap text-[var(--text-primary)]">{promptRange(s.from, s.to)}</span>
              <span className="text-[10px] tabular-nums text-[var(--text-muted)]">{formatExactInt(s.requests)} req.</span>
            </span>
            <svg width="100%" height="38" className={`${PLOT} block h-5 overflow-visible @md:h-[38px]`} aria-hidden="true">
              {decades.map((d) => (
                <line key={d} x1={x(d)} x2={x(d)} y1="0" y2="100%" stroke="var(--plot-grid)" />
              ))}
              {s.ttft_p50 !== null && s.ttft_p95 !== null && Number.isFinite(s.ttft_p50) && Number.isFinite(s.ttft_p95) && s.ttft_p50 > 0 && s.ttft_p95 > 0 && (
                <>
                  <line x1={x(s.ttft_p50)} x2={x(s.ttft_p95)} y1="50%" y2="50%" stroke={ROLE.prompt} strokeOpacity="0.45" strokeWidth="4" strokeLinecap="round" />
                  <circle cx={x(s.ttft_p95)} cy="50%" r="4" fill="var(--bg-surface)" stroke={ROLE.prompt} strokeWidth="2" />
                  <circle cx={x(s.ttft_p50)} cy="50%" r="5" fill={ROLE.prompt} stroke="var(--bg-surface)" strokeWidth="2" />
                </>
              )}
            </svg>
            <span className="grid grid-cols-2 gap-x-2 text-right whitespace-nowrap tabular-nums">
              <span className="font-medium text-[var(--text-primary)]">{formatMs(s.ttft_p50)}</span>
              <span className="text-[var(--text-secondary)]">{formatMs(s.ttft_p95)}</span>
            </span>
          </li>
        ))}
      </ul>
      <div className={GRID} aria-hidden="true">
        <span className="hidden @md:block" />
        <svg width="100%" height="16" className={`${PLOT} block overflow-visible`}>
          {decades.map((d, i) => (
            <text
              key={d}
              x={x(d)}
              y="12"
              textAnchor={i === 0 ? "start" : i === decades.length - 1 ? "end" : "middle"}
              className="fill-[var(--text-muted)] text-[10px] tabular-nums"
            >
              {decade(d)}
            </text>
          ))}
        </svg>
        <span className="hidden @md:block" />
      </div>
    </div>
  );
}

export const promptTable = (steps: readonly Step[]): ChartTable => ({
  columns: [
    { label: "Tokens à lire" },
    { label: "Requêtes", unit: "count" },
    { label: "Premier token (médiane)", unit: "ms" },
    { label: "Premier token (p95)", unit: "ms" },
  ],
  rows: steps.map((s) => [promptRange(s.from, s.to), s.requests, s.ttft_p50, s.ttft_p95]),
});
