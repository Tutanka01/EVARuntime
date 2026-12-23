import { formatCompactNumber, formatExactInt } from "../lib/format";
import { ProgressBar } from "./ProgressBar";

export interface RankedItem {
  id: string;
  label: string;
  tokens: number;
  requests: number;
  errors: number;
  /** Précision affichée après le nombre de requêtes. */
  note?: string;
}

// Au-delà, les moins consommateurs sont regroupés en « Autres ».
const MAX_ROWS = 6;

/** Part des tokens par élément, du plus gros au plus petit ; `items` déjà trié. */
export function RankedBars({ items }: { items: RankedItem[] }) {
  const total = items.reduce((a, m) => a + m.tokens, 0);
  const rest = items.slice(MAX_ROWS);
  const sum = (field: "tokens" | "requests" | "errors") => rest.reduce((a, m) => a + m[field], 0);
  const rows: (RankedItem & { other?: boolean })[] = items.slice(0, MAX_ROWS);
  if (rest.length > 0) {
    rows.push({
      id: "__others__",
      label: `Autres (${rest.length})`,
      tokens: sum("tokens"),
      requests: sum("requests"),
      errors: sum("errors"),
      other: true,
    });
  }

  return (
    <div className="space-y-3">
      {rows.map((m) => {
        const pct = total > 0 ? (m.tokens / total) * 100 : 0;
        return (
          <div key={m.id} className="space-y-1">
            <div className="flex items-baseline justify-between gap-3 text-xs">
              <span
                className={`font-mono truncate ${
                  m.other ? "text-[var(--text-muted)]" : "font-medium text-[var(--text-primary)]"
                }`}
                title={m.label}
              >
                {m.label}
              </span>
              <span className="font-mono tabular-nums whitespace-nowrap text-[var(--text-secondary)]">
                {formatCompactNumber(m.tokens)}{" "}
                <span className="text-[var(--text-muted)]">({pct.toFixed(1)}%)</span>
              </span>
            </div>
            <ProgressBar
              value={pct}
              variant={m.other ? "muted" : "accent"}
              size="xs"
              label={`${m.label} : ${pct.toFixed(1)}% des tokens`}
            />
            <div className="text-[11px] font-mono tabular-nums text-[var(--text-muted)]">
              {formatExactInt(m.requests)} req.
              {m.errors > 0 && (
                <span className="text-[var(--signal-warn-text)]"> · {formatExactInt(m.errors)} err.</span>
              )}
              {m.note && <span> · {m.note}</span>}
            </div>
          </div>
        );
      })}
    </div>
  );
}
