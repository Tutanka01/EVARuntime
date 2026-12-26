import type { ReactNode } from "react";
import { ArrowDownRight, ArrowRight, ArrowUpRight, Minus } from "lucide-react";
import type { KpiValue, Num } from "../../types/insights";
import { formatDecimal, formatDelta } from "../../lib/format";
import { InfoHint } from "./InfoHint";
import type { ChartColor } from "./palette";
import { Sparkline } from "./Sparkline";
import { formatUnit, resolveUnit, UNITS, type Unit, type UnitName } from "./units";

/** Sens favorable d'une hausse ; `neutral` pour un volume, ni bon ni mauvais. */
export type GoodWhen = "up" | "down" | "neutral";

interface DeltaProps {
  value: Num;
  previous: Num;
  goodWhen: GoodWhen;
  unit: UnitName | Unit;
  /** Période de référence, au complet : « les 24 h précédentes ». */
  versus: string;
}

// Sous ce seuil, une variation est du bruit : l'annoncer en vert ou rouge tromperait.
const STEADY = 0.05;

/** Variation avec flèche, valeur et verdict en toutes lettres. */
export function Delta({ value, previous, goodWhen, unit, versus }: DeltaProps) {
  if (value === null || previous === null || !Number.isFinite(value) || !Number.isFinite(previous)) {
    return <span className="text-[var(--text-muted)]">Pas de comparaison</span>;
  }
  const resolved = resolveUnit(unit);
  // Un taux se compare en points : « +50 % » pour 2 % → 3 % affolerait à tort.
  const isRatio = resolved === UNITS.ratio;
  const isRate = isRatio || resolved === UNITS.percent;
  const change = isRate ? (value - previous) * (isRatio ? 1 : 0.01) : previous === 0 ? null : (value - previous) / previous;
  const title = `${formatUnit(unit, previous)} sur ${versus}`;
  if (change === null || !Number.isFinite(change)) {
    return (
      <span className="text-[var(--text-muted)]" title={title}>
        {value === 0 ? "Stable" : "Rien auparavant"}
      </span>
    );
  }
  // 0,5 point compte sur 99 % de disponibilité, pas sur 56 % de cache : l'écart d'un
  // taux se juge face à sa distance au bord le plus proche, 0 ou 100 %.
  const rate = previous * (isRatio ? 1 : 0.01);
  const steady = Math.abs(change) < (isRate ? Math.max(0.001, STEADY * Math.min(rate, 1 - rate)) : STEADY);
  const up = change > 0;
  const good = goodWhen === "neutral" || steady ? null : (goodWhen === "up") === up;
  const Icon = steady ? Minus : up ? ArrowUpRight : ArrowDownRight;
  const tone =
    good === null ? "text-[var(--text-secondary)]" : good ? "text-[var(--signal-ok-text)]" : "text-[var(--signal-danger-text)]";
  const text = steady
    ? "Stable"
    : isRate
      ? `${up ? "+" : "−"}${formatDecimal(Math.abs(change) * 100, 1)}\u00a0pt`
      : formatDelta(change);
  return (
    <span className="inline-flex min-w-0 items-center gap-1" title={title}>
      <span className={`inline-flex items-center gap-0.5 font-medium whitespace-nowrap tabular-nums ${tone}`}>
        <Icon className="h-3 w-3" aria-hidden="true" />
        {text}
      </span>
      {good !== null && <span className="truncate text-[var(--text-muted)]">{good ? "mieux" : "moins bien"}</span>}
      <span className="sr-only">par rapport à {title}</span>
    </span>
  );
}

export interface StatTileProps {
  label: string;
  /** Ce que mesure la valeur et comment ; souligne le libellé et s'ouvre au survol ou au focus. */
  definition?: ReactNode;
  value: Num;
  unit: UnitName | Unit;
  /** Mise en forme du grand chiffre, quand l'unité seule ne suffit pas (volumes compacts). */
  format?: (value: number) => string;
  /** Valeur de la période précédente ; absent = pas de ligne de variation. */
  previous?: Num;
  goodWhen?: GoodWhen;
  versus?: string;
  spark?: readonly Num[];
  sparkKind?: "line" | "bar";
  color?: ChartColor;
  /** Ligne libre sous la valeur, à la place ou en plus de la variation. */
  detail?: ReactNode;
  /** Toute la tuile mène à l'analyse qui explique la valeur. */
  href?: string;
  loading?: boolean;
}

export function StatTile({
  label,
  definition,
  value,
  unit,
  format,
  previous,
  goodWhen = "neutral",
  versus = "la période précédente",
  spark,
  sparkKind,
  color,
  detail,
  href,
  loading = false,
}: StatTileProps) {
  const text = value !== null && Number.isFinite(value) && format ? format(value) : formatUnit(unit, value);
  // « 1,8 s » : l'unité accompagne le chiffre sans lui disputer la place.
  const [, figure = text, suffix = ""] = /^([^a-zA-Z%°]*\d)(\u00a0(?:tok\/s|[a-zA-Z%°/]+))$/.exec(text) ?? [];
  const number = (
    <>
      {figure}
      {suffix && <span className="text-xs font-medium text-[var(--text-secondary)]">{suffix}</span>}
    </>
  );
  return (
    <div
      className={`group relative -mr-px -mb-px flex min-w-0 flex-col gap-1 border-r border-b border-[var(--border-subtle)] px-4 py-3 ${
        href ? "transition-colors hover:bg-[var(--bg-canvas)]" : ""
      }`}
    >
      <div className="flex min-w-0 items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
        {definition ? (
          <InfoHint label={label} trigger={label}>
            {definition}
          </InfoHint>
        ) : (
          <span className="min-w-0">{label}</span>
        )}
        {href && (
          <ArrowRight
            className="h-3 w-3 shrink-0 text-[var(--text-faint)] transition-colors group-hover:text-[var(--text-primary)]"
            aria-hidden="true"
          />
        )}
      </div>
      {loading ? (
        <div className="eva-skeleton my-1 h-6 w-20" />
      ) : (
        <div className={`text-[1.375rem] leading-8 font-semibold tracking-tight whitespace-nowrap ${value === null ? "text-[var(--text-faint)]" : "text-[var(--text-primary)]"}`}>
          {href ? (
            // Le lien couvre la tuile ; la définition reste au-dessus.
            <a href={href} aria-label={`${label} : ${text}, voir le détail`} className="after:absolute after:inset-0">
              {number}
            </a>
          ) : (
            number
          )}
        </div>
      )}
      {(previous !== undefined || detail) && (
        <div className="flex min-h-4 min-w-0 flex-wrap items-center gap-x-2 text-[11px] leading-4 text-[var(--text-muted)]">
          {loading ? (
            <span className="eva-skeleton h-3 w-24" />
          ) : (
            <>
              {previous !== undefined && <Delta value={value} previous={previous} goodWhen={goodWhen} unit={unit} versus={versus} />}
              {detail && <span className="min-w-0">{detail}</span>}
            </>
          )}
        </div>
      )}
      {spark && (
        <div className="mt-auto pt-1.5">
          {loading ? <div className="eva-skeleton h-7" /> : <Sparkline data={spark} kind={sparkKind} color={color} />}
        </div>
      )}
    </div>
  );
}

/** Propriétés d'une tuile tirées d'un `KpiValue` du contrat (référence : 24 h précédentes). */
export const kpiProps = (kpi: KpiValue | undefined) => ({
  value: kpi?.value ?? null,
  previous: kpi?.previous ?? null,
  spark: kpi?.spark ?? [],
  versus: "les 24 h précédentes",
});

const COLUMNS = {
  2: "sm:grid-cols-2",
  3: "sm:grid-cols-3",
  4: "sm:grid-cols-2 lg:grid-cols-4",
  // Nombre impair : sur téléphone, la dernière tuile prend les deux colonnes.
  5: "max-sm:[&>*:last-child]:col-span-2 sm:grid-cols-3 xl:grid-cols-5",
  6: "sm:grid-cols-3 xl:grid-cols-6",
} as const;

/** Bandeau de tuiles à filets communs ; `columns` vaut sur grand écran, deux colonnes sur téléphone. */
export function StatStrip({ columns, label, children }: { columns: keyof typeof COLUMNS; label: string; children: ReactNode }) {
  return (
    <section
      aria-label={label}
      className={`grid grid-cols-2 overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] ${COLUMNS[columns]}`}
    >
      {children}
    </section>
  );
}
