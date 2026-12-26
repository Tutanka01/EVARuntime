import { useId, useMemo, useState, type ReactNode } from "react";
import { ChartLine, Download, RotateCw, Table2, TriangleAlert } from "lucide-react";
import type { Insight } from "../../lib/insights";
import { Button } from "../Button";
import { swatchShape, type ChartSeries } from "./Cartesian";
import { ChartContext, HEIGHT_CLASS, MIN_HEIGHT_CLASS, type ChartContextValue, type PlotHeight } from "./context";
import { InfoHint } from "./InfoHint";
import type { ChartColor } from "./palette";
import { Swatch, type SwatchShape } from "./Swatch";
import { exportTable, TableView, type ChartTable } from "./table";

export interface LegendItem {
  id: string;
  label: string;
  color: ChartColor;
  shape?: SwatchShape;
  /** Dernière valeur ou total, déjà mis en forme. */
  value?: string;
}

const isSeries = (item: LegendItem | ChartSeries): item is ChartSeries => "data" in item;

export interface ChartCardProps {
  /** Ce que montre le graphe, avec sa grandeur : « Attente avant le premier token ». */
  title: string;
  /** Ce qu'il faut en conclure, idéalement calculé sur les données. */
  subtitle?: ReactNode;
  /** Comment c'est calculé, sur quelles requêtes. */
  definition?: ReactNode;
  /** Séries du graphe, ou entrées à la main. Rien pour une série unique. */
  legend?: readonly (ChartSeries | LegendItem)[];
  /** Légende seulement informative (couleurs d'un graphe sans séries masquables). */
  staticLegend?: boolean;
  /** Mêmes données en tableau : bascule accessible et export CSV. */
  table?: ChartTable | (() => ChartTable);
  /** Nom du fichier exporté : « evaruntime-<csvName>-<date>.csv ». */
  csvName?: string;
  /** Résultat de useInsight : chargement, erreur et réessai suivent. */
  state?: Pick<Insight<unknown>, "data" | "error" | "loading" | "stale" | "reload">;
  /** Rien à montrer : dire pourquoi, et quand la donnée arrivera. */
  empty?: { title: string; detail: ReactNode } | null | false;
  /** Hauteur réservée au tracé, transmise aux graphes de la carte. */
  height?: PlotHeight;
  actions?: ReactNode;
  footer?: ReactNode;
  className?: string;
  children?: ReactNode;
}

const ICON_BUTTON =
  "inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-md text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)] aria-pressed:bg-[var(--bg-subtle)] aria-pressed:text-[var(--text-primary)]";

const SKELETON_BARS = [38, 52, 45, 66, 58, 80, 72, 61, 84, 70, 55, 63];

function Skeleton({ height }: { height: PlotHeight }) {
  return (
    <div role="status" className={`${HEIGHT_CLASS[height]} w-full`}>
      <span className="sr-only">Chargement…</span>
      <svg viewBox="0 0 120 100" preserveAspectRatio="none" className="h-full w-full animate-pulse" aria-hidden="true">
        {SKELETON_BARS.map((h, i) => (
          <rect key={i} x={i * 10 + 1} y={100 - h} width="8" height={h} fill="var(--bg-subtle)" />
        ))}
      </svg>
    </div>
  );
}

/** Cadre commun d'un graphe : titre, définition, légende, tableau, export et états. */
export function ChartCard({
  title,
  subtitle,
  definition,
  legend = [],
  staticLegend = false,
  table,
  csvName,
  state,
  empty,
  height = "md",
  actions,
  footer,
  className = "",
  children,
}: ChartCardProps) {
  const titleId = useId();
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const [highlight, setHighlight] = useState<string | null>(null);
  const [asTable, setAsTable] = useState(false);

  const loading = state?.loading ?? false;
  const failed = !loading && state !== undefined && state.data === null && state.error !== null;
  const showEmpty = !loading && !failed && Boolean(empty);
  const ready = !loading && !failed && !showEmpty;
  const resolveTable = () => (typeof table === "function" ? table() : table);
  const tableData = ready && asTable ? resolveTable() : undefined;

  // Une série disparue (filtre) ne doit pas laisser le graphe entièrement masqué.
  const visibleCount = legend.filter((l) => !hidden.has(l.id)).length;
  const context = useMemo<ChartContextValue>(
    () => ({ hidden: visibleCount === 0 ? new Set() : hidden, highlight, height }),
    [hidden, highlight, height, visibleCount]
  );

  const toggle = (id: string) =>
    setHidden((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      // Tout masquer n'a pas d'usage : on revient à l'ensemble.
      return legend.every((l) => next.has(l.id)) ? new Set() : next;
    });
  const isolate = (id: string) => setHidden(new Set(legend.filter((l) => l.id !== id).map((l) => l.id)));

  return (
    <section
      aria-labelledby={titleId}
      aria-busy={loading || undefined}
      className={`flex min-w-0 flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] ${className}`}
    >
      <header className="flex items-start justify-between gap-3 px-4 pt-3.5">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h3 id={titleId} className="text-[13px] leading-5 font-semibold tracking-tight text-[var(--text-primary)]">
              {title}
            </h3>
            {definition && <InfoHint label={title}>{definition}</InfoHint>}
          </div>
          {subtitle && <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">{subtitle}</p>}
        </div>
        <div className="-mt-1 -mr-1.5 flex shrink-0 items-center gap-0.5">
          {actions}
          {ready && table && (
            <>
              <button
                type="button"
                aria-pressed={asTable}
                aria-label={`${title} : afficher en tableau`}
                title={asTable ? "Revenir au graphe" : "Afficher en tableau"}
                onClick={() => setAsTable((v) => !v)}
                className={ICON_BUTTON}
              >
                {asTable ? <ChartLine className="h-3.5 w-3.5" aria-hidden="true" /> : <Table2 className="h-3.5 w-3.5" aria-hidden="true" />}
              </button>
              {csvName && (
                <button
                  type="button"
                  aria-label={`${title} : exporter en CSV`}
                  title="Exporter en CSV"
                  onClick={() => {
                    const data = resolveTable();
                    if (data) exportTable(csvName, data);
                  }}
                  className={ICON_BUTTON}
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              )}
            </>
          )}
        </div>
      </header>

      {ready && legend.length > 0 && !asTable && (
        <ul aria-label="Légende" className="-ml-1.5 flex flex-wrap gap-x-1.5 px-4 pt-2">
          {legend.map((item) => {
            const off = context.hidden.has(item.id);
            const content = (
              <>
                <Swatch color={off ? "var(--border-strong)" : item.color} shape={isSeries(item) ? swatchShape(item) : (item.shape ?? "rect")} />
                <span title={item.label} className={`max-w-72 truncate ${off ? "line-through decoration-[var(--text-faint)]" : ""}`}>{item.label}</span>
                {isSeries(item) && item.band && (
                  <span className="inline-flex items-center gap-1.5 pl-1">
                    <Swatch color={off ? "var(--border-strong)" : item.color} shape="band" />
                    {item.band.label}
                  </span>
                )}
                {!isSeries(item) && item.value && <span className="font-medium tabular-nums text-[var(--text-primary)]">{item.value}</span>}
              </>
            );
            const style = "inline-flex h-6 items-center gap-1.5 rounded px-1.5 text-[11px]";
            return (
              <li key={item.id}>
                {staticLegend || legend.length === 1 ? (
                  <span className={`${style} text-[var(--text-secondary)]`}>{content}</span>
                ) : (
                  <button
                    type="button"
                    aria-pressed={!off}
                    title="Cliquer pour masquer, double-cliquer pour isoler"
                    onClick={() => toggle(item.id)}
                    onDoubleClick={() => isolate(item.id)}
                    onPointerEnter={(e) => e.pointerType === "mouse" && !off && setHighlight(item.id)}
                    onPointerLeave={() => setHighlight(null)}
                    className={`${style} cursor-pointer transition-colors hover:bg-[var(--bg-subtle)] ${off ? "text-[var(--text-muted)]" : "text-[var(--text-secondary)]"}`}
                  >
                    {content}
                  </button>
                )}
              </li>
            );
          })}
        </ul>
      )}

      {ready && state?.error && (
        <div className="mx-4 mt-2 flex items-center gap-2 text-[11px] text-[var(--signal-warn-text)]" role="status">
          <TriangleAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span className="min-w-0">Dernière mise à jour échouée : {state.error}</span>
          <button type="button" onClick={state.reload} className="cursor-pointer font-medium whitespace-nowrap underline underline-offset-2">
            Réessayer
          </button>
        </div>
      )}

      <div
        className={`flex flex-1 flex-col px-4 pt-3 pb-3.5 transition-opacity duration-200 ${MIN_HEIGHT_CLASS[height]} ${showEmpty || failed ? "justify-center" : ""} ${
          state?.stale && ready ? "opacity-50" : ""
        }`}
      >
        {loading && <Skeleton height={height} />}
        {failed && (
          <div role="alert" className="flex flex-col items-center gap-2 py-4 text-center">
            <TriangleAlert className="h-4 w-4 text-[var(--signal-danger-text)]" aria-hidden="true" />
            <p className="text-xs font-medium text-[var(--text-primary)]">Données indisponibles</p>
            <p className="max-w-sm text-[11px] leading-relaxed break-words text-[var(--text-muted)]">{state?.error}</p>
            <Button size="xs" onClick={state?.reload}>
              <RotateCw className="h-3 w-3" aria-hidden="true" />
              Réessayer
            </Button>
          </div>
        )}
        {showEmpty && empty && (
          <div className="flex flex-col items-center gap-1 py-4 text-center">
            <p className="text-xs font-medium text-[var(--text-primary)]">{empty.title}</p>
            <p className="max-w-sm text-[11px] leading-relaxed text-[var(--text-muted)]">{empty.detail}</p>
          </div>
        )}
        {ready &&
          (tableData ? (
            <TableView table={tableData} caption={title} height={height} />
          ) : (
            <ChartContext.Provider value={context}>{children}</ChartContext.Provider>
          ))}
      </div>

      {ready && footer && (
        <footer className="border-t border-[var(--border-subtle)] px-4 py-2.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">{footer}</footer>
      )}
    </section>
  );
}
