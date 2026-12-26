import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp } from "lucide-react";
import { PeriodPicker } from "../../components/AnalysisToolbar";
import { ChartCard, exportTable, InfoHint, modelColor, SectionHeader, Sparkline, Swatch, type ChartTable } from "../../components/charts";
import { Button } from "../../components/Button";
import { formatCompactNumber, formatExactInt, formatMs, formatPct, formatTps } from "../../lib/format";
import { insights, useInsight } from "../../lib/insights";
import { usePeriod } from "../../lib/urlState";
import type { ModelComparisonRow, Num } from "../../types/insights";
import { MIN_REQUESTS, modelHref, POLL_MS, roundTps } from "../performance/common";

type SortKey = "requests" | "ttft_p50" | "ttft_p95" | "decode_tps_p50" | "wait_p95" | "error_ratio" | "truncated_ratio" | "cache_hit_ratio" | "acceptance_ratio" | "load";

interface Column {
  key: SortKey;
  label: string;
  hint: string;
  value: (r: ModelComparisonRow) => Num;
  show: (r: ModelComparisonRow) => string;
}

const loadRatio = (r: ModelComparisonRow): Num => (r.slots ? r.concurrency_peak / r.slots : null);

const COLUMNS: readonly Column[] = [
  { key: "requests", label: "Requêtes", hint: "Toutes les requêtes parvenues au modèle, réussies ou non. La courbe les répartit sur la période.", value: (r) => r.requests, show: (r) => formatCompactNumber(r.requests) },
  { key: "ttft_p50", label: "1er token", hint: "Attente médiane avant le premier token, en streaming.", value: (r) => r.ttft_p50, show: (r) => formatMs(r.ttft_p50) },
  { key: "ttft_p95", label: "1er token (p95)", hint: "Une requête sur vingt attend son premier token plus longtemps.", value: (r) => r.ttft_p95, show: (r) => formatMs(r.ttft_p95) },
  { key: "decode_tps_p50", label: "Vitesse", hint: "Vitesse de génération reçue par une requête, médiane. Elle dépend aussi de la charge du modèle.", value: (r) => r.decode_tps_p50, show: (r) => formatTps(r.decode_tps_p50) },
  { key: "wait_p95", label: "Attente (p95)", hint: "File, chargement du modèle et attente d'un slot. Une requête sur vingt attend davantage.", value: (r) => r.wait_p95, show: (r) => formatMs(r.wait_p95) },
  { key: "load", label: "Pic / slots", hint: "Plus grand nombre de requêtes traitées au même instant, à la seconde près, face au nombre de slots. Égal ou au-dessus : tous les slots ont été pris.", value: loadRatio, show: (r) => `${r.concurrency_peak} / ${r.slots ?? "—"}` },
  { key: "error_ratio", label: "Erreurs", hint: "Part des requêtes en échec, abandons du client exclus.", value: (r) => r.error_ratio, show: (r) => formatPct(r.error_ratio) },
  { key: "truncated_ratio", label: "Tronquées", hint: "Part des réponses coupées par la limite de tokens ou la fin du contexte.", value: (r) => r.truncated_ratio, show: (r) => formatPct(r.truncated_ratio) },
  { key: "cache_hit_ratio", label: "Cache", hint: "Part des tokens de prompt relus du cache au lieu d'être évalués.", value: (r) => r.cache_hit_ratio, show: (r) => formatPct(r.cache_hit_ratio) },
  { key: "acceptance_ratio", label: "Spéculatif", hint: "Part des tokens proposés d'avance que le modèle a confirmés. Tiret : pas de décodage spéculatif.", value: (r) => r.acceptance_ratio, show: (r) => formatPct(r.acceptance_ratio) },
];

/** Sans mesure : toujours en bas, quel que soit le sens du tri. */
function sortRows(rows: readonly ModelComparisonRow[], column: Column, descending: boolean): ModelComparisonRow[] {
  return [...rows].sort((a, b) => {
    const [x, y] = [column.value(a), column.value(b)];
    if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1;
    return descending ? y - x : x - y;
  });
}

function conclusion(rows: readonly ModelComparisonRow[]): string | null {
  const best = (key: "decode_tps_p50" | "wait_p95") =>
    rows.filter((r) => r.requests >= MIN_REQUESTS && r[key] !== null).sort((a, b) => b[key]! - a[key]!);
  const speeds = best("decode_tps_p50");
  const waits = best("wait_p95");
  const parts: string[] = [];
  if (speeds.length > 1) parts.push(`Le plus rapide par requête : ${speeds[0]!.model} (${roundTps(speeds[0]!.decode_tps_p50!)})`);
  if (waits.length > 1 && waits[0]!.wait_p95! >= 1000) parts.push(`le plus d'attente : ${waits[0]!.model} (p95 ${formatMs(waits[0]!.wait_p95)})`);
  return parts.length > 0 ? `${parts.join(" ; ")}. Leurs usages et leurs charges diffèrent : ce n'est pas un banc d'essai.` : null;
}

const table = (rows: readonly ModelComparisonRow[]): ChartTable => ({
  columns: [{ label: "Modèle" }, { label: "Requêtes" }, { label: "Tokens" }, ...COLUMNS.slice(1).filter((c) => c.key !== "load").map((c) => ({ label: c.label })), { label: "Pic de simultanéité" }, { label: "Slots" }],
  rows: rows.map((r) => [r.model, r.requests, r.tokens, ...COLUMNS.slice(1).filter((c) => c.key !== "load").map((c) => c.value(r)), r.concurrency_peak, r.slots]),
});

/** Les modèles côte à côte, sur leur trafic réel. */
export function ModelComparison({ refreshTick, known }: { refreshTick: number; known: ReadonlySet<string> }) {
  const [period] = usePeriod();
  const comparison = useInsight((s) => insights.models(period, s), [period, refreshTick], { pollMs: POLL_MS });
  const [sort, setSort] = useState<{ key: SortKey; descending: boolean }>({ key: "requests", descending: true });
  const all = comparison.data?.models;
  const rows = useMemo(() => {
    const column = COLUMNS.find((c) => c.key === sort.key)!;
    return sortRows((all ?? []).filter((r) => r.requests > 0), column, sort.descending);
  }, [all, sort]);
  const silent = (all ?? []).filter((r) => r.requests === 0).map((r) => r.model);
  const text = conclusion(rows);

  return (
    <div className="space-y-3 pt-2">
      <SectionHeader title="Mesures comparées" description={text ?? "Ce que chaque modèle a réellement servi. Une ligne mène à sa fiche."} aside={<PeriodPicker />} />
      {comparison.loading || (comparison.error && !comparison.data) || rows.length === 0 ? (
        <ChartCard
          title="Comparaison des modèles"
          state={comparison}
          height="sm"
          empty={{ title: "Aucune requête sur cette période", detail: "Les modèles se comparent dès qu'ils ont servi. Essayer une période plus longue." }}
        />
      ) : (
        <section
          aria-label="Comparaison des modèles"
          className={`overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] transition-opacity duration-200 ${comparison.stale ? "opacity-50" : ""}`}
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[62rem] text-xs">
              <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] text-[var(--text-secondary)]">
                <tr>
                  <th scope="col" className="sticky left-0 z-20 bg-[var(--bg-canvas)] px-4 py-2 text-left font-medium">
                    Modèle
                  </th>
                  {COLUMNS.map((c) => {
                    const active = sort.key === c.key;
                    const Arrow = sort.descending ? ArrowDown : ArrowUp;
                    return (
                      <th
                        key={c.key}
                        scope="col"
                        aria-sort={active ? (sort.descending ? "descending" : "ascending") : "none"}
                        className="px-2 py-1 text-right font-medium whitespace-nowrap last:pr-4"
                      >
                        <button
                          type="button"
                          title={`${c.hint} Cliquer pour trier.`}
                          onClick={() => setSort((s) => ({ key: c.key, descending: s.key === c.key ? !s.descending : true }))}
                          className={`inline-flex h-7 cursor-pointer items-center gap-0.5 rounded-sm hover:text-[var(--text-primary)] ${active ? "text-[var(--text-primary)]" : ""}`}
                        >
                          {active && <Arrow className="h-3 w-3" aria-hidden="true" />}
                          {c.label}
                        </button>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {rows.map((r) => (
                  <Row key={r.model} row={r} sorted={sort.key} href={known.has(r.model) ? modelHref(r.model, period) : null} />
                ))}
              </tbody>
            </table>
          </div>
          <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] px-4 py-2 text-[11px] text-[var(--text-muted)]">
            <span className="min-w-0">
              {silent.length > 0 ? (
                <>
                  Sans trafic sur la période : <span className="font-mono">{silent.join(", ")}</span>
                </>
              ) : (
                `${formatExactInt(rows.length)} modèles ont servi sur la période.`
              )}
            </span>
            <span className="flex items-center gap-3">
              <InfoHint label="Colonnes" trigger="Que veulent dire ces colonnes ?">
                <span className="block space-y-1">
                  {COLUMNS.map((c) => (
                    <span key={c.key} className="block">
                      <span className="font-medium text-[var(--text-primary)]">{c.label}</span> : {c.hint}
                    </span>
                  ))}
                </span>
              </InfoHint>
              <Button size="xs" variant="ghost" onClick={() => exportTable("modeles", table(rows))}>
                Exporter en CSV
              </Button>
            </span>
          </footer>
        </section>
      )}
    </div>
  );
}

function Row({ row, sorted, href }: { row: ModelComparisonRow; sorted: SortKey; href: string | null }) {
  const name = (
    <>
      <Swatch color={modelColor(row.model)} />
      <span className="truncate">{row.model}</span>
    </>
  );
  const over = (loadRatio(row) ?? 0) > 1;
  return (
    <tr className="group relative transition-colors hover:bg-[var(--bg-canvas)]">
      <th scope="row" className="sticky left-0 z-10 w-60 max-w-60 bg-[var(--bg-surface)] px-4 py-2.5 text-left font-normal group-hover:bg-[var(--bg-canvas)] max-sm:w-40 max-sm:max-w-40">
        {href ? (
          <a href={href} title={`Ouvrir la fiche de ${row.model}`} className="flex min-w-0 items-center gap-2 font-mono font-medium text-[var(--text-primary)] group-hover:underline">
            {name}
          </a>
        ) : (
          <span className="flex min-w-0 items-center gap-2 font-mono text-[var(--text-secondary)]" title={`${row.model} n'est plus dans le registre`}>
            {name}
          </span>
        )}
        {!href && <span className="ml-4.5 block text-[10px] text-[var(--text-muted)]">retiré du registre</span>}
      </th>
      {COLUMNS.map((c) => (
        <td
          key={c.key}
          className={`px-2 py-2.5 text-right whitespace-nowrap tabular-nums last:pr-4 ${
            c.value(row) === null ? "text-[var(--text-faint)]" : sorted === c.key ? "font-medium text-[var(--text-primary)]" : "text-[var(--text-secondary)]"
          }`}
        >
          {c.key === "requests" ? (
            <span className="inline-flex items-center gap-2.5 align-middle">
              <Sparkline data={row.trend} kind="bar" color={modelColor(row.model)} className="h-5 w-20" label={`Requêtes de ${row.model} au fil de la période`} />
              <span className="min-w-12">{c.show(row)}</span>
            </span>
          ) : c.key === "load" && over ? (
            <span title="Des requêtes ont attendu un slot" className="font-medium text-[var(--signal-warn-text)]">
              {c.show(row)}
            </span>
          ) : (
            c.show(row)
          )}
        </td>
      ))}
    </tr>
  );
}
