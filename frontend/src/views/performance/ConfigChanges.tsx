import { useState } from "react";
import { Delta, InfoHint, formatUnit, type GoodWhen, type UnitName } from "../../components/charts";
import { insights, useInsight } from "../../lib/insights";
import { formatDecimal, formatInstant, formatInterval, toEpoch } from "../../lib/format";
import { routeHref } from "../../lib/urlState";
import type { HistoryMarker, Num, PerformanceInsights } from "../../types/insights";
import { beforeAfter, type Side } from "./findings";
import { TextLink, modelHref } from "./common";

const ROWS: { key: "speed" | "ttft" | "wait" | "acceptance"; label: string; unit: UnitName; goodWhen: GoodWhen }[] = [
  { key: "speed", label: "Vitesse par requête", unit: "tps", goodWhen: "up" },
  { key: "ttft", label: "Premier token (médiane)", unit: "ms", goodWhen: "down" },
  { key: "wait", label: "Attente (p95)", unit: "ms", goodWhen: "down" },
  { key: "acceptance", label: "Tokens spéculatifs acceptés", unit: "ratio", goodWhen: "neutral" },
];

const SHOWN = 6;

/** Ce qui a changé dans les réglages, et les mesures de part et d'autre. */
export function ConfigChanges({ data }: { data: PerformanceInsights }) {
  const [picked, setPicked] = useState<number | null>(null);
  const recent = [...data.markers].sort((a, b) => b.t - a.t);
  const model = data.model;
  const journal = useInsight(
    (s) => insights.events({ kind: "config_changed", model, limit: 100 }, s),
    [model, recent[0]?.t ?? 0]
  );
  if (recent.length === 0) return null;

  const keysOf = (m: HistoryMarker): string => {
    const event = journal.data?.items.find((e) => e.model_id === m.model_id && toEpoch(e.created_at) === m.t);
    const keys = event?.data.changed_keys;
    return Array.isArray(keys) ? keys.filter((k): k is string => typeof k === "string").join(", ") : "";
  };
  const current = recent.find((m) => m.t === picked) ?? recent[0]!;
  const comparable = model !== null || data.models.length === 1;
  const pair = comparable ? beforeAfter(data, current) : null;

  return (
    <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <header className="px-4 pt-3.5">
        <div className="flex items-center gap-2">
          <h3 className="text-[13px] leading-5 font-semibold tracking-tight">Avant et après un changement de réglage</h3>
          <InfoHint label="Avant et après un changement de réglage">
            Durées égales de chaque côté du changement. Chaque valeur est la médiane des intervalles de la courbe, pas un
            percentile recalculé sur toutes les requêtes. La charge aussi a pu changer : la comparer avant de conclure.
          </InfoHint>
        </div>
        <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">
          {comparable
            ? "Une différence n'est attribuable au réglage que si le trafic est resté comparable."
            : "Filtrer le modèle concerné pour comparer ses mesures : tous modèles réunis, l'effet se noierait."}
        </p>
      </header>
      <div className="grid gap-x-8 gap-y-4 px-4 pt-3 pb-3.5 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
        <ul className="space-y-1 text-xs">
          {recent.slice(0, SHOWN).map((m) => {
            const active = comparable && m === current;
            const text = (
              <>
                <span className="block font-medium tabular-nums text-[var(--text-primary)]">{formatInstant(m.t)}</span>
                <span className="block truncate text-[11px] text-[var(--text-muted)]">
                  {!model && <span className="font-mono">{m.model_id} </span>}
                  {keysOf(m)}
                </span>
              </>
            );
            const box = `block w-full rounded-md px-2.5 py-1.5 text-left transition-colors ${active ? "bg-[var(--bg-subtle)]" : "hover:bg-[var(--bg-canvas)]"}`;
            return (
              <li key={`${m.model_id}-${m.t}`}>
                {comparable ? (
                  <button type="button" aria-pressed={active} onClick={() => setPicked(m.t)} className={`${box} cursor-pointer`}>
                    {text}
                  </button>
                ) : (
                  <a href={routeHref("performance", { model: m.model_id })} aria-label={`Comparer avant et après, ${m.model_id}, ${formatInstant(m.t)}`} className={box}>
                    {text}
                  </a>
                )}
              </li>
            );
          })}
          {recent.length > SHOWN && (
            <li className="px-2.5 text-[11px] text-[var(--text-muted)]">
              et {recent.length - SHOWN} plus anciens, marqués sur les courbes
            </li>
          )}
        </ul>
        {comparable &&
          (pair ? (
            <Comparison before={pair.before} after={pair.after} />
          ) : (
            <p className="self-center text-xs text-[var(--text-muted)]">
              Pas assez de trafic de chaque côté du changement. Une période plus longue peut suffire.
            </p>
          ))}
      </div>
      {comparable && (
        <footer className="border-t border-[var(--border-subtle)] px-4 py-2.5 text-[11px] text-[var(--text-secondary)]">
          Pour isoler l&apos;effet d&apos;un réglage à charge égale :{" "}
          <TextLink href={modelHref(current.model_id, data.period)}>essai A/B du labo</TextLink>
        </footer>
      )}
    </section>
  );
}

function Comparison({ before, after }: { before: Side; after: Side }) {
  const rows = ROWS.filter((r) => before[r.key] !== null || after[r.key] !== null);
  const cell = "py-1.5 pl-3 text-right whitespace-nowrap tabular-nums";
  const value = (unit: UnitName, v: Num) => formatUnit(unit, v);
  const perHour = (s: Side) => `${formatDecimal(s.requestsPerHour, s.requestsPerHour < 10 ? 1 : 0)}\u00a0/\u00a0h`;
  return (
    <div className="min-w-0 overflow-x-auto">
      <table className="w-full text-xs">
        <thead>
          <tr className="text-[11px] text-[var(--text-muted)]">
            <th scope="col" className="pb-1.5 text-left font-medium">
              <span className="sr-only">Mesure</span>
            </th>
            <th scope="col" className="pb-1.5 pl-3 text-right font-medium" title={formatInterval(before.from, before.to)}>
              Avant
            </th>
            <th scope="col" className="pb-1.5 pl-3 text-right font-medium" title={formatInterval(after.from, after.to)}>
              Après
            </th>
            <th scope="col" className="pb-1.5 pl-3 text-right font-medium">
              Écart
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)]">
          {rows.map((r) => (
            <tr key={r.key}>
              <th scope="row" className="py-1.5 text-left font-normal text-[var(--text-secondary)]">
                {r.label}
              </th>
              <td className={`${cell} text-[var(--text-secondary)]`}>{value(r.unit, before[r.key])}</td>
              <td className={`${cell} font-medium text-[var(--text-primary)]`}>{value(r.unit, after[r.key])}</td>
              <td className={`${cell} text-[11px]`}>
                <Delta value={after[r.key]} previous={before[r.key]} goodWhen={r.goodWhen} unit={r.unit} versus="l'intervalle d'avant" />
              </td>
            </tr>
          ))}
          <tr>
            <th scope="row" className="py-1.5 text-left font-normal text-[var(--text-secondary)]">
              Trafic (à comparer d&apos;abord)
            </th>
            <td className={`${cell} text-[var(--text-secondary)]`}>{perHour(before)}</td>
            <td className={`${cell} font-medium text-[var(--text-primary)]`}>{perHour(after)}</td>
            <td className={`${cell} text-[11px]`}>
              <Delta value={after.requestsPerHour} previous={before.requestsPerHour} goodWhen="neutral" unit="level" versus="l'intervalle d'avant" />
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
