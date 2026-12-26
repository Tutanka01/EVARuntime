import type { CapacityInsights, Num } from "../../types/insights";
import { InfoHint, modelColor, ROLE, STATUS, Swatch } from "../../components/charts";
import { formatCompactNumber, formatExactInt, formatMs, formatPct } from "../../lib/format";
import { routeHref } from "../../lib/urlState";
import { contextUse, pressure, type CapacityModel } from "./findings";

const TH = "px-3 py-2 text-right font-medium whitespace-nowrap";

function Head({ label, children }: { label: string; children: string }) {
  return (
    <th scope="col" className={TH}>
      <InfoHint label={label} trigger={label}>
        {children}
      </InfoHint>
    </th>
  );
}

/** Part d'une limite ; un dépassement remplit la barre et change de couleur. */
function Track({ ratio, tone }: { ratio: Num; tone: "normal" | "warn" }) {
  if (ratio === null) return null;
  return (
    <svg width="100%" height="4" className="mt-1 block" aria-hidden="true">
      <rect width="100%" height="4" rx="2" fill="var(--series-track)" />
      {ratio > 0 && (
        <rect width={`${Math.min(100, Math.max(1, ratio * 100)).toFixed(1)}%`} height="4" rx="2" fill={tone === "warn" ? STATUS.warn : ROLE.primary} />
      )}
    </svg>
  );
}

/** Slots, attente et contexte de chaque modèle ; une ligne filtre toute la vue. */
export function ModelTable({ data }: { data: CapacityInsights }) {
  return (
    <section aria-label="Par modèle" className="overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[46rem] text-xs">
          <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] text-[var(--text-secondary)]">
            <tr>
              <th scope="col" className="px-4 py-2 text-left font-medium">
                Modèle
              </th>
              <Head label="Tous slots pris">Part du temps d&apos;activité du modèle pendant laquelle autant de requêtes que de slots étaient en cours. Une de plus aurait attendu.</Head>
              <Head label="Simultanées">Niveau respecté 95 % du temps d&apos;activité, puis pic, face au nombre de slots actuel.</Head>
              <Head label="Attente (p95)">File, chargement et attente d&apos;un slot. Une requête sur vingt attend davantage.</Head>
              <Head label="Requête longue (p95)">Prompt et réponse réunis. Une requête sur vingt est plus longue.</Head>
              <Head label="Plus longue">Plus grande requête servie, face au contexte dont une requête dispose aujourd&apos;hui.</Head>
              <th scope="col" className={`${TH} pr-4`}>
                Contexte permis
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {data.per_model.map((m) => (
              <ModelRow key={m.model} m={m} />
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function ModelRow({ m }: { m: CapacityModel }) {
  const context = contextUse(m);
  const high = pressure(m) === "high";
  const href = routeHref("capacity", { model: m.model });
  const cell = "px-3 py-2.5 text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]";
  return (
    <tr
      // Confort souris ; au clavier et au clic milieu, le nom reste un vrai lien.
      onClick={(e) => {
        if ((e.target as HTMLElement).closest("a, button") || window.getSelection()?.toString()) return;
        window.location.hash = href;
      }}
      className="group cursor-pointer transition-colors hover:bg-[var(--bg-canvas)]"
    >
      <th scope="row" className="max-w-64 px-4 py-2.5 text-left font-normal">
        <a
          href={href}
          title={`Filtrer la vue sur ${m.model}`}
          className="flex min-w-0 items-center gap-2 font-mono font-medium text-[var(--text-primary)] group-hover:underline"
        >
          <Swatch color={modelColor(m.model)} />
          <span className="truncate">{m.model}</span>
        </a>
      </th>
      <td className={cell}>
        <span className={`font-medium ${high ? "text-[var(--signal-warn-text)]" : "text-[var(--text-primary)]"}`}>{formatPct(m.saturated_ratio)}</span>
        <Track ratio={m.saturated_ratio} tone={high ? "warn" : "normal"} />
      </td>
      <td className={cell}>
        <span className="text-[var(--text-primary)]">{m.concurrency_p95}</span> sur {m.slots ?? "—"} slots
        <span className="text-[var(--text-muted)]">, pic {m.concurrency_peak}</span>
      </td>
      <td className={`${cell} text-[var(--text-primary)]`}>{formatMs(m.wait_p95)}</td>
      <td className={cell}>{formatExactInt(m.tokens_p95)}</td>
      <td className={cell}>
        <span className="text-[var(--text-primary)]">{formatExactInt(m.tokens_max)}</span>
        {context.exceeded && <span className="ml-1.5 text-[11px] text-[var(--signal-warn-text)]">au-delà</span>}
        <Track ratio={context.max} tone={context.near ? "warn" : "normal"} />
      </td>
      <td className={`${cell} pr-4`}>{m.ctx_per_request === null ? "—" : `${formatCompactNumber(m.ctx_per_request)} tokens`}</td>
    </tr>
  );
}
