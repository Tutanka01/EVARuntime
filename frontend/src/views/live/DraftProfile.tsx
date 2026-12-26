import { InfoHint, ROLE } from "../../components/charts";
import { formatDecimal, formatPct } from "../../lib/format";
import type { LiveModel } from "../../types/insights";

// Au-delà, les dernières positions ne pèsent plus rien et la liste s'allonge pour rien.
const MAX_ROWS = 8;

const ordinal = (n: number) => (n === 1 ? "1re" : `${n}e`);

/**
 * Le draft propose plusieurs tokens d'un coup ; chaque position acceptée est un
 * token gagné sans passe supplémentaire. Le profil dit où s'arrêter.
 */
export function DraftProfile({ model }: { model: LiveModel }) {
  const positions = model.acceptance_by_position;
  if (model.acceptance_ratio === null || positions.length === 0) return null;
  const perPass = 1 + positions.reduce((a, b) => a + b, 0);
  const last = positions.at(-1)!;
  const shown = positions.slice(0, MAX_ROWS);
  const rows = [{ label: "Sans draft", gain: 1, base: true }, ...shown.map((gain, i) => ({ label: `${ordinal(i + 1)} position`, gain, base: false }))];
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <InfoHint label="Draft" trigger="Gain du draft">
          Le modèle propose {positions.length > 1 ? `${positions.length} tokens` : "un token"} d&apos;avance, puis les vérifie en une seule passe. Une position n&apos;est retenue que si
          toutes celles d&apos;avant le sont. Mesuré sur les réponses terminées ces deux dernières minutes.
        </InfoHint>
        <span className="tabular-nums text-[var(--text-secondary)]">{formatPct(model.acceptance_ratio)} acceptés</span>
      </div>
      <table className="mt-2 w-full text-[11px]">
        <caption className="sr-only">Tokens gagnés à chaque passe, par position du draft</caption>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label}>
              <th scope="row" className="py-[3px] pr-2 text-left font-normal whitespace-nowrap text-[var(--text-secondary)]">
                {r.label}
              </th>
              <td className="w-full py-[3px]">
                <svg width="100%" height="8" className="block" aria-hidden="true">
                  <rect width="100%" height="8" rx="2" fill="var(--series-track)" />
                  {r.gain > 0 && <rect width={`${(r.gain * 100).toFixed(1)}%`} height="8" rx="2" fill={r.base ? ROLE.neutral : ROLE.generation} />}
                </svg>
              </td>
              <td className="py-[3px] pl-2 text-right font-medium whitespace-nowrap tabular-nums text-[var(--text-primary)]">
                {r.base ? "1" : `+\u00a0${formatDecimal(r.gain, 2, 2)}`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
        <span className="font-medium text-[var(--text-primary)]">{formatDecimal(perPass, 2)} tokens par passe</span> au lieu d&apos;un.
        {positions.length > 1 && ` La ${ordinal(positions.length)} position ne sert que ${formatDecimal(last * 100, 0)}\u00a0fois sur 100.`}
      </p>
    </div>
  );
}
