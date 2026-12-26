import { formatCompactNumber, formatDecimal, formatExactInt, formatPct, formatSeconds, formatTps } from "../../lib/format";
import { SLOT_PHASE_LABELS } from "../../lib/labels";
import { ROLE, type ChartColor } from "../../components/charts";
import type { LiveModel, LiveSlot } from "../../types/insights";

const PHASE_COLOR: Record<LiveSlot["phase"], ChartColor> = {
  idle: "var(--border-strong)",
  prompt: ROLE.prompt,
  generation: ROLE.generation,
};

// Au-delà, seuls les slots occupés gardent leur case : les libres se comptent.
const DETAILED = 12;

/** Contexte rempli par la requête, face au plafond du slot. */
function ContextLine({ slot }: { slot: LiveSlot }) {
  if (slot.context_tokens === null) return null;
  const ratio = slot.n_ctx ? Math.min(1, slot.context_tokens / slot.n_ctx) : null;
  const tight = ratio !== null && ratio >= 0.85;
  return (
    <div>
      <svg width="100%" height="4" className="block" aria-hidden="true">
        <rect width="100%" height="4" rx="2" fill="var(--series-track)" />
        {ratio !== null && ratio > 0 && (
          <rect width={`${Math.max(1.5, ratio * 100).toFixed(1)}%`} height="4" rx="2" fill={tight ? "var(--signal-warn)" : PHASE_COLOR[slot.phase]} />
        )}
      </svg>
      <p className="mt-1.5 truncate text-[11px] tabular-nums text-[var(--text-muted)]" title={slot.n_ctx ? `${formatExactInt(slot.context_tokens)} tokens sur ${formatExactInt(slot.n_ctx)}` : undefined}>
        {tight ? (
          "Contexte presque plein"
        ) : (
          <>
            Contexte<span className="max-sm:hidden"> {formatExactInt(slot.context_tokens)}</span>
          </>
        )}
        {ratio !== null && ` · ${ratio > 0 && ratio < 0.01 ? "<\u00a01\u00a0%" : formatPct(Math.round(ratio * 100) / 100)}`}
      </p>
    </div>
  );
}

function Figure({ children }: { children: string }) {
  return <span className="text-base leading-6 font-semibold tracking-tight text-[var(--text-primary)]">{children}</span>;
}

function SlotCell({ slot }: { slot: LiveSlot }) {
  const phase = SLOT_PHASE_LABELS[slot.phase];
  const idle = slot.phase === "idle";
  return (
    <li
      className={`relative flex min-h-[5.75rem] min-w-0 flex-col gap-1 overflow-hidden rounded-md border py-2 pr-3 pl-3.5 ${
        idle ? "border-dashed border-[var(--border-strong)]" : "border-[var(--border-subtle)] bg-[var(--bg-canvas)]"
      }`}
    >
      {!idle && (
        <svg width="3" height="100%" className="absolute inset-y-0 left-0" aria-hidden="true">
          <rect width="3" height="100%" fill={PHASE_COLOR[slot.phase]} />
        </svg>
      )}
      <div className="flex items-baseline justify-between gap-2 text-[11px]">
        <span title={phase.explain} className={`truncate ${idle ? "text-[var(--text-muted)]" : "font-medium text-[var(--text-primary)]"}`}>
          {phase.label}
        </span>
        <span className="whitespace-nowrap tabular-nums text-[var(--text-muted)]" title={`Slot ${slot.id}`}>
          {slot.busy_seconds !== null ? slot.busy_seconds > 0 ? formatSeconds(slot.busy_seconds) : "à l'instant" : `n°\u00a0${slot.id + 1}`}
        </span>
      </div>
      {idle ? (
        <p className="mt-auto text-[11px] leading-snug text-[var(--text-muted)]">
          {slot.context_tokens ? `${formatExactInt(slot.context_tokens)} tokens gardés en cache` : "Cache vide"}
        </p>
      ) : (
        <>
          <p className="flex items-baseline justify-between gap-x-2 text-[11px] whitespace-nowrap tabular-nums text-[var(--text-secondary)]">
            {slot.phase === "generation" ? (
              <>
                {slot.tokens_per_second !== null ? (
                  <span>
                    <Figure>{formatDecimal(slot.tokens_per_second, 0)}</Figure>&nbsp;tok/s
                  </span>
                ) : (
                  <span className="leading-6" title="La vitesse se mesure entre deux relevés">
                    Démarre
                  </span>
                )}
                <span className="truncate" title={`${formatExactInt(slot.decoded)} tokens générés`}>
                  {formatCompactNumber(slot.decoded)}&nbsp;<span className="max-sm:hidden">générés</span>
                  <span className="sm:hidden">tok</span>
                </span>
              </>
            ) : (
              <>
                <span>
                  <Figure>{formatCompactNumber(slot.prompt_processed)}</Figure>&nbsp;lus
                </span>
                {slot.prompt_cached ? (
                  <span className="truncate" title={`${formatExactInt(slot.prompt_cached)} tokens repris du cache`}>
                    {formatCompactNumber(slot.prompt_cached)}<span className="max-sm:hidden"> en</span> cache
                  </span>
                ) : null}
              </>
            )}
          </p>
          <div className="mt-auto pt-1">
            <ContextLine slot={slot} />
          </div>
        </>
      )}
    </li>
  );
}

/** Les slots un par un : qui travaille, à quelle vitesse, depuis quand. */
export function SlotGrid({ model }: { model: LiveModel }) {
  const { slots } = model;
  if (slots.length === 0) {
    return (
      <p className="rounded-md border border-dashed border-[var(--border-strong)] px-3 py-4 text-xs leading-relaxed text-[var(--text-secondary)]">
        {model.slots_busy !== null && model.slots_total !== null
          ? `Slots occupés : ${model.slots_busy} sur ${model.slots_total}. Le détail n'est pas publié par ce serveur.`
          : "Ce modèle n'a pas encore été mesuré : le prochain relevé arrive dans quelques secondes."}
      </p>
    );
  }
  const compact = slots.length > DETAILED;
  const shown = compact ? slots.filter((s) => s.phase !== "idle") : slots;
  const free = slots.length - shown.length;
  const cells = shown.length + (free > 0 ? 1 : 0);
  return (
    <ul aria-label={`Slots de ${model.id}`} className={`grid grid-cols-2 gap-2 ${cells % 4 === 0 || cells > 9 ? "sm:grid-cols-4" : "sm:grid-cols-3"}`}>
      {shown.map((s) => (
        <SlotCell key={s.id} slot={s} />
      ))}
      {free > 0 && (
        <li className="flex min-h-[5.75rem] items-center justify-center rounded-md border border-dashed border-[var(--border-strong)] px-3 text-center text-[11px] text-[var(--text-muted)]">
          {free} slots libres
        </li>
      )}
    </ul>
  );
}

/** Une pastille par slot, pour une ligne de tableau. */
export function SlotDots({ model }: { model: LiveModel }) {
  const total = model.slots_total ?? 0;
  const busy = model.slots_busy ?? 0;
  if (!total) return <span className="text-[var(--text-muted)]">—</span>;
  const phases = model.slots.length > 0 ? model.slots.map((s) => s.phase) : Array.from({ length: total }, (_, i) => (i < busy ? "generation" : "idle") as LiveSlot["phase"]);
  return (
    <span className="inline-flex items-center gap-2">
      {total <= DETAILED && (
        <svg width={total * 9 - 2} height="12" aria-hidden="true" className="shrink-0">
          {phases.map((p, i) => (
            <rect key={i} x={i * 9 + 0.5} y="0.5" width="6" height="11" rx="1.5" fill={p === "idle" ? "none" : PHASE_COLOR[p]} stroke={PHASE_COLOR[p]} />
          ))}
        </svg>
      )}
      <span className="whitespace-nowrap tabular-nums" title={formatTps(model.decode_tps)}>
        {busy} / {total}
      </span>
    </span>
  );
}
