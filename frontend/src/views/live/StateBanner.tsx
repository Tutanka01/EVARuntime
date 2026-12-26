import type { ReactNode } from "react";
import { ArrowRight, CircleAlert, CircleCheck, Info, TriangleAlert } from "lucide-react";
import { formatExactInt } from "../../lib/format";
import type { LiveSnapshot } from "../../types/insights";
import { headline, limits, missingProbes, plural, type Limit, type Tone } from "./diagnosis";

const ICON: Record<Tone, typeof Info> = { danger: CircleAlert, warn: TriangleAlert, info: Info, ok: CircleCheck };
const INK: Record<Tone, string> = {
  danger: "text-[var(--signal-danger-text)]",
  warn: "text-[var(--signal-warn-text)]",
  info: "text-[var(--signal-info-text)]",
  ok: "text-[var(--signal-ok-text)]",
};
const WORD: Record<Tone, string> = { danger: "Critique", warn: "À surveiller", info: "Information", ok: "Tout va bien" };

export function LimitLine({ limit }: { limit: Limit }) {
  const Icon = ICON[limit.tone];
  return (
    <li className="flex items-start gap-2 text-xs leading-5">
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${INK[limit.tone]}`} aria-label={WORD[limit.tone]} />
      <p className="min-w-0 break-words text-[var(--text-secondary)]">
        <span className="font-medium text-[var(--text-primary)]">{limit.title}.</span> {limit.detail}{" "}
        {limit.link && (
          <a href={limit.link.href} className="inline-flex items-center gap-0.5 font-medium whitespace-nowrap text-[var(--accent-text)] underline-offset-2 hover:underline">
            {limit.link.label}
            <ArrowRight className="h-3 w-3" aria-hidden="true" />
          </a>
        )}
      </p>
    </li>
  );
}

function Fact({ value, children }: { value: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline gap-1.5 whitespace-nowrap">
      <dd className="order-first font-semibold tabular-nums text-[var(--text-primary)]">{value}</dd>
      <dt>{children}</dt>
    </div>
  );
}

/** L'état de la machine en une phrase, ce qui la limite, et le trafic qui arrive. */
export function StateBanner({ live, past }: { live: LiveSnapshot; /** Relevé périmé : il ne dit plus rien du présent. */ past: boolean }) {
  const { gateway } = live;
  const found = limits(live).filter((l) => !past || l.tone !== "ok");
  const missing = missingProbes(live);
  return (
    <section aria-label="État à l'instant" className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-4 sm:px-5">
      <p className="text-lg leading-7 font-semibold tracking-tight text-balance text-[var(--text-primary)] tabular-nums sm:text-xl">
        {past && <span className="text-[var(--text-muted)]">Au dernier relevé : </span>}
        {headline(live)}
      </p>
      {found.length > 0 && (
        <ul className="mt-2.5 space-y-1.5">
          {found.map((l) => (
            <LimitLine key={l.id} limit={l} />
          ))}
        </ul>
      )}
      {missing.length > 0 && (
        <p className="mt-2 text-[11px] leading-relaxed text-[var(--text-muted)]">Non mesuré pour l&apos;instant : {missing.join(", ")}.</p>
      )}
      <dl className="mt-3.5 flex flex-wrap gap-x-5 gap-y-1.5 border-t border-[var(--border-subtle)] pt-3 text-[11px] text-[var(--text-secondary)]">
        <Fact value={formatExactInt(gateway.requests_per_minute)}>{gateway.requests_per_minute < 2 ? "requête reçue" : "requêtes reçues"} en une minute</Fact>
        <Fact value={formatExactInt(gateway.refusals_per_minute)}>
          <a href="#/reliability" className="underline decoration-[var(--border-strong)] underline-offset-2 hover:decoration-current">
            {gateway.refusals_per_minute < 2 ? "refusée" : "refusées"}
          </a>
        </Fact>
        <Fact value={formatExactInt(gateway.in_flight)}>
          en cours{gateway.streaming > 0 ? `, dont ${formatExactInt(gateway.streaming)} en streaming` : ""}
        </Fact>
        <Fact value={formatExactInt(gateway.active_users_5m)}>{plural(gateway.active_users_5m, "utilisateur actif", "utilisateurs actifs").replace(/^\S+\u00a0/, "")} sur 5 minutes</Fact>
      </dl>
    </section>
  );
}
