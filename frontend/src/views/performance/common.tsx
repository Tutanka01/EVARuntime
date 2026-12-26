import type { ReactNode } from "react";
import { ArrowRight } from "lucide-react";
import { formatDecimal } from "../../lib/format";
import { routeHref } from "../../lib/urlState";
import type { InsightPeriod, Num } from "../../types/insights";
import type { RequestQuery } from "../../lib/insights";

/** Sous cet effectif, un p95 n'est que la pire requête : aucune conclusion n'est écrite. */
export const MIN_REQUESTS = 20;

export const PREVIOUS_PERIOD: Record<InsightPeriod, string> = {
  "24h": "les 24 h précédentes",
  "7d": "les 7 jours précédents",
  "30d": "les 30 jours précédents",
};

/** Une minute : assez pour suivre une charge, sans recalculer trente jours en boucle. */
export const POLL_MS = 60_000;

/** Vitesse dans une phrase : la décimale n'y apporte rien. */
export const roundTps = (value: number): string => `${formatDecimal(value, 0)}\u00a0tok/s`;

/** Part dans une phrase ; une part minuscule n'est pas nulle, ni une part immense entière. */
export function roundShare(ratio: number): string {
  const pct = ratio * 100;
  if (pct > 0 && pct < 1) return "moins de 1\u00a0%";
  if (pct < 100 && pct > 99) return "plus de 99\u00a0%";
  return `${formatDecimal(pct, pct < 10 ? 1 : 0)}\u00a0%`;
}

/** Requêtes terminées dans un intervalle, dans la vue Trafic. */
export const requestsHref = (from: number, to: number, sort: NonNullable<RequestQuery["sort"]>): string =>
  routeHref("usage", { from: new Date(from).toISOString(), to: new Date(to).toISOString(), sort });

export function openRequests(from: number, to: number, sort: NonNullable<RequestQuery["sort"]>): void {
  window.location.hash = requestsHref(from, to, sort);
}

/** Fiche d'un modèle, sur la même période. */
export const modelHref = (id: string, period: InsightPeriod): string =>
  `#/models/${encodeURIComponent(id)}${period === "24h" ? "" : `?period=${period}`}`;

export function TextLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a
      href={href}
      className="group inline-flex items-center gap-1 rounded-sm font-medium text-[var(--accent-text)] underline decoration-transparent underline-offset-[3px] hover:decoration-current"
    >
      {children}
      <ArrowRight className="h-3 w-3 shrink-0" aria-hidden="true" />
    </a>
  );
}

/** Conclusion de la vue, avant toute preuve. Hauteur stable pendant le chargement. */
export function Conclusion({
  title,
  loading,
  stale,
  children,
}: {
  title: ReactNode;
  loading: boolean;
  stale: boolean;
  children?: ReactNode;
}) {
  return (
    <section
      aria-label="Conclusion"
      aria-busy={loading || undefined}
      className={`min-w-0 transition-opacity duration-200 ${stale ? "opacity-50" : ""}`}
    >
      {loading ? (
        <div className="space-y-2.5 py-1">
          <span className="sr-only" role="status">
            Chargement…
          </span>
          <div className="eva-skeleton h-5 w-full max-w-xl" />
          <div className="eva-skeleton h-3.5 w-full max-w-2xl" />
        </div>
      ) : (
        <>
          <h2 className="max-w-4xl text-lg leading-snug font-semibold tracking-tight text-[var(--text-primary)]">{title}</h2>
          {children}
        </>
      )}
    </section>
  );
}

/** Nom d'un tracé quand une carte en superpose plusieurs sur le même axe de temps. */
export function PlotCaption({ children }: { children: ReactNode }) {
  return <p className="pt-1 text-[11px] font-medium text-[var(--text-secondary)]">{children}</p>;
}

export const isNumber = (v: Num | undefined): v is number => v !== null && v !== undefined;
