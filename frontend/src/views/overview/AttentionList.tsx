import { useState } from "react";
import { ArrowRight, CircleAlert, CircleCheck, Info, TriangleAlert } from "lucide-react";
import type { AttentionItem, AttentionSeverity, OverviewInsights } from "../../types/insights";
import type { Insight } from "../../lib/insights";

const LOOK: Record<AttentionSeverity, { icon: typeof Info; ink: string; word: string }> = {
  critical: { icon: CircleAlert, ink: "text-[var(--signal-danger-text)]", word: "Critique" },
  warning: { icon: TriangleAlert, ink: "text-[var(--signal-warn-text)]", word: "À surveiller" },
  info: { icon: Info, ink: "text-[var(--signal-info-text)]", word: "Information" },
};

// Au-delà, la liste pousserait les indicateurs hors de l'écran d'accueil.
const VISIBLE = 4;

function Item({ item }: { item: AttentionItem }) {
  const { icon: Icon, ink, word } = LOOK[item.severity];
  const body = (
    <>
      <Icon className={`mt-px h-4 w-4 shrink-0 ${ink}`} aria-label={word} />
      <span className="min-w-0 flex-1 text-xs leading-[1.125rem] break-words lg:flex lg:gap-3">
        <span className="font-medium text-[var(--text-primary)] lg:w-96 lg:shrink-0">{item.title}</span>
        <span className="block text-[var(--text-secondary)] lg:min-w-0 lg:flex-1">{item.detail}</span>
      </span>
    </>
  );
  return (
    <li>
      {item.href ? (
        <a href={item.href} className="group flex items-start gap-2.5 px-4 py-2.5 transition-colors hover:bg-[var(--bg-canvas)]">
          {body}
          <ArrowRight className="mt-px h-3.5 w-3.5 shrink-0 text-[var(--text-faint)] group-hover:text-[var(--text-primary)]" aria-hidden="true" />
        </a>
      ) : (
        <div className="flex items-start gap-2.5 px-4 py-2.5">{body}</div>
      )}
    </li>
  );
}

/** Ce qui demande une action, avant tout chiffre. */
export function AttentionList({ overview }: { overview: Insight<OverviewInsights> }) {
  const [all, setAll] = useState(false);
  const { data, loading, error, reload } = overview;
  const frame = "overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]";

  if (loading) return <div className="eva-skeleton h-24" role="status" aria-label="Recherche des points d'attention" />;
  if (data === null) {
    return (
      <section aria-label="Points d'attention" className={`${frame} flex items-center gap-2.5 px-4 py-3 text-xs text-[var(--text-secondary)]`}>
        <TriangleAlert className="h-4 w-4 shrink-0 text-[var(--signal-warn-text)]" aria-hidden="true" />
        <span className="min-w-0 flex-1">Points d&apos;attention indisponibles : {error}</span>
        <button type="button" onClick={reload} className="cursor-pointer font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
          Réessayer
        </button>
      </section>
    );
  }
  if (data.attention.length === 0) {
    return (
      <section aria-label="Points d'attention" className={`${frame} flex items-start gap-2.5 px-4 py-3 text-xs leading-[1.125rem]`}>
        <CircleCheck className="mt-px h-4 w-4 shrink-0 text-[var(--signal-ok-text)]" aria-hidden="true" />
        <p className="text-[var(--text-secondary)]">
          <span className="font-medium text-[var(--text-primary)]">Rien à signaler.</span> Incidents, disponibilité, attente, matériel, quotas et clés : aucun ne demande d&apos;action.
        </p>
      </section>
    );
  }
  // Un reste d'une seule ligne tient dans la place du bouton qui la cacherait.
  const cut = all || data.attention.length <= VISIBLE + 1 ? data.attention.length : VISIBLE;
  return (
    <section aria-labelledby="attention-title" className={frame}>
      <h2 id="attention-title" className="border-b border-[var(--border-subtle)] px-4 py-2.5 text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">
        {data.attention.length === 1 ? "Un point demande votre attention" : `${data.attention.length} points demandent votre attention`}
      </h2>
      <ul className="divide-y divide-[var(--border-subtle)]">
        {data.attention.slice(0, cut).map((item, i) => (
          <Item key={`${item.code}:${item.title}:${i}`} item={item} />
        ))}
      </ul>
      {(all || cut < data.attention.length) && (
        <button
          type="button"
          aria-expanded={all}
          onClick={() => setAll((v) => !v)}
          className="w-full cursor-pointer border-t border-[var(--border-subtle)] px-4 py-2 text-left text-[11px] font-medium text-[var(--accent-text)] hover:bg-[var(--bg-canvas)]"
        >
          {all ? "Réduire la liste" : `Voir les ${data.attention.length - cut} autres`}
        </button>
      )}
    </section>
  );
}
