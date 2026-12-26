import type { ReactNode } from "react";

interface SectionHeaderProps {
  title: string;
  /** La question à laquelle répond la section. */
  description?: ReactNode;
  aside?: ReactNode;
  id?: string;
}

/** Titre d'un groupe de cartes. */
export function SectionHeader({ title, description, aside, id }: SectionHeaderProps) {
  return (
    <div id={id} className="flex scroll-mt-16 flex-wrap items-end justify-between gap-x-4 gap-y-2 pt-1">
      <div className="min-w-0">
        <h2 className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">{title}</h2>
        {description && <p className="mt-0.5 max-w-3xl text-xs leading-relaxed text-[var(--text-secondary)]">{description}</p>}
      </div>
      {aside}
    </div>
  );
}
