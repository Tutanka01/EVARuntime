import type { ReactNode } from "react";
import { Inbox, RotateCw, TriangleAlert } from "lucide-react";
import { Button } from "./Button";

interface ViewNoticeProps {
  title: string;
  detail: ReactNode;
  /** Réessayer : présent, le panneau annonce un échec. */
  onRetry?: () => void;
  actions?: ReactNode;
}

/** Une vue sans rien à montrer le dit une fois, au lieu de répéter le même vide dans chaque carte. */
export function ViewNotice({ title, detail, onRetry, actions }: ViewNoticeProps) {
  const Icon = onRetry ? TriangleAlert : Inbox;
  return (
    <section
      role={onRetry ? "alert" : undefined}
      className="flex flex-col items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-6 py-14 text-center"
    >
      <Icon className={`h-5 w-5 ${onRetry ? "text-[var(--signal-danger-text)]" : "text-[var(--text-faint)]"}`} aria-hidden="true" />
      <h2 className="text-sm font-semibold text-[var(--text-primary)]">{title}</h2>
      <p className="max-w-md text-xs leading-relaxed break-words text-[var(--text-secondary)]">{detail}</p>
      <div className="mt-1 flex flex-wrap justify-center gap-2">
        {onRetry && (
          <Button size="xs" onClick={onRetry}>
            <RotateCw className="h-3 w-3" aria-hidden="true" />
            Réessayer
          </Button>
        )}
        {actions}
      </div>
    </section>
  );
}
