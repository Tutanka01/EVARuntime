import type { ReactNode } from "react";
import { AlertTriangle, ArrowRight, CheckCircle2, CircleAlert, Info } from "lucide-react";
import { Button } from "../../components/Button";
import type { Finding, FindingAction } from "./diagnosis";
import type { UserTab } from "../../lib/userUsage";

/** Gestes que la fiche délègue à la vue Utilisateurs, et passage d'un onglet à l'autre. */
export interface UserActions {
  onEdit: () => void;
  onOpenKeys: () => void;
  tabHref: (tab: UserTab, extra?: Record<string, string>) => string;
}

export function Card({
  title,
  subtitle,
  aside,
  className = "",
  flush = false,
  children,
}: {
  title: string;
  subtitle?: ReactNode;
  aside?: ReactNode;
  className?: string;
  /** Contenu bord à bord (tableau, liste). */
  flush?: boolean;
  children: ReactNode;
}) {
  return (
    <section className={`flex min-w-0 flex-col rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] ${className}`}>
      <header className="flex flex-wrap items-start justify-between gap-x-3 gap-y-2 px-4 pt-3.5">
        <div className="min-w-0 flex-1 basis-44">
          <h3 className="text-[13px] leading-5 font-semibold tracking-tight text-[var(--text-primary)]">{title}</h3>
          {subtitle && <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">{subtitle}</p>}
        </div>
        {aside}
      </header>
      <div className={`flex flex-1 flex-col ${flush ? "pt-3" : "px-4 pt-3 pb-4"}`}>{children}</div>
    </section>
  );
}

const TONE = {
  danger: { icon: CircleAlert, mark: "text-[var(--signal-danger-text)]", word: "Critique" },
  warn: { icon: AlertTriangle, mark: "text-[var(--signal-warn-text)]", word: "À surveiller" },
  info: { icon: Info, mark: "text-[var(--signal-info-text)]", word: "À savoir" },
  ok: { icon: CheckCircle2, mark: "text-[var(--signal-ok-text)]", word: "En ordre" },
  neutral: { icon: Info, mark: "text-[var(--text-muted)]", word: "Information" },
  accent: { icon: Info, mark: "text-[var(--accent-text)]", word: "Information" },
} as const;

const LINK =
  "inline-flex h-7 shrink-0 items-center gap-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 text-[11px] font-medium whitespace-nowrap text-[var(--text-primary)] transition-colors hover:bg-[var(--bg-subtle)]";

export function ActionLink({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} className={LINK}>
      {children}
      <ArrowRight className="h-3 w-3" aria-hidden="true" />
    </a>
  );
}

function FindingButton({ action, actions }: { action: FindingAction; actions: UserActions }) {
  if (action.kind === "tab") return <ActionLink href={actions.tabHref(action.tab)}>{action.label}</ActionLink>;
  return (
    <Button size="xs" onClick={action.kind === "edit" ? actions.onEdit : actions.onOpenKeys}>
      {action.label}
    </Button>
  );
}

/** Constats classés du plus urgent au plus anodin, chacun avec son geste. */
export function FindingList({ findings, actions }: { findings: readonly Finding[]; actions: UserActions }) {
  return (
    <ul className="divide-y divide-[var(--border-subtle)] rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]" aria-label="Ce qu'il faut savoir sur ce compte">
      {findings.map((f) => {
        const { icon: Icon, mark, word } = TONE[f.tone];
        return (
          <li key={f.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
            <div className="flex min-w-0 flex-1 basis-64 items-start gap-2.5">
              <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${mark}`} aria-hidden="true" />
              <div className="min-w-0">
                <p className="text-xs font-semibold text-[var(--text-primary)]">
                  <span className="sr-only">{word} : </span>
                  {f.title}
                </p>
                <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">{f.detail}</p>
              </div>
            </div>
            {f.action && (
              <div className="ml-6.5 sm:ml-0">
                <FindingButton action={f.action} actions={actions} />
              </div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/** Conclusion d'un onglet, avant ses preuves. */
export function Headline({ tone, title, detail, aside }: { tone: keyof typeof TONE; title: string; detail: ReactNode; aside?: ReactNode }) {
  const { icon: Icon, mark, word } = TONE[tone];
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
      <div className="flex min-w-0 flex-1 basis-72 items-start gap-2.5">
        <Icon className={`mt-0.5 h-4.5 w-4.5 shrink-0 ${mark}`} aria-hidden="true" />
        <div className="min-w-0">
          <h2 className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
            <span className="sr-only">{word} : </span>
            {title}
          </h2>
          <p className="mt-0.5 max-w-3xl text-xs leading-relaxed text-[var(--text-secondary)]">{detail}</p>
        </div>
      </div>
      {aside}
    </div>
  );
}

export const TD = "px-4 py-2 align-top";
export const TD_NUM = "px-4 py-2 text-right align-top tabular-nums whitespace-nowrap";

export interface Column {
  label: string;
  right?: boolean;
}

export function DataTable({ columns, caption, children }: { columns: readonly Column[]; caption: string; children: ReactNode }) {
  return (
    <div className="relative overflow-x-auto">
      <table className="w-full text-xs">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
            {columns.map((c) => (
              <th key={c.label} scope="col" className={`px-4 pb-2 font-medium whitespace-nowrap ${c.right ? "text-right" : "text-left"}`}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)]">{children}</tbody>
      </table>
    </div>
  );
}

/** Nombre qui n'attire l'œil que s'il n'est pas nul. */
export function Count({ value, format }: { value: number; format: (n: number) => string }) {
  return <span className={value > 0 ? "text-[var(--signal-warn-text)]" : "text-[var(--text-faint)]"}>{format(value)}</span>;
}
