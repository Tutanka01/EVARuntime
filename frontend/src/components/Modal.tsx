import { useEffect, useId, useRef, type ReactNode } from "react";
import { AlertTriangle, X } from "lucide-react";
import { Button } from "./Button";

interface ModalProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  size?: "md" | "lg" | "xl";
  children: ReactNode;
  footer?: ReactNode;
  /**
   * false : ni Échap, ni clic à côté, ni croix ne ferment (action en cours,
   * secret affiché une seule fois). Seuls les boutons du pied de fenêtre restent.
   */
  dismissible?: boolean;
}

// Pile des calques ouverts (modales, tiroir, palette) : Échap ne ferme que
// celui du dessus, au lieu de toutes les fenêtres empilées d'un coup.
const layers: symbol[] = [];

/** Inscrit un calque tant que `open` ; `onEscape` n'est appelé que s'il est au sommet. */
export function useEscapeLayer(open: boolean, onEscape: () => void): void {
  const handler = useRef(onEscape);
  handler.current = onEscape;
  useEffect(() => {
    if (!open) return;
    const id = Symbol("layer");
    layers.push(id);
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || layers[layers.length - 1] !== id) return;
      e.preventDefault();
      handler.current();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      layers.splice(layers.indexOf(id), 1);
    };
  }, [open]);
}

/** Un calque (modale, tiroir) est-il ouvert ? La palette ne s'ouvre pas par-dessus. */
export function hasOpenLayer(): boolean {
  return layers.length > 0;
}

const SIZE_CLASSES: Record<"md" | "lg" | "xl", string> = {
  md: "max-w-lg",
  lg: "max-w-2xl",
  xl: "max-w-4xl",
};

export function Modal({
  open,
  onClose,
  title,
  subtitle,
  size = "md",
  children,
  footer,
  dismissible = true,
}: ModalProps) {
  const titleId = useId();
  const panel = useRef<HTMLDivElement | null>(null);
  useEscapeLayer(open, () => {
    if (dismissible) onClose();
  });

  // Focus dans la fenêtre à l'ouverture, rendu à l'élément d'origine à la fermeture.
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    const target =
      panel.current?.querySelector<HTMLElement>("[data-autofocus], input, select, textarea") ??
      panel.current;
    target?.focus({ preventScroll: true });
    return () => previous?.focus?.({ preventScroll: true });
  }, [open]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/55 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onClick={(e) => {
        if (dismissible && e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={panel}
        tabIndex={-1}
        className={`outline-none w-full ${SIZE_CLASSES[size]} max-h-[88vh] flex flex-col rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] eva-shadow-float overflow-hidden`}
      >
        <div className="flex items-start justify-between gap-4 px-5 py-4 border-b border-[var(--border-subtle)]">
          <div className="min-w-0">
            <h2
              id={titleId}
              title={title}
              className="text-sm font-semibold tracking-tight text-[var(--text-primary)] truncate"
            >
              {title}
            </h2>
            {subtitle && (
              <p className="text-xs text-[var(--text-muted)] mt-0.5 leading-snug">
                {subtitle}
              </p>
            )}
          </div>
          {dismissible && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Fermer"
              className="p-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        <div className="p-5 overflow-y-auto flex-1">{children}</div>

        {footer && (
          <div className="flex items-center justify-end gap-2 px-5 py-3 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
            {footer}
          </div>
        )}
      </div>
    </div>
  );
}

interface BusyConflictDialogProps {
  open: boolean;
  title: string;
  detail: string;
  busy?: boolean;
  onCancel: () => void;
  onRetry: () => void;
  onForce: () => void;
}

export function BusyConflictDialog({
  open,
  title,
  detail,
  busy = false,
  onCancel,
  onRetry,
  onForce,
}: BusyConflictDialogProps) {
  return (
    <Modal
      open={open}
      onClose={onCancel}
      dismissible={!busy}
      title={title}
      subtitle="Requêtes en cours sur ce modèle"
      size="md"
      footer={
        <>
          <Button variant="secondary" disabled={busy} onClick={onCancel}>
            Annuler
          </Button>
          <Button variant="primary" disabled={busy} onClick={onRetry}>
            Réessayer
          </Button>
          <Button variant="danger" disabled={busy} onClick={onForce}>
            Forcer
          </Button>
        </>
      }
    >
      <div className="flex gap-3 p-3.5 rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] text-[var(--signal-warn-text)] text-xs leading-relaxed">
        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
        <div className="space-y-1.5">
          <p className="font-medium text-[var(--text-primary)]">
            Le modèle traite encore au moins une requête active.
          </p>
          <p className="font-mono text-[11px]">{detail}</p>
          <p className="text-[var(--text-secondary)] pt-0.5">
            L&apos;option <strong className="text-[var(--text-primary)]">Forcer</strong>{" "}
            interrompt immédiatement les générations en cours en mode local (sans effet en
            mode cluster).
          </p>
        </div>
      </div>
    </Modal>
  );
}
