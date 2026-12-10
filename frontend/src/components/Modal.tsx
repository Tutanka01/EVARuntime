import { useEffect, type ReactNode } from "react";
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
}: ModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/55 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className={`w-full ${SIZE_CLASSES[size]} max-h-[88vh] flex flex-col rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] eva-shadow-float overflow-hidden`}
      >
        <div className="flex items-start justify-between gap-4 px-5 py-4 border-b border-[var(--border-subtle)]">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold tracking-tight text-[var(--text-primary)] truncate">
              {title}
            </h2>
            {subtitle && (
              <p className="text-xs text-[var(--text-muted)] mt-0.5 leading-snug">
                {subtitle}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Fermer"
            className="p-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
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
      title={title}
      subtitle="Conflit HTTP 409 — requêtes actives en cours"
      size="md"
      footer={
        <>
          <Button variant="secondary" disabled={busy} onClick={onCancel}>
            Annuler
          </Button>
          <Button variant="primary" disabled={busy} onClick={onRetry}>
            Réessayer (drain normal)
          </Button>
          <Button variant="danger" disabled={busy} onClick={onForce}>
            Forcer (?force=true)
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
