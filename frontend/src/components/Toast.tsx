import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Info, AlertTriangle, XCircle, X, Copy, Check } from "lucide-react";

export type ToastKind = "success" | "error" | "warning" | "info";

export interface ToastItem {
  id: string;
  kind: ToastKind;
  message: string;
}

interface ToastStackProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

function ToastIcon({ kind }: { kind: ToastKind }) {
  switch (kind) {
    case "success":
      return <CheckCircle2 className="w-4 h-4 text-[var(--signal-ok)] shrink-0" />;
    case "error":
      return <XCircle className="w-4 h-4 text-[var(--signal-danger)] shrink-0" />;
    case "warning":
      return <AlertTriangle className="w-4 h-4 text-[var(--signal-warn)] shrink-0" />;
    default:
      return <Info className="w-4 h-4 text-[var(--signal-info)] shrink-0" />;
  }
}

const AUTO_DISMISS_MS = 5000;

// error et warning restent jusqu'à fermeture manuelle (diagnostic à conserver).
const isSticky = (kind: ToastKind) => kind === "error" || kind === "warning";

function ToastRow({ toast: t, onDismiss }: { toast: ToastItem; onDismiss: (id: string) => void }) {
  const [hovered, setHovered] = useState(false);
  const [copied, setCopied] = useState(false);
  const remaining = useRef(AUTO_DISMISS_MS);

  // Minuteur en pause au survol : on retient le temps restant.
  useEffect(() => {
    if (isSticky(t.kind) || hovered) return;
    const startedAt = Date.now();
    const timer = window.setTimeout(() => onDismiss(t.id), remaining.current);
    return () => {
      window.clearTimeout(timer);
      remaining.current = Math.max(0, remaining.current - (Date.now() - startedAt));
    };
  }, [hovered, t.id, t.kind, onDismiss]);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const copy = () => {
    // Échec silencieux si l'API presse-papiers est indisponible.
    try {
      void navigator.clipboard?.writeText(t.message).then(
        () => setCopied(true),
        () => undefined,
      );
    } catch {
      /* indisponible (contexte non sécurisé) */
    }
  };

  return (
    <div
      role={t.kind === "error" ? "alert" : undefined}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className="pointer-events-auto flex items-start gap-2.5 px-3.5 py-2.5 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] text-[var(--text-primary)] eva-shadow-float text-xs"
    >
      <div className="pt-0.5">
        <ToastIcon kind={t.kind} />
      </div>
      <span className="flex-1 leading-relaxed break-words">{t.message}</span>
      {t.kind === "error" && (
        <button
          type="button"
          onClick={copy}
          aria-label="Copier le message d'erreur"
          className="flex items-center gap-1 px-1 py-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer shrink-0"
        >
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          <span>{copied ? "Copié" : "Copier"}</span>
        </button>
      )}
      <button
        type="button"
        onClick={() => onDismiss(t.id)}
        aria-label="Fermer la notification"
        className="p-0.5 text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer shrink-0"
      >
        <X className="w-3.5 h-3.5" />
      </button>
    </div>
  );
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  if (toasts.length === 0) return null;
  return (
    <div
      className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm w-full pointer-events-none"
      aria-live="polite"
    >
      {toasts.map((t) => (
        <ToastRow key={t.id} toast={t} onDismiss={onDismiss} />
      ))}
    </div>
  );
}
