import { CheckCircle2, Info, AlertTriangle, XCircle, X } from "lucide-react";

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

const KIND_STYLE: Record<ToastKind, string> = {
  success:
    "border-emerald-500/30 bg-emerald-50 text-emerald-900 dark:bg-emerald-950/90 dark:text-emerald-100",
  error:
    "border-rose-500/30 bg-rose-50 text-rose-900 dark:bg-rose-950/90 dark:text-rose-100",
  warning:
    "border-amber-500/30 bg-amber-50 text-amber-900 dark:bg-amber-950/90 dark:text-amber-100",
  info: "border-cyan-500/30 bg-cyan-50 text-cyan-900 dark:bg-cyan-950/90 dark:text-cyan-100",
};

function ToastIcon({ kind }: { kind: ToastKind }) {
  switch (kind) {
    case "success":
      return <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />;
    case "error":
      return <XCircle className="w-4 h-4 text-rose-500 shrink-0" />;
    case "warning":
      return <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />;
    default:
      return <Info className="w-4 h-4 text-cyan-500 shrink-0" />;
  }
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  if (toasts.length === 0) return null;
  return (
    <div
      className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-md w-full pointer-events-none"
      aria-live="polite"
    >
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`pointer-events-auto flex items-start gap-2.5 px-4 py-3 rounded-xl border shadow-lg text-xs font-medium backdrop-blur-sm ${KIND_STYLE[t.kind]}`}
        >
          <ToastIcon kind={t.kind} />
          <span className="flex-1 leading-relaxed break-words">{t.message}</span>
          <button
            type="button"
            onClick={() => onDismiss(t.id)}
            aria-label="Fermer la notification"
            className="opacity-70 hover:opacity-100 cursor-pointer shrink-0"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
}
