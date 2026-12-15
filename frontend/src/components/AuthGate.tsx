import { useState, type FormEvent } from "react";
import { Lock, Eye, EyeOff, ArrowRight, AlertCircle, Sun, Moon } from "lucide-react";
import { api, ApiError, setStoredToken } from "../lib/api";
import type { GatewayStatus } from "../types/api";
import { EvaMark } from "./EvaMark";
import { Button } from "./Button";

interface AuthGateProps {
  onAuthenticated: (initialStatus: GatewayStatus) => void;
  sessionExpired?: boolean;
  theme: "dark" | "light";
  onToggleTheme: () => void;
}

export function AuthGate({
  onAuthenticated,
  sessionExpired = false,
  theme,
  onToggleTheme,
}: AuthGateProps) {
  const [secret, setSecret] = useState("");
  const [reveal, setReveal] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(
    sessionExpired
      ? "Session verrouillée ou expirée. Veuillez saisir ADMIN_SECRET pour continuer."
      : null
  );

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = secret.trim();
    if (!trimmed) {
      setError("Veuillez saisir le secret d'administration (ADMIN_SECRET).");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const status = await api.verifyToken(trimmed);
      setStoredToken(trimmed);
      setSecret("");
      onAuthenticated(status);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 401 || err.status === 403) {
          setError("Secret administrateur invalide ou refusé par la gateway.");
        } else if (err.status === 503) {
          setError(err.detail || "Routes admin désactivées côté serveur.");
        } else {
          setError(err.detail);
        }
      } else {
        setError("Impossible de joindre la gateway EVARuntime.");
      }
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen eva-dot-grid flex flex-col justify-between p-6">
      {/* Top minimal bar */}
      <div className="flex items-center justify-between max-w-5xl w-full mx-auto">
        <div className="flex items-center gap-2">
          <EvaMark className="w-5 h-5" />
          <span className="text-xs font-semibold tracking-tight text-[var(--text-primary)]">
            EVARuntime
          </span>
        </div>
        <button
          type="button"
          onClick={onToggleTheme}
          aria-label="Changer de thème"
          title={theme === "dark" ? "Passer en thème clair" : "Passer en thème sombre"}
          className="h-7 w-7 inline-flex items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer"
        >
          {theme === "dark" ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
        </button>
      </div>

      {/* Centered auth panel */}
      <div className="w-full max-w-[380px] mx-auto my-auto py-8">
        <div className="rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] eva-shadow-float overflow-hidden">
          <div className="px-6 pt-6 pb-5 border-b border-[var(--border-subtle)]">
            <div className="flex items-center gap-2.5 mb-2">
              <EvaMark className="w-7 h-7 shrink-0" />
              <div>
                <h1 className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
                  Console d&apos;administration
                </h1>
                <p className="text-[11px] text-[var(--text-muted)]">
                  Passerelle d&apos;inférence locale &amp; souveraine
                </p>
              </div>
            </div>
          </div>

          <form onSubmit={handleSubmit} className="p-6 space-y-4">
            <div>
              <label
                htmlFor="eva-admin-secret"
                className="block text-[11px] font-medium text-[var(--text-secondary)] mb-1.5"
              >
                Secret administrateur (<code className="font-mono">ADMIN_SECRET</code>)
              </label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-2.5 flex items-center pointer-events-none text-[var(--text-muted)]">
                  <Lock className="w-3.5 h-3.5" />
                </div>
                <input
                  id="eva-admin-secret"
                  type={reveal ? "text" : "password"}
                  autoComplete="current-password"
                  autoFocus
                  value={secret}
                  onChange={(e) => setSecret(e.target.value)}
                  placeholder="Collez votre ADMIN_SECRET…"
                  className="w-full h-9 pl-8 pr-9 text-xs font-mono rounded-md border border-[var(--border-strong)] bg-[var(--bg-canvas)] text-[var(--text-primary)] placeholder:text-[var(--text-faint)] focus:border-[var(--border-focus)] focus:outline-none transition-colors"
                />
                <button
                  type="button"
                  onClick={() => setReveal((r) => !r)}
                  aria-label={reveal ? "Masquer le secret" : "Afficher le secret"}
                  className="absolute inset-y-0 right-0 pr-2.5 flex items-center text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
                >
                  {reveal ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                </button>
              </div>
            </div>

            {error && (
              <div className="flex items-start gap-2 p-2.5 rounded-md border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] text-[var(--signal-danger-text)] text-xs leading-snug">
                <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}

            <Button
              type="submit"
              variant="primary"
              size="md"
              disabled={loading}
              className="w-full"
            >
              {loading ? (
                <span>Vérification…</span>
              ) : (
                <>
                  <span>Accéder à la console</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </>
              )}
            </Button>
          </form>

          <div className="px-6 py-3 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] text-[var(--text-muted)] flex items-center justify-between gap-2">
            <span>Session mémoire navigateur uniquement</span>
            <span className="font-mono text-[10px]">CSP strict</span>
          </div>
        </div>
      </div>

      {/* Bottom subtle footer */}
      <div className="text-center text-[11px] text-[var(--text-muted)]">
        Accès opérateur • Zéro dépendance externe
      </div>
    </div>
  );
}
