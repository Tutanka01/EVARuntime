import { useState, type FormEvent } from "react";
import { ShieldCheck, Lock, Eye, EyeOff, ArrowRight, Cpu, AlertCircle } from "lucide-react";
import { api, ApiError, setStoredToken } from "../lib/api";
import type { GatewayStatus } from "../types/api";

interface AuthGateProps {
  onAuthenticated: (initialStatus: GatewayStatus) => void;
  sessionExpired?: boolean;
}

export function AuthGate({ onAuthenticated, sessionExpired = false }: AuthGateProps) {
  const [secret, setSecret] = useState("");
  const [reveal, setReveal] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(
    sessionExpired ? "Session verrouillée ou expirée. Veuillez vous reconnecter." : null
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
    <div className="min-h-screen flex items-center justify-center p-6 bg-slate-50 dark:bg-[#090d16]">
      <div className="w-full max-w-md">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] shadow-2xl overflow-hidden">
          <div className="px-7 pt-7 pb-6 border-b border-slate-200/80 dark:border-slate-800/80">
            <div className="flex items-center gap-3 mb-4">
              <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center text-white shadow-lg shadow-cyan-500/20">
                <Cpu className="w-5 h-5" />
              </div>
              <div>
                <h1 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">
                  EVARuntime
                </h1>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Console d&apos;administration &amp; Télémétrie GPU
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400 bg-slate-100/80 dark:bg-slate-900/70 border border-slate-200/70 dark:border-slate-800 rounded-lg px-3 py-2">
              <ShieldCheck className="w-4 h-4 text-emerald-500 shrink-0" />
              <span>
                Jeton stocké uniquement en <code className="font-mono">sessionStorage</code> —
                aucun appel externe (CSP stricte).
              </span>
            </div>
          </div>

          <form onSubmit={handleSubmit} className="p-7 space-y-5">
            <div>
              <label
                htmlFor="eva-admin-secret"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400 mb-2"
              >
                ADMIN_SECRET
              </label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none text-slate-400">
                  <Lock className="w-4 h-4" />
                </div>
                <input
                  id="eva-admin-secret"
                  type={reveal ? "text" : "password"}
                  autoComplete="current-password"
                  autoFocus
                  value={secret}
                  onChange={(e) => setSecret(e.target.value)}
                  placeholder="Collez votre ADMIN_SECRET…"
                  className="w-full pl-10 pr-10 py-2.5 text-sm font-mono rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900/90 text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-cyan-500/50 focus:border-cyan-500 transition"
                />
                <button
                  type="button"
                  onClick={() => setReveal((r) => !r)}
                  aria-label={reveal ? "Masquer le secret" : "Afficher le secret"}
                  className="absolute inset-y-0 right-0 pr-3 flex items-center text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 cursor-pointer"
                >
                  {reveal ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
            </div>

            {error && (
              <div className="flex items-start gap-2.5 p-3 rounded-xl border border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300 text-xs">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl text-sm font-semibold bg-cyan-600 hover:bg-cyan-500 text-white shadow-sm shadow-cyan-500/20 transition cursor-pointer disabled:opacity-60"
            >
              {loading ? (
                <span>Vérification auprès de la gateway…</span>
              ) : (
                <>
                  <span>Déverrouiller la console</span>
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>
          </form>
        </div>

        <p className="text-center text-[11px] text-slate-500 dark:text-slate-500 mt-4">
          Passerelle d&apos;inférence souveraine • Accès restreint opérateurs
        </p>
      </div>
    </div>
  );
}
