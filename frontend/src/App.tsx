import { useCallback, useEffect, useState } from "react";
import {
  api,
  ApiError,
  clearStoredToken,
  getStoredToken,
  isAuthRefusal,
  setAuthExpiredListener,
} from "./lib/api";
import { Button } from "./components/Button";
import { hasOpenLayer } from "./components/Modal";
import type { GatewayStatus } from "./types/api";
import { AuthGate } from "./components/AuthGate";
import { Layout, type RouteId } from "./components/Layout";
import { ToastStack, type ToastItem, type ToastKind } from "./components/Toast";
import { CommandPalette } from "./components/CommandPalette";
import { OverviewView } from "./views/OverviewView";
import { ModelsView } from "./views/ModelsView";
import { UsersView } from "./views/UsersView";
import { UsageView } from "./views/UsageView";
import { SystemView } from "./views/SystemView";

const THEME_STORAGE_KEY = "eva_theme";

const VALID_ROUTES: readonly RouteId[] = [
  "overview",
  "models",
  "users",
  "usage",
  "system",
] as const;

function parseHashRoute(): RouteId {
  // « #/models/<id> » : la route est le premier segment, la suite appartient à la vue.
  const raw = window.location.hash.replace(/^#\/?/, "").split("?")[0]?.split("/")[0] ?? "";
  if ((VALID_ROUTES as readonly string[]).includes(raw)) {
    return raw as RouteId;
  }
  return "overview";
}

function loadInitialTheme(): "dark" | "light" {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore
  }
  if (typeof window !== "undefined" && window.matchMedia) {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  return "light";
}

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(loadInitialTheme);
  const [route, setRoute] = useState<RouteId>(parseHashRoute);
  const [authed, setAuthed] = useState(false);
  const [checkingSession, setCheckingSession] = useState(true);
  const [sessionExpired, setSessionExpired] = useState(false);
  const [status, setStatus] = useState<GatewayStatus | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  // Battement du sondage de 15 s : seule la vue d'ensemble (métriques live) le suit.
  const [pollTick, setPollTick] = useState(0);
  // Reprise de session impossible sans que le secret soit en cause (gateway
  // redémarrée, 502 nginx…) : le secret est conservé, on propose de réessayer.
  const [resumeError, setResumeError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // Apply theme class on <html>
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  // Hash routing sync
  useEffect(() => {
    if (!window.location.hash) {
      window.location.hash = "#/overview";
    }
    const onHashChange = () => setRoute(parseHashRoute());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  // Global Cmd+K / Ctrl+K command palette shortcut
  useEffect(() => {
    if (!authed) return;
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        // Pas de palette par-dessus une modale ou un tiroir ouvert.
        setCommandOpen((prev) => (prev ? false : !hasOpenLayer()));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [authed]);

  const navigate = useCallback((next: RouteId) => {
    window.location.hash = `#/${next}`;
    setRoute(next);
  }, []);

  const notify = useCallback((kind: ToastKind, message: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    // L'auto-fermeture (success/info) est gérée par ToastStack, qui met le
    // minuteur en pause au survol ; error/warning restent jusqu'à fermeture.
    setToasts((prev) => {
      const next = [...prev, { id, kind, message }];
      if (next.length <= 4) return next;
      // Pile bornée à 4 : on retire d'abord le plus ancien toast
      // auto-fermable, sinon le plus ancien tout court.
      const victim = next.findIndex((t) => t.kind !== "error" && t.kind !== "warning");
      next.splice(victim >= 0 && victim < next.length - 1 ? victim : 0, 1);
      return next;
    });
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Auth expiration hook
  useEffect(() => {
    setAuthExpiredListener(() => {
      setAuthed(false);
      setStatus(null);
      setCommandOpen(false);
      setSessionExpired(true);
    });
    return () => setAuthExpiredListener(null);
  }, []);

  // Resume sessionStorage token on mount
  const resumeSession = useCallback(() => {
    const existing = getStoredToken();
    if (!existing) {
      setCheckingSession(false);
      return;
    }
    setCheckingSession(true);
    setResumeError(null);
    api
      .verifyToken(existing)
      .then((st) => {
        setStatus(st);
        setLastUpdated(new Date());
        setAuthed(true);
      })
      .catch((err) => {
        if (err instanceof ApiError && !isAuthRefusal(err.status, err.body)) {
          setResumeError(err.detail);
        } else if (err instanceof ApiError) {
          clearStoredToken();
        } else {
          setResumeError("Gateway injoignable.");
        }
        setAuthed(false);
      })
      .finally(() => setCheckingSession(false));
  }, []);

  useEffect(() => {
    resumeSession();
  }, [resumeSession]);

  const refreshStatus = useCallback(() => {
    setRefreshing(true);
    api
      .getStatus()
      .then((st) => {
        setStatus(st);
        setLastUpdated(new Date());
        setRefreshTick((n) => n + 1);
      })
      .catch(() => {})
      .finally(() => setRefreshing(false));
  }, []);

  // Auto-poll status every 15s when authenticated and tab is visible
  useEffect(() => {
    if (!authed) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        api
          .getStatus()
          .then((st) => {
            setStatus(st);
            setLastUpdated(new Date());
            setPollTick((n) => n + 1);
          })
          .catch(() => {});
      }
    }, 15000);
    return () => window.clearInterval(timer);
  }, [authed]);

  const toggleTheme = useCallback(() => {
    setTheme((t) => (t === "dark" ? "light" : "dark"));
  }, []);

  const handleLock = useCallback(() => {
    clearStoredToken();
    setAuthed(false);
    setStatus(null);
    setCommandOpen(false);
    setSessionExpired(false);
    setResumeError(null);
    setToasts([]);
  }, []);

  if (checkingSession) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[var(--bg-canvas)] text-xs text-[var(--text-muted)] font-mono">
        Initialisation EVARuntime…
      </div>
    );
  }

  if (!authed && resumeError) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[var(--bg-canvas)] p-6">
        <div className="max-w-sm w-full rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-5 space-y-3">
          <h1 className="text-sm font-semibold text-[var(--text-primary)]">Gateway injoignable</h1>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
            La session est conservée, mais la gateway ne répond pas pour l&apos;instant (redémarrage en
            cours ?).
          </p>
          <p className="text-[11px] font-mono text-[var(--text-muted)] break-words">{resumeError}</p>
          <div className="flex justify-end gap-2 pt-1">
            <Button variant="secondary" size="sm" onClick={handleLock}>
              Changer de secret
            </Button>
            <Button variant="primary" size="sm" onClick={resumeSession}>
              Réessayer
            </Button>
          </div>
        </div>
      </div>
    );
  }

  if (!authed) {
    return (
      <AuthGate
        sessionExpired={sessionExpired}
        theme={theme}
        onToggleTheme={toggleTheme}
        onAuthenticated={(initialStatus) => {
          setStatus(initialStatus);
          setLastUpdated(new Date());
          setSessionExpired(false);
          setAuthed(true);
          setRefreshTick((n) => n + 1);
        }}
      />
    );
  }

  return (
    <>
      <Layout
        route={route}
        onNavigate={navigate}
        theme={theme}
        onToggleTheme={toggleTheme}
        onLock={handleLock}
        onRefresh={refreshStatus}
        onOpenCommand={() => setCommandOpen(true)}
        refreshing={refreshing}
        lastUpdated={lastUpdated}
        status={status}
      >
        {route === "overview" && (
          <OverviewView
            status={status}
            theme={theme}
            refreshTick={refreshTick + pollTick}
            onNavigateModels={() => navigate("models")}
          />
        )}
        {route === "models" && (
          <ModelsView
            status={status}
            refreshTick={refreshTick}
            onRefreshStatus={refreshStatus}
            onNotify={notify}
          />
        )}
        {route === "users" && (
          <UsersView theme={theme} refreshTick={refreshTick} onNotify={notify} />
        )}
        {route === "usage" && (
          <UsageView theme={theme} refreshTick={refreshTick} onNotify={notify} />
        )}
        {route === "system" && (
          <SystemView
            status={status}
            refreshTick={refreshTick}
            onRefreshStatus={refreshStatus}
            onNotify={notify}
          />
        )}
      </Layout>

      <CommandPalette
        open={commandOpen}
        onClose={() => setCommandOpen(false)}
        onNavigate={navigate}
        onRefresh={refreshStatus}
        onToggleTheme={toggleTheme}
        onLock={handleLock}
        theme={theme}
        status={status}
      />

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </>
  );
}
