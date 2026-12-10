import { useCallback, useEffect, useState } from "react";
import {
  api,
  clearStoredToken,
  getStoredToken,
  setAuthExpiredListener,
} from "./lib/api";
import type { GatewayStatus } from "./types/api";
import { AuthGate } from "./components/AuthGate";
import { Layout, type RouteId } from "./components/Layout";
import { ToastStack, type ToastItem, type ToastKind } from "./components/Toast";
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
  const raw = window.location.hash.replace(/^#\/?/, "").split("?")[0] ?? "";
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
  return "dark";
}

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(loadInitialTheme);
  const [route, setRoute] = useState<RouteId>(parseHashRoute);
  const [authed, setAuthed] = useState(false);
  const [checkingSession, setCheckingSession] = useState(true);
  const [sessionExpired, setSessionExpired] = useState(false);
  const [status, setStatus] = useState<GatewayStatus | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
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

  const navigate = useCallback((next: RouteId) => {
    window.location.hash = `#/${next}`;
    setRoute(next);
  }, []);

  const notify = useCallback((kind: ToastKind, message: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 5000);
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  // Auth expiration hook
  useEffect(() => {
    setAuthExpiredListener(() => {
      setAuthed(false);
      setStatus(null);
      setSessionExpired(true);
    });
    return () => setAuthExpiredListener(null);
  }, []);

  // Resume sessionStorage token on mount
  useEffect(() => {
    const existing = getStoredToken();
    if (!existing) {
      setCheckingSession(false);
      return;
    }
    api
      .verifyToken(existing)
      .then((st) => {
        setStatus(st);
        setAuthed(true);
      })
      .catch(() => {
        clearStoredToken();
        setAuthed(false);
      })
      .finally(() => setCheckingSession(false));
  }, []);

  const refreshStatus = useCallback(() => {
    setRefreshing(true);
    api
      .getStatus()
      .then((st) => {
        setStatus(st);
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
          .then((st) => setStatus(st))
          .catch(() => {});
      }
    }, 15000);
    return () => window.clearInterval(timer);
  }, [authed]);

  function handleLock() {
    clearStoredToken();
    setAuthed(false);
    setStatus(null);
    setSessionExpired(false);
  }

  if (checkingSession) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50 dark:bg-[#090d16] text-xs text-slate-500 font-mono">
        Initialisation EVARuntime…
      </div>
    );
  }

  if (!authed) {
    return (
      <AuthGate
        sessionExpired={sessionExpired}
        onAuthenticated={(initialStatus) => {
          setStatus(initialStatus);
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
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        onLock={handleLock}
        onRefresh={refreshStatus}
        refreshing={refreshing}
        status={status}
      >
        {route === "overview" && (
          <OverviewView
            status={status}
            theme={theme}
            refreshTick={refreshTick}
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
          <UsersView refreshTick={refreshTick} onNotify={notify} />
        )}
        {route === "usage" && (
          <UsageView refreshTick={refreshTick} onNotify={notify} />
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

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </>
  );
}
