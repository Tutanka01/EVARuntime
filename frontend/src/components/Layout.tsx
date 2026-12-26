import { useEffect, useState, type ReactNode } from "react";
import {
  Activity,
  Blocks,
  Gauge,
  LayoutDashboard,
  ShieldCheck,
  Users,
  BarChart3,
  Server,
  Sun,
  Moon,
  Lock,
  RefreshCw,
  PanelLeftClose,
  PanelLeftOpen,
  Layers,
  Search,
  Menu,
  X,
} from "lucide-react";
import type { GatewayStatus } from "../types/api";
import { formatGb } from "../lib/format";
import { routeHref, useHash, type RouteId } from "../lib/urlState";
import { EvaMark } from "./EvaMark";
import { ProgressBar } from "./ProgressBar";

interface NavItem {
  id: RouteId;
  label: string;
  icon: typeof Activity;
}

/** Du constat à la cause : piloter, analyser, puis agir. */
const NAV_SECTIONS: { heading: string; items: NavItem[] }[] = [
  {
    heading: "Pilotage",
    items: [
      { id: "overview", label: "Vue d'ensemble", icon: LayoutDashboard },
      { id: "live", label: "Direct", icon: Activity },
    ],
  },
  {
    heading: "Analyse",
    items: [
      { id: "performance", label: "Performance", icon: Gauge },
      { id: "capacity", label: "Capacité", icon: Blocks },
      { id: "reliability", label: "Fiabilité", icon: ShieldCheck },
      { id: "usage", label: "Trafic & requêtes", icon: BarChart3 },
    ],
  },
  {
    heading: "Gestion",
    items: [
      { id: "models", label: "Modèles", icon: Layers },
      { id: "users", label: "Utilisateurs & clés", icon: Users },
    ],
  },
  { heading: "Infrastructure", items: [{ id: "system", label: "Système", icon: Server }] },
];

interface LayoutProps {
  route: RouteId;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  onLock: () => void;
  onRefresh: () => void;
  onOpenCommand: () => void;
  refreshing: boolean;
  lastUpdated: Date | null;
  status: GatewayStatus | null;
  children: ReactNode;
}

function formatClock(d: Date | null): string {
  if (!d) return "—";
  return new Intl.DateTimeFormat("fr-FR", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(d);
}

export function Layout({
  route,
  theme,
  onToggleTheme,
  onLock,
  onRefresh,
  onOpenCommand,
  refreshing,
  lastUpdated,
  status,
  children,
}: LayoutProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    if (!mobileOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMobileOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mobileOpen]);

  const budget = status?.vram_budget;
  const isCluster = budget?.nodes !== null && budget?.nodes !== undefined;
  const netBudget = budget?.budget_net_gb ?? budget?.total_gb ?? 0;
  const usedGb = budget?.used_gb ?? 0;
  const vramPct = netBudget > 0 ? Math.min(100, (usedGb / netBudget) * 100) : 0;
  const readyCount = status?.models.filter((m) => m.state === "ready").length ?? 0;
  const totalModels = status?.models.length ?? 0;
  const waiters = status?.capacity_queue?.waiters ?? 0;

  const currentNav = NAV_SECTIONS.flatMap((g) => g.items).find((n) => n.id === route);
  // Les liens d'analyse portent les filtres courants : à relire quand l'URL change.
  useHash();

  const navigation = NAV_SECTIONS.map(({ heading, items }, section) => (
    <div key={heading} role="group" aria-label={heading} className="space-y-0.5">
      {collapsed ? (
        section > 0 && <div className="mx-2 my-1 border-t border-[var(--border-subtle)]" />
      ) : (
        <div className="px-2.5 pt-2 pb-1 text-[11px] font-medium text-[var(--text-muted)]">{heading}</div>
      )}
      {items.map((item) => {
        const Icon = item.icon;
        const active = route === item.id;
        return (
          <a
            key={item.id}
            href={routeHref(item.id)}
            aria-current={active ? "page" : undefined}
            aria-label={collapsed ? item.label : undefined}
            onClick={() => setMobileOpen(false)}
            title={collapsed ? item.label : undefined}
            className={`w-full flex items-center justify-between gap-2 px-2.5 h-8 rounded-md text-xs transition-colors ${
              active
                ? "bg-[var(--bg-subtle)] text-[var(--text-primary)] font-medium"
                : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
            }`}
          >
            <span className="flex items-center gap-2.5 min-w-0">
              <Icon
                className={`w-3.5 h-3.5 shrink-0 ${active ? "text-[var(--text-primary)]" : "text-[var(--text-muted)]"}`}
                aria-hidden="true"
              />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </span>
            {!collapsed && item.id === "models" && totalModels > 0 && (
              <span className="font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                {readyCount}/{totalModels}
              </span>
            )}
          </a>
        );
      })}
    </div>
  ));

  const sidebarContent = (
    <>
      {/* Brand header */}
      <div className="h-12 flex items-center justify-between px-3 border-b border-[var(--border-subtle)] shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <EvaMark className="w-5 h-5 shrink-0" />
          {!collapsed && (
            <div className="flex items-center gap-2 min-w-0">
              <span className="text-[13px] font-semibold tracking-tight text-[var(--text-primary)] truncate">
                EVARuntime
              </span>
              <span className="px-1.5 py-px rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] text-[10px] font-mono text-[var(--text-muted)]">
                {isCluster ? "cluster" : "local"}
              </span>
            </div>
          )}
        </div>
        {!collapsed && (
          <button
            type="button"
            onClick={() => setCollapsed(true)}
            title="Réduire la barre latérale"
            className="hidden lg:inline-flex p-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer"
          >
            <PanelLeftClose className="w-3.5 h-3.5" />
          </button>
        )}
      </div>

      {/* Navigation */}
      <nav aria-label="Vues de la console" className="flex-1 px-2 py-2 space-y-2 overflow-y-auto">
        {navigation}
      </nav>

      {/* Bottom VRAM & collapse */}
      <div className="p-2.5 border-t border-[var(--border-subtle)] shrink-0">
        {collapsed ? (
          <button
            type="button"
            onClick={() => setCollapsed(false)}
            title="Déplier la barre latérale"
            className="w-full h-8 inline-flex items-center justify-center rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer"
          >
            <PanelLeftOpen className="w-3.5 h-3.5" />
          </button>
        ) : (
          <div className="px-2.5 py-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] space-y-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-[var(--text-muted)]">VRAM</span>
              <span className="font-mono tabular-nums font-medium text-[var(--text-primary)]">
                {formatGb(usedGb)} / {formatGb(netBudget)}
              </span>
            </div>
            <ProgressBar
              value={vramPct}
              variant={vramPct > 90 ? "danger" : vramPct > 75 ? "warn" : "accent"}
              size="xs"
              label="VRAM utilisée"
            />
            <div className="flex items-center justify-between text-[10px] font-mono text-[var(--text-muted)]">
              <span className="inline-flex items-center gap-1.5">
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    readyCount > 0 ? "bg-[var(--signal-ok)]" : "bg-[var(--text-faint)]"
                  }`}
                />
                {readyCount > 0 ? `${readyCount} chargé(s)` : "En veille"}
              </span>
              {isCluster && (
                <span>
                  {budget?.nodes_online ?? 0}/{budget?.nodes ?? 0} nœuds
                </span>
              )}
            </div>
          </div>
        )}
      </div>
    </>
  );

  return (
    <div className="min-h-screen flex bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Desktop Sidebar */}
      <aside
        className={`hidden lg:flex sticky top-0 h-screen shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] transition-[width] duration-150 ${
          collapsed ? "w-14" : "w-56"
        }`}
      >
        {sidebarContent}
      </aside>

      {/* Mobile Drawer Sidebar */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 lg:hidden flex bg-black/50"
          onClick={(e) => {
            if (e.target === e.currentTarget) setMobileOpen(false);
          }}
        >
          <aside className="w-60 h-full flex flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] relative">
            <button
              type="button"
              autoFocus
              onClick={() => setMobileOpen(false)}
              aria-label="Fermer le menu"
              className="absolute top-2.5 right-2.5 p-1 rounded-md text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-30 h-12 flex items-center justify-between gap-3 px-4 lg:px-6 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Ouvrir la navigation"
              className="lg:hidden p-1.5 rounded-md text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] cursor-pointer"
            >
              <Menu className="w-4 h-4" />
            </button>

            <h1 className="text-[13px] font-semibold tracking-tight text-[var(--text-primary)] truncate">
              {currentNav?.label}
            </h1>

            {waiters > 0 && (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[5px] border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] text-[var(--signal-warn-text)] text-[11px] font-mono tabular-nums">
                <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-warn)] animate-pulse" />
                Queue: {waiters}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {/* Command palette trigger */}
            <button
              type="button"
              onClick={onOpenCommand}
              title="Palette de commandes (⌘K / Ctrl+K)"
              className="hidden sm:inline-flex items-center gap-2 h-7 px-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-colors cursor-pointer text-xs"
            >
              <Search className="w-3 h-3" />
              <span className="text-[11px]">Rechercher…</span>
              <kbd className="eva-kbd">⌘K</kbd>
            </button>

            {/* Updated timestamp + Refresh */}
            <button
              type="button"
              onClick={onRefresh}
              disabled={refreshing}
              title="Actualiser les données"
              className="inline-flex items-center gap-1.5 h-7 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer disabled:opacity-50 text-[11px]"
            >
              <RefreshCw className={`w-3 h-3 ${refreshing ? "animate-spin" : ""}`} />
              <span className="hidden md:inline font-mono tabular-nums text-[var(--text-muted)]">
                {formatClock(lastUpdated)}
              </span>
            </button>

            {/* Theme toggle */}
            <button
              type="button"
              onClick={onToggleTheme}
              title={theme === "dark" ? "Passer en thème clair" : "Passer en thème sombre"}
              aria-label="Changer de thème"
              className="h-7 w-7 inline-flex items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors cursor-pointer"
            >
              {theme === "dark" ? (
                <Sun className="w-3.5 h-3.5" />
              ) : (
                <Moon className="w-3.5 h-3.5" />
              )}
            </button>

            {/* Lock */}
            <button
              type="button"
              onClick={onLock}
              title="Verrouiller la console (efface ADMIN_SECRET de la session)"
              className="inline-flex items-center gap-1.5 h-7 px-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--signal-danger-text)] hover:border-[var(--signal-danger-border)] hover:bg-[var(--signal-danger-soft)] transition-colors cursor-pointer text-[11px] font-medium"
            >
              <Lock className="w-3 h-3" />
              <span className="hidden sm:inline">Verrouiller</span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
