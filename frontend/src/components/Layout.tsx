import { useState, type ReactNode } from "react";
import {
  Activity,
  Cpu,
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
} from "lucide-react";
import type { GatewayStatus } from "../types/api";
import { formatGb } from "../lib/format";

export type RouteId = "overview" | "models" | "users" | "usage" | "system";

interface NavItem {
  id: RouteId;
  label: string;
  icon: typeof Activity;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Vue d'ensemble", icon: Activity },
  { id: "models", label: "Modèles & Tuning", icon: Layers },
  { id: "users", label: "Utilisateurs & Clés", icon: Users },
  { id: "usage", label: "Usage & Exports", icon: BarChart3 },
  { id: "system", label: "Système & Cluster", icon: Server },
];

interface LayoutProps {
  route: RouteId;
  onNavigate: (r: RouteId) => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  onLock: () => void;
  onRefresh: () => void;
  refreshing: boolean;
  status: GatewayStatus | null;
  children: ReactNode;
}

export function Layout({
  route,
  onNavigate,
  theme,
  onToggleTheme,
  onLock,
  onRefresh,
  refreshing,
  status,
  children,
}: LayoutProps) {
  const [collapsed, setCollapsed] = useState(false);

  const budget = status?.vram_budget;
  const isCluster = budget?.nodes !== null && budget?.nodes !== undefined;
  const netBudget = budget?.budget_net_gb ?? budget?.total_gb ?? 0;
  const usedGb = budget?.used_gb ?? 0;
  const vramPct = netBudget > 0 ? Math.min(100, (usedGb / netBudget) * 100) : 0;
  const readyCount = status?.models.filter((m) => m.state === "ready").length ?? 0;
  const totalModels = status?.models.length ?? 0;

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-[#090d16] text-slate-900 dark:text-slate-100">
      {/* Sidebar */}
      <aside
        className={`sticky top-0 h-screen shrink-0 flex flex-col border-r border-slate-200 dark:border-slate-800/90 bg-white dark:bg-[#0c1220] transition-all duration-200 ${
          collapsed ? "w-16" : "w-60"
        }`}
      >
        {/* Brand */}
        <div className="h-14 flex items-center justify-between px-3.5 border-b border-slate-200 dark:border-slate-800/90">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center text-white shrink-0 shadow-sm shadow-cyan-500/20">
              <Cpu className="w-4 h-4" />
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <div className="text-sm font-bold tracking-tight truncate">
                  EVARuntime
                </div>
                <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400 truncate">
                  Mission Control
                </div>
              </div>
            )}
          </div>
          {!collapsed && (
            <button
              type="button"
              onClick={() => setCollapsed(true)}
              title="Réduire la barre latérale"
              className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              <PanelLeftClose className="w-4 h-4" />
            </button>
          )}
        </div>

        {/* Navigation */}
        <nav className="flex-1 p-2.5 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = route === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                title={collapsed ? item.label : undefined}
                className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-xs font-medium transition-colors cursor-pointer ${
                  active
                    ? "bg-cyan-500/12 text-cyan-700 dark:bg-cyan-500/15 dark:text-cyan-300 border border-cyan-500/25"
                    : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 hover:bg-slate-100/80 dark:hover:bg-slate-800/60 border border-transparent"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        {/* Bottom sidebar toggle / mode */}
        <div className="p-2.5 border-t border-slate-200 dark:border-slate-800/90 space-y-2">
          {collapsed ? (
            <button
              type="button"
              onClick={() => setCollapsed(false)}
              title="Déplier la barre latérale"
              className="w-full flex items-center justify-center p-2 rounded-xl text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
            >
              <PanelLeftOpen className="w-4 h-4" />
            </button>
          ) : (
            <div className="px-3 py-2 rounded-xl bg-slate-100/70 dark:bg-slate-900/70 border border-slate-200/70 dark:border-slate-800 text-[11px] space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-slate-500 dark:text-slate-400">Mode</span>
                <span className="font-mono font-semibold text-cyan-700 dark:text-cyan-300">
                  {isCluster
                    ? `cluster (${budget?.nodes_online ?? 0}/${budget?.nodes ?? 0})`
                    : "local"}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-500 dark:text-slate-400">Modèles</span>
                <span className="font-mono tabular-nums">
                  {readyCount}/{totalModels} prêts
                </span>
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Status Bar */}
        <header className="sticky top-0 z-30 h-14 flex items-center justify-between gap-4 px-6 border-b border-slate-200 dark:border-slate-800/90 bg-white/90 dark:bg-[#0c1220]/90 backdrop-blur-md">
          <div className="flex items-center gap-3 min-w-0">
            <h1 className="text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
              {NAV_ITEMS.find((n) => n.id === route)?.label}
            </h1>
            {budget && (
              <div className="hidden sm:flex items-center gap-2 px-2.5 py-1 rounded-full border border-slate-200 dark:border-slate-800 bg-slate-100/70 dark:bg-slate-900/80 text-[11px] font-mono tabular-nums">
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    vramPct > 90
                      ? "bg-rose-500"
                      : vramPct > 75
                        ? "bg-amber-500"
                        : "bg-emerald-500"
                  }`}
                />
                <span className="text-slate-500 dark:text-slate-400">VRAM</span>
                <span className="font-semibold text-slate-800 dark:text-slate-200">
                  {formatGb(usedGb)} / {formatGb(netBudget)}
                </span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onRefresh}
              disabled={refreshing}
              title="Actualiser les données"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer disabled:opacity-50"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${refreshing ? "animate-spin" : ""}`}
              />
              <span className="hidden md:inline">Actualiser</span>
            </button>

            <button
              type="button"
              onClick={onToggleTheme}
              title={theme === "dark" ? "Passer en thème clair" : "Passer en thème sombre"}
              aria-label="Changer de thème"
              className="p-2 rounded-lg border border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition cursor-pointer"
            >
              {theme === "dark" ? (
                <Sun className="w-3.5 h-3.5" />
              ) : (
                <Moon className="w-3.5 h-3.5" />
              )}
            </button>

            <button
              type="button"
              onClick={onLock}
              title="Verrouiller la console (efface le secret de la session)"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-rose-500/25 bg-rose-500/8 text-rose-700 dark:text-rose-300 hover:bg-rose-500/15 transition cursor-pointer"
            >
              <Lock className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Verrouiller</span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-[1600px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
