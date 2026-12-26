import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Blocks,
  CornerDownLeft,
  Gauge,
  Layers,
  LayoutDashboard,
  Lock,
  Moon,
  RefreshCw,
  Search,
  Server,
  ShieldCheck,
  Sun,
  Users,
} from "lucide-react";
import { api } from "../lib/api";
import { userHref } from "../lib/userUsage";
import type { GatewayStatus, UserRecord } from "../types/api";
import type { RouteId } from "../lib/urlState";
import { ModelStateBadge } from "./Badge";
import { formatGb } from "../lib/format";
import { useEscapeLayer } from "./Modal";

interface CommandItem {
  id: string;
  group: "Navigation" | "Modèles" | "Utilisateurs" | "Actions";
  label: string;
  hint?: string;
  /** Mots cherchés mais non affichés. */
  keywords?: string;
  badge?: string;
  icon: typeof Activity;
  onSelect: () => void;
}

type NavigationItem = Pick<CommandItem, "label" | "hint" | "keywords" | "icon"> & { route: RouteId };

const NAVIGATION: NavigationItem[] = [
  { route: "overview", label: "Vue d'ensemble", hint: "Ce qui va, ce qui demande attention", keywords: "accueil kpi alerte", icon: LayoutDashboard },
  { route: "live", label: "Direct", hint: "Slots, débit, GPU et mémoire à l'instant", keywords: "live temps réel télémétrie température puissance", icon: Activity },
  { route: "performance", label: "Performance", hint: "Premier token, vitesse, cache, attente", keywords: "latence ttft lenteur tokens seconde p95", icon: Gauge },
  { route: "capacity", label: "Capacité", hint: "Simultanéité, saturation des slots, contexte", keywords: "concurrence charge file chargement", icon: Blocks },
  { route: "reliability", label: "Fiabilité", hint: "Erreurs, refus, abandons, crashs", keywords: "disponibilité 429 500 panne éviction", icon: ShieldCheck },
  { route: "usage", label: "Trafic & requêtes", hint: "Volumes, journal des requêtes, export CSV", keywords: "usage tokens logs", icon: BarChart3 },
  { route: "models", label: "Modèles", hint: "Registre, réglages, benchmark", keywords: "gguf tuning vram", icon: Layers },
  { route: "users", label: "Utilisateurs & clés", hint: "Comptes, quotas, clés API", keywords: "rgpd accès", icon: Users },
  { route: "system", label: "Système", hint: "GPU, santé, runtime, nœuds", keywords: "cluster ready llama.cpp stockage", icon: Server },
];

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (r: RouteId) => void;
  onRefresh: () => void;
  onToggleTheme: () => void;
  onLock: () => void;
  theme: "dark" | "light";
  status: GatewayStatus | null;
}

export function CommandPalette({
  open,
  onClose,
  onNavigate,
  onRefresh,
  onToggleTheme,
  onLock,
  theme,
  status,
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const [users, setUsers] = useState<UserRecord[]>([]);
  useEscapeLayer(open, onClose);

  // Relus à chaque ouverture ; sans réponse, la palette garde les autres entrées.
  useEffect(() => {
    if (!open) return;
    api
      .listUsers()
      .then((list) => setUsers(list.filter((u) => !u.anonymized_at)))
      .catch(() => {});
  }, [open]);

  const items = useMemo<CommandItem[]>(() => {
    const nav = NAVIGATION.map<CommandItem>(({ route, ...item }) => ({
      ...item,
      id: `nav-${route}`,
      group: "Navigation",
      onSelect: () => onNavigate(route),
    }));

    const modelItems: CommandItem[] = (status?.models ?? []).map((m) => ({
      id: `model-${m.id}`,
      group: "Modèles",
      label: m.id,
      hint: `${formatGb(m.vram_gb)}${m.description ? ` — ${m.description}` : ""}`,
      badge: m.state,
      icon: Layers,
      // Ouvre l'espace de travail du modèle, pas seulement la liste.
      onSelect: () => {
        window.location.hash = `#/models/${encodeURIComponent(m.id)}`;
      },
    }));

    const userItems: CommandItem[] = users.map((u) => ({
      id: `user-${u.id}`,
      group: "Utilisateurs",
      label: u.username,
      hint: `Statistiques de consommation${u.email ? ` — ${u.email}` : ""}`,
      icon: Users,
      onSelect: () => {
        window.location.hash = userHref(u.username);
      },
    }));

    const actions: CommandItem[] = [
      {
        id: "act-refresh",
        group: "Actions",
        label: "Actualiser les métriques",
        hint: "Interroge /admin/status et la vue courante",
        icon: RefreshCw,
        onSelect: onRefresh,
      },
      {
        id: "act-theme",
        group: "Actions",
        label: theme === "dark" ? "Passer en thème clair" : "Passer en thème sombre",
        icon: theme === "dark" ? Sun : Moon,
        onSelect: onToggleTheme,
      },
      {
        id: "act-lock",
        group: "Actions",
        label: "Verrouiller la console",
        hint: "Efface ADMIN_SECRET de sessionStorage",
        icon: Lock,
        onSelect: onLock,
      },
    ];

    return [...nav, ...actions, ...modelItems, ...userItems];
  }, [status, users, theme, onNavigate, onRefresh, onToggleTheme, onLock]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items.slice(0, 18);
    return items.filter(
      (it) =>
        it.label.toLowerCase().includes(q) ||
        (it.hint ?? "").toLowerCase().includes(q) ||
        (it.keywords ?? "").includes(q) ||
        it.group.toLowerCase().includes(q)
    );
  }, [items, query]);

  useEffect(() => {
    if (open) {
      setQuery("");
      setActiveIndex(0);
      window.setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  // Garde l'élément actif visible quand on navigue au clavier.
  useEffect(() => {
    listRef.current
      ?.querySelector<HTMLElement>(`[data-index="${activeIndex}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [activeIndex]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIndex((i) => (filtered.length > 0 ? (i + 1) % filtered.length : 0));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIndex((i) =>
          filtered.length > 0 ? (i - 1 + filtered.length) % filtered.length : 0
        );
      } else if (e.key === "Enter" && filtered[activeIndex]) {
        e.preventDefault();
        filtered[activeIndex].onSelect();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, filtered, activeIndex, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[14vh] px-4 bg-black/50 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-label="Palette de commandes"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-lg rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] eva-shadow-float overflow-hidden">
        <div className="flex items-center gap-2.5 px-3.5 h-11 border-b border-[var(--border-subtle)]">
          <Search className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Aller à une vue, un modèle, un utilisateur ou une action…"
            className="flex-1 bg-transparent text-xs text-[var(--text-primary)] placeholder:text-[var(--text-faint)] focus:outline-none"
          />
          <kbd className="eva-kbd">Esc</kbd>
        </div>

        <div ref={listRef} className="max-h-80 overflow-y-auto p-1.5">
          {filtered.length === 0 ? (
            <div className="py-8 text-center text-xs text-[var(--text-muted)]">
              Aucun résultat pour « {query} ».
            </div>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon;
              const selected = idx === activeIndex;
              return (
                <button
                  key={item.id}
                  data-index={idx}
                  type="button"
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => {
                    item.onSelect();
                    onClose();
                  }}
                  className={`w-full flex items-center justify-between gap-3 px-2.5 py-2 rounded-md text-left transition-colors cursor-pointer ${
                    selected
                      ? "bg-[var(--bg-subtle)] text-[var(--text-primary)]"
                      : "text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)]"
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Icon className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" />
                    <div className="min-w-0">
                      <div
                        className={`text-xs font-medium truncate ${
                          item.group === "Modèles" || item.group === "Utilisateurs" ? "font-mono" : ""
                        } text-[var(--text-primary)]`}
                      >
                        {item.label}
                      </div>
                      {item.hint && (
                        <div className="text-[11px] text-[var(--text-muted)] truncate">
                          {item.hint}
                        </div>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {item.badge ? (
                      <ModelStateBadge state={item.badge} />
                    ) : (
                      <span className="text-[10px] uppercase tracking-wider text-[var(--text-faint)]">
                        {item.group}
                      </span>
                    )}
                    {selected && (
                      <CornerDownLeft className="w-3 h-3 text-[var(--text-muted)]" />
                    )}
                  </div>
                </button>
              );
            })
          )}
        </div>

        <div className="px-3.5 py-2 border-t border-[var(--border-subtle)] bg-[var(--bg-canvas)] flex items-center justify-between text-[10px] text-[var(--text-muted)]">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1">
              <kbd className="eva-kbd">↑</kbd>
              <kbd className="eva-kbd">↓</kbd> naviguer
            </span>
            <span className="inline-flex items-center gap-1">
              <kbd className="eva-kbd">↵</kbd> ouvrir
            </span>
          </div>
          <span className="font-mono">EVARuntime</span>
        </div>
      </div>
    </div>
  );
}
