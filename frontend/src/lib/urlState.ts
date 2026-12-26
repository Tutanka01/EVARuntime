import { useCallback, useMemo, useSyncExternalStore } from "react";
import type { HistoryWindow, InsightPeriod } from "../types/insights";

/**
 * Filtres portés par l'URL (« #/performance?period=7d&model=qwen ») : un lien
 * copié rouvre la même vue, et le bouton Précédent annule un filtre.
 */

export const ROUTES = [
  "overview",
  "live",
  "performance",
  "capacity",
  "reliability",
  "usage",
  "models",
  "users",
  "system",
] as const;

export type RouteId = (typeof ROUTES)[number];

/** Filtres conservés en passant d'une vue d'analyse à l'autre. */
const SHARED_PARAMS = ["period", "model"] as const;
const ANALYSIS_ROUTES: ReadonlySet<string> = new Set(["performance", "capacity", "reliability", "usage"]);

function split(hash: string): { path: string; params: URLSearchParams } {
  const [path = "", query = ""] = hash.replace(/^#\/?/, "").split(/\?(.*)/s);
  return { path, params: new URLSearchParams(query) };
}

/** Première partie du hash ; « #/models/<id> » reste la route « models ». */
export function parseRoute(hash: string = window.location.hash): RouteId {
  const first = split(hash).path.split("/")[0] ?? "";
  return (ROUTES as readonly string[]).includes(first) ? (first as RouteId) : "overview";
}

// Derniers filtres vus dans une vue d'analyse : passer par « Modèles » ne les perd pas.
const remembered = new Map<string, string>();

function remember(): void {
  const { params } = split(window.location.hash);
  if (!ANALYSIS_ROUTES.has(parseRoute())) return;
  for (const name of SHARED_PARAMS) {
    const value = params.get(name);
    if (value) remembered.set(name, value);
    else remembered.delete(name);
  }
}

function subscribe(onChange: () => void): () => void {
  const handler = () => {
    remember();
    onChange();
  };
  window.addEventListener("hashchange", handler);
  return () => window.removeEventListener("hashchange", handler);
}

const readHash = () => window.location.hash;

/** Hash courant, suivi. */
export function useHash(): string {
  return useSyncExternalStore(subscribe, readHash);
}

/**
 * Lien interne : `routeHref("usage", { model: "qwen" })`. Vers une vue
 * d'analyse, les filtres communs courants suivent, sauf valeur donnée ici
 * (`null` retire le filtre).
 */
export function routeHref(route: RouteId, params: Record<string, string | null> = {}): string {
  remember();
  const qs = new URLSearchParams();
  if (ANALYSIS_ROUTES.has(route)) {
    for (const [name, value] of remembered) qs.set(name, value);
  }
  for (const [name, value] of Object.entries(params)) {
    if (value) qs.set(name, value);
    else qs.delete(name);
  }
  const query = qs.toString();
  return `#/${route}${query ? `?${query}` : ""}`;
}

export interface SetParamOptions {
  /** true : sans étape « Précédent » (saisie au clavier, réglage continu). */
  replace?: boolean;
}

/** Modifie des paramètres de la vue courante ; `null` ou "" en retire un. */
export function setUrlParams(patch: Record<string, string | null>, { replace = false }: SetParamOptions = {}): void {
  const { path, params } = split(window.location.hash);
  for (const [name, value] of Object.entries(patch)) {
    if (value) params.set(name, value);
    else params.delete(name);
  }
  const query = params.toString();
  const next = `#/${path || "overview"}${query ? `?${query}` : ""}`;
  if (next === window.location.hash) return;
  if (replace) {
    // replaceState ne déclenche pas « hashchange » : on prévient les abonnés.
    window.history.replaceState(null, "", next);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    window.location.hash = next;
  }
}

/** Un paramètre texte de l'URL : `const [username, setUsername] = useUrlParam("username")`. */
export function useUrlParam(name: string): [string | null, (value: string | null, opts?: SetParamOptions) => void] {
  const hash = useHash();
  const value = useMemo(() => split(hash).params.get(name) || null, [hash, name]);
  const set = useCallback(
    (next: string | null, opts?: SetParamOptions) => setUrlParams({ [name]: next }, opts),
    [name]
  );
  return [value, set];
}

/** Paramètre à valeurs fermées ; la valeur par défaut n'encombre pas l'URL. */
export function useUrlChoice<T extends string>(
  name: string,
  choices: readonly T[],
  fallback: T
): [T, (value: T) => void] {
  const [raw, setRaw] = useUrlParam(name);
  const value = choices.find((c) => c === raw) ?? fallback;
  const set = useCallback((next: T) => setRaw(next === fallback ? null : next), [setRaw, fallback]);
  return [value, set];
}

export const INSIGHT_PERIODS = ["24h", "7d", "30d"] as const satisfies readonly InsightPeriod[];
export const HISTORY_WINDOWS = ["15m", "1h", "6h", "24h", "7d", "30d"] as const satisfies readonly HistoryWindow[];

/** Période commune aux vues d'analyse (24 h par défaut). */
export const usePeriod = () => useUrlChoice<InsightPeriod>("period", INSIGHT_PERIODS, "24h");

/** Modèle filtré commun aux vues d'analyse ; null = tous. */
export const useModelFilter = () => useUrlParam("model");

/** Fenêtre d'historique de la télémétrie, propre à la vue Direct. */
export const useHistoryWindow = () => useUrlChoice<HistoryWindow>("window", HISTORY_WINDOWS, "1h");
