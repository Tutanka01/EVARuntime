import { useCallback, useEffect, useRef, useState, type DependencyList } from "react";
import type {
  CapacityInsights,
  FleetEvents,
  HistoryWindow,
  InsightPeriod,
  LiveSnapshot,
  ModelsInsights,
  OverviewInsights,
  PerformanceInsights,
  PostureInsights,
  ReliabilityInsights,
  RequestDetail,
  RequestList,
  TelemetryHistory,
  TrafficInsights,
} from "../types/insights";
import { ApiError, request } from "./api";

/** Minutes à ajouter à UTC pour obtenir l'heure locale : la gateway y découpe la semaine. */
function utcOffsetMinutes(): number {
  return -new Date().getTimezoneOffset();
}

type QueryValue = string | number | boolean | null | undefined;

function get<T>(path: string, query: Record<string, QueryValue>, signal?: AbortSignal): Promise<T> {
  const qs = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== null && value !== undefined && value !== "") qs.set(key, String(value));
  }
  const text = qs.toString();
  return request<T>(`/admin/${path}${text ? `?${text}` : ""}`, { signal });
}

export interface ScopeQuery {
  period: InsightPeriod;
  model?: string | null;
}

export interface RequestQuery {
  period?: InsightPeriod;
  /** Bornes ISO ; remplacent `period`. */
  from?: string;
  to?: string;
  model?: string | null;
  username?: string | null;
  endpoint?: string | null;
  finish?: string | null;
  /** `error` réunit `client_error` (4xx) et `server_error` (5xx). */
  status?: "ok" | "error" | "client_error" | "server_error" | "aborted" | null;
  min_duration_ms?: number | null;
  /** Préfixe d'identifiant de requête. */
  q?: string | null;
  sort?: "recent" | "duration" | "ttft" | "wait" | "tokens";
  offset?: number;
  limit?: number;
}

export interface EventQuery {
  limit?: number;
  kind?: string | null;
  model?: string | null;
  before?: number | null;
}

/** Client typé de `/admin/telemetry/*` et `/admin/insights/*`. Dernier argument : annulation. */
export const insights = {
  live: (signal?: AbortSignal) => get<LiveSnapshot>("telemetry/live", {}, signal),
  history: (window: HistoryWindow, signal?: AbortSignal) =>
    get<TelemetryHistory>("telemetry/history", { window }, signal),
  overview: (signal?: AbortSignal) => get<OverviewInsights>("insights/overview", {}, signal),
  performance: ({ period, model }: ScopeQuery, signal?: AbortSignal) =>
    get<PerformanceInsights>("insights/performance", { period, model }, signal),
  capacity: ({ period, model }: ScopeQuery, signal?: AbortSignal) =>
    get<CapacityInsights>("insights/capacity", { period, model, tz: utcOffsetMinutes() }, signal),
  reliability: ({ period, model }: ScopeQuery, signal?: AbortSignal) =>
    get<ReliabilityInsights>("insights/reliability", { period, model }, signal),
  /** Filtré par modèle, sauf `models` qui les compare toujours tous. */
  traffic: (period: InsightPeriod, model: string | null, signal?: AbortSignal) =>
    get<TrafficInsights>("insights/traffic", { period, model, tz: utcOffsetMinutes() }, signal),
  models: (period: InsightPeriod, signal?: AbortSignal) =>
    get<ModelsInsights>("insights/models", { period }, signal),
  requests: (query: RequestQuery, signal?: AbortSignal) =>
    get<RequestList>("insights/requests", { ...query }, signal),
  request: (id: number, signal?: AbortSignal) =>
    get<RequestDetail>(`insights/requests/${encodeURIComponent(id)}`, {}, signal),
  events: (query: EventQuery, signal?: AbortSignal) =>
    get<FleetEvents>("insights/events", { ...query }, signal),
  posture: (signal?: AbortSignal) => get<PostureInsights>("insights/posture", {}, signal),
};

export interface Insight<T> {
  data: T | null;
  /** Dernier échec ; `data` peut rester affichable, mais n'est plus à jour. */
  error: string | null;
  /** Premier chargement : rien à afficher encore. */
  loading: boolean;
  /** Un rechargement est en cours derrière les données affichées. */
  refreshing: boolean;
  /** Les données affichées répondent à d'anciens paramètres (période, modèle…). */
  stale: boolean;
  /** Epoch ms de la dernière réponse reçue. */
  updatedAt: number | null;
  reload: () => void;
}

export interface InsightOptions {
  /** Sondage, suspendu quand l'onglet est caché ; repris aussitôt au retour. */
  pollMs?: number;
  /** false : ne charge rien (panneau fermé, filtre incomplet). */
  enabled?: boolean;
}

/**
 * Charge une analyse et la garde affichée pendant qu'elle se recharge.
 *
 *   const perf = useInsight((s) => insights.performance({ period, model }, s), [period, model, refreshTick]);
 *
 * Une réponse dépassée par un changement de `deps` est annulée puis ignorée.
 */
export function useInsight<T>(
  fetcher: (signal: AbortSignal) => Promise<T>,
  deps: DependencyList,
  { pollMs, enabled = true }: InsightOptions = {}
): Insight<T> {
  const [state, setState] = useState<Omit<Insight<T>, "reload" | "loading">>({
    data: null,
    error: null,
    refreshing: false,
    stale: false,
    updatedAt: null,
  });
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const pollMsRef = useRef(pollMs);
  pollMsRef.current = pollMs;
  const timerRef = useRef<number | undefined>(undefined);
  const inFlightRef = useRef(false);
  const lastRunRef = useRef(0);
  const runRef = useRef<() => void>(() => {});

  const schedule = useCallback(() => {
    window.clearTimeout(timerRef.current);
    timerRef.current = undefined;
    const ms = pollMsRef.current;
    if (ms && ms > 0 && !document.hidden) {
      timerRef.current = window.setTimeout(() => runRef.current(), ms);
    }
  }, []);

  // Chargement initial et sur changement de paramètres — découplé du sondage.
  useEffect(() => {
    if (!enabled) {
      setState((s) => (s.refreshing ? { ...s, refreshing: false } : s));
      return;
    }
    let controller: AbortController | null = null;

    function run() {
      window.clearTimeout(timerRef.current);
      timerRef.current = undefined;
      controller?.abort();
      const current = new AbortController();
      controller = current;
      inFlightRef.current = true;
      lastRunRef.current = Date.now();
      setState((s) => ({ ...s, refreshing: true }));
      fetcherRef
        .current(current.signal)
        .then((data) => {
          if (current.signal.aborted) return;
          setState({ data, error: null, refreshing: false, stale: false, updatedAt: Date.now() });
        })
        .catch((err: unknown) => {
          if (current.signal.aborted) return;
          const error = err instanceof ApiError ? err.detail : "La gateway ne répond pas.";
          setState((s) => ({ ...s, error, refreshing: false }));
        })
        .finally(() => {
          if (current.signal.aborted) return;
          inFlightRef.current = false;
          // Le délai court après la réponse : une gateway lente n'est pas pressée davantage.
          schedule();
        });
    }

    runRef.current = run;
    setState((s) => ({ ...s, stale: s.data !== null }));
    run();
    return () => {
      runRef.current = () => {};
      inFlightRef.current = false;
      controller?.abort();
      window.clearTimeout(timerRef.current);
      timerRef.current = undefined;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled, schedule]);

  // Minuterie de sondage : modifier `pollMs` (ex. Pause) arrête ou relance le timer sans recharger aussitôt.
  useEffect(() => {
    window.clearTimeout(timerRef.current);
    timerRef.current = undefined;
    if (!enabled || !pollMs || pollMs <= 0) return;

    if (!inFlightRef.current) schedule();

    const onVisibility = () => {
      if (document.hidden) {
        window.clearTimeout(timerRef.current);
        timerRef.current = undefined;
      } else if (Date.now() - lastRunRef.current >= pollMs) {
        runRef.current();
      } else if (!inFlightRef.current) {
        schedule();
      }
    };

    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearTimeout(timerRef.current);
      timerRef.current = undefined;
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [enabled, pollMs, schedule]);

  const reload = useCallback(() => runRef.current(), []);
  return { ...state, loading: enabled && state.data === null && state.error === null, reload };
}
