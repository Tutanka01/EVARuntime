import type { HistogramBin, HistoryMarker, Num, PerformanceInsights, PerformancePoint, PhaseBreakdown } from "../../types/insights";

export type PhaseId = "admission" | "slot_wait" | "prompt" | "generation";

export interface PhaseShare {
  id: PhaseId;
  ms: number;
  share: number;
}

/** Étape qui prend le plus de temps parmi `ids`, et sa part de leur somme. */
export function dominantPhase(phases: PhaseBreakdown, ids: readonly PhaseId[]): PhaseShare | null {
  const known = ids.map((id) => ({ id, ms: phases[`${id}_ms`] ?? 0 }));
  const total = known.reduce((acc, p) => acc + p.ms, 0);
  if (total <= 0) return null;
  const top = known.reduce((best, p) => (p.ms > best.ms ? p : best));
  return { ...top, share: top.ms / total };
}

export const BEFORE_FIRST_TOKEN = ["admission", "slot_wait", "prompt"] as const;
export const WHOLE_REQUEST = [...BEFORE_FIRST_TOKEN, "generation"] as const;

export const PHASE_NAME: Record<PhaseId, string> = {
  admission: "la mise en file ou le chargement du modèle",
  slot_wait: "l'attente d'un slot libre",
  prompt: "la lecture du prompt",
  generation: "la génération",
};

/** De quoi dépend cette étape : le mécanisme, pas une prescription. */
export const PHASE_CAUSE: Record<PhaseId, string> = {
  admission: "Le modèle n'était pas en mémoire, ou attendait une place pour s'y charger.",
  slot_wait: "Tous les slots étaient pris : ce temps suit le nombre de requêtes simultanées.",
  prompt: "Ce temps suit le nombre de tokens à lire, une fois retirés ceux que le cache fournit.",
  generation: "Ce temps suit la longueur des réponses, et s'allonge quand d'autres requêtes tournent en même temps.",
};

/** Part des effectifs sous une borne de classe ; null si la borne tombe dans une classe. */
export function shareBelow(bins: readonly HistogramBin[], limit: number): Num {
  const total = bins.reduce((acc, b) => acc + b.count, 0);
  if (total === 0 || !bins.some((b) => b.to === limit || b.from === limit)) return null;
  return bins.filter((b) => b.to !== null && b.to <= limit).reduce((acc, b) => acc + b.count, 0) / total;
}

// ── Avant / après un changement de configuration ──────────────────────────────

const median = (values: readonly Num[]): Num => {
  const known = values.filter((v): v is number => v !== null).sort((a, b) => a - b);
  if (known.length === 0) return null;
  const mid = Math.floor(known.length / 2);
  return known.length % 2 ? known[mid]! : (known[mid - 1]! + known[mid]!) / 2;
};

export interface Side {
  from: number;
  to: number;
  /** Intervalles avec trafic : l'effectif réel de la comparaison. */
  measured: number;
  ttft: Num;
  speed: Num;
  wait: Num;
  acceptance: Num;
  requestsPerHour: number;
}

function side(points: readonly PerformancePoint[], stepMs: number): Side | null {
  const first = points[0];
  const last = points.at(-1);
  if (!first || !last) return null;
  const typical = (key: "ttft_p50" | "decode_tps_p50" | "wait_p95" | "acceptance_ratio") => median(points.map((p) => p[key]));
  return {
    from: first.t,
    to: last.t + stepMs,
    measured: points.filter((p) => p.requests > 0).length,
    ttft: typical("ttft_p50"),
    speed: typical("decode_tps_p50"),
    wait: typical("wait_p95"),
    acceptance: typical("acceptance_ratio"),
    requestsPerHour: points.reduce((acc, p) => acc + p.requests, 0) / ((points.length * stepMs) / 3_600_000),
  };
}

/** Durées égales de part et d'autre, sans déborder sur le changement voisin. */
export function beforeAfter(data: PerformanceInsights, marker: HistoryMarker): { before: Side; after: Side } | null {
  const step = data.bucket_seconds * 1000;
  const times = data.markers.map((m) => m.t);
  const start = Math.max(-Infinity, ...times.filter((t) => t < marker.t));
  const end = Math.min(Infinity, ...times.filter((t) => t > marker.t));
  const before = data.series.filter((p) => p.t >= start && p.t + step <= marker.t);
  const after = data.series.filter((p) => p.t >= marker.t && p.t + step <= end);
  const span = Math.min(before.length, after.length);
  if (span === 0) return null;
  const a = side(before.slice(-span), step);
  const b = side(after.slice(0, span), step);
  return a && b && a.measured > 0 && b.measured > 0 ? { before: a, after: b } : null;
}
