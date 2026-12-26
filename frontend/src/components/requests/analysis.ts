import type { Num, RequestDetail, RequestRow } from "../../types/insights";
import { formatDecimal, formatExactInt, formatMs, formatTps } from "../../lib/format";
import { finishLabel, httpLabel } from "../../lib/labels";
import { ROLE, type WaterfallStep, requestSteps } from "../charts";
import type { BadgeTone } from "../Badge";

/** Issue d'une requête du journal, telle que comptée par la vue Fiabilité. */
export type RequestOutcome = "ok" | "aborted" | "client_error" | "server_error";

export function outcomeOf(status: Num): RequestOutcome {
  if (status === null || status === 200) return "ok";
  if (status === 499) return "aborted";
  return status >= 500 ? "server_error" : "client_error";
}

/** Badge d'issue : un mot, jamais le seul code. */
export function outcomeBadge(r: Pick<RequestRow, "status" | "finish_reason">): { label: string; tone: BadgeTone; title: string } {
  const outcome = outcomeOf(r.status);
  if (outcome === "ok" && r.finish_reason === "length") {
    const cut = finishLabel("length");
    return { label: cut.label, tone: cut.tone, title: cut.explain };
  }
  const http = httpLabel(r.status);
  if (outcome === "ok") return { label: "Réussie", tone: "ok", title: http.explain };
  if (outcome === "aborted") return { label: "Abandon", tone: "info", title: http.explain };
  return { label: `${http.label} · ${r.status}`, tone: http.tone, title: http.explain };
}

/** Temps vécu par le client, de l'arrivée à la fin. */
export function totalMs(r: RequestRow): Num {
  return r.duration_ms === null ? null : r.duration_ms + (r.admission_ms ?? 0);
}

/** File, chargement et slot : tout ce qui n'est pas du calcul. */
export function waitMs(r: RequestRow): Num {
  return r.slot_wait_ms === null ? null : r.slot_wait_ms + (r.admission_ms ?? 0);
}

/** Premier token vu du client : `ttft_ms` court depuis que le modèle est prêt. */
export function firstTokenMs(r: RequestRow): Num {
  return r.ttft_ms === null ? null : r.ttft_ms + (r.admission_ms ?? 0);
}

export function readTokens(r: RequestRow): number {
  return Math.max(0, r.prompt_tokens - (r.cached_tokens ?? 0));
}

/**
 * Étapes à dessiner. Une requête interrompue n'a pas le détail du modèle : son
 * temps de traitement reste montré, d'un seul bloc nommé comme tel.
 */
export function timelineSteps(r: RequestRow): WaterfallStep[] {
  // Une étape de durée nulle n'explique rien.
  const steps = requestSteps(r).filter((s) => s.duration > 0);
  if (r.duration_ms !== null && !steps.some((s) => s.id !== "admission")) {
    steps.push({
      id: "untimed",
      label: "Traitement",
      color: ROLE.neutral,
      start: r.admission_ms ?? 0,
      duration: r.duration_ms,
      detail: "Étapes non mesurées : la requête n'est pas allée au bout",
    });
  }
  return steps;
}

// ── Simultanéité ──────────────────────────────────────────────────────────────

export interface Span {
  started_at: number;
  ended_at: number;
}

// Les fins sont enregistrées à la seconde : deux requêtes qui se succèdent sur un
// même slot peuvent sembler se recouvrir d'autant.
const TICK_MS = 1000;

/** Plus grand nombre de requêtes actives au même instant dans [from, to]. */
export function peakActive(spans: readonly Span[], from: number, to: number): number {
  const edges: [number, number][] = [];
  for (const s of spans) {
    if (s.ended_at <= from || s.started_at >= to) continue;
    const start = s.started_at + Math.min(TICK_MS, (s.ended_at - s.started_at) / 2);
    edges.push([Math.max(from, start), 1], [s.ended_at, -1]);
  }
  // À instant égal, une fin passe avant un début : les deux ne se recouvrent pas.
  edges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let level = 0;
  let peak = 0;
  for (const [, delta] of edges) {
    level += delta;
    peak = Math.max(peak, level);
  }
  return peak;
}

/** Nombre moyen de requêtes actives sur [from, to]. */
export function averageActive(spans: readonly Span[], from: number, to: number): number {
  if (to <= from) return 0;
  const covered = spans.reduce((acc, s) => acc + Math.max(0, Math.min(to, s.ended_at) - Math.max(from, s.started_at)), 0);
  return covered / (to - from);
}

/** Range les intervalles sur le moins de lignes possible, sans recouvrement. */
export function packLanes<T extends Span>(spans: readonly T[]): T[][] {
  const lanes: T[][] = [];
  for (const s of [...spans].sort((a, b) => a.started_at - b.started_at)) {
    const lane = lanes.find((l) => l[l.length - 1]!.ended_at <= s.started_at + TICK_MS);
    if (lane) lane.push(s);
    else lanes.push([s]);
  }
  return lanes;
}

// ── Verdict ───────────────────────────────────────────────────────────────────

export interface Verdict {
  tone: BadgeTone;
  headline: string;
  /** Causes, de la plus coûteuse à la moins coûteuse. */
  causes: string[];
  /** Geste conseillé, quand il en existe un. */
  action?: string;
}

const others = (n: number) => `${formatExactInt(n)} ${n > 1 ? "autres requêtes" : "autre requête"}`;
const times = (ratio: number) => `${formatDecimal(ratio, ratio < 10 ? 1 : 0)}\u00a0fois`;

/** Ce qui a coûté du temps ou fait échouer la requête, d'après ses seules mesures. */
export function verdict({ request: r, concurrent, typical }: RequestDetail): Verdict {
  const outcome = outcomeOf(r.status);
  const total = totalMs(r);
  const ready = r.started_at + (r.admission_ms ?? 0);

  if (outcome !== "ok") {
    const http = httpLabel(r.status);
    const causes = [http.explain];
    if (total !== null) {
      const peak = peakActive(concurrent, r.started_at, r.ended_at);
      causes.push(
        `${outcome === "aborted" ? "Le client est parti" : "L'échec est survenu"} après ${formatMs(total)}${peak > 0 ? `, avec ${peak > 1 ? "jusqu'à " : ""}${others(peak)} en cours sur le modèle` : ""}.`
      );
    }
    if (outcome === "aborted" && r.ttft_ms === null) causes.push("Aucun premier token enregistré avant le départ du client.");
    const impatient = outcome === "aborted" && total !== null && total >= 30_000;
    return {
      tone: http.tone,
      headline: http.label,
      causes,
      action:
        outcome !== "aborted" ? http.action : impatient ? "Comparer cette durée au délai maximal réglé dans le client." : undefined,
    };
  }

  if (total === null) {
    return { tone: "neutral", headline: "Requête réussie, durée non mesurée", causes: [] };
  }

  const found: { cost: number; text: string; action?: string }[] = [];
  // Une étape compte si elle pèse dans l'attente du client, pas pour quelques millisecondes.
  const matters = (ms: Num): ms is number => ms !== null && ms >= 500 && ms >= total * 0.1;

  if (matters(r.admission_ms)) {
    found.push({
      cost: r.admission_ms,
      text: `${formatMs(r.admission_ms)} avant que le modèle soit prêt : il fallait le charger ou lui faire de la place en mémoire.`,
      action: "Garder ce modèle chargé, ou réduire le nombre de modèles qui se disputent la mémoire.",
    });
  }
  if (matters(r.slot_wait_ms)) {
    const peak = peakActive(concurrent, ready, ready + r.slot_wait_ms);
    found.push({
      cost: r.slot_wait_ms,
      text: `${formatMs(r.slot_wait_ms)} d'attente d'un slot${peak > 0 ? ` : ${others(peak)} en cours` : ""}.`,
      action: "Augmenter les slots du modèle, ou étaler les appels : la vue Capacité montre l'effet de la charge.",
    });
  }
  if (matters(r.prompt_ms)) {
    const usual = typical.prompt_tokens;
    const big = usual !== null && usual > 0 && r.prompt_tokens > usual * 1.5 ? `, soit ${times(r.prompt_tokens / usual)} le prompt médian` : "";
    const cache =
      r.cached_tokens === null ? "" : r.cached_tokens === 0 ? ", rien repris du cache" : `, ${formatExactInt(r.cached_tokens)} repris du cache`;
    found.push({
      cost: r.prompt_ms,
      text: `${formatMs(r.prompt_ms)} de lecture du prompt : ${formatExactInt(readTokens(r))} tokens lus${cache}${big}.`,
      action: r.cached_tokens === 0 ? "Garder un début de prompt identique d'un appel à l'autre pour profiter du cache." : undefined,
    });
  }
  if (matters(r.generation_ms)) {
    const usual = typical.decode_tps;
    const slow = usual !== null && r.decode_tps !== null && r.decode_tps < usual * 0.8;
    const level = averageActive(concurrent, r.ended_at - r.generation_ms, r.ended_at);
    const shared = slow && level >= 1 ? `, avec ${formatDecimal(level, 1)} autres requêtes en moyenne pour se partager le modèle` : "";
    found.push({
      cost: r.generation_ms,
      text: `${formatMs(r.generation_ms)} de génération : ${formatExactInt(r.completion_tokens)} tokens${
        r.decode_tps === null ? "" : ` à ${formatTps(r.decode_tps)}${slow ? ` au lieu de ${formatTps(usual)}` : ""}`
      }${shared}.`,
    });
  }
  found.sort((a, b) => b.cost - a.cost);

  const usual = typical.duration_ms;
  const ratio = usual !== null && usual > 0 && r.duration_ms !== null ? r.duration_ms / usual : null;
  const waited = (waitMs(r) ?? 0) >= Math.max(1000, total * 0.25);
  const pace =
    ratio === null
      ? null
      : ratio >= 1.5
        ? `${times(ratio)} la durée médiane du modèle`
        : ratio <= 0.67
          ? "Plus courte que d'habitude"
          : "Durée habituelle pour ce modèle";
  const truncated = r.finish_reason === "length";
  if (truncated) {
    const cut = finishLabel("length");
    found.push({ cost: 0, text: cut.explain, action: cut.action });
  }
  const head = [truncated ? "Réponse tronquée" : null, waited ? "Du temps perdu à attendre" : null, pace].filter((t) => t !== null);
  return {
    tone: truncated || waited ? "warn" : ratio !== null && ratio >= 3 ? "info" : "ok",
    headline: head.join(" · ") || "Requête réussie",
    causes: found.map((f) => f.text),
    // Un seul conseil : celui de la cause anormale la plus coûteuse.
    action: truncated ? finishLabel("length").action : waited ? found.find((f) => f.action)?.action : undefined,
  };
}
