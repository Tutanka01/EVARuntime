import type { BadgeTone } from "../../components/Badge";
import type { KeyRecord, UserRecord, UserUsage, UserUsageHeatCell } from "../../types/api";
import type { Num, OutcomeCounts } from "../../types/insights";
import { formatAgo, formatCompactNumber, formatDecimal, formatExactInt, formatMs, formatPct, formatTps, toEpoch } from "../../lib/format";
import { refusalLabel } from "../../lib/labels";
import { formatPlainDay, keyCondition, type QuotaForecast, type UserTab } from "../../lib/userUsage";

/** En dessous, une médiane ne dit rien du service rendu. */
export const MIN_SAMPLE = 20;

const s = (n: number) => (n >= 2 ? "s" : "");

// ── Issues ────────────────────────────────────────────────────────────────────

/** Tout ce que le compte a envoyé, refus compris, rangé par issue. */
export function userOutcomes(usage: UserUsage): OutcomeCounts & { sent: number } {
  const out = { ok: 0, client_error: 0, server_error: 0, aborted: 0, refused: 0 };
  for (const { status_code: code, request_count: n } of usage.status_codes) {
    // Lignes anciennes sans statut : enregistrées seulement en cas de réussite.
    if (code === null || code < 400) out.ok += n;
    else if (code === 499) out.aborted += n;
    else if (code < 500) out.client_error += n;
    else out.server_error += n;
  }
  out.refused = usage.insights.refusals.reduce((acc, r) => acc + r.count, 0);
  return { ...out, sent: out.ok + out.client_error + out.server_error + out.aborted + out.refused };
}

/** Réponses coupées parmi celles dont la fin est connue. */
export function truncation(usage: UserUsage): { count: number; known: number; ratio: Num } {
  const known = usage.insights.finish_reasons.reduce((acc, r) => acc + r.count, 0);
  const count = usage.insights.finish_reasons.find((r) => r.reason === "length")?.count ?? 0;
  return { count, known, ratio: known > 0 ? count / known : null };
}

// ── Face à la plateforme ──────────────────────────────────────────────────────

export type Verdict = "better" | "similar" | "worse";

export interface Comparison {
  id: "ttft" | "speed" | "wait" | "cache";
  label: string;
  definition: string;
  unit: "ms" | "tps" | "ratio";
  own: Num;
  fleet: Num;
  /** null : non mesuré, ou trop peu de requêtes. */
  verdict: Verdict | null;
  /** Écart en toutes lettres : « 1,5 fois plus long ». */
  gap: string | null;
}

export interface Tolerance {
  higherIsBetter: boolean;
  /** Écart relatif sous lequel deux valeurs se valent. */
  relative: number;
  /** Écart absolu sous lequel personne ne sent la différence. */
  absolute: number;
}

export const TOLERANCE = {
  ttft: { higherIsBetter: false, relative: 0.15, absolute: 100 },
  speed: { higherIsBetter: true, relative: 0.1, absolute: 1 },
  wait: { higherIsBetter: false, relative: 0.25, absolute: 500 },
} as const satisfies Record<string, Tolerance>;

export function judge(own: Num, fleet: Num, { higherIsBetter, relative, absolute }: Tolerance): Verdict | null {
  if (own === null || fleet === null) return null;
  const gap = own - fleet;
  if (Math.abs(gap) <= Math.max(absolute, relative * fleet)) return "similar";
  return gap > 0 === higherIsBetter ? "better" : "worse";
}

function ratioText(own: number, fleet: number, more: string, less: string): string {
  if (fleet <= 0 || own <= 0) return own > fleet ? more : less;
  const factor = own / fleet;
  if (factor >= 2) return `${formatDecimal(factor, 1)} fois ${more}`;
  if (factor <= 0.5) return `${formatDecimal(1 / factor, 1)} fois ${less}`;
  return `${formatDecimal(Math.abs(factor - 1) * 100, 0)} % ${factor > 1 ? more : less}`;
}

export function compareToFleet(usage: UserUsage): Comparison[] {
  const { insights, ttft_ms, totals } = usage;
  const { fleet } = insights;
  const enough = insights.wait_ms.n >= MIN_SAMPLE;
  const build = (
    base: Pick<Comparison, "id" | "label" | "definition" | "unit" | "own" | "fleet">,
    tolerance: Tolerance,
    words: (own: number, fleet: number) => string
  ): Comparison => {
    const verdict = enough ? judge(base.own, base.fleet, tolerance) : null;
    const gap =
      verdict === null || base.own === null || base.fleet === null
        ? null
        : verdict === "similar"
          ? "comparable"
          : words(base.own, base.fleet);
    return { ...base, verdict, gap };
  };
  return [
    build(
      {
        id: "ttft",
        label: "Premier token",
        definition: "Temps médian avant le début de la réponse, sur les requêtes réussies en streaming. Une sur deux fait mieux.",
        unit: "ms",
        own: ttft_ms.p50,
        fleet: fleet.ttft_p50,
      },
      TOLERANCE.ttft,
      (a, b) => ratioText(a, b, "plus long", "plus court")
    ),
    build(
      {
        id: "speed",
        label: "Vitesse de génération",
        definition: "Vitesse médiane à laquelle une requête reçoit ses tokens, une fois la réponse commencée.",
        unit: "tps",
        own: insights.decode_tps.n >= MIN_SAMPLE ? insights.decode_tps.p50 : null,
        fleet: fleet.decode_tps_p50,
      },
      TOLERANCE.speed,
      (a, b) => ratioText(a, b, "plus rapide", "plus lent")
    ),
    build(
      {
        id: "wait",
        label: "Attente (p95)",
        definition:
          "File, chargement du modèle et attente d'un slot libre. 95 % des requêtes réussies attendent moins que cette valeur ; la médiane est presque toujours nulle.",
        unit: "ms",
        own: insights.wait_ms.p95,
        fleet: fleet.wait_p95,
      },
      TOLERANCE.wait,
      (a, b) => ratioText(a, b, "plus longue", "plus courte")
    ),
    build(
      {
        id: "cache",
        label: "Prompt relu du cache",
        definition:
          "Part des tokens de prompt déjà connus du modèle, donc non recalculés. Dépend surtout de l'appelant : elle est haute quand ses requêtes commencent par le même texte.",
        unit: "ratio",
        own: totals.cache_hit_ratio,
        fleet: fleet.cache_hit_ratio,
      },
      { higherIsBetter: true, relative: 0, absolute: 0.08 },
      (a, b) => `${formatDecimal(Math.abs(a - b) * 100, 0)} points de ${a > b ? "plus" : "moins"}`
    ),
  ];
}

/** Ce qui explique un premier token plus long que chez les autres. */
export function slowStartCause(usage: UserUsage, comparisons: readonly Comparison[]): string {
  const verdict = (id: Comparison["id"]) => comparisons.find((c) => c.id === id)?.verdict;
  if (verdict("wait") === "worse") return "Ses requêtes attendent une place plus longtemps que les autres : il appelle aux heures chargées ou par rafales.";
  const perRequest = usage.totals.request_count > 0 ? usage.totals.prompt_tokens / usage.totals.request_count : 0;
  const size = `${formatCompactNumber(Math.round(perRequest))} tokens de prompt en moyenne`;
  if (verdict("cache") === "worse") return `Le modèle relit presque tout à chaque fois (${size}) : placer la partie fixe du prompt au début améliorerait le cache.`;
  return `Le modèle a beaucoup à lire avant de répondre : ${size}. Ni la file ni la vitesse ne sont en cause.`;
}

/** Phrase de tête de l'onglet « Expérience ». */
export function experienceHeadline(usage: UserUsage, comparisons: readonly Comparison[]): { tone: BadgeTone; title: string; detail: string } {
  if (usage.insights.wait_ms.n < MIN_SAMPLE) {
    return {
      tone: "neutral",
      title: "Trop peu de requêtes pour juger le service",
      detail: `${formatExactInt(usage.insights.wait_ms.n)} requête${s(usage.insights.wait_ms.n)} réussie${s(usage.insights.wait_ms.n)} sur la période, il en faut au moins ${MIN_SAMPLE}. Élargissez la période.`,
    };
  }
  const by = (id: Comparison["id"]) => comparisons.find((c) => c.id === id);
  const service = [by("ttft"), by("speed"), by("wait")].filter((c): c is Comparison => c !== undefined && c.verdict !== null);
  if (service.length === 0) {
    return { tone: "neutral", title: "Service non mesuré sur cette période", detail: "Aucune requête chronométrée : embeddings seulement, ou lignes antérieures à la mesure." };
  }
  const worse = service.filter((c) => c.verdict === "worse");
  const better = service.filter((c) => c.verdict === "better");
  const phrase = (list: readonly Comparison[]) =>
    list.map((c) => `${c.label.replace(" (p95)", "").toLowerCase()} ${c.gap}`).join(", ");
  if (worse.length === 0) {
    return better.length === 0
      ? { tone: "ok", title: "Service équivalent à celui des autres comptes", detail: "Premier token, vitesse et attente sont dans la moyenne de la plateforme." }
      : { tone: "ok", title: "Service au moins aussi bon que celui des autres", detail: `Mieux que l'ensemble : ${phrase(better)}.` };
  }
  const slow = worse.find((c) => c.id === "ttft");
  const cause = slow
    ? slowStartCause(usage, comparisons)
    : worse.some((c) => c.id === "wait")
      ? "L'attente vient de la charge au moment de ses appels : la vue Capacité montre les heures saturées."
      : "La vitesse baisse quand plusieurs requêtes partagent le modèle, ou quand il utilise un modèle plus lourd.";
  return {
    tone: "warn",
    title: `Service moins bon que la moyenne : ${phrase(worse)}`,
    detail: cause,
  };
}

/** Constat sur la décomposition du temps. */
export function phaseSentence(usage: UserUsage): string | null {
  const p = usage.insights.phases;
  const parts: [string, number][] = [
    ["à charger le modèle ou à attendre en file", p.admission_ms ?? 0],
    ["à attendre un slot libre", p.slot_wait_ms ?? 0],
    ["à lire le prompt", p.prompt_ms ?? 0],
    ["à générer la réponse", p.generation_ms ?? 0],
  ];
  const total = parts.reduce((acc, [, v]) => acc + v, 0);
  if (total <= 0) return null;
  const [what, value] = parts.reduce((a, b) => (b[1] > a[1] ? b : a));
  const advice: Record<string, string> = {
    "à générer la réponse": "des réponses plus courtes seraient le premier levier",
    "à lire le prompt": "un prompt plus court ou mieux mis en cache serait le premier levier",
    "à attendre un slot libre": "étaler les appels ou ajouter des slots serait le premier levier",
    "à charger le modèle ou à attendre en file": "garder le modèle en mémoire serait le premier levier",
  };
  return `${formatDecimal((value / total) * 100, 0)} % du temps passe ${what} : ${advice[what]}.`;
}

// ── Ce que fait le compte ─────────────────────────────────────────────────────

/** Part des requêtes en semaine de 8 h à 19 h (55 heures sur 168). */
export function officeShare(cells: readonly UserUsageHeatCell[]): number | null {
  const total = cells.reduce((acc, c) => acc + c.request_count, 0);
  const office = cells.filter((c) => c.weekday < 5 && c.hour >= 8 && c.hour < 19).reduce((acc, c) => acc + c.request_count, 0);
  return total > 0 ? office / total : null;
}

export function usageHeadline(usage: UserUsage, cells: readonly UserUsageHeatCell[]): { title: string; detail: string } {
  const { totals, insights, by_model } = usage;
  const perDay = totals.active_days > 0 ? totals.request_count / totals.active_days : 0;
  const top = by_model[0];
  const title = `${formatExactInt(Math.round(perDay))} requête${s(Math.round(perDay))} par jour d'activité${top ? `, surtout vers ${top.model}` : ""}`;

  const { measured, streamed, with_tools } = insights.features;
  const office = officeShare(cells);
  const traits: string[] = [];
  if (measured > 0 && with_tools / measured >= 0.3) traits.push("il appelle des outils, comme un agent");
  if (measured > 0 && streamed / measured < 0.2) traits.push("il lit ses réponses d'un bloc, comme un traitement automatique");
  if (usage.bucket === "day" && office !== null && totals.request_count >= 50) {
    if (office >= 0.75) traits.push("il suit les heures de bureau");
    else if (office <= 0.45) traits.push("il tourne aussi la nuit et le week-end");
  }
  const ratio = totals.completion_tokens > 0 ? totals.prompt_tokens / totals.completion_tokens : null;
  if (ratio !== null && ratio >= 8) traits.push("il envoie beaucoup de texte pour des réponses courtes : le cache compte plus pour lui que la vitesse");
  const volume =
    ratio === null
      ? "Aucun token généré : il ne demande que des embeddings ou des mesures."
      : `${formatCompactNumber(Math.round(totals.prompt_tokens / totals.request_count))} tokens de prompt et ${formatCompactNumber(Math.round(totals.completion_tokens / totals.request_count))} de réponse par requête en moyenne.`;
  return { title, detail: traits.length > 0 ? `${volume} À son profil : ${traits.join(" ; ")}.` : volume };
}

// ── Synthèse : ce qui mérite une action ───────────────────────────────────────

export type FindingAction = { kind: "edit"; label: string } | { kind: "keys"; label: string } | { kind: "tab"; tab: UserTab; label: string };

export interface Finding {
  id: string;
  tone: "danger" | "warn" | "info" | "ok";
  title: string;
  detail: string;
  action?: FindingAction;
}

const RANK: Record<Finding["tone"], number> = { danger: 0, warn: 1, info: 2, ok: 3 };

export function keyName(k: Pick<KeyRecord, "name" | "key_prefix">): string {
  return k.name ? `« ${k.name} »` : `${k.key_prefix}…`;
}

function keyFindings(keys: readonly KeyRecord[]): Finding[] {
  const out: Finding[] = [];
  const manage = { kind: "keys", label: "Gérer les clés" } as const;
  const having = (condition: ReturnType<typeof keyCondition>) => keys.filter((k) => keyCondition(k) === condition);
  const usable = keys.filter((k) => !["revoked", "expired"].includes(keyCondition(k)));
  const names = (list: readonly KeyRecord[]) => list.map(keyName).join(", ");
  if (usable.length === 0) {
    const expired = having("expired");
    out.push({
      id: "no-key",
      tone: "danger",
      title: expired.length > 0 ? "Toutes ses clés sont expirées" : "Aucune clé utilisable",
      detail: "Ce compte ne peut plus appeler la gateway. Émettre une clé s'il doit encore y accéder.",
      action: manage,
    });
  } else {
    for (const k of having("expired")) {
      out.push({ id: `expired-${k.id}`, tone: "warn", title: `Clé ${keyName(k)} expirée ${formatAgo(k.expires_at)}`, detail: "Refusée à chaque appel : la révoquer, ou la remplacer si elle sert encore.", action: manage });
    }
  }
  for (const k of having("expires_soon")) {
    const days = ((toEpoch(k.expires_at) ?? 0) - Date.now()) / 86_400_000;
    out.push({ id: `soon-${k.id}`, tone: days < 7 ? "warn" : "info", title: `Clé ${keyName(k)} expire ${formatAgo(k.expires_at)}`, detail: "Émettre la suivante avant cette date évite une coupure.", action: manage });
  }
  const idle = [...having("dormant"), ...having("never_used")];
  if (idle.length > 0) {
    out.push({ id: "idle-keys", tone: "info", title: `${idle.length} clé${s(idle.length)} sans usage : ${names(idle)}`, detail: "Dormante depuis plus de 90 jours, ou jamais utilisée. Un accès oublié reste un accès : la révoquer si personne ne l'attend.", action: manage });
  }
  return out;
}

export function diagnose(user: UserRecord, usage: UserUsage, keys: readonly KeyRecord[] | null, forecast: QuotaForecast | null): Finding[] {
  const out: Finding[] = [];
  const anonymized = Boolean(user.anonymized_at);
  if (!user.is_active && !anonymized) {
    out.push({ id: "suspended", tone: "warn", title: "Compte suspendu", detail: "Tous ses appels sont refusés, même avec une clé valide.", action: { kind: "edit", label: "Réactiver" } });
  }

  // Quota
  const { monthly_token_limit: limit, used_30d, in_flight_tokens } = usage.quota;
  const used = used_30d + in_flight_tokens;
  const editLimits = { kind: "edit", label: "Modifier les limites" } as const;
  const overQuota = limit > 0 && used >= limit;
  if (overQuota) {
    out.push({
      id: "quota",
      tone: "danger",
      title: `Quota épuisé : ${formatCompactNumber(used)} tokens consommés pour ${formatCompactNumber(limit)} autorisés`,
      detail: `Ses nouvelles requêtes sont refusées.${forecast?.recoversOn ? ` Sans changement, le compte repassera sous sa limite vers le ${formatPlainDay(forecast.recoversOn)}.` : ""}`,
      action: editLimits,
    });
  } else if (limit > 0 && forecast?.exhaustedOn) {
    out.push({
      id: "quota",
      tone: "warn",
      title: `Quota épuisé vers le ${formatPlainDay(forecast.exhaustedOn)} au rythme actuel`,
      detail: `${formatPct(used / limit)} consommés ; ${formatCompactNumber(forecast.perDay)} tokens par jour sur la dernière semaine.`,
      action: { kind: "tab", tab: "quota", label: "Voir la projection" },
    });
  } else if (limit > 0 && used / limit >= 0.8) {
    out.push({ id: "quota", tone: "warn", title: `Quota consommé à ${formatPct(used / limit)}`, detail: "Le rythme actuel ne l'épuise pas, mais la marge est faible.", action: { kind: "tab", tab: "quota", label: "Voir la projection" } });
  }

  // Refus : les deux premières raisons qui pèsent vraiment
  const outcomes = userOutcomes(usage);
  usage.insights.refusals
    .filter((r) => r.count >= 5 && r.count / outcomes.sent >= 0.005 && !(overQuota && r.reason === "quota"))
    .slice(0, 2)
    .forEach((r) => {
      const label = refusalLabel(r.reason);
      const share = r.count / outcomes.sent;
      out.push({
        id: `refusal-${r.reason}`,
        tone: share >= 0.05 ? "warn" : "info",
        title: `${formatExactInt(r.count)} appels refusés, ${label.label.toLowerCase()} (${formatPct(share)} de ses envois)`,
        detail:
          r.reason === "rate_limit"
            ? `Sa limite est de ${formatExactInt(user.rpm_limit)} requêtes par minute. ${label.action ?? ""}`
            : `${label.explain} ${label.action ?? ""}`.trim(),
        action: { kind: "tab", tab: "echecs", label: "Voir les refus" },
      });
    });

  // Échecs côté serveur
  const served = outcomes.ok + outcomes.server_error;
  const failure = served > 0 ? outcomes.server_error / served : 0;
  if (outcomes.server_error >= 3 && failure >= 0.01) {
    out.push({
      id: "server-errors",
      tone: failure >= 0.05 ? "danger" : "warn",
      title: `${formatExactInt(outcomes.server_error)} erreurs serveur (${formatPct(failure)} de ses requêtes)`,
      detail: "Ces échecs ne viennent pas de ses appels : la gateway ou le modèle n'a pas répondu.",
      action: { kind: "tab", tab: "echecs", label: "Voir les codes" },
    });
  }

  // Expérience
  const comparisons = compareToFleet(usage);
  const headline = experienceHeadline(usage, comparisons);
  if (headline.tone === "warn") {
    out.push({ id: "experience", tone: "warn", title: headline.title, detail: headline.detail, action: { kind: "tab", tab: "experience", label: "Comparer" } });
  }

  const cut = truncation(usage);
  if (cut.ratio !== null && cut.count >= 5 && cut.ratio >= 0.03) {
    out.push({
      id: "truncated",
      tone: cut.ratio >= 0.15 ? "warn" : "info",
      title: `${formatExactInt(cut.count)} réponses coupées avant la fin (${formatPct(cut.ratio)})`,
      detail: "La limite de tokens est atteinte. Relever max_tokens côté client, ou le contexte par requête du modèle.",
      action: { kind: "tab", tab: "echecs", label: "Voir le détail" },
    });
  }
  const aborted = usage.totals.request_count > 0 ? outcomes.aborted / usage.totals.request_count : 0;
  if (outcomes.aborted >= 5 && aborted >= 0.1) {
    out.push({
      id: "aborted",
      tone: "info",
      title: `${formatPct(aborted)} de ses requêtes sont abandonnées en cours de route`,
      detail: "Le client se déconnecte avant la fin : délai trop court de son côté, ou utilisateurs qui interrompent la réponse.",
      action: { kind: "tab", tab: "echecs", label: "Voir le détail" },
    });
  }

  if (keys && !anonymized) out.push(...keyFindings(keys));
  return out.sort((a, b) => RANK[a.tone] - RANK[b.tone]);
}

/** Constat positif quand rien ne demande d'action. */
export function allClear(usage: UserUsage): Finding {
  const { p50, p95 } = usage.ttft_ms;
  const speed = usage.insights.decode_tps.p50;
  const facts = [
    p50 !== null ? `premier token en ${formatMs(p50)} (95 % sous ${formatMs(p95)})` : null,
    speed !== null ? `génération à ${formatTps(speed)}` : null,
  ].filter(Boolean);
  return {
    id: "ok",
    tone: "ok",
    title: "Rien à signaler sur ce compte",
    detail: facts.length > 0 ? `Quota, clés, refus et service sont en ordre : ${facts.join(", ")}.` : "Quota, clés et refus sont en ordre.",
  };
}
