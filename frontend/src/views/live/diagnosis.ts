import { formatCelsius, formatDecimal, formatExactInt, formatMs, formatTps } from "../../lib/format";
import { throttleLabel } from "../../lib/labels";
import { routeHref } from "../../lib/urlState";
import type { LiveGpu, LiveHost, LiveModel, LiveSnapshot } from "../../types/insights";

/** Ce que le relevé permet d'affirmer : l'état en une phrase, puis ce qui freine. */

export type Tone = "danger" | "warn" | "info" | "ok";

export interface Limit {
  id: string;
  tone: Tone;
  title: string;
  detail: string;
  /** Où vérifier ou agir. */
  link?: { href: string; label: string };
}

export const plural = (n: number, one: string, many = `${one}s`) => `${formatExactInt(n)}\u00a0${Math.abs(n) < 2 ? one : many}`;

export const modelHref = (id: string) => `#/models/${encodeURIComponent(id)}`;

export const isCluster = (live: LiveSnapshot) =>
  new Set([...live.hosts.map((h) => h.node), ...live.models.map((m) => m.node), ...live.gpus.map((g) => g.node)]).size > 1;

export const gpuName = (gpu: Pick<LiveGpu, "node" | "index" | "name">, cluster: boolean, several: boolean) =>
  `${cluster ? `${gpu.node} · ` : ""}${several || cluster ? `GPU ${gpu.index ?? "?"}` : gpu.name}`;

/** Requêtes qui n'ont pas commencé : devant un slot, ou devant la mémoire. */
export const waiting = (live: LiveSnapshot) => (live.totals.requests_deferred ?? 0) + live.gateway.queue_waiters;

export const generating = (model: LiveModel) => model.slots.filter((s) => s.phase === "generation").length;

export const usedMemory = (host: LiveHost) =>
  host.memory_total_bytes !== null && host.memory_available_bytes !== null
    ? host.memory_total_bytes - host.memory_available_bytes
    : null;

export function headline(live: LiveSnapshot): string {
  const { slots_busy: busy, slots_total: total, decode_tps: decode, prefill_tps: prefill } = live.totals;
  const ready = live.models.filter((m) => m.state === "ready");
  const loading = live.models.filter((m) => m.state === "loading");
  const wait = waiting(live);
  const queue = wait > 0 ? `${plural(wait, "requête")} en attente` : "aucune attente";

  if (ready.length === 0) {
    if (loading.length > 0) return `${loading.map((m) => m.id).join(", ")} en cours de chargement, ${queue}`;
    return wait > 0 ? `Aucun modèle en mémoire, ${queue}` : "Aucun modèle en mémoire : la prochaine requête en chargera un";
  }
  if (busy === null || !total) {
    return `${plural(ready.length, "modèle")} en mémoire, activité non mesurée`;
  }
  if (busy === 0) {
    return wait > 0 ? `${plural(total, "slot libre", "slots libres")}, ${queue}` : `Au repos : ${plural(total, "slot libre", "slots libres")}`;
  }
  const speed =
    decode !== null && decode > 0
      ? formatTps(decode)
      : prefill !== null && prefill > 0
        ? `lecture de prompts à ${formatTps(prefill)}`
        : null;
  return [`${busy} ${busy > 1 ? "slots" : "slot"} sur ${total} ${busy > 1 ? "occupés" : "occupé"}`, queue, speed].filter(Boolean).join(", ");
}

const HARD_THROTTLES = new Set(["thermal", "hw_thermal", "hw_slowdown", "power_brake", "hw_power_brake"]);
const HOT_C = 85;
// Au-delà, chaque token de chaque stream part en retard : cf. LiveGateway.event_loop_lag_ms.
export const LAG_WARN_MS = 50;
export const LAG_DANGER_MS = 250;
export const MEMORY_WARN = 0.9;
export const MEMORY_DANGER = 0.96;

function gpuLimits(live: LiveSnapshot, cluster: boolean): Limit[] {
  const several = live.gpus.length > 1;
  const out = live.gpus.flatMap<Limit>((gpu) => {
    const name = gpuName(gpu, cluster, several);
    const id = `gpu:${gpu.node}:${gpu.uuid}`;
    const hard = gpu.throttle_reasons.filter((r) => HARD_THROTTLES.has(r)).map(throttleLabel);
    if (hard.length > 0) {
      const heat = gpu.temperature_c !== null ? ` Il est à ${formatCelsius(gpu.temperature_c)}.` : "";
      return [{ id, tone: "danger", title: `${name} ralentit : ${hard.map((l) => l.label.toLowerCase()).join(", ")}`, detail: `${hard[0]!.action ?? hard[0]!.explain}${heat}` }];
    }
    if (gpu.ecc_uncorrected) {
      return [{ id, tone: "danger", title: `${name} : ${plural(gpu.ecc_uncorrected, "erreur mémoire non corrigée", "erreurs mémoire non corrigées")}`, detail: "Des réponses peuvent être fausses : planifier le remplacement ou la réinitialisation du GPU." }];
    }
    const limit = gpu.temperature_limit_c;
    if (gpu.temperature_c !== null && gpu.temperature_c >= (limit !== null ? limit - 3 : HOT_C)) {
      return [{ id, tone: "warn", title: `${name} chauffe : ${formatCelsius(gpu.temperature_c)}`, detail: "Il ralentira de lui-même s'il monte encore : vérifier la ventilation." }];
    }
    return [];
  });
  // Attendu en pleine charge : une seule ligne, quel que soit le nombre de GPU.
  const capped = live.gpus.filter((g) => g.throttle_reasons.includes("power_cap"));
  if (capped.length > 0) {
    out.push({
      id: "power",
      tone: "info",
      title: capped.length === 1 ? `${gpuName(capped[0]!, cluster, several)} est à sa limite de puissance` : `${capped.length} GPU sont à leur limite de puissance`,
      detail: "Normal en pleine charge : le calcul va aussi vite que l'alimentation le permet.",
    });
  }
  return out;
}

function hostLimits(live: LiveSnapshot, cluster: boolean): Limit[] {
  return live.hosts.flatMap<Limit>((host) => {
    const where = cluster ? ` sur ${host.node}` : "";
    const out: Limit[] = [];
    const used = usedMemory(host);
    if (used !== null && host.memory_total_bytes) {
      const ratio = used / host.memory_total_bytes;
      if (ratio >= MEMORY_WARN) {
        out.push({
          id: `memory:${host.node}`,
          tone: ratio >= MEMORY_DANGER ? "danger" : "warn",
          title: `Mémoire presque pleine${where} : ${formatDecimal(ratio * 100, 0)}\u00a0%`,
          detail: "Le système peut arrêter un modèle sans prévenir. Décharger un modèle, ou réduire son contexte.",
          link: { href: "#/models", label: "Modèles" },
        });
      }
    }
    if (host.cpu_pct !== null && host.cpu_pct >= 90) {
      out.push({ id: `cpu:${host.node}`, tone: "warn", title: `Processeur saturé${where} : ${formatDecimal(host.cpu_pct, 0)}\u00a0%`, detail: "Le GPU attend le processeur : chercher une couche laissée sur CPU, ou un autre programme." });
    }
    return out;
  });
}

function slotLimits(live: LiveSnapshot, cluster: boolean): Limit[] {
  return live.models.flatMap<Limit>((m) => {
    if (m.state !== "ready" || !m.slots_total || m.slots_busy === null) return [];
    const deferred = m.requests_deferred ?? 0;
    if (m.slots_busy < m.slots_total && deferred === 0) return [];
    const name = cluster ? `${m.id} (${m.node})` : m.id;
    const link = { href: routeHref("capacity", { model: m.id }), label: "Capacité" };
    const id = `slots:${m.node}:${m.id}`;
    return deferred > 0
      ? [{ id, tone: "warn", title: `Slots pleins sur ${name}`, detail: `${plural(deferred, "requête attend", "requêtes attendent")} qu'une réponse se termine pour prendre sa place.`, link }]
      : [{ id, tone: "info", title: `Tous les slots de ${name} sont pris`, detail: "Personne n'attend encore, mais la prochaine requête patientera.", link }];
  });
}

const ORDER: Record<Tone, number> = { danger: 0, warn: 1, info: 2, ok: 3 };

/** Ce qui limite le service à l'instant, le plus grave d'abord ; jamais vide. */
export function limits(live: LiveSnapshot): Limit[] {
  const cluster = isCluster(live);
  const { gateway } = live;
  const found: Limit[] = [...gpuLimits(live, cluster), ...hostLimits(live, cluster)];

  if (gateway.queue_waiters > 0) {
    found.push({
      id: "queue",
      tone: "warn",
      title: `File de capacité : ${plural(gateway.queue_waiters, "requête attend", "requêtes attendent")} de la mémoire`,
      detail: `Leur modèle n'est pas chargé et ceux en place travaillent encore. La file en accepte ${formatExactInt(gateway.queue_max)}.`,
      link: { href: routeHref("capacity", { model: null }), label: "Capacité" },
    });
  }
  found.push(...slotLimits(live, cluster));
  const lag = gateway.event_loop_lag_ms;
  if (lag !== null && lag >= LAG_WARN_MS) {
    found.push({
      id: "lag",
      tone: lag >= LAG_DANGER_MS ? "danger" : "warn",
      title: `La gateway prend ${formatMs(lag)} de retard`,
      detail: "Sa boucle asyncio est bloquée par instants : les tokens partent en retard, quel que soit le modèle.",
    });
  }
  for (const [name, code] of Object.entries(live.unavailable)) {
    if (code === "node_offline") {
      found.push({ id: `node:${name}`, tone: "warn", title: `Nœud ${name} hors ligne`, detail: "Ses modèles et ses mesures manquent à cette page.", link: { href: "#/system", label: "Système" } });
    }
  }
  if (found.length > 0) return found.sort((a, b) => ORDER[a.tone] - ORDER[b.tone]);

  // Rien ne bloque : dire quand même pourquoi une requête va moins vite que seule.
  const shared = live.models
    .map((m) => {
      const speeds = m.slots.flatMap((s) => (s.tokens_per_second !== null ? [s.tokens_per_second] : []));
      return { m, speeds };
    })
    .sort((a, b) => b.speeds.length - a.speeds.length)[0];
  if (shared && shared.speeds.length > 1) {
    const mean = shared.speeds.reduce((a, b) => a + b, 0) / shared.speeds.length;
    return [{
      id: "shared",
      tone: "ok",
      title: "Rien ne bloque",
      detail: `${shared.speeds.length} générations se partagent le calcul de ${shared.m.id} : environ ${formatTps(mean)} chacune.`,
    }];
  }
  if (!live.models.some((m) => m.state === "ready")) {
    return [{ id: "cold", tone: "ok", title: "Rien ne bloque", detail: "La première requête attendra le temps du chargement, les suivantes non." }];
  }
  return [{ id: "none", tone: "ok", title: "Rien ne bloque", detail: "Une nouvelle requête sur un modèle en mémoire démarre aussitôt." }];
}

const PROBES: Record<string, string> = {
  gpu: "GPU",
  host: "machine",
  disks: "disques",
  models: "état des modèles",
  cluster: "nœuds distants",
  telemetry: "télémétrie",
};
const PROBE_ERRORS: Record<string, string> = {
  nvidia_smi_unavailable: "nvidia-smi ne répond pas",
  timeout: "délai dépassé",
  unreachable: "injoignable",
  metrics_unavailable: "/metrics refusé",
  node_unreachable: "injoignable",
  node_protocol_error: "réponse illisible",
  agent_outdated: "agent à mettre à jour",
  status_unavailable: "illisible",
  probe_error: "échec, voir le journal de la gateway",
};

/** Mesures manquantes, en clair : « GPU (nvidia-smi ne répond pas) ». */
export function missingProbes(live: LiveSnapshot): string[] {
  return Object.entries(live.unavailable)
    .filter(([, code]) => code !== "node_offline")
    .map(([key, code]) => {
      // « nœud:sonde », « llama:modèle », « nœud:llama:modèle » ou « gpu ».
      const llama = /(?:^|:)llama:(.+)$/.exec(key)?.[1];
      const last = key.split(":").at(-1)!;
      const node = !llama && key.includes(":") ? ` de ${key.slice(0, key.lastIndexOf(":"))}` : "";
      return `${llama ?? `${PROBES[last] ?? last}${node}`} (${PROBE_ERRORS[code] ?? code})`;
    });
}
