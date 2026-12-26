import type { BadgeTone } from "../components/Badge";
import { formatDecimal } from "./format";
import type { ModelEvent, ModelEventKind, ModelIncidentSummary } from "../types/api";

// Libellés du journal des événements d'un modèle (GET /admin/models/{id}/events).

export const EVENT_KIND_META: Record<ModelEventKind, { label: string; tone: BadgeTone }> = {
  load_ok: { label: "Chargé", tone: "ok" },
  load_failed: { label: "Échec de chargement", tone: "danger" },
  crashed: { label: "Crash", tone: "danger" },
  evicted: { label: "Évincé", tone: "warn" },
  idle_unloaded: { label: "Déchargé (inactif)", tone: "neutral" },
  config_changed: { label: "Configuration modifiée", tone: "info" },
};

export const EVENT_SOURCE_LABEL: Record<string, string> = {
  admin: "console",
  v1: "requête API",
  benchmark: "benchmark",
  lab: "labo",
  watchdog: "surveillance",
  unknown: "—",
};

/** Copie déchargée parce que son nœud est en drain (cluster) : même genre, autre cause. */
const DRAINED_UNLOAD_META = { label: "Déchargé (drain du nœud)", tone: "neutral" } as const;

export function eventKindMeta(
  kind: string,
  data?: ModelEvent["data"] | null,
): { label: string; tone: BadgeTone } {
  if (kind === "idle_unloaded" && data?.reason === "drained") return DRAINED_UNLOAD_META;
  return EVENT_KIND_META[kind as ModelEventKind] ?? { label: kind, tone: "neutral" };
}

function parseIso(iso: string): Date | null {
  const parsed = new Date(iso.includes("T") ? iso : iso.replace(" ", "T") + "Z");
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

/** « il y a 2 h », « il y a 3 j » ; « à l'instant » sous la minute. */
export function formatRelative(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "—";
  const parsed = parseIso(iso);
  if (!parsed) return iso;
  const seconds = Math.max(0, Math.round((now - parsed.getTime()) / 1000));
  if (seconds < 60) return "à l'instant";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `il y a ${minutes} min`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `il y a ${hours} h`;
  return `il y a ${Math.floor(hours / 24)} j`;
}

/** Texte du badge persistant de la liste des modèles. */
export function incidentBadgeText(
  incident: ModelIncidentSummary,
  count: number,
): string {
  const verb = incident.kind === "crashed" ? "a crashé" : "échec de chargement";
  const extra = count > 1 ? ` (${count})` : "";
  return `${verb} ${formatRelative(incident.created_at)}${extra}`;
}

/** Faits techniques d'un événement, en une ligne. */
export function eventFacts(event: ModelEvent): string[] {
  const d = event.data ?? {};
  const out: string[] = [];
  if (d.exit) out.push(d.exit);
  if (typeof d.load_seconds === "number") out.push(`${formatDecimal(d.load_seconds)} s`);
  if (d.evicted_for) out.push(`pour ${d.evicted_for}`);
  if (typeof d.idle_seconds === "number" && event.kind === "idle_unloaded") {
    out.push(`inactif ${Math.round(d.idle_seconds)} s`);
  }
  if (d.changed_keys && d.changed_keys.length) out.push(d.changed_keys.join(", "));
  if (d.node) out.push(`nœud ${d.node}`);
  if (d.request_id) out.push(`requête ${d.request_id}`);
  return out;
}
