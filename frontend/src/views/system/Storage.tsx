import { Meter } from "../../components/charts";
import { formatBytes, formatDecimal, formatExactInt, formatInstant } from "../../lib/format";
import type { LiveHost, PostureInsights } from "../../types/insights";
import { Card, DataTable, TD, TD_NUM } from "../user/parts";
import { Fact } from "./Machine";

const DAY = 86_400_000;
/** En dessous d'une semaine de journal, le rythme n'est pas établi. */
const MIN_HISTORY_DAYS = 7;

/** Purge à l'écriture, constante côté gateway (`MODEL_EVENTS_RETENTION_DAYS`). */
const MODEL_EVENTS_DAYS = 90;

const TABLES: Record<string, { label: string; keep: "usage" | "telemetry" | number | null }> = {
  usage_log: { label: "Requêtes servies", keep: "usage" },
  refusals: { label: "Refus, regroupés", keep: "usage" },
  telemetry_samples: { label: "Relevés de télémétrie", keep: "telemetry" },
  model_events: { label: "Événements des modèles", keep: MODEL_EVENTS_DAYS },
  perf_runs: { label: "Mesures du labo", keep: null },
  load_reports: { label: "Relevés de chargement", keep: null },
  users: { label: "Comptes", keep: null },
  api_keys: { label: "Clés API", keep: null },
};

const days = (n: number) => (n > 0 ? `${formatExactInt(n)} jours` : "Sans limite");

/**
 * Taille de la base une fois la rétention pleine, au rythme moyen depuis le
 * début du journal. Tout y est supposé grandir : la télémétrie, plus courte,
 * plafonne avant, si bien que l'estimation est plutôt haute.
 */
function sizeForecast(storage: PostureInsights["storage"], now: number): { text: string; bytes: number | null } {
  const { database_bytes: bytes, oldest_usage: oldest, usage_retention_days: keep } = storage;
  if (bytes === null || oldest === null) return { text: "", bytes: null };
  const age = (now - oldest) / DAY;
  if (age < MIN_HISTORY_DAYS) return { text: "Moins de 7 jours d'historique : trop peu pour estimer sa croissance.", bytes: null };
  if (keep > 0 && age >= keep) return { text: "La rétention est atteinte : à trafic égal, la base ne grandit plus.", bytes };
  const horizon = keep > 0 ? keep : 365 + age;
  const target = (bytes * horizon) / age;
  return {
    bytes: target,
    text:
      keep > 0
        ? `Au rythme des ${formatDecimal(age, 0)} jours de journal, elle plafonnerait vers ${formatBytes(target)}, une fois ${formatExactInt(keep)} jours conservés.`
        : `Sans limite de conservation, elle atteindrait ${formatBytes(target)} dans un an au rythme actuel.`,
  };
}

const ROLES: Record<string, string> = { models: "modèles", database: "base", logs: "journaux" };
const roleLabel = (role: string) => {
  const [, base = role, n] = /^(.*?)(?:-(\d+))?$/.exec(role) ?? [];
  return `${ROLES[base] ?? base}${n ? ` ${n}` : ""}`;
};

interface Volume {
  key: string;
  node: string;
  roles: string[];
  total: number;
  free: number;
}

/** Deux rôles aux mêmes total et espace libre partagent le même volume : une seule jauge. */
function volumes(hosts: readonly LiveHost[]): Volume[] {
  const out = new Map<string, Volume>();
  for (const h of hosts) {
    for (const d of h.disks) {
      const key = `${h.node}|${d.total_bytes}|${d.free_bytes}`;
      const known = out.get(key);
      if (known) known.roles.push(roleLabel(d.role));
      else out.set(key, { key, node: h.node, roles: [roleLabel(d.role)], total: d.total_bytes, free: d.free_bytes });
    }
  }
  return [...out.values()];
}

export function Database({ posture, error, now }: { posture: PostureInsights | null; error: string | null; now: number }) {
  const storage = posture?.storage ?? null;
  const forecast = storage && sizeForecast(storage, now);
  const rows = [...(storage?.tables ?? [])].sort((a, b) => b.rows - a.rows);
  return (
    <Card flush title="Base de données" subtitle={forecast?.text || undefined}>
      {storage === null ? (
        <p className="px-4 pb-4 text-xs text-[var(--text-muted)]">{error ?? "Chargement…"}</p>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-3 px-4 pb-4 sm:grid-cols-3">
            <Fact label="Base">{formatBytes(storage.database_bytes)}</Fact>
            <Fact label="Journal d'écriture" definition="Fichier WAL de SQLite : écritures récentes, reversées dans la base au fil de l'eau. S'il dépasse durablement la base, une lecture longue bloque ce report.">
              {formatBytes(storage.wal_bytes)}
            </Fact>
            <Fact label="Requêtes depuis">{storage.oldest_usage ? formatInstant(storage.oldest_usage) : "Aucune"}</Fact>
          </dl>
          <DataTable caption="Lignes et conservation par table" columns={[{ label: "Contenu" }, { label: "Lignes", right: true }, { label: "Conservation", right: true }]}>
            {rows.map((t) => {
              const known = TABLES[t.name];
              const keep = known?.keep === "usage" ? storage.usage_retention_days : known?.keep === "telemetry" ? storage.telemetry_retention_days : (known?.keep ?? null);
              return (
                <tr key={t.name}>
                  <td className={TD}>
                    <span className="text-[var(--text-primary)]">{known?.label ?? t.name}</span>
                    {known && <span className="ml-2 font-mono text-[11px] max-sm:hidden text-[var(--text-muted)]">{t.name}</span>}
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(t.rows)}</td>
                  <td className={`${TD_NUM} text-[var(--text-muted)]`}>{keep === null ? "Permanente" : days(keep)}</td>
                </tr>
              );
            })}
          </DataTable>
        </>
      )}
    </Card>
  );
}

export function Disks({ posture, hosts, now }: { posture: PostureInsights | null; hosts: readonly LiveHost[]; now: number }) {
  const storage = posture?.storage ?? null;
  const forecast = storage && sizeForecast(storage, now);
  const disks = volumes(hosts);
  const manyNodes = new Set(disks.map((d) => d.node)).size > 1;
  // Le disque de la base est le seul dont la gateway connaît la croissance.
  const baseDisk = disks.find((d) => d.roles.includes("base"));
  const growth = forecast?.bytes != null && storage?.database_bytes != null ? forecast.bytes - storage.database_bytes : null;
  return (
    <Card title="Disques" subtitle={disks.length > 0 ? "Un modèle quantifié occupe souvent 15 à 80 Go : gardez-en la place." : undefined}>
      {disks.length === 0 ? (
        <p className="text-xs text-[var(--text-muted)]">Occupation non mesurée : elle vient de la télémétrie.</p>
      ) : (
        <div className="space-y-5">
          {disks.map((d) => (
            <Meter
              key={d.key}
              label={`${manyNodes ? `${d.node} : ` : ""}${d.roles.join(", ")}`}
              value={d.total - d.free}
              max={d.total}
              unit={{ format: formatBytes, axis: () => ({ factor: 1, label: "" }) }}
              warn={d.total * 0.85}
              danger={d.total * 0.95}
              detail={`${formatBytes(d.free)} libres.${d === baseDisk && growth !== null && growth > 0 ? (growth < d.free ? ` À trafic égal, la base en prendrait encore ${formatBytes(growth)}.` : ` Trop peu pour la croissance estimée de la base (${formatBytes(growth)}).`) : ""}`}
            />
          ))}
        </div>
      )}
    </Card>
  );
}
