import { Badge } from "../../components/Badge";
import { formatAgo, formatDateTime } from "../../lib/format";
import type { Insight } from "../../lib/insights";
import type { AutotuneSchedule } from "../../types/api";
import type { PostureInsights } from "../../types/insights";
import { Card, DataTable, TD, TD_NUM } from "../user/parts";
import { Fact } from "./Machine";

const modelHref = (id: string) => `#/models/${encodeURIComponent(id)}`;
const LINK = "font-mono font-medium break-all text-[var(--text-primary)] underline decoration-transparent underline-offset-[3px] hover:decoration-[var(--text-muted)]";

/** Empreinte SHA-256 déclarée au registre : sans elle, un fichier remplacé passe inaperçu. */
export function Integrity({ posture, error }: { posture: PostureInsights | null; error: string | null }) {
  const rows = posture?.integrity ?? [];
  const missing = rows.filter((r) => r.enabled && r.sha256 === "missing").length;
  const enabled = rows.filter((r) => r.enabled).length;
  return (
    <Card
      flush
      title="Intégrité des modèles"
      subtitle={
        posture === null
          ? undefined
          : missing === 0
            ? "Chaque modèle activé a une empreinte : un fichier modifié est refusé au chargement."
            : `${missing} modèle${missing > 1 ? "s" : ""} activé${missing > 1 ? "s" : ""} sur ${enabled} sans empreinte : un fichier remplacé ou abîmé serait chargé sans alerte. Renseignez sha256 dans le registre.`
      }
    >
      {rows.length === 0 ? (
        <p className="px-4 pb-4 text-xs text-[var(--text-muted)]">{posture ? "Aucun modèle au registre." : (error ?? "Chargement…")}</p>
      ) : (
        <ul className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)]">
          {rows.map((r) => (
            <li key={r.model} className="flex items-center justify-between gap-3 px-4 py-2 text-xs">
              <span className="min-w-0">
                <a href={modelHref(r.model)} className={LINK}>
                  {r.model}
                </a>
                {!r.enabled && <span className="ml-2 text-[11px] text-[var(--text-muted)]">désactivé</span>}
              </span>
              <Badge tone={r.sha256 === "configured" ? "ok" : r.enabled ? "warn" : "neutral"}>{r.sha256 === "configured" ? "Vérifiée" : "Sans empreinte"}</Badge>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

/** Heures UTC servies par l'ordonnanceur, lues à l'heure locale : « 1 h, 2 h, 3 h ». */
function quietHours(hours: readonly number[]): string {
  const shift = -new Date().getTimezoneOffset() / 60;
  return hours
    .map((h) => (((h + shift) % 24) + 24) % 24)
    .sort((a, b) => a - b)
    .map((h) => `${Math.floor(h)} h${h % 1 ? ` ${Math.round((h % 1) * 60)}` : ""}`)
    .join(", ");
}

const STATUS: Record<string, string> = {
  running: "en cours",
  queued: "en attente",
  succeeded: "réussie",
  completed: "réussie",
  failed: "en échec",
  cancelled: "interrompue par le trafic",
};

export function Autotune({ schedule }: { schedule: Insight<AutotuneSchedule> }) {
  const s = schedule.data;
  const active = s !== null && s.enabled && s.running;
  return (
    <Card
      flush
      title="Réglage automatique planifié"
      subtitle="Mesure les réglages des modèles aux heures creuses et recommande ; rien n'est appliqué sans vous."
      aside={s && <Badge tone={active ? "ok" : s.enabled ? "warn" : "neutral"}>{active ? "Actif" : s.enabled ? "Arrêté" : "Désactivé"}</Badge>}
    >
      {s === null ? (
        <p className="px-4 pb-4 text-xs text-[var(--text-muted)]">{schedule.error ?? "Chargement…"}</p>
      ) : !active ? (
        <div className="space-y-1.5 px-4 pb-4 text-xs leading-relaxed text-[var(--text-secondary)]">
          {s.enabled && <p>{s.reason ?? "L'ordonnanceur ne tourne pas."}</p>}
          {!s.enabled && (
            <p>
              Pour l&apos;activer : <code className="font-mono text-[11px] text-[var(--text-primary)]">AUTOTUNE_SCHEDULE_ENABLED=true</code> dans la configuration, puis redémarrer la gateway. Mode
              local seulement.
            </p>
          )}
          <p>Une mesure se lance aussi à la main depuis la fiche d&apos;un modèle.</p>
        </div>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-3 px-4 pb-4 sm:grid-cols-3">
            <Fact label="Prochain modèle" mono={Boolean(s.next_model)}>
              {s.next_model ?? "Aucun à mesurer"}
            </Fact>
            <Fact label="Heures creuses" definition="Les six heures les moins chargées des 7 derniers jours, à l'heure locale. Sans assez de trafic, seule l'inactivité décide.">
              {s.quiet_hours_utc?.length ? quietHours(s.quiet_hours_utc) : "Non établies"}
            </Fact>
            <Fact label="Mesure en cours">{s.current_experiment_id ? "Oui" : "Non"}</Fact>
            <div className="col-span-full">
              <Fact label={`Dernière décision${s.last_decision_at ? `, ${formatAgo(s.last_decision_at)}` : ""}`}>{s.last_decision ?? "Pas encore de décision"}</Fact>
              {s.backoff_until && <p className="mt-1 text-[11px] text-[var(--text-muted)]">En pause jusqu&apos;au {formatDateTime(s.backoff_until)} après une mesure interrompue.</p>}
            </div>
          </dl>
          {s.models.length > 0 && (
            <DataTable caption="Dernière mesure par modèle" columns={[{ label: "Modèle" }, { label: "État" }, { label: "Dernière mesure", right: true }]}>
              {s.models.map((m) => (
                <tr key={m.model_id}>
                  <td className={TD}>
                    <a href={modelHref(m.model_id)} className={LINK}>
                      {m.model_id}
                    </a>
                  </td>
                  <td className={`${TD} text-[var(--text-secondary)]`}>
                    {m.due ? (m.config_changed ? "À remesurer : ses réglages ont changé" : m.last_autotune_at ? "À remesurer" : "Jamais mesuré") : "À jour"}
                    {m.last_scheduled_status && <span className="block text-[11px] text-[var(--text-muted)]">Dernière planifiée {STATUS[m.last_scheduled_status] ?? m.last_scheduled_status}</span>}
                  </td>
                  <td className={`${TD_NUM} text-[var(--text-muted)]`} title={formatDateTime(m.last_autotune_at)}>
                    {m.last_autotune_at ? formatAgo(m.last_autotune_at) : "—"}
                    {m.last_origin && <span className="block text-[11px]">{m.last_origin === "scheduled" ? "planifiée" : "manuelle"}</span>}
                  </td>
                </tr>
              ))}
            </DataTable>
          )}
        </>
      )}
    </Card>
  );
}
