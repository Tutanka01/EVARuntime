import { AlertTriangle, CheckCircle2, MinusCircle, XCircle } from "lucide-react";
import { Badge, TechTag } from "../../components/Badge";
import type { ReadinessCheckDetail, ReadinessResponse } from "../../types/api";
import { Card } from "../user/parts";

const ICON = {
  pass: { icon: CheckCircle2, color: "text-[var(--signal-ok)]", word: "Réussi" },
  fail: { icon: XCircle, color: "text-[var(--signal-danger)]", word: "En échec" },
  warn: { icon: AlertTriangle, color: "text-[var(--signal-warn)]", word: "Avertissement" },
  skip: { icon: MinusCircle, color: "text-[var(--text-faint)]", word: "Sans objet" },
} as const;

const TONE = { pass: "ok", fail: "danger", warn: "warn", skip: "neutral" } as const;

function Checks({ checks }: { checks: readonly ReadinessCheckDetail[] }) {
  return (
    <ul className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)]">
      {checks.map((c) => {
        const { icon: Icon, color, word } = ICON[c.status];
        return (
          <li key={c.name} className="flex items-start gap-2.5 px-4 py-2.5 text-xs">
            <Icon className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${color}`} aria-label={word} />
            <div className="min-w-0 flex-1">
              <p className="leading-relaxed break-words text-[var(--text-primary)]">{c.message}</p>
              <p className="font-mono text-[11px] break-all text-[var(--text-muted)]">{c.name}</p>
            </div>
            <span className="flex shrink-0 items-center gap-1.5">
              {!c.critical && c.status !== "pass" && c.status !== "skip" && <TechTag>non bloquant</TechTag>}
              {c.status !== "pass" && (
                <Badge tone={TONE[c.status]} mono>
                  {c.code}
                </Badge>
              )}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

/** Première question d'un administrateur : l'installation tient-elle debout ? */
function verdict(ready: ReadinessResponse | null, failed: boolean): { title: string; detail?: string } {
  if (ready === null) {
    return failed
      ? { title: "État de la gateway illisible", detail: "La route /ready ne répond pas. Vérifiez le service et ses journaux sur l'hôte." }
      : { title: "Vérifications de l'installation" };
  }
  if (!ready.levels.structural) {
    return { title: "L'installation n'est pas en état de servir", detail: "Corrigez les points ci-dessous dans la configuration, puis redémarrez la gateway." };
  }
  if (!ready.levels.serving) {
    return { title: "Installation correcte, mais aucun modèle servi", detail: "La première requête chargera le sien, si la place en mémoire le permet." };
  }
  const warned = (ready.details ?? []).some((c) => c.status === "warn" || c.status === "fail");
  return warned
    ? { title: "L'installation sert les requêtes, avec des points à corriger" }
    : { title: "L'installation est en ordre et sert les requêtes", detail: "Configuration, fichiers des modèles, base et mémoire passent leurs vérifications." };
}

/** Le verdict de `/ready` : ce qui bloque d'abord, ce qui passe replié. */
export function Readiness({ ready, failed }: { ready: ReadinessResponse | null; failed: boolean }) {
  const details = ready?.details ?? [];
  const problems = details.filter((c) => c.status === "fail" || c.status === "warn");
  const others = details.filter((c) => c.status === "pass" || c.status === "skip");
  const passed = others.filter((c) => c.status === "pass").length;
  const skipped = others.length - passed;
  const { title, detail } = verdict(ready, failed);
  return (
    <Card
      flush
      title={title}
      subtitle={detail}
      aside={
        ready && (
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone={ready.levels.structural ? "ok" : "danger"} dot>
              {ready.levels.structural ? "Configuration valide" : "Configuration incomplète"}
            </Badge>
            <Badge tone={ready.levels.serving ? "ok" : "warn"} dot>
              {ready.levels.serving ? `${ready.models_ready.length} modèle${ready.models_ready.length > 1 ? "s" : ""} en mémoire` : "Aucun modèle servi"}
            </Badge>
          </div>
        )
      }
    >
      {ready === null || details.length === 0 ? (
        <p className="px-4 pb-4 text-xs text-[var(--text-muted)]">
          {ready !== null || failed ? "Le détail des vérifications n'a pas pu être lu." : "Chargement…"}
        </p>
      ) : (
        <>
          {problems.length > 0 && <Checks checks={problems} />}
          <details className="group">
            <summary className="flex cursor-pointer items-center gap-2 border-t border-[var(--border-subtle)] px-4 py-2.5 text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)]">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--signal-ok)]" aria-hidden="true" />
              {passed} vérification{passed > 1 ? "s" : ""} réussie{passed > 1 ? "s" : ""}
              {skipped > 0 && `, ${skipped} sans objet`}
              <span className="ml-auto text-[11px] text-[var(--text-muted)] group-open:hidden">Voir</span>
              <span className="ml-auto hidden text-[11px] text-[var(--text-muted)] group-open:inline">Replier</span>
            </summary>
            <Checks checks={others} />
          </details>
        </>
      )}
    </Card>
  );
}
