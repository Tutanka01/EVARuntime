import { PowerOff } from "lucide-react";
import { Badge } from "../../components/Badge";
import { Button } from "../../components/Button";
import { Meter } from "../../components/charts";
import { formatExactInt } from "../../lib/format";
import { routeHref } from "../../lib/urlState";
import type { GatewayStatus } from "../../types/api";
import { ActionLink, Card } from "../user/parts";

export function Controls({ status, loaded, onUnloadAll }: { status: GatewayStatus | null; loaded: number; onUnloadAll: () => void }) {
  const queue = status?.capacity_queue;
  const transitions = status?.bootstrap_transitions ?? [];
  return (
    <Card
      title="Exploitation"
      aside={
        <Button size="xs" disabled={loaded === 0} onClick={onUnloadAll} className="hover:border-[var(--signal-danger-border)] hover:text-[var(--signal-danger-text)]">
          <PowerOff className="h-3 w-3" />
          <span>Tout décharger ({loaded})</span>
        </Button>
      }
    >
      <div className="space-y-5">
        {queue?.enabled ? (
          <Meter
            label="File d'attente d'une place en mémoire"
            definition="Requêtes qui attendent qu'un modèle puisse se charger. File pleine, ou délai dépassé : la requête est refusée (503)."
            value={queue.waiters}
            max={queue.max_waiters}
            unit="count"
            warn={queue.max_waiters * 0.5}
            danger={queue.max_waiters * 0.9}
            detail={`Chaque requête attend au plus ${formatExactInt(queue.timeout_seconds)} s.`}
          />
        ) : (
          <div className="space-y-1 text-xs">
            <p className="font-medium text-[var(--text-primary)]">File d&apos;attente {queue ? "désactivée" : "non exposée par la gateway"}</p>
            {queue && <p className="text-[var(--text-muted)]">Sans place en mémoire, une requête est refusée aussitôt (503).</p>}
          </div>
        )}
        <ActionLink href={routeHref("capacity")}>Analyser la capacité</ActionLink>

        <div className="space-y-2 border-t border-[var(--border-subtle)] pt-4">
          <h4 className="text-[11px] font-medium text-[var(--text-secondary)]">Modèles en cours d&apos;installation</h4>
          {transitions.length === 0 ? (
            <p className="text-xs text-[var(--text-muted)]">Aucun : bootstrap-sync n&apos;a pas de changement provisoire à confirmer.</p>
          ) : (
            <ul className="space-y-2">
              {transitions.map((b) => (
                <li key={b.model_id} className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-3 py-2 text-xs">
                  <span className="min-w-0">
                    <span className="font-mono font-medium break-all text-[var(--text-primary)]">{b.model_id}</span>
                    <span className="ml-2 text-[11px] text-[var(--text-secondary)]">
                      {b.rollback_attempts} retour{b.rollback_attempts > 1 ? "s" : ""} arrière tenté{b.rollback_attempts > 1 ? "s" : ""}
                    </span>
                  </span>
                  <Badge tone={b.phase === "rolling_back" ? "danger" : "warn"}>
                    {b.phase === "rolling_back" ? "Retour arrière" : "À confirmer"}
                    {b.lease_expired ? ", délai expiré" : ""}
                  </Badge>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </Card>
  );
}
