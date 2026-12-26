import { AlertTriangle, Pause, Play } from "lucide-react";
import { Badge, TechTag } from "../../components/Badge";
import { Button } from "../../components/Button";
import { Modal } from "../../components/Modal";
import { ProgressBar } from "../../components/ProgressBar";
import { formatGb } from "../../lib/format";
import type { ClusterNodeStatus, ClusterResponse } from "../../types/api";
import { Card } from "../user/parts";

/** Nœud en drain sans copie ni requête en vol : prêt pour la maintenance. */
export function isEmptied(n: ClusterNodeStatus): boolean {
  return n.draining && n.active_requests === 0 && n.loaded_models.length === 0;
}

function NodeStatus({ node }: { node: ClusterNodeStatus }) {
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap gap-1">
        {node.online ? (
          <Badge tone="ok" dot>
            En ligne
          </Badge>
        ) : (
          <Badge tone="danger" dot>
            Hors ligne ({node.consecutive_failures} échecs)
          </Badge>
        )}
        {node.draining &&
          (isEmptied(node) ? (
            <span title="Aucune copie chargée ni requête en vol : prêt pour la maintenance">
              <Badge tone="info" dot>
                Vidé
              </Badge>
            </span>
          ) : (
            <span title="Les requêtes en vol finissent, chaque copie est déchargée dès qu'elle est libre">
              <Badge tone="warn" dot pulse>
                En drain
              </Badge>
            </span>
          ))}
        {node.compatible === false && <Badge tone="danger">Protocole incompatible</Badge>}
      </div>
      {node.compatible === false && (
        <p className="flex items-start gap-1 max-w-[240px] text-[11px] leading-snug text-[var(--signal-danger-text)]">
          <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
          <span>
            Protocole {node.protocol_version ?? "non annoncé"} non pris en charge par cette
            gateway : aligner les versions de la gateway et du node-agent.
          </span>
        </p>
      )}
    </div>
  );
}

export interface DrainTarget {
  node: ClusterNodeStatus;
  /** État demandé : true = mettre en drain, false = reprendre. */
  draining: boolean;
}

export function DrainNodeDialog({
  target,
  noFallback,
  pinnedModels,
  busy,
  onCancel,
  onConfirm,
}: {
  target: DrainTarget | null;
  /** Aucun autre nœud en ligne hors drain ne peut prendre le relais. */
  noFallback: boolean;
  pinnedModels: string[];
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const id = target?.node.node_id ?? "";
  const draining = target?.draining ?? true;
  return (
    <Modal
      open={target !== null}
      onClose={onCancel}
      dismissible={!busy}
      title={draining ? `Drainer le nœud « ${id} » ?` : `Reprendre le nœud « ${id} » ?`}
      subtitle={
        draining
          ? `POST /admin/cluster/nodes/${id}/drain — maintenance du nœud`
          : `DELETE /admin/cluster/nodes/${id}/drain — retour en service`
      }
      size="md"
      footer={
        <>
          <Button variant="secondary" disabled={busy} onClick={onCancel}>
            Annuler
          </Button>
          <Button variant="primary" disabled={busy} onClick={onConfirm}>
            {draining
              ? busy
                ? "Mise en drain…"
                : "Drainer le nœud"
              : busy
                ? "Reprise…"
                : "Reprendre le nœud"}
          </Button>
        </>
      }
    >
      {draining ? (
        <div className="space-y-3 text-xs text-[var(--text-secondary)] leading-relaxed">
          <p>
            Le nœud ne reçoit plus aucun placement : les nouvelles requêtes sont servies par un
            autre nœud, qui charge le modèle au besoin. Les requêtes en cours finissent
            normalement, puis chaque copie est déchargée dès qu&apos;elle est libre.
          </p>
          {(noFallback || pinnedModels.length > 0) && (
            <div className="flex gap-3 p-3 rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] text-[var(--signal-warn-text)]">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div className="space-y-1">
                {noFallback && (
                  <p>
                    Aucun autre nœud en ligne hors drain : les nouvelles requêtes seront
                    refusées (503) jusqu&apos;à la reprise.
                  </p>
                )}
                {pinnedModels.length > 0 && (
                  <p>
                    Modèles épinglés sur ce nœud, refusés pendant le drain :{" "}
                    <span className="font-mono">{pinnedModels.join(", ")}</span>.
                  </p>
                )}
              </div>
            </div>
          )}
          <p className="text-[11px] text-[var(--text-muted)]">
            État non persisté, perdu au redémarrage de la gateway : pour une maintenance
            durable, poser <code className="font-mono">draining: true</code> dans{" "}
            <code className="font-mono">nodes.yaml</code>.
          </p>
        </div>
      ) : (
        <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
          Le nœud redevient candidat au placement et au routage. Rien n&apos;est rechargé
          d&apos;avance : les modèles y reviennent au fil des requêtes.
        </p>
      )}
    </Modal>
  );
}

function summary(nodes: readonly ClusterNodeStatus[]): string {
  const online = nodes.filter((n) => n.online).length;
  const draining = nodes.filter((n) => n.draining).length;
  const incompatible = nodes.filter((n) => n.compatible === false).length;
  return [
    `${online} sur ${nodes.length} en ligne`,
    draining > 0 && `${draining} en drain`,
    incompatible > 0 && `${incompatible} au protocole incompatible`,
  ]
    .filter(Boolean)
    .join(", ")
    .concat(".");
}

export function ClusterNodes({
  cluster,
  busy,
  onDrain,
}: {
  cluster: ClusterResponse;
  busy: boolean;
  onDrain: (target: DrainTarget) => void;
}) {
  return (
    <Card flush title="Nœuds du cluster" subtitle={cluster.nodes.length > 0 ? summary(cluster.nodes) : "Aucun nœud déclaré dans nodes.yaml."}>
      <div className="relative overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] text-[11px] font-medium text-[var(--text-muted)]">
              <th className="text-left px-4 py-2.5">Nœud</th>
              <th className="text-left px-4 py-2.5">Statut</th>
              <th className="text-left px-4 py-2.5">VRAM</th>
              <th className="text-right px-4 py-2.5">Ports libres</th>
              <th className="text-right px-4 py-2.5">Requêtes</th>
              <th className="text-left px-4 py-2.5">Modèles chargés</th>
              <th className="text-right px-4 py-2.5">Maintenance</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {cluster.nodes.map((n) => {
              const total = n.total_vram_gb ?? 0;
              const used = n.used_vram_gb ?? 0;
              const pct = total > 0 ? (used / total) * 100 : 0;
              const agent = [
                n.agent_version ? `agent ${n.agent_version}` : null,
                n.protocol_version != null ? `protocole ${n.protocol_version}` : null,
              ]
                .filter(Boolean)
                .join(" · ");
              return (
                <tr
                  key={n.node_id}
                  className="hover:bg-[var(--bg-subtle)] transition-colors"
                >
                  <td className="px-4 py-3">
                    <div className="font-mono font-medium text-[var(--text-primary)]">
                      {n.node_id}
                    </div>
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">
                      {n.base_url}
                    </div>
                    {agent && (
                      <div className="text-[11px] font-mono text-[var(--text-muted)]">
                        {agent}
                      </div>
                    )}
                  </td>
                  <td className="px-4 py-3">
                    <NodeStatus node={n} />
                  </td>
                  <td className="px-4 py-3 min-w-[170px]">
                    <div className="space-y-1.5 max-w-[200px]">
                      <div className="text-[11px] font-mono tabular-nums text-[var(--text-secondary)]">
                        {formatGb(used)} / {formatGb(total)}
                      </div>
                      <ProgressBar
                        value={pct}
                        variant={pct > 90 ? "danger" : pct > 75 ? "warn" : "accent"}
                        size="xs"
                        label={n.node_id}
                      />
                    </div>
                  </td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                    {n.free_ports ?? "—"}
                  </td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                    {n.active_requests}
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex flex-wrap gap-1">
                      {n.loaded_models.length === 0 ? (
                        <span className="text-[var(--text-faint)]">—</span>
                      ) : (
                        n.loaded_models.map((lm) => (
                          <TechTag key={lm.model_id}>
                            {lm.model_id} · {formatGb(lm.vram_gb)}
                            {lm.active_requests > 0 ? ` · ${lm.active_requests} req.` : ""}
                          </TechTag>
                        ))
                      )}
                    </div>
                  </td>
                  <td className="px-4 py-3 text-right">
                    <Button
                      variant="secondary"
                      size="xs"
                      disabled={busy}
                      onClick={() => onDrain({ node: n, draining: !n.draining })}
                    >
                      {n.draining ? (
                        <Play className="w-3 h-3" />
                      ) : (
                        <Pause className="w-3 h-3" />
                      )}
                      <span>{n.draining ? "Reprendre" : "Drainer"}</span>
                    </Button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
