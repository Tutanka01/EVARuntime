import { useEffect, useState } from "react";
import {
  AlertTriangle,
  PowerOff,
  CheckCircle2,
  XCircle,
  MinusCircle,
  Pause,
  Play,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatGb } from "../lib/format";
import type {
  ClusterNodeStatus,
  ClusterResponse,
  GatewayStatus,
  ReadinessResponse,
  SystemHardwareResponse,
} from "../types/api";
import { Badge, TechTag } from "../components/Badge";
import { Button } from "../components/Button";
import { Modal } from "../components/Modal";
import { ProgressBar } from "../components/ProgressBar";
import { RuntimeCard } from "../components/RuntimeCard";

interface SystemViewProps {
  status: GatewayStatus | null;
  refreshTick: number;
  onRefreshStatus: () => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

function CheckIcon({ status }: { status: "pass" | "fail" | "warn" | "skip" }) {
  switch (status) {
    case "pass":
      return <CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-ok)] shrink-0" />;
    case "fail":
      return <XCircle className="w-3.5 h-3.5 text-[var(--signal-danger)] shrink-0" />;
    case "warn":
      return <AlertTriangle className="w-3.5 h-3.5 text-[var(--signal-warn)] shrink-0" />;
    default:
      return <MinusCircle className="w-3.5 h-3.5 text-[var(--text-faint)] shrink-0" />;
  }
}

/** Nœud en drain sans copie ni requête en vol : prêt pour la maintenance. */
function isEmptied(n: ClusterNodeStatus): boolean {
  return n.draining && n.active_requests === 0 && n.loaded_models.length === 0;
}

function NodeStatus({ node }: { node: ClusterNodeStatus }) {
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap gap-1">
        {node.online ? (
          <Badge tone="ok" dot mono>
            ONLINE
          </Badge>
        ) : (
          <Badge tone="danger" dot mono>
            OFFLINE ({node.consecutive_failures})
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

interface DrainTarget {
  node: ClusterNodeStatus;
  /** État demandé : true = mettre en drain, false = reprendre. */
  draining: boolean;
}

function DrainNodeDialog({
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

export function SystemView({
  status,
  refreshTick,
  onRefreshStatus,
  onNotify,
}: SystemViewProps) {
  const [hw, setHw] = useState<SystemHardwareResponse | null>(null);
  const [ready, setReady] = useState<ReadinessResponse | null>(null);
  const [cluster, setCluster] = useState<ClusterResponse | null>(null);
  const [confirmUnloadAll, setConfirmUnloadAll] = useState(false);
  const [unloadingAll, setUnloadingAll] = useState(false);
  const [drainTarget, setDrainTarget] = useState<DrainTarget | null>(null);
  const [drainBusy, setDrainBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      api.getSystemHardware().catch(() => null),
      api.getReady().catch(() => null),
      api.getCluster().catch(() => null),
    ]).then(([h, r, c]) => {
      if (cancelled) return;
      setHw(h);
      setReady(r);
      setCluster(c);
    });
    return () => {
      cancelled = true;
    };
  }, [refreshTick]);

  // Drain en cours (copies ou requêtes restantes) : la table suit la
  // convergence jusqu'à « Vidé » sans attendre un rafraîchissement manuel.
  const drainConverging = cluster?.nodes.some((n) => n.draining && !isEmptied(n)) ?? false;
  useEffect(() => {
    if (!drainConverging) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState !== "visible") return;
      api
        .getCluster()
        .then(setCluster)
        .catch(() => {});
    }, 5000);
    return () => window.clearInterval(timer);
  }, [drainConverging]);

  async function handleSetDraining() {
    if (!drainTarget) return;
    const { node, draining } = drainTarget;
    setDrainBusy(true);
    try {
      const entry = await api.setNodeDraining(node.node_id, draining);
      setCluster((c) =>
        c ? { ...c, nodes: c.nodes.map((n) => (n.node_id === entry.node_id ? entry : n)) } : c
      );
      setDrainTarget(null);
      onNotify(
        "success",
        !draining
          ? `Nœud « ${entry.node_id} » sorti du drain : il reçoit de nouveau des placements.`
          : isEmptied(entry)
            ? `Nœud « ${entry.node_id} » en drain, déjà vidé : prêt pour la maintenance.`
            : `Nœud « ${entry.node_id} » en drain : ${entry.active_requests} requête(s) en cours, ` +
              `${entry.loaded_models.length} copie(s) à décharger.`
      );
      onRefreshStatus();
    } catch (err) {
      setDrainTarget(null);
      onNotify(
        "error",
        err instanceof ApiError ? err.detail : "Impossible de modifier le drain du nœud."
      );
    } finally {
      setDrainBusy(false);
    }
  }

  async function handleUnloadAll() {
    setUnloadingAll(true);
    try {
      const res = await api.unloadAllModels();
      setConfirmUnloadAll(false);
      onNotify("success", res.message);
      onRefreshStatus();
    } catch (err) {
      setConfirmUnloadAll(false);
      onNotify(
        "error",
        err instanceof ApiError
          ? err.detail
          : "Impossible de décharger tous les modèles."
      );
    } finally {
      setUnloadingAll(false);
    }
  }

  const budget = hw?.vram_budget ?? status?.vram_budget;
  const gpuMeasurement = budget?.gpu_measurement;
  const loadedCount = status?.models.filter((m) => m.state === "ready").length ?? 0;
  const isCluster = cluster?.cluster_mode === "cluster";
  // Drain du dernier nœud capable de servir : les requêtes seraient refusées.
  const drainNoFallback =
    drainTarget !== null &&
    !(cluster?.nodes ?? []).some(
      (n) => n.node_id !== drainTarget.node.node_id && n.online && !n.draining
    );
  const drainPinnedModels =
    drainTarget === null
      ? []
      : (status?.models ?? [])
          .filter((m) => m.pin_to_node === drainTarget.node.node_id)
          .map((m) => m.id);

  return (
    <div className="space-y-5">
      <RuntimeCard onNotify={onNotify} refreshTick={refreshTick} />

      {/* Top 2-column grid: Hardware & Operations */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Hardware & llama.cpp runtime */}
        <section className="lg:col-span-7 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-[var(--border-subtle)]">
            <h2 className="text-xs font-semibold text-[var(--text-primary)]">
              Matériel &amp; Runtime llama.cpp
            </h2>
            <div className="flex items-center gap-1.5">
              {hw?.hardware.unified_memory && <TechTag highlight>Mémoire unifiée</TechTag>}
              <TechTag>{hw?.cluster_mode ?? "local"}</TechTag>
            </div>
          </div>

          <dl className="grid grid-cols-2 sm:grid-cols-3 gap-px bg-[var(--border-subtle)] border-b border-[var(--border-subtle)]">
            <div className="p-3.5 bg-[var(--bg-surface)]">
              <dt className="text-[11px] text-[var(--text-muted)]">GPU principal</dt>
              <dd className="text-xs font-mono font-medium text-[var(--text-primary)] mt-1 truncate">
                {hw?.hardware.gpu_name || hw?.hardware.platform_system || "—"}
              </dd>
            </div>
            <div className="p-3.5 bg-[var(--bg-surface)]">
              <dt className="text-[11px] text-[var(--text-muted)]">Budget net / total</dt>
              <dd className="text-xs font-mono font-medium tabular-nums text-[var(--text-primary)] mt-1">
                {formatGb(hw?.hardware.budget_net_gb)} / {formatGb(hw?.hardware.total_vram_gb)}
              </dd>
            </div>
            <div className="p-3.5 bg-[var(--bg-surface)] col-span-2 sm:col-span-1">
              <dt className="text-[11px] text-[var(--text-muted)]">Cœurs CPU</dt>
              <dd className="text-xs font-mono font-medium tabular-nums text-[var(--text-primary)] mt-1">
                {hw?.hardware.cpu_cores ?? "—"}
              </dd>
            </div>
          </dl>

          <dl className="grid grid-cols-1 sm:grid-cols-3 gap-px bg-[var(--border-subtle)]">
            <div className="p-3.5 bg-[var(--bg-surface)]">
              <dt className="text-[11px] text-[var(--text-muted)]">Build llama-server</dt>
              <dd className="text-xs font-mono font-semibold text-[var(--accent-text)] mt-1">
                {hw?.llama_build ? `b${hw.llama_build}` : "—"}
              </dd>
            </div>
            <div className="sm:col-span-2 p-3.5 bg-[var(--bg-surface)]">
              <dt className="text-[11px] text-[var(--text-muted)]">Version brute</dt>
              <dd className="text-[11px] font-mono text-[var(--text-secondary)] mt-1 truncate">
                {hw?.llama_version_raw ?? "Non sondée (mode cluster ou indisponible)"}
              </dd>
            </div>
          </dl>

          {/* GPU Devices by UUID */}
          {gpuMeasurement && gpuMeasurement.devices.length > 0 && (
            <div className="border-t border-[var(--border-subtle)]">
              <div className="flex items-center justify-between px-4 py-2.5 bg-[var(--bg-canvas)] border-b border-[var(--border-subtle)]">
                <span className="text-[11px] font-medium text-[var(--text-muted)]">
                  Inventaire GPU (UUID)
                </span>
                <Badge
                  tone={gpuMeasurement.status === "measured" ? "ok" : "warn"}
                  dot
                  mono
                >
                  {gpuMeasurement.status}
                </Badge>
              </div>

              <div className="divide-y divide-[var(--border-subtle)]">
                {gpuMeasurement.devices.map((d) => {
                  const usedMb = d.memory_used_mb ?? 0;
                  const totalMb = d.memory_total_mb ?? 0;
                  const pct = totalMb > 0 ? (usedMb / totalMb) * 100 : 0;
                  return (
                    <div key={d.uuid} className="px-4 py-3 space-y-2 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-medium text-[var(--text-primary)]">
                            {d.name || "GPU"}
                          </span>
                          <Badge tone={d.visible ? "ok" : "neutral"}>
                            {d.visible ? "Visible" : "Masqué"}
                          </Badge>
                        </div>
                        <span className="font-mono text-[11px] text-[var(--text-muted)]">
                          {d.uuid}
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)] tabular-nums">
                        <span>
                          Driver {d.driver_version || "—"} • CC {d.compute_capability || "—"}
                        </span>
                        <span className="text-[var(--text-secondary)]">
                          {d.memory_used_mb !== null && d.memory_used_mb !== undefined
                            ? `${(d.memory_used_mb / 1024).toFixed(2)} Go`
                            : "—"}
                          {totalMb > 0 ? ` / ${(totalMb / 1024).toFixed(1)} Go` : ""}
                        </span>
                      </div>
                      {totalMb > 0 && (
                        <ProgressBar
                          value={pct}
                          variant={pct > 90 ? "danger" : pct > 75 ? "warn" : "accent"}
                          size="xs"
                          label={d.uuid}
                        />
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>

        {/* Operations, Capacity Queue & Bootstrap Transitions */}
        <section className="lg:col-span-5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col">
          <div className="flex items-center justify-between gap-2 px-4 py-3 border-b border-[var(--border-subtle)]">
            <h2 className="text-xs font-semibold text-[var(--text-primary)]">
              Contrôles &amp; file d&apos;admission
            </h2>
            <Button
              variant="secondary"
              size="xs"
              disabled={loadedCount === 0}
              onClick={() => setConfirmUnloadAll(true)}
              className="hover:border-[var(--signal-danger-border)] hover:text-[var(--signal-danger-text)]"
            >
              <PowerOff className="w-3 h-3" />
              <span>Tout décharger ({loadedCount})</span>
            </Button>
          </div>

          <div className="p-4 space-y-5 flex-1">
            {/* VRAM Admission Queue */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-[11px] font-medium text-[var(--text-secondary)]">
                  File d&apos;admission VRAM
                  {isCluster && <TechTag>cluster</TechTag>}
                </span>
                {status?.capacity_queue && (
                  <Badge
                    tone={status.capacity_queue.enabled ? "ok" : "neutral"}
                    dot
                  >
                    {status.capacity_queue.enabled ? "Active" : "Désactivée"}
                  </Badge>
                )}
              </div>

              {status?.capacity_queue ? (
                <div className="grid grid-cols-3 divide-x divide-[var(--border-subtle)] rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-xs">
                  <div className="p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">En attente</div>
                    <div className="font-mono font-semibold tabular-nums mt-0.5">
                      {status.capacity_queue.waiters}
                    </div>
                  </div>
                  <div className="p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">Max waiters</div>
                    <div className="font-mono font-semibold tabular-nums mt-0.5">
                      {status.capacity_queue.max_waiters}
                    </div>
                  </div>
                  <div className="p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">Timeout</div>
                    <div className="font-mono font-semibold tabular-nums mt-0.5">
                      {status.capacity_queue.timeout_seconds}s
                    </div>
                  </div>
                </div>
              ) : (
                <p className="text-xs text-[var(--text-muted)]">
                  File d&apos;admission non exposée par la gateway.
                </p>
              )}
            </div>

            {/* Bootstrap-sync transitions */}
            <div className="space-y-2 pt-4 border-t border-[var(--border-subtle)]">
              <div className="text-[11px] font-medium text-[var(--text-secondary)]">
                Transitions bootstrap-sync
              </div>
              {status?.bootstrap_transitions && status.bootstrap_transitions.length > 0 ? (
                <div className="space-y-2">
                  {status.bootstrap_transitions.map((b) => (
                    <div
                      key={b.model_id}
                      className="flex items-center justify-between gap-2 px-3 py-2 rounded-md border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] text-xs"
                    >
                      <div className="min-w-0">
                        <span className="font-mono font-medium text-[var(--text-primary)]">
                          {b.model_id}
                        </span>
                        <span className="text-[11px] text-[var(--text-muted)] ml-2">
                          rollbacks : {b.rollback_attempts}
                        </span>
                      </div>
                      <Badge
                        tone={b.phase === "rolling_back" ? "danger" : "warn"}
                        mono
                      >
                        {b.phase}
                        {b.lease_expired ? " (expiré)" : ""}
                      </Badge>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-[var(--text-muted)]">
                  Aucune transition bootstrap provisoire en cours.
                </p>
              )}
            </div>
          </div>
        </section>
      </div>

      {/* Live Readiness (/ready) */}
      <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)]">
          <div className="flex items-center gap-2">
            <h2 className="text-xs font-semibold text-[var(--text-primary)]">
              Readiness structurelle &amp; de service
            </h2>
            <TechTag>/ready</TechTag>
          </div>
          {ready && (
            <div className="flex items-center gap-1.5">
              <Badge tone={ready.levels.liveness ? "ok" : "danger"} dot>
                Liveness
              </Badge>
              <Badge tone={ready.levels.structural ? "ok" : "danger"} dot>
                Structural
              </Badge>
              <Badge tone={ready.levels.serving ? "ok" : "warn"} dot>
                Serving ({ready.models_ready.length})
              </Badge>
            </div>
          )}
        </div>

        {ready?.details ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-px bg-[var(--border-subtle)]">
            {ready.details.map((c) => (
              <div
                key={c.name}
                className="flex items-start gap-2.5 px-4 py-3 text-xs bg-[var(--bg-surface)]"
              >
                <div className="pt-0.5">
                  <CheckIcon status={c.status} />
                </div>
                <div className="min-w-0 flex-1 space-y-0.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-medium text-[var(--text-primary)] truncate">
                      {c.name}
                    </span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {!c.critical && <TechTag>info</TechTag>}
                      <Badge
                        tone={
                          c.status === "pass"
                            ? "ok"
                            : c.status === "fail"
                              ? "danger"
                              : c.status === "warn"
                                ? "warn"
                                : "neutral"
                        }
                        mono
                      >
                        {c.code}
                      </Badge>
                    </div>
                  </div>
                  <p className="text-[11px] text-[var(--text-muted)] break-words leading-relaxed">
                    {c.message}
                  </p>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="px-4 py-6 text-xs text-[var(--text-muted)]">
            Résultats de readiness indisponibles.
          </div>
        )}
      </section>

      {/* Cluster Nodes */}
      {cluster && cluster.cluster_mode === "cluster" && (
        <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)]">
            <h2 className="text-xs font-semibold text-[var(--text-primary)]">
              Nœuds du cluster
            </h2>
            <span className="font-mono text-[11px] text-[var(--text-muted)]">
              {cluster.nodes.length} nœud(s)
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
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
                          disabled={drainBusy}
                          onClick={() => setDrainTarget({ node: n, draining: !n.draining })}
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
        </section>
      )}

      <DrainNodeDialog
        target={drainTarget}
        noFallback={drainNoFallback}
        pinnedModels={drainPinnedModels}
        busy={drainBusy}
        onCancel={() => setDrainTarget(null)}
        onConfirm={() => void handleSetDraining()}
      />

      {/* Unload All Confirmation Modal */}
      <Modal
        open={confirmUnloadAll}
        onClose={() => setConfirmUnloadAll(false)}
        title="Décharger tous les modèles ?"
        subtitle="POST /admin/unload — libère 100 % de la VRAM GPU"
        size="md"
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirmUnloadAll(false)}>
              Annuler
            </Button>
            <Button
              variant="danger"
              disabled={unloadingAll}
              onClick={handleUnloadAll}
            >
              {unloadingAll ? "Déchargement…" : "Tout décharger"}
            </Button>
          </>
        }
      >
        <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
          Tous les processus <code className="font-mono text-[var(--text-primary)]">llama-server</code>{" "}
          actifs seront drainés puis arrêtés. Si une génération est encore en vol après le
          délai de drain, l&apos;opération sera refusée en 409 sans interrompre aucun flux.
        </p>
      </Modal>
    </div>
  );
}
