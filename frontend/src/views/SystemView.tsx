import { useEffect, useState } from "react";
import { Button } from "../components/Button";
import { InfoHint } from "../components/charts";
import { Modal } from "../components/Modal";
import { RuntimeCard } from "../components/RuntimeCard";
import { api, ApiError } from "../lib/api";
import { formatInstant, formatSeconds } from "../lib/format";
import { insights, useInsight } from "../lib/insights";
import type { ClusterResponse, GatewayStatus, ReadinessResponse, SystemHardwareResponse } from "../types/api";
import type { PostureInsights } from "../types/insights";
import { ClusterNodes, DrainNodeDialog, isEmptied, type DrainTarget } from "./system/ClusterNodes";
import { Controls } from "./system/Controls";
import { Machine } from "./system/Machine";
import { Readiness } from "./system/Readiness";
import { Database, Disks } from "./system/Storage";
import { Autotune, Integrity } from "./system/Upkeep";

interface SystemViewProps {
  status: GatewayStatus | null;
  refreshTick: number;
  onRefreshStatus: () => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

function Identity({ posture, hw, mode }: { posture: PostureInsights | null; hw: SystemHardwareResponse | null; mode: string | null }) {
  const g = posture?.gateway;
  const facts = [
    { label: "Gateway", value: g ? `v${g.version}` : "—", detail: g ? `schéma de base v${g.schema_version}` : null },
    { label: "En service depuis", value: formatSeconds(g?.uptime_seconds), detail: g ? `démarrée le ${formatInstant(g.started_at)}` : null },
    {
      label: "Mode",
      value: mode === "cluster" ? "Cluster" : mode === "local" ? "Local" : "—",
      detail: mode === "cluster" ? "modèles sur des nœuds distants" : mode === "local" ? "modèles sur cette machine" : null,
    },
    { label: "Moteur llama.cpp", value: hw?.llama_build ? `b${hw.llama_build}` : "—", detail: hw && !hw.llama_build ? "non sondé (cluster ou indisponible)" : null, hint: hw?.llama_version_raw },
  ];
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--border-subtle)] lg:grid-cols-4">
      {facts.map((f) => (
        <div key={f.label} className="min-w-0 bg-[var(--bg-surface)] px-4 py-3">
          <dt className="flex items-center gap-1 text-[11px] text-[var(--text-secondary)]">
            {f.label}
            {f.hint && (
              <InfoHint label="Version complète">
                <span className="font-mono text-[11px] break-words">{f.hint}</span>
              </InfoHint>
            )}
          </dt>
          <dd className="mt-1 text-base font-semibold tracking-tight tabular-nums text-[var(--text-primary)]">
            {f.value}
            {f.detail && <span className="block text-[11px] font-normal tracking-normal text-[var(--text-muted)]">{f.detail}</span>}
          </dd>
        </div>
      ))}
    </dl>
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
  const [readFailed, setReadFailed] = useState(false);
  const [cluster, setCluster] = useState<ClusterResponse | null>(null);
  const [confirmUnloadAll, setConfirmUnloadAll] = useState(false);
  const [unloadingAll, setUnloadingAll] = useState(false);
  const [drainTarget, setDrainTarget] = useState<DrainTarget | null>(null);
  const [drainBusy, setDrainBusy] = useState(false);
  const posture = useInsight((s) => insights.posture(s), [refreshTick]);
  const live = useInsight((s) => insights.live(s), [refreshTick], { pollMs: 10_000 });
  const schedule = useInsight(() => api.getAutotuneSchedule(), [refreshTick]);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      api.getSystemHardware().catch(() => null),
      api.getReady().catch(() => null),
      api.getCluster().catch(() => null),
    ]).then(([h, r, c]) => {
      if (cancelled) return;
      // Une lecture manquée garde le dernier état connu à l'écran.
      if (h) setHw(h);
      if (c) setCluster(c);
      setReady(r);
      setReadFailed(r === null);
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
  const loadedCount = status?.models.filter((m) => m.state === "ready").length ?? 0;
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
    <div className="space-y-4">
      <Readiness ready={ready} failed={readFailed} />
      <Identity posture={posture.data} hw={hw} mode={cluster?.cluster_mode ?? hw?.cluster_mode ?? null} />

      {cluster?.cluster_mode === "cluster" && <ClusterNodes cluster={cluster} busy={drainBusy} onDrain={setDrainTarget} />}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 [&>*]:min-w-0 [&>*:first-child]:lg:col-span-7 [&>*:last-child]:lg:col-span-5">
        <Machine hw={hw} budget={budget} live={live} />
        <Controls status={status} loaded={loadedCount} onUnloadAll={() => setConfirmUnloadAll(true)} />
      </div>

      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12 [&>*]:min-w-0">
        <div className="lg:col-span-7">
          <Database posture={posture.data} error={posture.error} now={posture.updatedAt ?? 0} />
        </div>
        <div className="space-y-4 lg:col-span-5">
          <Disks posture={posture.data} hosts={live.data?.enabled && !live.data.stale ? live.data.hosts : []} now={posture.updatedAt ?? 0} />
          <Integrity posture={posture.data} error={posture.error} />
        </div>
      </div>

      <RuntimeCard onNotify={onNotify} refreshTick={refreshTick} />
      <Autotune schedule={schedule} />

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
        subtitle="Toute la mémoire GPU occupée par les modèles est libérée."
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
