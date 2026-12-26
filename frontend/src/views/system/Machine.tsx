import type { ReactNode } from "react";
import { Badge, TechTag } from "../../components/Badge";
import { InfoHint, Meter } from "../../components/charts";
import { formatBytes, formatCelsius, formatDecimal, formatExactInt, formatGb, formatInstant, formatMb, formatMhz, formatWatts } from "../../lib/format";
import type { Insight } from "../../lib/insights";
import { throttleLabel } from "../../lib/labels";
import { routeHref } from "../../lib/urlState";
import type { SystemHardwareResponse, VramBudget } from "../../types/api";
import type { LiveGpu, LiveHost, LiveSnapshot } from "../../types/insights";
import { missingProbes } from "../live/diagnosis";
import { ActionLink, Card } from "../user/parts";

export function Fact({ label, definition, mono = false, children }: { label: string; definition?: ReactNode; mono?: boolean; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="flex items-center gap-1 text-[11px] text-[var(--text-muted)]">
        {label}
        {definition && <InfoHint label={label}>{definition}</InfoHint>}
      </dt>
      <dd className={`mt-0.5 text-xs font-medium break-words tabular-nums text-[var(--text-primary)] ${mono ? "font-mono" : ""}`}>{children}</dd>
    </div>
  );
}

interface GpuCard {
  node: string | null;
  uuid: string;
  name: string;
  visible: boolean;
  driver: string | null;
  compute: string | null;
  usedMb: number | null;
  totalMb: number | null;
  live: LiveGpu | null;
}

/** L'inventaire du pilote et le relevé en direct décrivent les mêmes cartes, reliées par UUID. */
function gpuCards(budget: VramBudget | undefined, live: readonly LiveGpu[]): GpuCard[] {
  const byUuid = new Map(live.map((g) => [g.uuid, g]));
  const known = (budget?.gpu_measurement?.devices ?? []).map((d) => {
    const now = byUuid.get(d.uuid) ?? null;
    byUuid.delete(d.uuid);
    return {
      node: now?.node ?? null,
      uuid: d.uuid,
      name: d.name || now?.name || "GPU",
      visible: Boolean(d.visible),
      driver: d.driver_version || null,
      compute: d.compute_capability || null,
      usedMb: d.memory_used_mb ?? now?.memory_used_mb ?? null,
      totalMb: d.memory_total_mb ?? now?.memory_total_mb ?? null,
      live: now,
    };
  });
  const others = [...byUuid.values()].map((g) => ({
    node: g.node,
    uuid: g.uuid,
    name: g.name,
    visible: g.visible,
    driver: null,
    compute: null,
    usedMb: g.memory_used_mb,
    totalMb: g.memory_total_mb,
    live: g,
  }));
  return [...known, ...others];
}

function gpuState(g: LiveGpu): string {
  return [
    g.utilization_pct !== null && `occupé à ${formatDecimal(g.utilization_pct, 0)} %`,
    g.temperature_c !== null && formatCelsius(g.temperature_c),
    g.power_w !== null && formatWatts(g.power_w),
    g.clock_sm_mhz !== null && `${formatMhz(g.clock_sm_mhz)}${g.clock_sm_max_mhz !== null ? ` sur ${formatMhz(g.clock_sm_max_mhz)}` : ""}`,
  ]
    .filter(Boolean)
    .join(", ");
}

function GpuBlock({ gpu, showNode, fresh }: { gpu: GpuCard; showNode: boolean; fresh: boolean }) {
  const now = fresh && gpu.live ? gpuState(gpu.live) : "";
  const throttled = fresh ? (gpu.live?.throttle_reasons ?? []) : [];
  return (
    <li className="space-y-2 px-4 py-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold text-[var(--text-primary)]">{gpu.name}</span>
        {showNode && gpu.node && <TechTag>{gpu.node}</TechTag>}
        {!gpu.visible && (
          <span title="Écarté par CUDA_VISIBLE_DEVICES : la gateway ne l'utilise pas.">
            <Badge tone="neutral">Non utilisé</Badge>
          </span>
        )}
        {throttled.map((code) => (
          <span key={code} title={throttleLabel(code).explain}>
            <Badge tone={throttleLabel(code).tone}>{throttleLabel(code).label}</Badge>
          </span>
        ))}
      </div>
      {now && <p className="text-xs text-[var(--text-secondary)]">En ce moment : {now}.</p>}
      {gpu.totalMb ? (
        <Meter label="Mémoire GPU" value={gpu.usedMb} max={gpu.totalMb} unit={{ format: formatMb, axis: () => ({ factor: 1, label: "" }) }} warn={gpu.totalMb * 0.92} danger={gpu.totalMb * 0.98} />
      ) : null}
      <p className="font-mono text-[11px] break-all text-[var(--text-muted)]">
        {[gpu.driver && `pilote ${gpu.driver}`, gpu.compute && `compute ${gpu.compute}`, gpu.uuid].filter(Boolean).join(" · ")}
      </p>
    </li>
  );
}

function HostBlock({ host, showNode }: { host: LiveHost; showNode: boolean }) {
  const total = host.memory_total_bytes;
  const used = total !== null && host.memory_available_bytes !== null ? total - host.memory_available_bytes : null;
  const bytes = { format: formatBytes, axis: () => ({ factor: 1, label: "" }) };
  return (
    <div className="space-y-3">
      {showNode && <TechTag>{host.node}</TechTag>}
      <div className="grid gap-4 sm:grid-cols-2">
        <Meter
          label="Mémoire vive"
          value={used}
          max={total}
          unit={bytes}
          warn={total === null ? undefined : total * 0.9}
          danger={total === null ? undefined : total * 0.97}
          detail={host.swap_used_bytes ? `${formatBytes(host.swap_used_bytes)} de swap utilisés.` : undefined}
        />
        <Meter
          label="Processeur"
          value={host.cpu_pct}
          max={100}
          unit="percent"
          hideMax
          warn={90}
          detail={host.load_5m !== null ? `Charge ${formatDecimal(host.load_5m, 1)} sur 5 min${host.cores ? ` pour ${formatExactInt(host.cores)} cœurs` : ""}.` : undefined}
        />
      </div>
    </div>
  );
}

function liveNote(live: Insight<LiveSnapshot>): string | null {
  if (live.data === null) return live.error ? `État en direct illisible : ${live.error}` : null;
  if (!live.data.enabled) return "Télémétrie désactivée (TELEMETRY_ENABLED=false) : seules les caractéristiques fixes sont connues.";
  if (live.data.stale) return `Relevé interrompu${live.data.ts ? ` depuis le ${formatInstant(live.data.ts)}` : ""} : l'état en direct n'est pas affiché.`;
  const missing = missingProbes(live.data).filter((m) => m.startsWith("GPU") || m.startsWith("machine"));
  return missing.length > 0 ? `Mesures manquantes : ${missing.join(", ")}.` : null;
}

export function Machine({ hw, budget, live }: { hw: SystemHardwareResponse | null; budget: VramBudget | undefined; live: Insight<LiveSnapshot> }) {
  const fresh = Boolean(live.data?.enabled && !live.data.stale);
  const hosts = fresh ? live.data!.hosts : [];
  const gpus = gpuCards(budget, fresh ? (live.data?.gpus ?? []) : []);
  const nodes = new Set([...hosts.map((h) => h.node), ...gpus.map((g) => g.node)].filter(Boolean)).size;
  const net = budget?.budget_net_gb ?? hw?.hardware.budget_net_gb ?? null;
  const note = liveNote(live);
  return (
    <Card
      flush
      title="Machine et GPU"
      subtitle={hw?.hardware.unified_memory ? "Mémoire unifiée : modèles, système et autres programmes puisent dans la même réserve." : undefined}
      aside={<ActionLink href={routeHref("live")}>Voir en direct</ActionLink>}
    >
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 px-4 pb-4 sm:flex sm:flex-wrap sm:gap-x-10">
        <Fact label="GPU principal">{hw?.hardware.gpu_name || "Aucun GPU détecté"}</Fact>
        <Fact label="Système">
          {hw?.hardware.platform_system === "darwin" ? "macOS" : hw?.hardware.platform_system === "linux" ? "Linux" : (hw?.hardware.platform_system ?? "—")}
          {hw?.hardware.cpu_cores ? `, ${hw.hardware.cpu_cores} cœurs` : ""}
        </Fact>
        {hosts.length === 0 && <Fact label="Mémoire vive">{formatGb(hw?.hardware.ram_total_gb)}</Fact>}
        <Fact
          label="Budget des modèles"
          definition={`Mémoire GPU que la gateway s'autorise à remplir : le total déclaré (${formatGb(budget?.total_gb)}), moins la réserve${budget?.overhead_gb != null ? ` de ${formatGb(budget.overhead_gb)}` : ""}${budget?.safety_margin != null ? ` et la marge de ${formatDecimal(budget.safety_margin * 100, 0)} %` : ""}.`}
        >
          {formatGb(net)} sur {formatGb(budget?.total_gb ?? hw?.hardware.total_vram_gb)}
        </Fact>
      </dl>
      {hosts.length > 0 && (
        <div className="space-y-4 border-t border-[var(--border-subtle)] px-4 py-3.5">
          {hosts.map((h) => (
            <HostBlock key={h.node} host={h} showNode={nodes > 1} />
          ))}
        </div>
      )}
      {gpus.length > 0 && (
        <ul className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)]">
          {gpus.map((g) => (
            <GpuBlock key={`${g.node}-${g.uuid}`} gpu={g} showNode={nodes > 1} fresh={fresh} />
          ))}
        </ul>
      )}
      {note && <p className="mt-auto border-t border-[var(--border-subtle)] px-4 py-2.5 text-[11px] leading-relaxed text-[var(--text-muted)]">{note}</p>}
    </Card>
  );
}
