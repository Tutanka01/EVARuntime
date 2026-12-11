import { useState } from "react";
import {
  Check,
  Copy,
  ExternalLink,
  FlaskConical,
  Gauge,
  Info,
  OctagonX,
  RefreshCw,
  Search,
  Sparkles,
  TriangleAlert,
} from "lucide-react";
import type { AdviceFinding, AdviceSeverity, ModelAdvice } from "../types/api";
import {
  CONFIDENCE_META,
  formatDeltaGb,
  patchDiff,
  patchReloads,
  type DiffRow,
} from "../lib/advice";
import { Badge } from "./Badge";
import { Button } from "./Button";
import { Modal } from "./Modal";

const SEVERITY_ICON: Record<AdviceSeverity, typeof Info> = {
  blocker: OctagonX,
  warning: TriangleAlert,
  opportunity: Sparkles,
  info: Info,
};

const SEVERITY_ICON_CLASS: Record<AdviceSeverity, string> = {
  blocker: "text-[var(--signal-danger)]",
  warning: "text-[var(--signal-warn)]",
  opportunity: "text-[var(--accent)]",
  info: "text-[var(--text-faint)]",
};

export type FindingActionHandler = (finding: AdviceFinding) => void;

interface FindingCardProps {
  finding: AdviceFinding;
  config: ModelAdvice["config"];
  busy: boolean;
  onApply: FindingActionHandler;
  onAction: FindingActionHandler;
}

export function DiffTable({ rows }: { rows: DiffRow[] }) {
  return (
    <table className="text-[11px] font-mono">
      <tbody>
        {rows.map((r) => (
          <tr key={r.field} className="border-b last:border-b-0 border-[var(--border-subtle)]">
            <td className="py-1 pr-6 text-[var(--text-secondary)] whitespace-nowrap">{r.field}</td>
            <td className="py-1 pr-2 text-[var(--text-muted)] line-through decoration-[var(--text-faint)] whitespace-nowrap">
              {r.before}
            </td>
            <td className="py-1 px-1 text-[var(--text-faint)]">→</td>
            <td className="py-1 pl-1 text-[var(--text-primary)] font-medium break-all">
              {r.after}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function actionLabel(finding: AdviceFinding): { label: string; icon: typeof Info } | null {
  switch (finding.action?.kind) {
    case "benchmark":
      return { label: "Mesurer maintenant", icon: Gauge };
    case "baseline":
      return { label: "Mesure de référence", icon: Gauge };
    case "ab_test":
      return { label: "Mesurer le gain (A/B)", icon: FlaskConical };
    case "search_hub_drafts":
      return { label: "Chercher sur Hugging Face", icon: Search };
    case "convert":
      return { label: "Copier la conversion", icon: Copy };
    default:
      return null;
  }
}

export function FindingCard({ finding, config, busy, onApply, onAction }: FindingCardProps) {
  const [copied, setCopied] = useState(false);
  const Icon = SEVERITY_ICON[finding.severity];
  const confidence = CONFIDENCE_META[finding.confidence];
  const diff = finding.patch ? patchDiff(finding.patch, config) : [];
  // Un patch sans effet sur la configuration courante n'a rien à appliquer.
  const applicable = finding.patch !== null && diff.length > 0;
  const delta = formatDeltaGb(finding.memory_delta_gb);
  const action = actionLabel(finding);
  const convert = finding.action?.kind === "convert" ? finding.action : null;

  async function handleAction() {
    if (convert) {
      try {
        await navigator.clipboard.writeText(convert.convert_command);
        setCopied(true);
        window.setTimeout(() => setCopied(false), 2000);
      } catch {
        // Presse-papiers indisponible (HTTP non sécurisé) : la commande reste affichée.
      }
      return;
    }
    onAction(finding);
  }

  return (
    <article
      className={`rounded-lg border bg-[var(--bg-surface)] px-4 py-3 ${
        finding.severity === "blocker"
          ? "border-[var(--signal-danger-border)]"
          : "border-[var(--border-subtle)]"
      }`}
    >
      <header className="flex items-start gap-2.5">
        <Icon className={`w-4 h-4 mt-px shrink-0 ${SEVERITY_ICON_CLASS[finding.severity]}`} />
        <div className="min-w-0 flex-1">
          <div className="flex items-start justify-between gap-3">
            <h3 className="text-[13px] font-semibold leading-snug text-[var(--text-primary)]">
              {finding.title}
            </h3>
            <span title={confidence.hint} className="shrink-0">
              <Badge tone={confidence.tone}>{confidence.label}</Badge>
            </span>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">
            {finding.detail}
          </p>

          {convert && (
            <pre className="mt-2 px-2.5 py-2 rounded-md bg-[var(--bg-terminal)] text-[10.5px] leading-relaxed font-mono text-zinc-200 whitespace-pre-wrap break-all">
              {convert.convert_command}
            </pre>
          )}

          {diff.length > 0 && (
            <div className="mt-2.5 px-2.5 py-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
              <DiffTable rows={diff} />
            </div>
          )}

          {(applicable || action || finding.docs) && (
            <footer className="mt-2.5 flex flex-wrap items-center gap-2">
              {applicable && (
                <Button
                  variant={finding.severity === "info" ? "secondary" : "primary"}
                  size="xs"
                  disabled={busy}
                  onClick={() => onApply(finding)}
                >
                  <Check className="w-3 h-3" />
                  <span>Appliquer</span>
                </Button>
              )}
              {action && (
                <Button variant="secondary" size="xs" disabled={busy} onClick={handleAction}>
                  {copied ? <Check className="w-3 h-3" /> : <action.icon className="w-3 h-3" />}
                  <span>{copied ? "Copié" : action.label}</span>
                </Button>
              )}
              {delta && (
                <span
                  className={`text-[11px] font-mono ${
                    (finding.memory_delta_gb ?? 0) < 0
                      ? "text-[var(--signal-ok-text)]"
                      : "text-[var(--text-secondary)]"
                  }`}
                  title="Variation de l'empreinte mémoire si le correctif est appliqué"
                >
                  mémoire {delta}
                </span>
              )}
              {finding.fits_after === false && (
                <Badge tone="danger">ne tient plus dans le budget</Badge>
              )}
              {applicable && finding.patch && patchReloads(finding.patch) && (
                <span className="text-[10px] text-[var(--text-muted)]">relance llama-server</span>
              )}
              {finding.docs && (
                <a
                  href={finding.docs}
                  target="_blank"
                  rel="noreferrer noopener"
                  className="ml-auto inline-flex items-center gap-1 text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                >
                  llama.cpp
                  <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </footer>
          )}
        </div>
      </header>
    </article>
  );
}

interface ApplyDialogProps {
  finding: AdviceFinding | null;
  config: ModelAdvice["config"] | null;
  modelId: string;
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}

/** Confirmation d'un correctif : ce qui change, ce que cela coûte, ce qui sera relancé. */
export function ApplyDialog({ finding, config, modelId, busy, onCancel, onConfirm }: ApplyDialogProps) {
  if (!finding || !finding.patch || !config) return null;
  const rows = patchDiff(finding.patch, config);
  const delta = formatDeltaGb(finding.memory_delta_gb);
  const reloads = patchReloads(finding.patch);
  const nothing = rows.length === 0;
  return (
    <Modal
      open
      onClose={onCancel}
      dismissible={!busy}
      title={finding.title}
      subtitle={`Modification de « ${modelId} » dans models.yaml`}
      size="md"
      footer={
        <>
          <Button variant="secondary" disabled={busy} onClick={onCancel}>
            Annuler
          </Button>
          <Button variant="primary" disabled={busy || nothing} onClick={onConfirm}>
            {reloads ? <RefreshCw className="w-3.5 h-3.5" /> : <Check className="w-3.5 h-3.5" />}
            <span>Appliquer</span>
          </Button>
        </>
      }
    >
      {nothing ? (
        <p className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
          <Check className="w-3.5 h-3.5 text-[var(--signal-ok-text)]" />
          Ces réglages sont déjà ceux de la configuration en service : rien à appliquer.
        </p>
      ) : (
      <div className="space-y-3">
        <div className="px-3 py-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)]">
          <DiffTable rows={rows} />
        </div>
        <ul className="space-y-1.5 text-xs text-[var(--text-secondary)] leading-relaxed">
          {delta && (
            <li>
              Empreinte mémoire : <span className="font-mono text-[var(--text-primary)]">{delta}</span>
              {finding.fits_after === false && (
                <span className="text-[var(--signal-danger-text)]"> — dépasse alors le budget.</span>
              )}
            </li>
          )}
          {reloads ? (
            <li>
              Le modèle est déchargé s&apos;il est en service (après drain des requêtes actives) et
              relancé avec ces paramètres à la prochaine requête. Les mesures seront reprises à ce
              chargement.
            </li>
          ) : (
            <li>Aucun redémarrage : seule l&apos;admission par l&apos;ordonnanceur change.</li>
          )}
          {finding.patch.vram_gb === undefined && patchReloads(finding.patch) && (
            <li>
              vram_gb n&apos;est pas modifié : le diagnostic suivant indiquera s&apos;il faut
              l&apos;ajuster.
            </li>
          )}
        </ul>
      </div>
      )}
    </Modal>
  );
}
