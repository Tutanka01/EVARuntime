import { useEffect, useRef, useState } from "react";
import { Check, Download, Loader2, Search, X } from "lucide-react";
import { api, ApiError } from "../lib/api";
import { formatDecimal, formatExactInt, formatGb } from "../lib/format";
import type {
  AdviceFinding,
  AdvicePatch,
  DraftCandidate,
  DraftSearchResponse,
  HubPullJob,
  KvCacheType,
  ModelAdvice,
  SpeculativeParams,
  SpeculativeType,
} from "../types/api";
import { Badge, TechTag } from "./Badge";
import { isDraftCapableType, SPEC_TUNABLES } from "../lib/llamaCmd";
import { Button } from "./Button";
import { Modal } from "./Modal";
import { ProgressBar } from "./ProgressBar";

// Contexte servant seulement à l'estimation du téléchargement : un draft
// hérite du contexte de la cible au chargement.
const DRAFT_PULL_CTX = 4096;
const DRAFT_MAX_START = 8;
const MTP_DRAFT_MAX_START = 3;

const SPEC_TYPE_LABELS: Record<SpeculativeType, string> = {
  mtp: "MTP",
  draft: "Modèle draft",
  eagle3: "EAGLE-3",
  dflash: "DFlash",
  dflash2: "DFlash 2",
  "ngram-mod": "N-gram Mod",
  "ngram-simple": "N-gram Simple",
  "ngram-cache": "N-gram Cache",
};

const CANDIDATE_TYPE_TAG: Partial<Record<NonNullable<DraftCandidate["spec_type"]>, string>> = {
  mtp: "MTP",
  eagle3: "EAGLE-3",
  dflash: "DFlash",
  dflash2: "DFlash 2",
};

function fileBasename(path: string): string {
  return path.split("/").pop() || path;
}

type Notify = (kind: "success" | "error" | "warning" | "info", msg: string) => void;

interface DraftFinderProps {
  modelId: string;
  advice: ModelAdvice;
  busy: boolean;
  searchRequest: number;
  onUseDraft: (patch: AdvicePatch, label: string) => void;
  onDownloaded: () => void;
  onNotify: Notify;
}

function CompatBadge({ c }: { c: DraftCandidate }) {
  if (c.compat.status === "incompatible") return <Badge tone="danger">vocabulaire différent</Badge>;
  if (c.compat.status === "unknown") return <Badge tone="neutral">non vérifiable</Badge>;
  if (!c.useful) return <Badge tone="warn">trop gros</Badge>;
  return (
    <Badge tone="ok">{c.compat.confidence === "verified" ? "compatible · vérifié" : "compatible"}</Badge>
  );
}

// Provenance d'un candidat Hugging Face : table revue, saisie, ou recherche élargie.
const PROVENANCE: Record<NonNullable<DraftCandidate["provenance"]>, { label: string; title: string }> = {
  curated: { label: "table revue", title: "Famille connue d'EVARuntime, revue à la main" },
  operator: { label: "dépôt saisi", title: "Dépôt indiqué dans le champ de recherche" },
  discovered: {
    label: "découvert",
    title: "Trouvé par recherche sur le Hub (même éditeur, même famille), vérifié comme les autres",
  },
};

const FULL_PRECISION = new Set(["f32", "f16", "bf16"]);

/** Cache du draft : celui de la cible s'il est quantisé, q8_0 sinon (même règle que la gateway). */
function draftCache(type: KvCacheType): KvCacheType {
  return FULL_PRECISION.has(type) ? "q8_0" : type;
}

function draftPatch(
  path: string,
  advice: ModelAdvice,
  specType: NonNullable<DraftCandidate["spec_type"]> = "draft"
): AdvicePatch {
  const current = advice.config.speculative;
  const sameType = current?.type === specType;
  const tunables = SPEC_TUNABLES[specType];
  const next: Partial<SpeculativeParams> = {
    type: specType,
    draft_path: path,
    draft_max:
      sameType && current?.draft_max != null
        ? current.draft_max
        : specType === "mtp"
          ? MTP_DRAFT_MAX_START
          : DRAFT_MAX_START,
    draft_cache_type_k:
      sameType && current?.draft_cache_type_k
        ? current.draft_cache_type_k
        : draftCache(advice.config.llama_params.cache_type_k),
    draft_cache_type_v:
      sameType && current?.draft_cache_type_v
        ? current.draft_cache_type_v
        : draftCache(advice.config.llama_params.cache_type_v),
  };
  // Changement de fichier au sein du même mode : on conserve les réglages
  // compatibles mais jamais draft_sha256 (qui attestait l'ancien fichier).
  if (sameType && current) {
    if (tunables.draft_min && current.draft_min) next.draft_min = current.draft_min;
    if (tunables.draft_p_min && current.draft_p_min) next.draft_p_min = current.draft_p_min;
    if (current.draft_gpu_layers != null) next.draft_gpu_layers = current.draft_gpu_layers;
  }
  return { speculative: next };
}

function ActiveSpecBanner({
  spec,
  advice,
  busy,
  onDisable,
}: {
  spec: Partial<SpeculativeParams>;
  advice: ModelAdvice;
  busy: boolean;
  onDisable: () => void;
}) {
  if (!spec.type) return null;
  const type = spec.type;
  const tunables = SPEC_TUNABLES[type];
  const modeLabel =
    type === "mtp"
      ? spec.draft_path
        ? "MTP (fichier compagnon)"
        : "MTP (tête intégrée)"
      : SPEC_TYPE_LABELS[type];
  const details: string[] = [];
  if (tunables.draft_max) details.push(`n-max ${spec.draft_max ?? 16}`);
  if (tunables.draft_min && spec.draft_min) details.push(`n-min ${spec.draft_min}`);
  if (tunables.draft_p_min && spec.draft_p_min) details.push(`p-min ${spec.draft_p_min}`);
  if (tunables.ngram_n && spec.ngram_n != null) details.push(`n ${spec.ngram_n}`);
  if (tunables.ngram_m && spec.ngram_m != null) details.push(`m ${spec.ngram_m}`);
  if (spec.draft_path) {
    details.push(`cache KV ${spec.draft_cache_type_k ?? "f16"}/${spec.draft_cache_type_v ?? "f16"}`);
  }
  if (advice.draft_gguf?.file_size_gb) {
    details.push(formatGb(advice.draft_gguf.file_size_gb, 2));
  }
  if (advice.live?.speculative_mean_accepted != null) {
    details.push(`${formatDecimal(advice.live.speculative_mean_accepted, 1, 1)} tok/passe`);
  }
  if (advice.live?.speculative_drafts_total != null && advice.live.speculative_drafts_total > 0) {
    details.push(`${formatExactInt(advice.live.speculative_drafts_total)} prop.`);
  }
  return (
    <div className="rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-2.5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone="accent" dot>En service</Badge>
            <span className="text-xs font-medium text-[var(--text-primary)]">{modeLabel}</span>
          </div>
          {spec.draft_path && (
            <div
              className="font-mono text-[11.5px] text-[var(--text-primary)] break-all"
              title={spec.draft_path}
            >
              {fileBasename(spec.draft_path)}
            </div>
          )}
          {details.length > 0 && (
            <div className="text-[11px] font-mono text-[var(--text-secondary)]">
              {details.join(" · ")}
            </div>
          )}
        </div>
        <Button variant="secondary" size="xs" disabled={busy} onClick={onDisable}>
          <X className="w-3 h-3" />
          <span>Désactiver</span>
        </Button>
      </div>
    </div>
  );
}

function CandidateRow({
  c,
  active = false,
  action,
}: {
  c: DraftCandidate;
  active?: boolean;
  action: React.ReactNode;
}) {
  const typeTag = c.spec_type ? CANDIDATE_TYPE_TAG[c.spec_type] : undefined;
  return (
    <tr className={`align-top ${active ? "bg-[var(--accent-soft)]" : ""}`}>
      <td className="py-2 pr-3 pl-1">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-mono text-[11.5px] text-[var(--text-primary)] break-all">{c.label}</span>
          {typeTag && <TechTag highlight>{typeTag}</TechTag>}
        </div>
        {c.provenance && (
          <div className="mt-0.5" title={PROVENANCE[c.provenance].title}>
            <Badge tone={c.provenance === "discovered" ? "info" : "neutral"}>
              {PROVENANCE[c.provenance].label}
            </Badge>
          </div>
        )}
        {c.compat.reasons.length > 0 && (
          <p className="mt-0.5 text-[10.5px] leading-snug text-[var(--text-muted)]">
            {c.compat.reasons.join(" ; ")}
          </p>
        )}
      </td>
      <td className="py-2 px-2 text-right font-mono tabular-nums whitespace-nowrap text-[var(--text-secondary)]">
        {formatGb(c.size_gb, 2)}
      </td>
      <td className="py-2 px-2 text-right font-mono tabular-nums whitespace-nowrap text-[var(--text-secondary)]">
        {formatDecimal(c.size_ratio * 100, c.size_ratio < 0.1 ? 1 : 0, c.size_ratio < 0.1 ? 1 : 0)} %
      </td>
      <td className="py-2 px-2 whitespace-nowrap">
        <CompatBadge c={c} />
        {c.license && (
          <div className="mt-1">
            <TechTag>{c.license}</TechTag>
          </div>
        )}
      </td>
      <td className="py-2 pl-2 pr-1 text-right whitespace-nowrap">{action}</td>
    </tr>
  );
}

/** Accélérations sans draft à télécharger, quand la recherche ne trouve rien d'utilisable. */
/**
 * Même fichier draft ? Le scan renvoie le chemin résolu, le registre celui
 * déclaré : un lien symbolique les fait différer pour un même GGUF.
 */
function sameDraft(a: string | null | undefined, b: string | null | undefined): boolean {
  if (!a || !b) return false;
  if (a === b) return true;
  const base = (p: string) => p.split("/").pop() ?? p;
  return base(a) === base(b);
}

function Alternatives({
  items,
  busy,
  activeType,
  onApply,
}: {
  items: AdviceFinding[];
  busy: boolean;
  activeType: string | null;
  onApply: (patch: AdvicePatch, label: string) => void;
}) {
  return (
    <div className="mt-2 space-y-1.5">
      <p className="text-[11px] font-medium text-[var(--text-secondary)]">Sans téléchargement :</p>
      <ul className="space-y-1.5">
        {items.map((a) => (
          <li
            key={a.id}
            className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[11.5px] font-medium text-[var(--text-primary)]">{a.title}</div>
                <p className="mt-0.5 text-[10.5px] leading-snug text-[var(--text-muted)]">{a.detail}</p>
              </div>
              {a.patch && a.patch.speculative?.type && a.patch.speculative.type === activeType ? (
                <Badge tone="accent">en service</Badge>
              ) : a.patch && (
                <Button
                  variant="secondary"
                  size="xs"
                  disabled={busy}
                  onClick={() => a.patch && onApply(a.patch, a.patch.speculative?.type ?? a.title)}
                >
                  <Check className="w-3 h-3" />
                  <span>Essayer</span>
                </Button>
              )}
            </div>
            {a.action?.kind === "convert" && (
              <code className="mt-1 block text-[10.5px] font-mono break-all text-[var(--text-secondary)]">
                {a.action.convert_command}
              </code>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

function CandidateTable({ children }: { children: React.ReactNode }) {
  return (
    <div className="overflow-x-auto">
    <table className="w-full text-xs">
      <thead>
        <tr className="text-[10.5px] text-[var(--text-muted)] border-b border-[var(--border-subtle)]">
          <th className="text-left font-medium pb-1.5 pr-3">Candidat</th>
          <th className="text-right font-medium pb-1.5 px-2">Taille</th>
          <th className="text-right font-medium pb-1.5 px-2" title="Taille du draft rapportée à la cible">
            / cible
          </th>
          <th className="text-left font-medium pb-1.5 px-2">Vérification</th>
          <th className="pb-1.5 pl-2" />
        </tr>
      </thead>
      <tbody className="divide-y divide-[var(--border-subtle)]">{children}</tbody>
    </table>
    </div>
  );
}

export function DraftFinder({
  modelId,
  advice,
  busy,
  searchRequest,
  onUseDraft,
  onDownloaded,
  onNotify,
}: DraftFinderProps) {
  const [extraRef, setExtraRef] = useState("");
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState<DraftSearchResponse | null>(null);
  const [job, setJob] = useState<HubPullJob | null>(null);
  const [licenseFor, setLicenseFor] = useState<DraftCandidate | null>(null);
  const lastRequest = useRef(0);

  const spec = advice.config.speculative;
  const currentDraft = spec?.type && isDraftCapableType(spec.type) ? (spec.draft_path ?? null) : null;
  const families = advice.drafts.hub_families;

  async function search() {
    setSearching(true);
    try {
      const res = await api.searchHubDrafts(modelId, extraRef.trim() || undefined);
      setResults(res);
      if (res.candidates.length === 0) {
        onNotify("warning", res.explanation ?? "Aucun candidat trouvé sur Hugging Face.");
      }
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Recherche Hugging Face impossible.");
    } finally {
      setSearching(false);
    }
  }

  // Une action « Chercher sur Hugging Face » d'un constat déclenche la recherche.
  useEffect(() => {
    if (searchRequest > lastRequest.current) {
      lastRequest.current = searchRequest;
      void search();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchRequest]);

  async function pull(c: DraftCandidate, acceptLicense: boolean) {
    if (!c.reference || !c.revision) return;
    try {
      const started = await api.startHubPull({
        reference: c.reference,
        revision: c.revision,
        ctx_size: DRAFT_PULL_CTX,
        accept_license: acceptLicense,
        purpose: "draft",
      });
      setLicenseFor(null);
      setJob(started);
    } catch (err) {
      if (err instanceof ApiError && err.status === 422 && /licence/i.test(err.detail) && !acceptLicense) {
        setLicenseFor(c);
        return;
      }
      onNotify("error", err instanceof ApiError ? err.detail : "Téléchargement impossible.");
    }
  }

  // Suivi du téléchargement en cours.
  useEffect(() => {
    if (!job || !["pending", "running"].includes(job.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const next = await api.getHubPull(job.job_id);
        setJob(next);
        if (next.status === "completed") {
          onNotify("success", `${next.repo_id}:${next.variant} téléchargé : prêt à servir de draft.`);
          onDownloaded();
        } else if (next.status === "failed" || next.status === "cancelled") {
          onNotify("error", next.error ?? "Téléchargement interrompu.");
        }
      } catch {
        // Erreur passagère : nouvel essai au tour suivant.
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [job, onDownloaded, onNotify]);

  const running = job !== null && ["pending", "running"].includes(job.status);
  const local = advice.drafts.local;
  const pct = job && job.total_bytes > 0 ? (job.downloaded_bytes / job.total_bytes) * 100 : 0;

  return (
    <div className="space-y-4">
      {spec?.type && (
        <ActiveSpecBanner
          spec={spec}
          advice={advice}
          busy={busy}
          onDisable={() => onUseDraft({ speculative: null }, "désactiver")}
        />
      )}

      <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
        Un draft propose plusieurs tokens que la cible vérifie en une seule passe. Il doit avoir
        exactement le vocabulaire de la cible (sinon llama-server refuse de démarrer) et être
        10 à 20 fois plus petit qu&apos;elle. Chaque candidat ci-dessous est vérifié sur son
        en-tête GGUF, avant tout téléchargement pour ceux de Hugging Face.
      </p>

      {/* Sur disque */}
      <div>
        <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1.5">
          Sur disque
        </h4>
        {local.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)]">
            Aucun GGUF compatible et plus petit dans les dossiers autorisés.
          </p>
        ) : (
          <CandidateTable>
            {local.map((c) => {
              const isActive = sameDraft(c.path, currentDraft);
              return (
                <CandidateRow
                  key={c.label}
                  c={c}
                  active={isActive}
                  action={
                    isActive ? (
                      <Badge tone="accent" dot>en service</Badge>
                    ) : (
                      <Button
                        variant="secondary"
                        size="xs"
                        disabled={busy || !c.useful || !c.path}
                        onClick={() =>
                          c.path && onUseDraft(draftPatch(c.path, advice, c.spec_type ?? "draft"), c.label)
                        }
                      >
                        <Check className="w-3 h-3" />
                        <span>Utiliser</span>
                      </Button>
                    )
                  }
                />
              );
            })}
          </CandidateTable>
        )}
      </div>

      {/* Hugging Face */}
      <div>
        <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1.5">
          Hugging Face
        </h4>
        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            value={extraRef}
            onChange={(e) => setExtraRef(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !searching) void search();
            }}
            placeholder={
              families.length > 0
                ? `en plus de ${families.flatMap((f) => f.bases).slice(0, 2).join(", ")}… (org/nom)`
                : "org/nom (facultatif : la recherche suit l'éditeur et la famille)"
            }
            className="flex-1 min-w-[220px] h-7 px-2.5 text-[11.5px] font-mono rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-primary)] placeholder:text-[var(--text-faint)] focus:border-[var(--border-focus)] focus:outline-none"
          />
          <Button variant="secondary" size="xs" disabled={searching} onClick={() => void search()}>
            {searching ? <Loader2 className="w-3 h-3 animate-spin" /> : <Search className="w-3 h-3" />}
            <span>{searching ? "Vérification…" : "Chercher et vérifier"}</span>
          </Button>
        </div>

        {job && (
          <div className="mt-3 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 space-y-1.5">
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-mono text-[var(--text-primary)] truncate">
                {job.repo_id}:{job.variant}
              </span>
              <span className="font-mono text-[var(--text-muted)] shrink-0">
                {job.status === "completed"
                  ? "terminé"
                  : job.status === "failed"
                    ? "échec"
                    : job.status === "cancelled"
                      ? "annulé"
                      : `${formatDecimal(pct, 0)} %`}
              </span>
            </div>
            {running && <ProgressBar value={pct} size="xs" label="Téléchargement du draft" />}
            {job.status === "completed" && sameDraft(job.artifact_path, currentDraft) && (
              <Badge tone="accent">en service</Badge>
            )}
            {job.status === "completed" && job.artifact_path && !sameDraft(job.artifact_path, currentDraft) && (
              <Button
                variant="primary"
                size="xs"
                disabled={busy}
                onClick={() =>
                  job.artifact_path &&
                  onUseDraft(draftPatch(job.artifact_path, advice), `${job.repo_id}:${job.variant}`)
                }
              >
                <Check className="w-3 h-3" />
                <span>Utiliser comme draft</span>
              </Button>
            )}
            {running && (
              <Button
                variant="ghost"
                size="xs"
                onClick={() => api.cancelHubPull(job.job_id).then(setJob).catch(() => undefined)}
              >
                <X className="w-3 h-3" />
                <span>Annuler</span>
              </Button>
            )}
          </div>
        )}

        {results && results.candidates.length > 0 && (
          <div className="mt-3">
            <CandidateTable>
              {results.candidates.map((c) => (
                <CandidateRow
                  key={c.label}
                  c={c}
                  action={
                    <Button
                      variant="secondary"
                      size="xs"
                      disabled={running || !c.useful}
                      title={
                        c.useful
                          ? "Télécharge le fichier sans l'inscrire comme modèle servable"
                          : "Candidat inutilisable comme draft"
                      }
                      onClick={() => void pull(c, false)}
                    >
                      <Download className="w-3 h-3" />
                      <span>Télécharger</span>
                    </Button>
                  }
                />
              ))}
            </CandidateTable>
          </div>
        )}
        {results && results.searched.length > 0 && (
          <p className="mt-2 text-[10.5px] text-[var(--text-muted)]">
            Recherche élargie sur le Hub :{" "}
            <span className="font-mono">{results.searched.join(", ")}</span>
          </p>
        )}
        {results && results.explanation && (
          <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
            {results.explanation}
          </p>
        )}
        {results && results.alternatives.length > 0 && (
          <Alternatives
            items={results.alternatives}
            busy={busy}
            activeType={spec?.type ?? null}
            onApply={onUseDraft}
          />
        )}
        {results && results.problems.length > 0 && (
          <ul className="mt-2 space-y-0.5 text-[10.5px] font-mono text-[var(--text-muted)]">
            {results.problems.map((p) => (
              <li key={p}>· {p}</li>
            ))}
          </ul>
        )}
      </div>

      <Modal
        open={licenseFor !== null}
        onClose={() => setLicenseFor(null)}
        title="Licence à accepter"
        subtitle={licenseFor?.reference ?? ""}
        size="md"
        footer={
          <>
            <Button variant="secondary" onClick={() => setLicenseFor(null)}>
              Annuler
            </Button>
            <Button
              variant="primary"
              onClick={() => licenseFor && void pull(licenseFor, true)}
            >
              Accepter et télécharger
            </Button>
          </>
        }
      >
        <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
          Ce modèle est publié sous la licence{" "}
          <span className="font-mono text-[var(--text-primary)]">{licenseFor?.license ?? "?"}</span>,
          qui demande une acceptation explicite. L&apos;acceptation est enregistrée au nom de la
          console d&apos;administration, à côté du fichier téléchargé.
        </p>
      </Modal>
    </div>
  );
}
