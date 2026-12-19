import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { RuntimeJob, RuntimeLatest, RuntimeStatus } from "../types/api";
import { Badge } from "./Badge";
import { Button } from "./Button";
import { Modal } from "./Modal";

type Notify = (kind: "success" | "error" | "warning" | "info", msg: string) => void;

const POLL_MS = 3000;
const POLL_CAP_MS = 50 * 60 * 1000; // TimeoutStartSec=45min + 5 min de marge

const STATE_BADGE = {
  running: { tone: "info", label: "En cours" },
  succeeded: { tone: "ok", label: "Réussie" },
  failed: { tone: "danger", label: "Échec" },
} as const;

function errText(e: unknown): string {
  return e instanceof ApiError ? e.detail : e instanceof Error ? e.message : String(e);
}

function formatPublishedDate(value: string): string | null {
  if (!value) return null;
  const ms = Date.parse(value);
  if (Number.isNaN(ms)) return null;
  return new Date(ms).toLocaleDateString("fr-FR");
}

interface RuntimeCardProps {
  onNotify: Notify;
  refreshTick?: number;
}

/** Carte « Runtime llama.cpp » : version servie, dernière release, mise à jour / retour arrière. */
export function RuntimeCard({ onNotify, refreshTick }: RuntimeCardProps) {
  const [rt, setRt] = useState<RuntimeStatus | null>(null);
  const [unavailable, setUnavailable] = useState(false); // 501 : mode cluster
  const [loadError, setLoadError] = useState<string | null>(null);
  const [latest, setLatest] = useState<RuntimeLatest | null>(null);
  const [latestError, setLatestError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [confirm, setConfirm] = useState<"update" | "rollback" | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [requested, setRequested] = useState(false);
  const [pollTimedOut, setPollTimedOut] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);

  const wasBusyRef = useRef(false);
  const timedOutRef = useRef(false);
  timedOutRef.current = pollTimedOut;
  const requestedBaselineRef = useRef<{
    startedAt: string | null;
    finishedAt: string | null;
  } | null>(null);
  const lastFailedKeyRef = useRef<string | null>(null);
  const lastRefreshTickRef = useRef(refreshTick);
  const notifyRef = useRef(onNotify);
  notifyRef.current = onNotify;

  const loadLatest = useCallback(async () => {
    setChecking(true);
    setLatestError(null);
    try {
      setLatest(await api.getRuntimeLatest());
    } catch (e) {
      setLatestError(errText(e));
    } finally {
      setChecking(false);
    }
  }, []);

  const loadRuntime = useCallback(async (silent: boolean): Promise<boolean> => {
    try {
      const r = await api.getRuntime();
      setRt(r);
      setLoadError(null);
      const baseline = requestedBaselineRef.current;
      if (r.pending || r.job?.state === "running") {
        requestedBaselineRef.current = null;
        setRequested(false);
      } else if (
        baseline !== null &&
        r.job &&
        (r.job.state === "succeeded" || r.job.state === "failed") &&
        (r.job.started_at !== baseline.startedAt || r.job.finished_at !== baseline.finishedAt)
      ) {
        // Opération terminée entre deux sondages sans passer par « running » côté UI.
        requestedBaselineRef.current = null;
        setRequested(false);
      }
      if (!r.pending && r.job?.state !== "running" && requestedBaselineRef.current === null) {
        setPollTimedOut(false);
      }
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.status === 501) setUnavailable(true);
      else if (!silent) setLoadError(errText(e));
      return false;
    }
  }, []);

  // Ne solliciter /admin/runtime/latest qu'après confirmation du mode local (pas de 501 inutile en cluster).
  useEffect(() => {
    let cancelled = false;
    void loadRuntime(false).then((ok) => {
      if (ok && !cancelled) void loadLatest();
    });
    return () => {
      cancelled = true;
    };
  }, [loadRuntime, loadLatest]);

  // Resynchronisation avec le rafraîchissement global de la vue Système.
  useEffect(() => {
    if (refreshTick === lastRefreshTickRef.current) return;
    lastRefreshTickRef.current = refreshTick;
    if (unavailable) return;
    setPollTimedOut(false);
    void loadRuntime(true);
  }, [refreshTick, unavailable, loadRuntime]);

  const busy = requested || !!rt?.pending || rt?.job?.state === "running";

  // Sondage tant qu'un job est en cours : la gateway redémarre, les échecs réseau
  // / 502 / 503 sont ignorés (un 401 déclenche toujours la déconnexion via le client).
  useEffect(() => {
    if (!busy || pollTimedOut) return;
    const start = Date.now();
    const timer = window.setInterval(() => {
      if (Date.now() - start > POLL_CAP_MS) {
        window.clearInterval(timer);
        requestedBaselineRef.current = null;
        setPollTimedOut(true);
        setRequested(false);
        return;
      }
      void loadRuntime(true);
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [busy, pollTimedOut, loadRuntime]);

  // Toast à la transition occupé (requested / pending / running) -> terminé,
  // même si l'opération s'est achevée plus vite qu'un intervalle de sondage.
  useEffect(() => {
    const wasBusy = wasBusyRef.current;
    wasBusyRef.current = busy;
    if (!wasBusy || busy || timedOutRef.current || !rt?.job) return;
    if (rt.job.state === "succeeded") {
      notifyRef.current("success", `Runtime llama.cpp : ${rt.job.message || "opération réussie"}`);
      void loadLatest();
    } else if (rt.job.state === "failed") {
      notifyRef.current("error", `Runtime llama.cpp : ${rt.job.message || "opération échouée"}`);
    }
  }, [busy, rt?.job, loadLatest]);

  // Déplier automatiquement les étapes lorsqu'un nouvel échec apparaît (l'utilisateur peut ensuite replier).
  useEffect(() => {
    const j = rt?.job;
    if (j?.state === "failed") {
      const key = `${j.action}:${j.started_at ?? ""}:${j.finished_at ?? ""}`;
      if (key !== lastFailedKeyRef.current) {
        lastFailedKeyRef.current = key;
        setDetailsOpen(true);
      }
    }
  }, [rt?.job]);

  if (unavailable) return null;

  const submit = async () => {
    if (!confirm) return;
    setSubmitting(true);
    setActionError(null);
    try {
      await api.requestRuntimeAction(confirm);
      setConfirm(null);
      setPollTimedOut(false);
      requestedBaselineRef.current = {
        startedAt: rt?.job?.started_at ?? null,
        finishedAt: rt?.job?.finished_at ?? null,
      };
      setRequested(true);
      void loadRuntime(true);
    } catch (e) {
      setActionError(errText(e));
    } finally {
      setSubmitting(false);
    }
  };

  const handleManualRefresh = () => {
    setPollTimedOut(false);
    void loadRuntime(false);
  };

  const copyCommand = (cmd: string) => {
    const fail = () =>
      onNotify(
        "warning",
        "Copie impossible dans ce contexte navigateur : copiez la commande manuellement."
      );
    if (!navigator.clipboard) {
      fail();
      return;
    }
    navigator.clipboard.writeText(cmd).then(() => onNotify("info", "Commande copiée."), fail);
  };

  const job: RuntimeJob | null = rt?.job ?? null;
  const build = rt?.current?.build ?? rt?.llama_build ?? null;
  const publishedLabel = latest ? formatPublishedDate(latest.published_at) : null;
  const target = confirm === "update" ? `la version ${latest?.tag ?? ""}` : `la version ${rt?.previous?.name ?? ""}`;

  return (
    <section
      className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden"
      aria-labelledby="runtime-card-title"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-[var(--border-subtle)]">
        <h2 id="runtime-card-title" className="text-xs font-semibold text-[var(--text-primary)]">
          Runtime llama.cpp
        </h2>
        <Button size="xs" variant="secondary" disabled={checking} onClick={() => void loadLatest()}>
          {checking ? "Vérification…" : "Vérifier"}
        </Button>
      </div>

      <div className="p-4 space-y-3 text-xs text-[var(--text-secondary)]">
        {loadError && <p className="text-[var(--signal-danger-text)]">{loadError}</p>}
        {!rt && !loadError && <p>Chargement…</p>}
        {rt && (
          <>
            <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2">
              <div>
                <dt className="text-[11px] text-[var(--text-muted)]">Version servie</dt>
                <dd className="font-mono text-[var(--text-primary)] flex flex-wrap items-center gap-1.5">
                  {rt.current?.name ?? "—"}
                  {rt.current?.local && <Badge tone="neutral">compilé localement</Badge>}
                </dd>
              </div>
              <div>
                <dt className="text-[11px] text-[var(--text-muted)]">Build</dt>
                <dd className="font-mono text-[var(--text-primary)]">
                  {build !== null ? `b${build}` : "—"}
                </dd>
              </div>
              <div>
                <dt className="text-[11px] text-[var(--text-muted)]">Version précédente</dt>
                <dd className="font-mono">{rt.previous?.name ?? "—"}</dd>
              </div>
              <div>
                <dt className="text-[11px] text-[var(--text-muted)]">Version épinglée (installation)</dt>
                <dd className="font-mono">{rt.pinned_tag}</dd>
              </div>
              <div className="sm:col-span-2">
                <dt className="text-[11px] text-[var(--text-muted)]">Dernière version disponible</dt>
                <dd className="font-mono text-[var(--text-primary)] flex flex-wrap items-center gap-1.5">
                  {latest ? (
                    <>
                      {latest.tag}
                      {publishedLabel && (
                        <span className="text-[var(--text-muted)]">({publishedLabel})</span>
                      )}
                      {latest.newer ? (
                        <Badge tone="accent">mise à jour disponible</Badge>
                      ) : (
                        !latestError && <Badge tone="ok">À jour</Badge>
                      )}
                    </>
                  ) : checking ? (
                    "Vérification…"
                  ) : (
                    "—"
                  )}
                </dd>
                {latestError && (
                  <p className="mt-1 text-[var(--signal-warn-text)]">
                    Vérification impossible : {latestError}
                  </p>
                )}
              </div>
            </dl>

            {rt.console_updates ? (
              <div className="flex flex-wrap gap-2">
                {latest?.newer && (
                  <Button
                    size="sm"
                    variant="primary"
                    disabled={busy}
                    onClick={() => {
                      setActionError(null);
                      setConfirm("update");
                    }}
                  >
                    Mettre à jour vers {latest.tag}
                  </Button>
                )}
                {rt.previous && (
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={busy}
                    onClick={() => {
                      setActionError(null);
                      setConfirm("rollback");
                    }}
                  >
                    Revenir à {rt.previous.name}
                  </Button>
                )}
              </div>
            ) : (
              <div className="space-y-1.5">
                <p>
                  Mise à jour depuis la console indisponible sur cet hôte (unité systemd absente ou
                  désactivée, ou hôte macOS). Lancer sur l&apos;hôte :
                </p>
                <div className="flex items-center gap-2">
                  <code className="flex-1 overflow-x-auto whitespace-pre rounded-md border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--text-primary)]">
                    {rt.command}
                  </code>
                  <Button size="xs" variant="secondary" onClick={() => copyCommand(rt.command)}>
                    Copier
                  </Button>
                </div>
                {rt.previous && (
                  <p className="text-[11px] text-[var(--text-muted)]">
                    Retour vers la version précédente ({rt.previous.name}) :{" "}
                    <code className="font-mono text-[var(--text-primary)]">
                      sudo evaruntime runtime rollback
                    </code>
                  </p>
                )}
              </div>
            )}

            <div className="space-y-2">
              {pollTimedOut ? (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-3 py-2 text-[var(--signal-warn-text)]">
                  <p role="status" aria-live="polite">
                    Le suivi automatique a expiré après 50 minutes — cliquez sur Actualiser pour
                    vérifier l&apos;état.
                  </p>
                  <Button size="xs" variant="secondary" onClick={handleManualRefresh}>
                    Actualiser
                  </Button>
                </div>
              ) : (
                busy && (
                  <p
                    role="status"
                    aria-live="polite"
                    className="flex items-center gap-2 text-[var(--signal-info-text)]"
                  >
                    <Badge tone="info" dot pulse>
                      En cours
                    </Badge>
                    Opération en cours : la gateway va redémarrer, cette page se met à jour toute seule.
                  </p>
                )
              )}
              {job && (
                <div className="rounded-md border border-[var(--border-subtle)] p-2.5 space-y-1.5">
                  <div role="status" aria-live="polite" className="flex flex-wrap items-center gap-2">
                    <span className="text-[var(--text-muted)]">Dernière opération :</span>
                    <span className="text-[var(--text-primary)]">
                      {job.action === "update" ? "mise à jour" : "retour arrière"}
                    </span>
                    <Badge tone={STATE_BADGE[job.state].tone}>{STATE_BADGE[job.state].label}</Badge>
                  </div>
                  {job.message && <p className="break-words">{job.message}</p>}
                  {job.steps.length > 0 && (
                    <details
                      open={detailsOpen}
                      onToggle={(e) => setDetailsOpen(e.currentTarget.open)}
                    >
                      <summary className="cursor-pointer text-[var(--text-muted)]">
                        Détail ({job.steps.length} étapes)
                      </summary>
                      <ul className="mt-1 space-y-0.5 font-mono text-[11px]">
                        {job.steps.map((s, i) => (
                          <li key={i} className="break-words">
                            {s}
                          </li>
                        ))}
                      </ul>
                    </details>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </div>

      <Modal
        open={confirm !== null}
        onClose={() => setConfirm(null)}
        dismissible={!submitting}
        title={confirm === "update" ? "Mettre à jour llama.cpp ?" : "Revenir à la version précédente ?"}
        subtitle={`POST /admin/runtime/actions — ${confirm ?? ""}`}
        size="md"
        footer={
          <>
            <Button variant="secondary" disabled={submitting} onClick={() => setConfirm(null)}>
              Annuler
            </Button>
            <Button variant="primary" disabled={submitting} onClick={() => void submit()}>
              {submitting ? "Envoi…" : confirm === "update" ? "Mettre à jour" : "Revenir en arrière"}
            </Button>
          </>
        }
      >
        <div className="space-y-3 text-xs text-[var(--text-secondary)] leading-relaxed">
          <p>
            Basculer vers {target}. Le service de la gateway sera redémarré : les requêtes en cours
            seront interrompues et les modèles chargés déchargés.
          </p>
          {confirm === "update" && rt?.current?.local && (
            <p className="rounded-md border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-3 py-2 text-[var(--signal-warn-text)]">
              Votre version actuelle a été compilée localement : cette mise à jour la remplacera
              par un binaire officiel précompilé.
            </p>
          )}
          <p>
            Le nouveau binaire est vérifié (SHA-256, GPU, options) avant la bascule, et la gateway
            revient automatiquement à la version précédente si /health ne répond pas.
          </p>
          {actionError && (
            <p role="alert" className="text-[var(--signal-danger-text)]">
              {actionError}
            </p>
          )}
        </div>
      </Modal>
    </section>
  );
}
