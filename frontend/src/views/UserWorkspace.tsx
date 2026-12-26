import { useEffect, useMemo } from "react";
import { AlertTriangle, ArrowLeft, Download, KeyRound, Pencil, UserX } from "lucide-react";
import { Badge } from "../components/Badge";
import { Button } from "../components/Button";
import { RequestExplorer } from "../components/requests";
import { api, ApiError } from "../lib/api";
import { downloadCsv, formatExactInt, formatShortDate } from "../lib/format";
import { useInsight } from "../lib/insights";
import { setUrlParams } from "../lib/urlState";
import {
  addDays,
  journalPeriod,
  periodBounds,
  QUOTA_HISTORY_DAYS,
  quotaForecast,
  userHref,
  userSeries,
  utcToday,
  type Period,
  type UserPoint,
  type UserSeries,
  type UserTab,
} from "../lib/userUsage";
import type { UserRecord } from "../types/api";
import { diagnose, userOutcomes } from "./user/diagnosis";
import { ExperienceTab } from "./user/ExperienceTab";
import { FailuresTab } from "./user/FailuresTab";
import { FindingList, type UserActions } from "./user/parts";
import { PeriodBar } from "./user/PeriodBar";
import { QuotaKeysTab } from "./user/QuotaKeysTab";
import { SummaryTab } from "./user/SummaryTab";
import { UsageTab } from "./user/UsageTab";

const EXPORT_MAX = 10_000;

const TABS: readonly { id: UserTab; label: string }[] = [
  { id: "synthese", label: "Synthèse" },
  { id: "experience", label: "Expérience" },
  { id: "echecs", label: "Refus et erreurs" },
  { id: "usage", label: "Usage" },
  { id: "quota", label: "Quota et clés" },
  { id: "requetes", label: "Requêtes" },
];

interface UserWorkspaceProps {
  user: UserRecord;
  period: Period;
  tab: UserTab;
  refreshTick: number;
  onOpenKeys: () => void;
  onEdit: () => void;
  onAnonymize: () => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

function Skeleton() {
  return (
    <div className="space-y-4" role="status">
      <span className="sr-only">Chargement des statistiques…</span>
      <div className="eva-skeleton h-16 rounded-lg" />
      <div className="eva-skeleton h-24 rounded-lg" />
      <div className="eva-skeleton h-72 rounded-lg" />
    </div>
  );
}

export function UserWorkspace({ user, period, tab, refreshTick, onOpenKeys, onEdit, onAnonymize, onNotify }: UserWorkspaceProps) {
  const { username } = user;
  const { from, to } = periodBounds(period);
  const isAnon = Boolean(user.anonymized_at);
  const hasQuota = user.monthly_token_limit > 0;

  const state = useInsight(() => api.getUserUsage(username, { from_date: from, to_date: to }), [username, from, to, refreshTick]);
  const keys = useInsight(() => api.listUserKeys(username), [username, refreshTick]);
  const history = useInsight(
    () => api.getUsageDaily({ username, from_date: addDays(utcToday(), -QUOTA_HISTORY_DAYS) }),
    [username, refreshTick],
    { enabled: hasQuota }
  );
  const usage = state.data;

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [username]);

  const series = useMemo(() => (usage ? userSeries(usage) : null), [usage]);
  const quota = usage?.quota;
  const forecast = useMemo(() => (quota && history.data && hasQuota ? quotaForecast(history.data, quota) : null), [quota, history.data, hasQuota]);
  const findings = useMemo(() => (usage ? diagnose(user, usage, keys.data, forecast) : []), [user, usage, keys.data, forecast]);
  const lost = useMemo(() => {
    if (!usage) return 0;
    const o = userOutcomes(usage);
    return o.refused + o.server_error + o.client_error;
  }, [usage]);

  const actions: UserActions = {
    onEdit,
    onOpenKeys,
    tabHref: (next, extra = {}) => userHref(username, period, next, extra),
  };

  // La période de la fiche fixe les bornes du journal ; un zoom horaire éventuel est retiré au changement.
  const go = (next: Period) => {
    setUrlParams({
      p: "preset" in next && next.preset !== "30" ? next.preset : null,
      du: "from" in next ? next.from : null,
      au: "to" in next ? next.to : null,
      from: null,
      to: null,
      page: null,
    });
  };

  // Bornes UTC alignées sur la PeriodBar, transmises directement au journal sans pastille supprimable.
  const explorerRange = useMemo(() => {
    const today = utcToday();
    return {
      from: `${from ?? "2000-01-01"}T00:00:00Z`,
      ...(to !== today ? { to: `${addDays(to, 1)}T00:00:00Z` } : {}),
    };
  }, [from, to]);

  /** Un jour s'ouvre heure par heure ; une heure, sur ses requêtes. */
  function drillDown(p: UserPoint, granularity: UserSeries["granularity"]) {
    if (granularity === "hour") {
      window.location.hash = userHref(username, period, "requetes", { from: String(p.t), to: String(p.t + 3_600_000) });
    } else {
      go({ from: p.from, to: p.to });
    }
  }

  async function exportJournal() {
    try {
      const entries = await api.getUsage({ username, from_date: from, to_date: to, limit: EXPORT_MAX });
      const cols = ["id", "timestamp", "model", "prompt_tokens", "completion_tokens", "total_tokens", "duration_ms", "status_code", "request_id"] as const;
      downloadCsv(`evaruntime-${username}-journal-${from ?? "debut"}_${to}.csv`, [...cols], entries.map((r) => cols.map((c) => r[c])));
      if (entries.length >= EXPORT_MAX) onNotify("warning", `Export limité aux ${formatExactInt(EXPORT_MAX)} requêtes les plus récentes de la période.`);
      else onNotify("success", `Export CSV téléchargé (${formatExactInt(entries.length)} requêtes).`);
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Journal des requêtes indisponible.");
    }
  }

  const preset = "preset" in period ? period.preset : null;
  const nothing = usage !== null && usage.totals.request_count === 0 && usage.insights.refusals.length === 0;
  const periodBar = <PeriodBar period={period} onPeriod={go} />;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-2.5">
          <a
            href="#/users"
            aria-label="Retour à la liste des utilisateurs"
            title="Retour à la liste"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]"
          >
            <ArrowLeft className="h-4 w-4" />
          </a>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold tracking-tight break-all text-[var(--text-primary)]">{username}</h2>
              {isAnon ? (
                <Badge tone="neutral">Anonymisé RGPD</Badge>
              ) : (
                <Badge tone={user.is_active ? "ok" : "warn"} dot>
                  {user.is_active ? "Actif" : "Suspendu"}
                </Badge>
              )}
            </div>
            <p className="mt-0.5 text-[11px] break-words text-[var(--text-muted)]">
              {user.email && `${user.email} · `}créé le {formatShortDate(user.created_at)}
              {user.notes && ` · ${user.notes}`}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <Button variant="secondary" onClick={onOpenKeys}>
            <KeyRound className="h-3.5 w-3.5" />
            <span>Clés</span>
          </Button>
          {!isAnon && (
            <>
              <Button variant="secondary" onClick={onEdit}>
                <Pencil className="h-3.5 w-3.5" />
                <span>Modifier</span>
              </Button>
              <Button variant="danger-ghost" onClick={onAnonymize} title="Anonymiser (RGPD)" aria-label={`Anonymiser ${username}`} className="px-2">
                <UserX className="h-3.5 w-3.5" />
              </Button>
            </>
          )}
        </div>
      </div>

      <nav aria-label="Rubriques du compte" className="overflow-x-auto border-b border-[var(--border-subtle)]">
        <ul className="flex min-w-max gap-1">
          {TABS.map((t) => {
            const active = t.id === tab;
            const count = t.id === "echecs" && lost > 0 ? lost : null;
            return (
              <li key={t.id}>
                <a
                  href={actions.tabHref(t.id)}
                  aria-current={active ? "page" : undefined}
                  className={`-mb-px inline-flex h-9 items-center gap-1.5 border-b-2 px-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                    active
                      ? "border-[var(--text-primary)] text-[var(--text-primary)]"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {t.label}
                  {count !== null && <span className="text-[11px] tabular-nums text-[var(--text-muted)]">{formatExactInt(count)}</span>}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>

      {tab !== "quota" && (
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          {periodBar}
          {tab === "requetes" && (
            <Button variant="secondary" onClick={() => void exportJournal()} title="Toutes les requêtes de la période, sans tenir compte des filtres">
              <Download className="h-3.5 w-3.5" />
              <span>Exporter la période</span>
            </Button>
          )}
        </div>
      )}

      {state.error && (
        <div
          role="alert"
          className="flex flex-wrap items-center gap-2 rounded-lg border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] px-4 py-2.5 text-xs text-[var(--signal-danger-text)]"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
          <span className="min-w-0 flex-1">{state.error}</span>
          <Button size="xs" onClick={state.reload}>
            Réessayer
          </Button>
        </div>
      )}

      {tab === "requetes" ? (
        // Le journal suit la période de la fiche via `lockedRange` et lit ses propres filtres dans l'URL.
        <RequestExplorer username={username} period={journalPeriod(period)} lockedRange={explorerRange} model={null} refreshTick={refreshTick} onNotify={onNotify} />
      ) : !usage || !series ? (
        state.loading && <Skeleton />
      ) : nothing && tab !== "quota" && tab !== "synthese" ? (
        <EmptyPeriod all={preset === "all"} onAll={() => go({ preset: "all" })} />
      ) : (
        // Pendant un changement de période, l'affichage précédent reste en place,
        // estompé : ni squelette, ni saut de mise en page.
        <div aria-busy={state.stale} className={`transition-opacity duration-150 ${state.stale ? "opacity-50" : ""}`}>
          {tab === "synthese" &&
            (nothing ? (
              // Un compte muet a souvent une cause : quota épuisé, clé expirée, suspension.
              <div className="space-y-4">
                {findings.length > 0 && <FindingList findings={findings} actions={actions} />}
                <EmptyPeriod all={preset === "all"} onAll={() => go({ preset: "all" })} />
              </div>
            ) : (
              <SummaryTab usage={usage} series={series} keys={keys.data} forecast={forecast} findings={findings} actions={actions} onSelect={drillDown} />
            ))}
          {tab === "experience" && <ExperienceTab usage={usage} series={series} actions={actions} onSelect={drillDown} />}
          {tab === "echecs" && <FailuresTab user={user} usage={usage} series={series} actions={actions} onSelect={drillDown} />}
          {tab === "usage" && <UsageTab usage={usage} actions={actions} />}
          {tab === "quota" && (
            <QuotaKeysTab user={user} usage={usage} keys={keys} history={history} forecast={forecast} periodBar={periodBar} actions={actions} />
          )}
        </div>
      )}
    </div>
  );
}

function EmptyPeriod({ all, onAll }: { all: boolean; onAll: () => void }) {
  return (
    <div className="space-y-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-6 py-20 text-center">
      <p className="text-sm font-medium text-[var(--text-primary)]">
        {all ? "Ce compte n'a encore envoyé aucune requête" : "Aucune requête sur cette période"}
      </p>
      <p className="text-xs text-[var(--text-muted)]">
        {all ? "Les statistiques apparaîtront dès le premier appel avec l'une de ses clés API." : "Élargissez la période pour retrouver son activité."}
      </p>
      {!all && (
        <Button variant="secondary" onClick={onAll}>
          Voir tout l&apos;historique
        </Button>
      )}
    </div>
  );
}
