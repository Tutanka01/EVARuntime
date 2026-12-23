import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Download,
  KeyRound,
  Pencil,
  UserX,
} from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  downloadCsv,
  formatCompactNumber,
  formatDateTime,
  formatExactInt,
  formatMs,
  formatPct,
  formatShortDate,
} from "../lib/format";
import {
  activityPoints,
  addDays,
  formatBucket,
  formatDay,
  isValidDay,
  periodBounds,
  PRESETS,
  relativeChange,
  shiftPeriod,
  statusLabel,
  userHref,
  utcToday,
  type Granularity,
  type Period,
} from "../lib/userUsage";
import type { UsageEntry, UserRecord, UserUsage, UserUsageKey } from "../types/api";
import { ActivityChart, type ActivityMode, type ActivityPoint } from "../components/ActivityChart";
import { Badge, type BadgeTone } from "../components/Badge";
import { Button } from "../components/Button";
import { INPUT_BASE } from "../components/Field";
import { ProgressBar, type ProgressVariant } from "../components/ProgressBar";
import { RankedBars } from "../components/RankedBars";
import { SegmentedControl } from "../components/SegmentedControl";
import { UsageHeatmap } from "../components/UsageHeatmap";

const LOG_LIMIT = 500;

type Tab = "series" | "models" | "keys" | "status" | "logs";

interface UserWorkspaceProps {
  user: UserRecord;
  period: Period;
  theme: "dark" | "light";
  refreshTick: number;
  onOpenKeys: () => void;
  onEdit: () => void;
  onAnonymize: () => void;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

function Card({
  title,
  subtitle,
  aside,
  className = "",
  children,
}: {
  title: string;
  subtitle?: string;
  aside?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section
      className={`min-w-0 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col ${className}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)]">
        <div className="min-w-0">
          <h2 className="text-xs font-semibold text-[var(--text-primary)]">{title}</h2>
          {subtitle && <p className="text-[11px] text-[var(--text-muted)]">{subtitle}</p>}
        </div>
        {aside}
      </div>
      <div className="p-4 flex-1 flex flex-col">{children}</div>
    </section>
  );
}

function Stat({ label, value, sub, foot }: { label: string; value: string; sub: ReactNode; foot?: ReactNode }) {
  return (
    <div className="px-4 py-3 bg-[var(--bg-surface)] min-w-0">
      <div className="text-[11px] text-[var(--text-muted)]">{label}</div>
      <div className="text-xl font-semibold tracking-tight mt-0.5 text-[var(--text-primary)]">{value}</div>
      <div className="text-[11px] text-[var(--text-secondary)] mt-0.5 truncate">{sub}</div>
      <div className="text-[11px] text-[var(--text-muted)] mt-0.5 min-h-4 truncate">{foot}</div>
    </div>
  );
}

/** Une limite du compte, avec sa jauge. Sans limite, pas de jauge à remplir. */
function LimitCard({
  title,
  used,
  limit,
  unit,
  formatValue,
  children,
}: {
  title: string;
  used: number;
  limit: number;
  unit: string;
  formatValue: (n: number) => string;
  children: ReactNode;
}) {
  const pct = limit > 0 ? (used / limit) * 100 : null;
  const variant: ProgressVariant = pct === null || pct < 75 ? "accent" : pct < 95 ? "warn" : "danger";
  return (
    <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3.5 space-y-2">
      <div className="flex items-center justify-between gap-3 min-h-6">
        <h2 className="text-xs font-semibold text-[var(--text-primary)]">{title}</h2>
        {pct === null ? (
          <Badge tone="neutral">Illimité</Badge>
        ) : (
          <span className="text-xs font-semibold tabular-nums text-[var(--text-primary)]">
            {pct > 0 && pct < 1 ? "< 1" : Math.round(pct)} %
          </span>
        )}
      </div>
      <div className="flex items-baseline gap-1.5">
        <span className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">{formatValue(used)}</span>
        <span className="text-xs text-[var(--text-muted)]">
          {limit > 0 ? `/ ${formatValue(limit)} ${unit}` : unit}
        </span>
      </div>
      {pct !== null && <ProgressBar value={pct} variant={variant} size="md" label={`${title} : ${pct.toFixed(1)} %`} />}
      <p className="text-[11px] leading-relaxed text-[var(--text-muted)]">{children}</p>
    </section>
  );
}

/**
 * Champ date appliqué une fois la saisie posée. À la frappe, le navigateur émet
 * une date valide mais intermédiaire à chaque chiffre : l'appliquer aussitôt
 * chargerait autant de périodes et réécrirait le champ sous les doigts.
 */
function DayInput({
  value,
  max,
  label,
  onDay,
}: {
  value: string;
  max: string;
  label: string;
  onDay: (day: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    setDraft(value);
    return () => window.clearTimeout(timer.current);
  }, [value]);

  function commit(day: string) {
    window.clearTimeout(timer.current);
    if (day !== value && isValidDay(day) && day <= max) onDay(day);
  }

  return (
    <input
      type="date"
      aria-label={label}
      value={draft}
      max={max}
      onChange={(e) => {
        const day = e.target.value;
        setDraft(day);
        window.clearTimeout(timer.current);
        timer.current = window.setTimeout(() => commit(day), 700);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit(draft);
      }}
      onBlur={() => {
        commit(draft);
        // Une date incomplète ou future revient à la période affichée.
        if (!isValidDay(draft) || draft > max) setDraft(value);
      }}
      className={`${INPUT_BASE} min-w-0 flex-1 sm:flex-none sm:!w-[8.75rem] font-mono`}
    />
  );
}

const TH = "px-4 py-2.5 whitespace-nowrap";
const TD_NUM = "px-4 py-2 text-right font-mono tabular-nums whitespace-nowrap";

interface Column {
  label: string;
  right?: boolean;
}

function DataTable({ columns, empty, children }: { columns: Column[]; empty: string | null; children: ReactNode }) {
  return (
    <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
      <div className="overflow-auto max-h-[34rem]">
        <table className="w-full text-xs">
          <thead className="sticky top-0 z-10 bg-[var(--bg-canvas)]">
            <tr className="border-b border-[var(--border-subtle)] text-[11px] font-medium text-[var(--text-muted)]">
              {columns.map((c) => (
                <th key={c.label} scope="col" className={`${TH} ${c.right ? "text-right" : "text-left"}`}>
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {empty !== null ? (
              <tr>
                <td colSpan={columns.length} className="px-4 py-8 text-center text-[var(--text-muted)]">
                  {empty}
                </td>
              </tr>
            ) : (
              children
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function statusTone(code: number | null): BadgeTone {
  if (code === null) return "neutral";
  return code < 300 ? "ok" : code < 500 ? "warn" : "danger";
}

function ErrorCount({ value }: { value: number }) {
  return (
    <td className={`${TD_NUM} ${value > 0 ? "text-[var(--signal-warn-text)]" : "text-[var(--text-faint)]"}`}>
      {formatExactInt(value)}
    </td>
  );
}

function KeyState({ k }: { k: UserUsageKey }) {
  if (k.key_prefix === null) return <span className="text-[var(--text-faint)]">—</span>;
  if (!k.is_active) return <Badge tone="neutral">Révoquée</Badge>;
  if (k.expires_at && new Date(k.expires_at).getTime() < Date.now()) return <Badge tone="warn">Expirée</Badge>;
  return (
    <Badge tone="ok" dot>
      Active
    </Badge>
  );
}

const keyLabel = (k: UserUsageKey) => k.name ?? (k.key_prefix ? `${k.key_prefix}…` : "Sans clé");
const speed = (v: number | null) => (v === null ? "—" : `${v.toFixed(1)} tok/s`);

const GRANULARITY: Record<Granularity, string> = {
  hour: "Par heure (UTC)",
  day: "Par jour (UTC)",
  week: "Par semaine, du lundi au dimanche (UTC)",
};

const CHART_TITLES: Record<ActivityMode, string> = {
  tokens: "Tokens consommés",
  requests: "Requêtes",
  rate: "Pic de débit (requêtes par minute)",
};

export function UserWorkspace({
  user,
  period,
  theme,
  refreshTick,
  onOpenKeys,
  onEdit,
  onAnonymize,
  onNotify,
}: UserWorkspaceProps) {
  const [usage, setUsage] = useState<UserUsage | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<ActivityMode>("tokens");
  const [tab, setTab] = useState<Tab>("series");
  // Journal chargé à la demande ; `key` dit à quelle période il correspond.
  const [logs, setLogs] = useState<{ key: string; entries: UsageEntry[] } | null>(null);

  const today = utcToday();
  const { from, to } = periodBounds(period);
  const preset = "preset" in period ? period.preset : null;
  const key = `${user.username}|${from ?? ""}|${to}|${refreshTick}`;

  // Pendant un changement de période, l'affichage précédent reste en place,
  // estompé : ni squelette, ni saut de mise en page.
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .getUserUsage(user.username, { from_date: from, to_date: to })
      .then((res) => {
        if (cancelled) return;
        setUsage(res);
        setError(null);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof ApiError ? err.detail : "Statistiques indisponibles.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  useEffect(() => {
    if (tab !== "logs" || logs?.key === key) return;
    let cancelled = false;
    api
      .getUsage({ username: user.username, from_date: from, to_date: to, limit: LOG_LIMIT })
      .then((entries) => {
        if (!cancelled) setLogs({ key, entries });
      })
      .catch((err) => {
        if (cancelled) return;
        setLogs({ key, entries: [] });
        onNotify("error", err instanceof ApiError ? err.detail : "Journal des requêtes indisponible.");
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab, key]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [user.username]);

  const { points, granularity } = useMemo(
    () => (usage ? activityPoints(usage) : { points: [], granularity: "day" as const }),
    [usage]
  );

  const go = (next: Period) => {
    window.location.hash = userHref(user.username, next);
  };
  const previousPeriod = shiftPeriod(period, -1);
  const nextPeriod = shiftPeriod(period, 1);

  function drillDown(p: ActivityPoint) {
    go({ from: p.from, to: p.to });
  }

  const isAnon = Boolean(user.anonymized_at);
  const totals = usage?.totals;
  const empty = usage !== null && totals?.request_count === 0;

  // Comparaison à la période précédente, à durée écoulée égale.
  const previous = usage?.previous ?? null;
  const previousTitle = previous
    ? `Période de référence : du ${formatDateTime(previous.from_time)} au ${formatDateTime(previous.to_time)}`
    : undefined;
  function change(current: number, before: number | undefined): ReactNode {
    const ratio = before === undefined ? null : relativeChange(current, before);
    if (ratio === null) return null;
    const pct = ratio * 100;
    const text =
      Math.abs(pct) < 0.5
        ? "stable"
        : ratio >= 9
          ? `×${formatExactInt(ratio + 1)}`
          : `${pct > 0 ? "+" : "−"}${formatExactInt(Math.abs(pct))} %`;
    return <span title={previousTitle}>{text} vs période préc.</span>;
  }

  const errorRate = totals && totals.request_count > 0 ? totals.error_count / totals.request_count : null;
  const previousErrorRate =
    previous && previous.request_count > 0 ? previous.error_count / previous.request_count : null;
  const errorDelta =
    errorRate !== null && previousErrorRate !== null ? (errorRate - previousErrorRate) * 100 : null;

  const quota = usage?.quota;
  const projected = quota ? (quota.used_7d / 7) * 30 : 0;
  const overrun =
    quota !== undefined && quota.monthly_token_limit > 0 && projected > quota.monthly_token_limit;
  const rate = usage?.rate;

  const keysCard = usage && (
    <Card className="lg:col-span-4" title="Clés API" subtitle="Part des tokens">
      <RankedBars
        items={usage.by_key.map((k) => ({
          id: k.key_prefix ?? "none",
          label: keyLabel(k),
          tokens: k.total_tokens,
          requests: k.request_count,
          errors: k.error_count,
          note: k.is_active === false ? "révoquée" : undefined,
        }))}
      />
    </Card>
  );

  const logEntries = logs?.key === key ? logs.entries : null;

  function exportCsv() {
    if (!usage) return;
    const stem = `evaruntime-${user.username}-${tab}-${usage.from_date ?? "debut"}_${usage.to_date}.csv`;
    const counters = ["request_count", "error_count", "prompt_tokens", "completion_tokens", "total_tokens"] as const;
    if (tab === "series") {
      const cols = ["bucket", ...counters, "peak_rpm"] as const;
      downloadCsv(stem, ["bucket_utc", ...cols.slice(1)], usage.series.map((r) => cols.map((c) => r[c])));
    } else if (tab === "models") {
      const cols = ["model", ...counters, "avg_duration_ms", "tokens_per_second", "last_request"] as const;
      downloadCsv(stem, [...cols], usage.by_model.map((r) => cols.map((c) => r[c])));
    } else if (tab === "keys") {
      const cols = ["key_prefix", "name", "is_active", ...counters, "last_request"] as const;
      downloadCsv(stem, [...cols], usage.by_key.map((r) => cols.map((c) => r[c])));
    } else if (tab === "status") {
      const cols = ["status_code", "request_count", "last_request"] as const;
      downloadCsv(stem, [...cols], usage.status_codes.map((r) => cols.map((c) => r[c])));
    } else {
      if (!logEntries) return;
      const cols = [
        "id", "timestamp", "model", "prompt_tokens", "completion_tokens",
        "total_tokens", "duration_ms", "status_code", "request_id",
      ] as const;
      downloadCsv(stem, [...cols], logEntries.map((r) => cols.map((c) => r[c])));
      if (logEntries.length >= LOG_LIMIT) {
        onNotify(
          "warning",
          `Export limité aux ${LOG_LIMIT} requêtes les plus récentes : la vue Usage & Exports monte à 10 000.`
        );
        return;
      }
    }
    onNotify("success", "Export CSV téléchargé.");
  }

  return (
    <div className="space-y-4">
      {/* En-tête */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5 min-w-0">
          <a
            href="#/users"
            aria-label="Retour à la liste des utilisateurs"
            title="Retour à la liste"
            className="h-8 w-8 shrink-0 inline-flex items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
          </a>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold tracking-tight text-[var(--text-primary)] break-all">
                {user.username}
              </h2>
              {isAnon ? (
                <Badge tone="neutral">Anonymisé RGPD</Badge>
              ) : user.is_active ? (
                <Badge tone="ok" dot>
                  Actif
                </Badge>
              ) : (
                <Badge tone="warn" dot>
                  Suspendu
                </Badge>
              )}
            </div>
            <p className="text-[11px] text-[var(--text-muted)] mt-0.5">
              {user.email && `${user.email} · `}créé le {formatShortDate(user.created_at)}
              {user.notes && ` · ${user.notes}`}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <Button variant="secondary" onClick={onOpenKeys}>
            <KeyRound className="w-3.5 h-3.5" />
            <span>Clés</span>
          </Button>
          {!isAnon && (
            <>
              <Button variant="secondary" onClick={onEdit}>
                <Pencil className="w-3.5 h-3.5" />
                <span>Modifier</span>
              </Button>
              <Button
                variant="danger-ghost"
                onClick={onAnonymize}
                title="Anonymiser (RGPD)"
                aria-label={`Anonymiser ${user.username}`}
                className="px-2"
              >
                <UserX className="w-3.5 h-3.5" />
              </Button>
            </>
          )}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-lg border border-[var(--signal-danger-border)] bg-[var(--signal-danger-soft)] px-4 py-2.5 text-xs text-[var(--signal-danger-text)]"
        >
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          {error}
        </div>
      )}

      {/* Limites du compte : état présent, hors du filtre de période */}
      {quota && rate && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <LimitCard
            title="Quota de tokens, 30 jours glissants"
            used={quota.used_30d + quota.in_flight_tokens}
            limit={quota.monthly_token_limit}
            unit="tokens"
            formatValue={formatCompactNumber}
          >
            {quota.used_7d > 0
              ? `Au rythme des 7 derniers jours : ${formatCompactNumber(projected)} tokens sur 30 jours.`
              : "Aucune consommation ces 7 derniers jours."}
            {overrun && (
              <span className="text-[var(--signal-warn-text)] font-medium"> Dépassement du quota probable.</span>
            )}
            {quota.in_flight_tokens > 0 &&
              ` Dont ${formatCompactNumber(quota.in_flight_tokens)} réservés par des requêtes en cours.`}
          </LimitCard>
          <LimitCard
            title="Débit instantané"
            used={rate.current_rpm}
            limit={rate.rpm_limit}
            unit="requêtes sur la dernière minute"
            formatValue={formatExactInt}
          >
            Relevé à l&apos;actualisation. Au-delà de la limite, les requêtes sont refusées (429) sans être
            journalisées : elles n&apos;apparaissent pas dans les chiffres ci-dessous.
          </LimitCard>
        </div>
      )}

      {/* Période : une seule rangée, qui pilote tout ce qui suit */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="max-w-full overflow-x-auto">
          <SegmentedControl
            value={preset ?? ""}
            onChange={(id) => {
              const next = PRESETS.find((p) => p.id === id);
              if (next) go({ preset: next.id });
            }}
            options={PRESETS}
          />
        </div>
        <div className="flex items-center gap-1.5 w-full sm:w-auto">
          <Button
            variant="ghost"
            className="px-1.5"
            disabled={!previousPeriod}
            onClick={() => previousPeriod && go(previousPeriod)}
            title="Période précédente"
            aria-label="Période précédente"
          >
            <ChevronLeft className="w-4 h-4" />
          </Button>
          <DayInput
            label="Premier jour"
            value={from ?? ""}
            max={today}
            onDay={(day) => go({ from: day, to: day > to ? day : to })}
          />
          <span className="text-[11px] text-[var(--text-muted)]">au</span>
          <DayInput
            label="Dernier jour inclus"
            value={to}
            max={today}
            onDay={(day) => go({ from: from && from <= day ? from : from ? day : addDays(day, -29), to: day })}
          />
          <Button
            variant="ghost"
            className="px-1.5"
            disabled={!nextPeriod}
            onClick={() => nextPeriod && go(nextPeriod)}
            title="Période suivante"
            aria-label="Période suivante"
          >
            <ChevronRight className="w-4 h-4" />
          </Button>
        </div>
      </div>

      {!usage ? (
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] py-24 text-center text-xs text-[var(--text-muted)]">
          {loading ? "Chargement des statistiques…" : "Statistiques indisponibles."}
        </div>
      ) : empty ? (
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] py-20 px-6 text-center space-y-3">
          <p className="text-sm font-medium text-[var(--text-primary)]">
            {preset === "all" ? "Ce compte n'a encore envoyé aucune requête" : "Aucune requête sur cette période"}
          </p>
          <p className="text-xs text-[var(--text-muted)]">
            {preset === "all"
              ? "Les statistiques apparaîtront dès le premier appel avec l'une de ses clés API."
              : "Élargissez la période pour retrouver son activité."}
          </p>
          {preset !== "all" && (
            <Button variant="secondary" onClick={() => go({ preset: "all" })}>
              Voir tout l&apos;historique
            </Button>
          )}
        </div>
      ) : (
        <div
          aria-busy={loading}
          className={`space-y-4 transition-opacity duration-150 ${loading ? "opacity-50" : ""}`}
        >
          {/* Indicateurs */}
          <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--border-subtle)] overflow-hidden grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-px">
            <Stat
              label="Tokens"
              value={formatCompactNumber(usage.totals.total_tokens)}
              sub={`${formatCompactNumber(usage.totals.prompt_tokens)} in · ${formatCompactNumber(usage.totals.completion_tokens)} out`}
              foot={change(usage.totals.total_tokens, previous?.total_tokens)}
            />
            <Stat
              label="Requêtes"
              value={formatExactInt(usage.totals.request_count)}
              sub={`${formatExactInt(usage.totals.active_days)} jour${usage.totals.active_days > 1 ? "s" : ""} d'activité`}
              foot={change(usage.totals.request_count, previous?.request_count)}
            />
            <Stat
              label="Taux d'erreur"
              value={formatPct(errorRate)}
              sub={
                usage.totals.error_count > 0 ? (
                  <button
                    type="button"
                    onClick={() => {
                      setTab("status");
                      document.getElementById("user-usage-detail")?.scrollIntoView({ behavior: "smooth" });
                    }}
                    className="underline decoration-[var(--border-strong)] underline-offset-2 hover:text-[var(--text-primary)] cursor-pointer"
                  >
                    {formatExactInt(usage.totals.error_count)} en échec, voir les codes
                  </button>
                ) : (
                  "Aucun échec"
                )
              }
              foot={
                errorDelta === null ? null : (
                  <span
                    title={previousTitle}
                    className={
                      errorDelta >= 0.1
                        ? "text-[var(--signal-warn-text)]"
                        : errorDelta <= -0.1
                          ? "text-[var(--signal-ok-text)]"
                          : ""
                    }
                  >
                    {Math.abs(errorDelta) < 0.1
                      ? "stable"
                      : `${errorDelta > 0 ? "+" : "−"}${Math.abs(errorDelta).toFixed(1)} pt`}{" "}
                    vs période préc.
                  </span>
                )
              }
            />
            <Stat
              label="Pic de débit"
              value={`${formatExactInt(usage.rate.peak_rpm)}/min`}
              sub={
                usage.rate.rpm_limit > 0
                  ? `${Math.round((usage.rate.peak_rpm / usage.rate.rpm_limit) * 100)} % de la limite actuelle`
                  : "Sans limite"
              }
              foot={usage.rate.peak_rpm_at && formatDateTime(usage.rate.peak_rpm_at)}
            />
            <Stat
              label="Durée médiane"
              value={formatMs(usage.duration_ms.p50)}
              sub={`95 % sous ${formatMs(usage.duration_ms.p95)}`}
              foot={`99 % sous ${formatMs(usage.duration_ms.p99)}`}
            />
            <Stat
              label="Vitesse de génération"
              value={speed(usage.totals.tokens_per_second)}
              sub={`1er token : ${formatMs(usage.ttft_ms.p50)}`}
              foot={
                usage.totals.cache_hit_ratio !== null &&
                `${Math.round(usage.totals.cache_hit_ratio * 100)} % du prompt en cache`
              }
            />
          </section>

          {/* Courbe + modèles */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <Card
              className="lg:col-span-8"
              title={CHART_TITLES[mode]}
              subtitle={`${GRANULARITY[granularity]}${granularity === "hour" ? "" : ". Cliquez sur une barre pour l'ouvrir."}`}
              aside={
                <SegmentedControl
                  value={mode}
                  onChange={setMode}
                  options={[
                    { id: "tokens", label: "Tokens" },
                    { id: "requests", label: "Requêtes" },
                    { id: "rate", label: "Débit" },
                  ]}
                />
              }
            >
              <div className="relative flex-1 min-h-[17rem]">
                <ActivityChart
                  points={points}
                  mode={mode}
                  theme={theme}
                  rpmLimit={usage.rate.rpm_limit}
                  onSelect={granularity === "hour" ? undefined : drillDown}
                  ariaLabel={`${CHART_TITLES[mode]}, ${GRANULARITY[granularity].toLowerCase()} ; valeurs dans l'onglet Chronologie.`}
                />
              </div>
            </Card>
            <div className="lg:col-span-4 flex flex-col gap-4">
              <Card className="flex-1" title="Modèles" subtitle="Part des tokens">
                <RankedBars
                  items={usage.by_model.map((m) => ({
                    id: m.model,
                    label: m.model,
                    tokens: m.total_tokens,
                    requests: m.request_count,
                    errors: m.error_count,
                    note: m.tokens_per_second === null ? undefined : speed(m.tokens_per_second),
                  }))}
                />
              </Card>
              {usage.bucket === "hour" && keysCard}
            </div>
          </div>

          {/* Rythme + clés ; sur un ou deux jours, la courbe horaire dit déjà tout */}
          {usage.bucket === "day" && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <Card
                className="lg:col-span-8"
                title="Rythme hebdomadaire"
                subtitle="Requêtes cumulées par jour de semaine et heure (UTC)"
              >
                <UsageHeatmap cells={usage.heatmap} />
              </Card>
              {keysCard}
            </div>
          )}

          {/* Détail */}
          <div id="user-usage-detail" className="scroll-mt-16 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="max-w-full overflow-x-auto">
                <SegmentedControl
                  value={tab}
                  onChange={setTab}
                  options={[
                    { id: "series", label: "Chronologie" },
                    { id: "models", label: "Modèles", count: usage.by_model.length },
                    { id: "keys", label: "Clés", count: usage.by_key.length },
                    { id: "status", label: "Codes HTTP", count: usage.status_codes.length },
                    { id: "logs", label: "Journal" },
                  ]}
                />
              </div>
              <Button variant="secondary" onClick={exportCsv} disabled={tab === "logs" && !logEntries}>
                <Download className="w-3.5 h-3.5" />
                <span>Exporter CSV</span>
              </Button>
            </div>

            {tab === "series" && (
              <DataTable
                empty={null}
                columns={[
                  { label: usage.bucket === "hour" ? "Heure (UTC)" : "Jour (UTC)" },
                  { label: "Requêtes", right: true },
                  { label: "Prompt", right: true },
                  { label: "Completion", right: true },
                  { label: "Total tokens", right: true },
                  { label: "Pic req/min", right: true },
                  { label: "Erreurs", right: true },
                ]}
              >
                {[...usage.series].reverse().map((r) => (
                  <tr key={r.bucket} className="hover:bg-[var(--bg-subtle)] transition-colors">
                    <td className="px-4 py-2 whitespace-nowrap text-[var(--text-secondary)]">
                      {usage.bucket === "day" ? (
                        <a
                          href={userHref(user.username, { from: r.bucket, to: r.bucket })}
                          className="hover:text-[var(--text-primary)] hover:underline underline-offset-2"
                          title="Ouvrir cette journée, heure par heure"
                        >
                          {formatDay(r.bucket)}
                        </a>
                      ) : (
                        formatBucket(r.bucket)
                      )}
                    </td>
                    <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(r.request_count)}</td>
                    <td className={`${TD_NUM} text-[var(--text-muted)]`}>{formatExactInt(r.prompt_tokens)}</td>
                    <td className={`${TD_NUM} text-[var(--text-muted)]`}>{formatExactInt(r.completion_tokens)}</td>
                    <td className={`${TD_NUM} font-semibold text-[var(--text-primary)]`}>
                      {formatExactInt(r.total_tokens)}
                    </td>
                    <td className={`${TD_NUM} text-[var(--text-secondary)]`}>{formatExactInt(r.peak_rpm)}</td>
                    <ErrorCount value={r.error_count} />
                  </tr>
                ))}
              </DataTable>
            )}

            {tab === "models" && (
              <DataTable
                empty={null}
                columns={[
                  { label: "Modèle" },
                  { label: "Requêtes", right: true },
                  { label: "Prompt", right: true },
                  { label: "Completion", right: true },
                  { label: "Total tokens", right: true },
                  { label: "Durée moy.", right: true },
                  { label: "Vitesse", right: true },
                  { label: "Erreurs", right: true },
                  { label: "Dernière requête" },
                ]}
              >
                {usage.by_model.map((m) => (
                  <tr key={m.model} className="hover:bg-[var(--bg-subtle)] transition-colors">
                    <td className="px-4 py-2 font-mono font-medium text-[var(--text-primary)]">{m.model}</td>
                    <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(m.request_count)}</td>
                    <td className={`${TD_NUM} text-[var(--text-muted)]`}>{formatExactInt(m.prompt_tokens)}</td>
                    <td className={`${TD_NUM} text-[var(--text-muted)]`}>{formatExactInt(m.completion_tokens)}</td>
                    <td className={`${TD_NUM} font-semibold text-[var(--text-primary)]`}>
                      {formatExactInt(m.total_tokens)}
                    </td>
                    <td className={`${TD_NUM} text-[var(--text-secondary)]`}>{formatMs(m.avg_duration_ms)}</td>
                    <td className={`${TD_NUM} text-[var(--text-secondary)]`}>{speed(m.tokens_per_second)}</td>
                    <ErrorCount value={m.error_count} />
                    <td className="px-4 py-2 font-mono text-[11px] whitespace-nowrap text-[var(--text-muted)]">
                      {formatDateTime(m.last_request)}
                    </td>
                  </tr>
                ))}
              </DataTable>
            )}

            {tab === "keys" && (
              <DataTable
                empty={null}
                columns={[
                  { label: "Clé" },
                  { label: "Préfixe" },
                  { label: "Statut" },
                  { label: "Requêtes", right: true },
                  { label: "Total tokens", right: true },
                  { label: "Erreurs", right: true },
                  { label: "Dernière requête" },
                ]}
              >
                {usage.by_key.map((k) => (
                  <tr key={k.key_prefix ?? "none"} className="hover:bg-[var(--bg-subtle)] transition-colors">
                    <td className="px-4 py-2 font-medium text-[var(--text-primary)]">{keyLabel(k)}</td>
                    <td className="px-4 py-2 font-mono text-[var(--text-muted)]">
                      {k.key_prefix ? `${k.key_prefix}…` : "—"}
                    </td>
                    <td className="px-4 py-2">
                      <KeyState k={k} />
                    </td>
                    <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(k.request_count)}</td>
                    <td className={`${TD_NUM} font-semibold text-[var(--text-primary)]`}>
                      {formatExactInt(k.total_tokens)}
                    </td>
                    <ErrorCount value={k.error_count} />
                    <td className="px-4 py-2 font-mono text-[11px] whitespace-nowrap text-[var(--text-muted)]">
                      {formatDateTime(k.last_request)}
                    </td>
                  </tr>
                ))}
              </DataTable>
            )}

            {tab === "status" && (
              <DataTable
                empty={null}
                columns={[
                  { label: "Code" },
                  { label: "Signification" },
                  { label: "Requêtes", right: true },
                  { label: "Part", right: true },
                  { label: "Dernière occurrence" },
                ]}
              >
                {usage.status_codes.map((s) => (
                  <tr key={s.status_code ?? "none"} className="hover:bg-[var(--bg-subtle)] transition-colors">
                    <td className="px-4 py-2">
                      <Badge tone={statusTone(s.status_code)} mono>
                        {s.status_code ?? "?"}
                      </Badge>
                    </td>
                    <td className="px-4 py-2 text-[var(--text-secondary)]">{statusLabel(s.status_code)}</td>
                    <td className={`${TD_NUM} text-[var(--text-primary)]`}>{formatExactInt(s.request_count)}</td>
                    <td className={`${TD_NUM} text-[var(--text-muted)]`}>
                      {formatPct(s.request_count / usage.totals.request_count)}
                    </td>
                    <td className="px-4 py-2 font-mono text-[11px] whitespace-nowrap text-[var(--text-muted)]">
                      {formatDateTime(s.last_request)}
                    </td>
                  </tr>
                ))}
              </DataTable>
            )}

            {tab === "logs" && (
              <>
                {logEntries && logEntries.length >= LOG_LIMIT && (
                  <p className="text-[11px] text-[var(--text-muted)]">
                    Les {LOG_LIMIT} requêtes les plus récentes de la période. Réduisez-la pour remonter plus loin.
                  </p>
                )}
                <DataTable
                  empty={logEntries === null ? "Chargement du journal…" : logEntries.length === 0 ? "Aucune requête." : null}
                  columns={[
                    { label: "Horodatage (local)" },
                    { label: "Modèle" },
                    { label: "Prompt", right: true },
                    { label: "Completion", right: true },
                    { label: "Durée", right: true },
                    { label: "HTTP" },
                    { label: "Request ID" },
                  ]}
                >
                  {(logEntries ?? []).map((r) => (
                    <tr key={r.id} className="hover:bg-[var(--bg-subtle)] transition-colors">
                      <td className="px-4 py-2 font-mono text-[11px] whitespace-nowrap text-[var(--text-muted)]">
                        {formatDateTime(r.timestamp)}
                      </td>
                      <td className="px-4 py-2 font-mono text-[var(--text-secondary)]">{r.model}</td>
                      <td className={`${TD_NUM} text-[var(--text-secondary)]`}>{formatExactInt(r.prompt_tokens)}</td>
                      <td className={`${TD_NUM} text-[var(--text-secondary)]`}>
                        {formatExactInt(r.completion_tokens)}
                      </td>
                      <td className={`${TD_NUM} text-[var(--text-secondary)]`}>{formatMs(r.duration_ms)}</td>
                      <td className="px-4 py-2" title={statusLabel(r.status_code)}>
                        <Badge tone={statusTone(r.status_code)} mono>
                          {r.status_code ?? "?"}
                        </Badge>
                      </td>
                      <td className="px-4 py-2 font-mono text-[11px] text-[var(--text-muted)]">
                        {r.request_id ?? "—"}
                      </td>
                    </tr>
                  ))}
                </DataTable>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
