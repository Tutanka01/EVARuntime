import { useMemo, useState, type FormEvent, type ReactNode } from "react";
import { ChevronRight, Download, Loader2, RotateCcw, TriangleAlert } from "lucide-react";
import type { UsageDailyEntry, UsageEntry, UsageSummaryEntry } from "../../types/api";
import { api, ApiError } from "../../lib/api";
import { downloadCsv, formatCompactNumber, formatDateTime, formatDecimal, formatExactInt, formatMs, formatPct } from "../../lib/format";
import { useInsight } from "../../lib/insights";
import { formatDay, isValidDay, userHref, utcToday, type Period } from "../../lib/userUsage";
import { Button } from "../../components/Button";
import { Field, Input } from "../../components/Field";
import { SegmentedControl } from "../../components/SegmentedControl";
import type { ToastKind } from "../../components/Toast";

interface UsageReportProps {
  refreshTick: number;
  onNotify: (kind: ToastKind, message: string) => void;
}

interface Bounds {
  username: string;
  from: string;
  to: string;
}

const NONE: Bounds = { username: "", from: "", to: "" };
const LOG_LIMIT = 10_000;
const ROWS_SHOWN = 100;

const stamp = () => new Date().toISOString().slice(0, 10);

/**
 * Décompte par dates choisies, au-delà des 30 jours des analyses : facturation
 * interne, bilan annuel. Replié et chargé à la demande.
 */
export function UsageReport({ refreshTick, onNotify }: UsageReportProps) {
  const [open, setOpen] = useState(false);
  return (
    <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <h2>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
          className="flex w-full cursor-pointer items-center gap-2.5 rounded-lg px-4 py-3 text-left hover:bg-[var(--bg-canvas)]"
        >
          <ChevronRight className={`h-4 w-4 shrink-0 text-[var(--text-muted)] transition-transform ${open ? "rotate-90" : ""}`} aria-hidden="true" />
          <span className="min-w-0">
            <span className="block text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">Décompte par dates et exports</span>
            <span className="block text-xs font-normal text-[var(--text-secondary)]">
              Consommation par utilisateur et par jour sur tout l&apos;historique, à exporter en CSV.
            </span>
          </span>
        </button>
      </h2>
      {open && <Report refreshTick={refreshTick} onNotify={onNotify} />}
    </section>
  );
}

function Report({ refreshTick, onNotify }: UsageReportProps) {
  const [tab, setTab] = useState<"users" | "days">("users");
  const [draft, setDraft] = useState<Bounds>(NONE);
  const [applied, setApplied] = useState<Bounds>(NONE);
  const [exporting, setExporting] = useState(false);

  const dates = { from_date: applied.from || undefined, to_date: applied.to || undefined };
  const username = applied.username || undefined;
  const report = useInsight(
    () => Promise.all([api.getUsageSummary(dates), api.getUsageDaily({ username, ...dates })]),
    [applied, refreshTick]
  );

  // L'API du résumé ne filtre pas par utilisateur : le tableau, le total et
  // l'export doivent pourtant dire la même chose que le décompte par jour.
  const summary = useMemo(
    () => (report.data?.[0] ?? []).filter((s) => !applied.username || s.username === applied.username),
    [report.data, applied.username]
  );
  const daily = useMemo(
    () => [...(report.data?.[1] ?? [])].sort((a, b) => (a.day === b.day ? b.total_tokens - a.total_tokens : a.day < b.day ? 1 : -1)),
    [report.data]
  );
  const totals = useMemo(
    () => ({
      requests: summary.reduce((acc, s) => acc + s.request_count, 0),
      tokens: summary.reduce((acc, s) => acc + s.total_tokens, 0),
      errors: daily.reduce((acc, r) => acc + r.error_count, 0),
      dailyRequests: daily.reduce((acc, r) => acc + r.request_count, 0),
    }),
    [summary, daily]
  );
  const linkTo = isValidDay(applied.to) ? applied.to : utcToday();
  const linkPeriod: Period = isValidDay(applied.from) && applied.from <= linkTo
    ? { from: applied.from, to: linkTo }
    : { preset: "all" };

  function submit(e: FormEvent) {
    e.preventDefault();
    setApplied({ ...draft, username: draft.username.trim() });
  }

  function exportTable() {
    if (tab === "users") exportSummary(summary);
    else exportDaily(daily);
    onNotify(
      "success",
      tab === "users" ? `Export CSV téléchargé (${summary.length} utilisateurs).` : `Export CSV téléchargé (${daily.length} lignes jour × modèle).`
    );
  }

  async function exportLog() {
    setExporting(true);
    try {
      const entries = await api.getUsage({ username, ...dates, limit: LOG_LIMIT });
      exportEntries(entries);
      const cut = entries.length >= LOG_LIMIT;
      onNotify(
        cut ? "warning" : "success",
        cut
          ? `Export limité aux ${formatExactInt(entries.length)} requêtes les plus récentes : réduisez les dates pour tout exporter.`
          : `Export CSV téléchargé (${formatExactInt(entries.length)} requêtes).`
      );
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Export impossible : la gateway ne répond pas.");
    } finally {
      setExporting(false);
    }
  }

  const rows = tab === "users" ? summary.length : daily.length;

  return (
    <div className="border-t border-[var(--border-subtle)]">
      <form onSubmit={submit} className="grid grid-cols-2 items-end gap-3 px-4 py-3 lg:flex">
        <Field label="Utilisateur (nom exact)" htmlFor="report-user" className="max-lg:col-span-2 lg:w-56">
          <Input id="report-user" value={draft.username} onChange={(e) => setDraft({ ...draft, username: e.target.value })} placeholder="Tous" />
        </Field>
        <Field label="Du (jour UTC)" htmlFor="report-from">
          <Input id="report-from" type="date" value={draft.from} onChange={(e) => setDraft({ ...draft, from: e.target.value })} />
        </Field>
        <Field label="Au, inclus" htmlFor="report-to">
          <Input id="report-to" type="date" value={draft.to} onChange={(e) => setDraft({ ...draft, to: e.target.value })} />
        </Field>
        <span className="flex gap-2 max-lg:col-span-2">
          <Button type="submit" variant="primary">Appliquer</Button>
          {(draft.username || draft.from || draft.to || applied !== NONE) && (
            <Button
              onClick={() => {
                setDraft(NONE);
                setApplied(NONE);
              }}
              aria-label="Réinitialiser les dates et l'utilisateur"
              title="Réinitialiser"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
          )}
        </span>
      </form>

      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t border-[var(--border-subtle)] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <SegmentedControl
            value={tab}
            onChange={setTab}
            options={[
              { id: "users", label: "Par utilisateur", count: summary.length },
              { id: "days", label: "Par jour et modèle", count: daily.length },
            ]}
          />
          {report.data && (
            <span className="text-xs tabular-nums text-[var(--text-secondary)]">
              {formatExactInt(totals.requests)} requêtes · {formatCompactNumber(totals.tokens)} tokens
              {totals.dailyRequests > 0 && <> · {formatPct(totals.errors / totals.dailyRequests)} non abouties</>}
            </span>
          )}
        </div>
        <span className="flex flex-wrap gap-2">
          <Button size="xs" onClick={exportTable} disabled={rows === 0}>
            <Download className="h-3 w-3" aria-hidden="true" />
            Ce tableau
          </Button>
          <Button size="xs" onClick={exportLog} disabled={exporting || totals.requests === 0} title={`Une ligne par requête, ${formatExactInt(LOG_LIMIT)} au plus`}>
            {exporting ? <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" /> : <Download className="h-3 w-3" aria-hidden="true" />}
            Requêtes brutes
          </Button>
        </span>
      </div>

      {report.error && (
        <p role="alert" className="flex items-center gap-2 border-t border-[var(--border-subtle)] px-4 py-3 text-xs text-[var(--signal-danger-text)]">
          <TriangleAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          {report.error}
        </p>
      )}
      <div
        tabIndex={0}
        role="region"
        aria-label="Décompte d'usage"
        className={`max-h-96 overflow-auto border-t border-[var(--border-subtle)] transition-opacity ${report.stale ? "opacity-50" : ""}`}
      >
        {report.loading ? (
          <p role="status" className="px-4 py-8 text-center text-xs text-[var(--text-muted)]">Chargement…</p>
        ) : rows === 0 ? (
          <p className="px-4 py-8 text-center text-xs text-[var(--text-muted)]">{report.error ? "—" : "Aucune requête sur ces dates."}</p>
        ) : tab === "users" ? (
          <SummaryTable rows={summary} total={totals.tokens} period={linkPeriod} />
        ) : (
          <DailyTable rows={daily.slice(0, ROWS_SHOWN)} />
        )}
      </div>
      {tab === "days" && daily.length > ROWS_SHOWN && (
        <p className="border-t border-[var(--border-subtle)] px-4 py-2 text-[11px] text-[var(--text-muted)]">
          Les {ROWS_SHOWN} lignes les plus récentes sur {formatExactInt(daily.length)} : l&apos;export les contient toutes.
        </p>
      )}
    </div>
  );
}

function Head({ columns }: { columns: readonly string[] }) {
  return (
    <thead className="sticky top-0 bg-[var(--bg-subtle)] text-[11px] text-[var(--text-secondary)]">
      <tr>
        {columns.map((c, i) => (
          <th key={c} scope="col" className={`px-4 py-2 font-medium whitespace-nowrap ${i === 0 ? "text-left" : "text-right"}`}>
            {c}
          </th>
        ))}
      </tr>
    </thead>
  );
}

const Num = ({ children }: { children: ReactNode }) => (
  <td className="px-4 py-2 text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]">{children}</td>
);

function SummaryTable({ rows, total, period }: { rows: readonly UsageSummaryEntry[]; total: number; period: Period }) {
  return (
    <table className="w-full text-xs">
      <Head columns={["Utilisateur", "Requêtes", "Entrée", "Sortie", "Tokens", "Part", "Durée moyenne", "Dernière requête"]} />
      <tbody className="divide-y divide-[var(--border-subtle)]">
        {rows.map((s) => (
          <tr key={s.username}>
            <th scope="row" className="px-4 py-2 text-left font-medium">
              <a href={userHref(s.username, period)} className="text-[var(--text-primary)] underline-offset-2 hover:underline">
                {s.username}
              </a>
            </th>
            <Num>{formatExactInt(s.request_count)}</Num>
            <Num>{formatCompactNumber(s.total_prompt_tokens)}</Num>
            <Num>{formatCompactNumber(s.total_completion_tokens)}</Num>
            <Num>
              <span className="font-semibold text-[var(--text-primary)]">{formatCompactNumber(s.total_tokens)}</span>
            </Num>
            <Num>{total > 0 ? `${formatDecimal((s.total_tokens / total) * 100, 1, 1)}\u00a0%` : "—"}</Num>
            <Num>{formatMs(s.avg_duration_ms)}</Num>
            <Num>{formatDateTime(s.last_request)}</Num>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function DailyTable({ rows }: { rows: readonly UsageDailyEntry[] }) {
  return (
    <table className="w-full text-xs">
      <Head columns={["Jour (UTC)", "Modèle", "Requêtes", "Entrée", "Sortie", "Tokens", "Non abouties"]} />
      <tbody className="divide-y divide-[var(--border-subtle)]">
        {rows.map((r) => (
          <tr key={`${r.day}|${r.model}`}>
            <th scope="row" className="px-4 py-2 text-left font-normal whitespace-nowrap text-[var(--text-primary)]">{formatDay(r.day)}</th>
            <td className="px-4 py-2 text-right font-mono text-[var(--text-secondary)]">{r.model}</td>
            <Num>{formatExactInt(r.request_count)}</Num>
            <Num>{formatCompactNumber(r.prompt_tokens)}</Num>
            <Num>{formatCompactNumber(r.completion_tokens)}</Num>
            <Num>
              <span className="font-semibold text-[var(--text-primary)]">{formatCompactNumber(r.total_tokens)}</span>
            </Num>
            <Num>
              <span className={r.error_count > 0 ? "text-[var(--signal-warn-text)]" : ""}>{formatExactInt(r.error_count)}</span>
            </Num>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// ── Exports : noms de colonnes stables, des feuilles de calcul s'y appuient ───

function exportSummary(rows: readonly UsageSummaryEntry[]): void {
  downloadCsv(
    `evaruntime-usage-summary-${stamp()}.csv`,
    ["username", "request_count", "total_prompt_tokens", "total_completion_tokens", "total_tokens", "avg_duration_ms", "first_request", "last_request"],
    rows.map((s) => [
      s.username,
      s.request_count,
      s.total_prompt_tokens,
      s.total_completion_tokens,
      s.total_tokens,
      s.avg_duration_ms !== null ? Math.round(s.avg_duration_ms) : "",
      s.first_request ?? "",
      s.last_request ?? "",
    ])
  );
}

function exportDaily(rows: readonly UsageDailyEntry[]): void {
  downloadCsv(
    `evaruntime-usage-daily-${stamp()}.csv`,
    ["day", "model", "request_count", "prompt_tokens", "completion_tokens", "total_tokens", "error_count"],
    rows.map((r) => [r.day, r.model, r.request_count, r.prompt_tokens, r.completion_tokens, r.total_tokens, r.error_count])
  );
}

function exportEntries(rows: readonly UsageEntry[]): void {
  downloadCsv(
    `evaruntime-usage-log-${stamp()}.csv`,
    ["id", "timestamp", "username", "model", "prompt_tokens", "completion_tokens", "total_tokens", "duration_ms", "status_code", "request_id"],
    rows.map((r) => [
      r.id, r.timestamp, r.username, r.model, r.prompt_tokens, r.completion_tokens, r.total_tokens,
      r.duration_ms ?? "", r.status_code ?? "", r.request_id ?? "",
    ])
  );
}
