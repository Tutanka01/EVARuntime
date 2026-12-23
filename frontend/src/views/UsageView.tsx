import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Download, Filter, RotateCcw } from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  downloadCsv,
  formatCompactNumber,
  formatDateTime,
  formatExactInt,
  formatMs,
  formatPct,
} from "../lib/format";
import { dailySeries, totalsByModel } from "../lib/usageDaily";
import { formatDay, isValidDay, userHref, utcToday, type Period } from "../lib/userUsage";
import type { UsageDailyEntry, UsageEntry, UsageSummaryEntry } from "../types/api";
import { ActivityChart } from "../components/ActivityChart";
import { Badge } from "../components/Badge";
import { Button } from "../components/Button";
import { Field, Input } from "../components/Field";
import { ProgressBar } from "../components/ProgressBar";
import { RankedBars } from "../components/RankedBars";
import { SegmentedControl } from "../components/SegmentedControl";

function shareOf(part: number, whole: number): number {
  return whole > 0 ? (part / whole) * 100 : 0;
}

interface UsageViewProps {
  theme: "dark" | "light";
  refreshTick: number;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

export function UsageView({ theme, refreshTick, onNotify }: UsageViewProps) {
  const [tab, setTab] = useState<"summary" | "daily" | "logs">("summary");
  const [chartMode, setChartMode] = useState<"tokens" | "requests">("tokens");
  const [username, setUsername] = useState("");
  const [fromDate, setFromDate] = useState("");
  const [toDate, setToDate] = useState("");
  const [limit, setLimit] = useState("200");

  const [allSummary, setSummary] = useState<UsageSummaryEntry[]>([]);
  // Filtres effectivement appliqués au dernier chargement (pas ceux en cours de saisie).
  const [applied, setApplied] = useState({ username: "", fromDate: "", toDate: "", limit: 200 });
  const [entries, setEntries] = useState<UsageEntry[]>([]);
  const [daily, setDaily] = useState<UsageDailyEntry[]>([]);
  const [loading, setLoading] = useState(true);

  function fetchUsage(overrides?: {
    username?: string;
    fromDate?: string;
    toDate?: string;
    limit?: string;
  }) {
    setLoading(true);
    const u = overrides?.username !== undefined ? overrides.username : username;
    const f = overrides?.fromDate !== undefined ? overrides.fromDate : fromDate;
    const t = overrides?.toDate !== undefined ? overrides.toDate : toDate;
    const l = overrides?.limit !== undefined ? overrides.limit : limit;
    const parsedLimit = Math.min(10000, Math.max(1, Number.parseInt(l, 10) || 200));

    Promise.all([
      api
        .getUsageSummary({
          from_date: f || undefined,
          to_date: t || undefined,
        })
        .catch((err) => {
          onNotify(
            "error",
            err instanceof ApiError ? err.detail : "Erreur chargement résumé usage."
          );
          return [];
        }),
      api
        .getUsage({
          username: u.trim() || undefined,
          from_date: f || undefined,
          to_date: t || undefined,
          limit: parsedLimit,
        })
        .catch((err) => {
          onNotify(
            "error",
            err instanceof ApiError ? err.detail : "Erreur chargement journal usage."
          );
          return [];
        }),
      api
        .getUsageDaily({
          username: u.trim() || undefined,
          from_date: f || undefined,
          to_date: t || undefined,
        })
        .catch((err) => {
          // Utilisateur inconnu : le journal le signale déjà, pas de second toast.
          if (!(err instanceof ApiError && err.status === 404)) {
            onNotify(
              "error",
              err instanceof ApiError ? err.detail : "Erreur chargement activité quotidienne."
            );
          }
          return [];
        }),
    ])
      .then(([sum, logs, days]) => {
        setSummary(sum);
        setEntries(logs);
        setDaily(days);
        setApplied({ username: u.trim(), fromDate: f, toDate: t, limit: parsedLimit });
      })
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    fetchUsage();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshTick]);

  function handleFilterSubmit(e: FormEvent) {
    e.preventDefault();
    fetchUsage();
  }

  function handleResetFilters() {
    setUsername("");
    setFromDate("");
    setToDate("");
    setLimit("200");
    fetchUsage({ username: "", fromDate: "", toDate: "", limit: "200" });
  }

  const hasFilters = Boolean(username.trim() || fromDate || toDate || limit !== "200");

  // L'API du résumé ne filtre pas par utilisateur : le filtre s'applique ici,
  // pour que les totaux, le tableau et l'export disent la même chose que le journal.
  const summary = useMemo(
    () => (applied.username ? allSummary.filter((s) => s.username === applied.username) : allSummary),
    [allSummary, applied.username]
  );
  const truncated = entries.length >= applied.limit;

  const totals = useMemo(() => {
    const reqs = summary.reduce((a, s) => a + s.request_count, 0);
    const prompt = summary.reduce((a, s) => a + s.total_prompt_tokens, 0);
    const completion = summary.reduce((a, s) => a + s.total_completion_tokens, 0);
    const tokens = summary.reduce((a, s) => a + s.total_tokens, 0);
    return { reqs, prompt, completion, tokens };
  }, [summary]);

  const series = useMemo(
    () => dailySeries(daily, applied.fromDate, applied.toDate),
    [daily, applied.fromDate, applied.toDate]
  );
  const models = useMemo(() => totalsByModel(daily), [daily]);
  const errors = useMemo(() => daily.reduce((a, r) => a + r.error_count, 0), [daily]);
  const dailyRequests = useMemo(() => daily.reduce((a, r) => a + r.request_count, 0), [daily]);
  const activeDays = series.filter((d) => d.requests > 0).length;
  const firstDay = series.at(0);
  const lastDay = series.at(-1);
  // Journal le plus récent en tête, comme l'onglet des requêtes.
  const dailyRows = useMemo(
    () =>
      [...daily].sort((a, b) =>
        a.day === b.day ? b.total_tokens - a.total_tokens : a.day < b.day ? 1 : -1
      ),
    [daily]
  );

  const points = useMemo(
    () =>
      series.map((d) => ({
        ...d,
        key: d.day,
        label: `${d.day.slice(8)}/${d.day.slice(5, 7)}`,
        title: formatDay(d.day),
        from: d.day,
        to: d.day,
      })),
    [series]
  );
  // Un clic sur un utilisateur ouvre ses statistiques sur la période filtrée.
  const linkPeriod: Period = isValidDay(applied.fromDate)
    ? { from: applied.fromDate, to: isValidDay(applied.toDate) ? applied.toDate : utcToday() }
    : { preset: "all" };

  function handleExportCsv() {
    const stamp = new Date().toISOString().slice(0, 10);
    if (tab === "summary") {
      downloadCsv(
        `evaruntime-usage-summary-${stamp}.csv`,
        [
          "username",
          "request_count",
          "total_prompt_tokens",
          "total_completion_tokens",
          "total_tokens",
          "avg_duration_ms",
          "first_request",
          "last_request",
        ],
        summary.map((s) => [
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
      onNotify("success", `Export CSV téléchargé (${summary.length} utilisateurs).`);
    } else if (tab === "daily") {
      downloadCsv(
        `evaruntime-usage-daily-${stamp}.csv`,
        [
          "day",
          "model",
          "request_count",
          "prompt_tokens",
          "completion_tokens",
          "total_tokens",
          "error_count",
        ],
        dailyRows.map((r) => [
          r.day,
          r.model,
          r.request_count,
          r.prompt_tokens,
          r.completion_tokens,
          r.total_tokens,
          r.error_count,
        ])
      );
      onNotify("success", `Export CSV téléchargé (${dailyRows.length} lignes jour × modèle).`);
    } else {
      downloadCsv(
        `evaruntime-usage-log-${stamp}.csv`,
        [
          "id",
          "timestamp",
          "username",
          "model",
          "prompt_tokens",
          "completion_tokens",
          "total_tokens",
          "duration_ms",
          "status_code",
          "request_id",
        ],
        entries.map((r) => [
          r.id,
          r.timestamp,
          r.username,
          r.model,
          r.prompt_tokens,
          r.completion_tokens,
          r.total_tokens,
          r.duration_ms ?? "",
          r.status_code ?? "",
          r.request_id ?? "",
        ])
      );
      onNotify(
        truncated ? "warning" : "success",
        truncated
          ? `Export CSV limité aux ${entries.length} requêtes les plus récentes : augmentez la limite pour tout exporter.`
          : `Export CSV téléchargé (${entries.length} requêtes).`
      );
    }
  }

  return (
    <div className="space-y-4">
      {/* Filter Bar */}
      <form
        onSubmit={handleFilterSubmit}
        className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3.5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-12 gap-3 items-end"
      >
        <Field label="Utilisateur (exact)" className="lg:col-span-3">
          <Input
            mono
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="Tous les utilisateurs"
          />
        </Field>

        <Field label="Date début" className="lg:col-span-3">
          <Input
            mono
            type="date"
            value={fromDate}
            onChange={(e) => setFromDate(e.target.value)}
          />
        </Field>

        <Field label="Date fin (incluse)" className="lg:col-span-3">
          <Input
            mono
            type="date"
            value={toDate}
            onChange={(e) => setToDate(e.target.value)}
          />
        </Field>

        <Field label="Limite" className="lg:col-span-1">
          <Input
            mono
            type="number"
            min={1}
            max={10000}
            value={limit}
            onChange={(e) => setLimit(e.target.value)}
          />
        </Field>

        <div className="lg:col-span-2 flex items-center gap-1.5">
          <Button
            type="submit"
            variant="primary"
            size="sm"
            disabled={loading}
            className="flex-1"
          >
            <Filter className="w-3.5 h-3.5" />
            <span>Filtrer</span>
          </Button>
          {hasFilters && (
            <Button
              variant="secondary"
              size="sm"
              onClick={handleResetFilters}
              title="Réinitialiser les filtres"
              aria-label="Réinitialiser les filtres"
              className="px-2"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </Button>
          )}
        </div>
      </form>

      {/* Aggregate KPI Strip */}
      <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--border-subtle)] overflow-hidden grid grid-cols-2 md:grid-cols-4 gap-px">
        <div className="px-4 py-3 bg-[var(--bg-surface)]">
          <div className="text-[11px] text-[var(--text-muted)]">Requêtes</div>
          <div className="text-lg font-semibold font-mono tabular-nums mt-0.5">
            {formatExactInt(totals.reqs)}
          </div>
          <div className="text-[11px] text-[var(--text-muted)] mt-0.5">
            {activeDays} jour(s) actif(s)
          </div>
        </div>
        <div className="px-4 py-3 bg-[var(--bg-surface)]">
          <div className="text-[11px] text-[var(--text-muted)]">Total tokens</div>
          <div className="text-lg font-semibold font-mono tabular-nums mt-0.5">
            {formatCompactNumber(totals.tokens)}
          </div>
          <div className="text-[11px] font-mono tabular-nums text-[var(--text-muted)] mt-0.5">
            {formatCompactNumber(totals.prompt)} in · {formatCompactNumber(totals.completion)} out
          </div>
        </div>
        <div className="px-4 py-3 bg-[var(--bg-surface)]">
          <div className="text-[11px] text-[var(--text-muted)]">Utilisateurs actifs</div>
          <div className="text-lg font-semibold font-mono tabular-nums mt-0.5">
            {formatExactInt(summary.length)}
          </div>
          <div className="text-[11px] text-[var(--text-muted)] mt-0.5">
            {models.length} modèle(s) sollicité(s)
          </div>
        </div>
        <div className="px-4 py-3 bg-[var(--bg-surface)]">
          <div className="text-[11px] text-[var(--text-muted)]">Taux d'erreur</div>
          <div
            className={`text-lg font-semibold font-mono tabular-nums mt-0.5 ${
              errors > 0 ? "text-[var(--signal-warn-text)]" : ""
            }`}
          >
            {dailyRequests > 0 ? formatPct(errors / dailyRequests) : "—"}
          </div>
          <div className="text-[11px] font-mono tabular-nums text-[var(--text-muted)] mt-0.5">
            {formatExactInt(errors)} réponse(s) non 200
          </div>
        </div>
      </section>

      {/* Daily activity + per-model breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <section className="lg:col-span-8 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)]">
            <div>
              <h2 className="text-xs font-semibold text-[var(--text-primary)]">
                Activité quotidienne
              </h2>
              <p className="text-[11px] text-[var(--text-muted)]">
                {firstDay && lastDay
                  ? `Jours UTC, du ${formatDay(firstDay.day)} au ${formatDay(lastDay.day)}`
                  : "Jours UTC sur la période filtrée"}
              </p>
            </div>
            <SegmentedControl
              value={chartMode}
              onChange={setChartMode}
              options={[
                { id: "tokens", label: "Tokens" },
                { id: "requests", label: "Requêtes" },
              ]}
            />
          </div>
          <div className="p-4 flex-1 flex flex-col">
            {/* Remplit la hauteur imposée par la colonne voisine ; canvas absolu
                pour que sa taille ne repousse pas le conteneur (boucle de resize). */}
            <div className="relative flex-1 min-h-[15.5rem]">
              {series.length === 0 ? (
                <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--text-muted)]">
                  {loading ? "Chargement…" : "Aucune requête sur cette période."}
                </div>
              ) : (
                <ActivityChart
                  points={points}
                  mode={chartMode}
                  theme={theme}
                  ariaLabel={
                    chartMode === "tokens"
                      ? "Tokens prompt et completion par jour ; détail dans l'onglet Par jour × modèle."
                      : "Requêtes réussies et en erreur par jour ; détail dans l'onglet Par jour × modèle."
                  }
                />
              )}
            </div>
          </div>
        </section>

        <section className="lg:col-span-4 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] flex flex-col">
          <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)]">
            <h2 className="text-xs font-semibold text-[var(--text-primary)]">Par modèle</h2>
            <span className="text-[11px] font-mono text-[var(--text-muted)]">part des tokens</span>
          </div>
          <div className="p-4 flex-1 flex flex-col justify-center">
            {models.length === 0 ? (
              <div className="py-6 text-center text-xs text-[var(--text-muted)]">
                {loading ? "Chargement…" : "Aucun modèle sollicité."}
              </div>
            ) : (
              <RankedBars items={models.map((m) => ({ id: m.model, label: m.model, ...m }))} />
            )}
          </div>
        </section>
      </div>

      {/* Tabs + CSV Export */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <SegmentedControl
          value={tab}
          onChange={setTab}
          options={[
            { id: "summary", label: "Résumé utilisateurs", count: summary.length },
            { id: "daily", label: "Par jour × modèle", count: dailyRows.length },
            { id: "logs", label: "Journal requêtes", count: entries.length },
          ]}
        />

        <Button variant="secondary" size="sm" onClick={handleExportCsv}>
          <Download className="w-3.5 h-3.5" />
          <span>Exporter CSV</span>
        </Button>
      </div>

      {tab === "logs" && truncated && (
        <p className="text-[11px] text-[var(--signal-warn-text)]">
          Journal limité aux {formatExactInt(entries.length)} requêtes les plus récentes de la période :
          augmentez la limite (10 000 max.) ou réduisez la période pour tout voir.
        </p>
      )}

      {/* Data Table */}
      <section className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden">
        <div className="overflow-x-auto">
          {tab === "summary" ? (
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                  <th className="text-left px-4 py-2.5">Utilisateur</th>
                  <th className="text-right px-4 py-2.5">Requêtes</th>
                  <th className="text-right px-4 py-2.5">Prompt tok.</th>
                  <th className="text-right px-4 py-2.5">Completion tok.</th>
                  <th className="text-right px-4 py-2.5">Total tokens</th>
                  <th className="text-left px-4 py-2.5">Part</th>
                  <th className="text-right px-4 py-2.5">Latence moy.</th>
                  <th className="text-left px-4 py-2.5">Dernière req.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {summary.length === 0 ? (
                  <tr>
                    <td
                      colSpan={8}
                      className="px-4 py-8 text-center text-[var(--text-muted)]"
                    >
                      {loading ? "Chargement…" : "Aucune donnée d'usage sur cette période."}
                    </td>
                  </tr>
                ) : (
                  summary.map((s) => (
                    <tr
                      key={s.username}
                      className="hover:bg-[var(--bg-subtle)] transition-colors"
                    >
                      <td className="px-4 py-2.5 font-mono font-medium text-[var(--text-primary)]">
                        <a
                          href={userHref(s.username, linkPeriod)}
                          title={`Voir les statistiques de ${s.username}`}
                          className="underline-offset-2 hover:underline"
                        >
                          {s.username}
                        </a>
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[var(--text-primary)]">
                        {formatExactInt(s.request_count)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[var(--text-muted)]">
                        {formatCompactNumber(s.total_prompt_tokens)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[var(--text-muted)]">
                        {formatCompactNumber(s.total_completion_tokens)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono font-semibold tabular-nums text-[var(--text-primary)]">
                        {formatCompactNumber(s.total_tokens)}
                      </td>
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-2">
                          <div className="w-20">
                            <ProgressBar
                              value={shareOf(s.total_tokens, totals.tokens)}
                              size="xs"
                              label={`${s.username} : part des tokens`}
                            />
                          </div>
                          <span className="font-mono tabular-nums text-[11px] text-[var(--text-muted)] w-11 text-right">
                            {shareOf(s.total_tokens, totals.tokens).toFixed(1)}%
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[var(--text-secondary)]">
                        {formatMs(s.avg_duration_ms)}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-[var(--text-muted)] whitespace-nowrap">
                        {formatDateTime(s.last_request)}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          ) : tab === "daily" ? (
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                  <th className="text-left px-4 py-2.5">Jour (UTC)</th>
                  <th className="text-left px-4 py-2.5">Modèle</th>
                  <th className="text-right px-4 py-2.5">Requêtes</th>
                  <th className="text-right px-4 py-2.5">Prompt tok.</th>
                  <th className="text-right px-4 py-2.5">Completion tok.</th>
                  <th className="text-right px-4 py-2.5">Total tokens</th>
                  <th className="text-right px-4 py-2.5">Erreurs</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {dailyRows.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-4 py-8 text-center text-[var(--text-muted)]">
                      {loading ? "Chargement…" : "Aucune donnée d'usage sur cette période."}
                    </td>
                  </tr>
                ) : (
                  dailyRows.map((r) => (
                    <tr
                      key={`${r.day}|${r.model}`}
                      className="hover:bg-[var(--bg-subtle)] transition-colors"
                    >
                      <td className="px-4 py-2 font-mono text-[11px] whitespace-nowrap text-[var(--text-muted)]">
                        {r.day}
                      </td>
                      <td className="px-4 py-2 font-mono text-[var(--text-secondary)]">{r.model}</td>
                      <td className="px-4 py-2 text-right font-mono tabular-nums text-[var(--text-primary)]">
                        {formatExactInt(r.request_count)}
                      </td>
                      <td className="px-4 py-2 text-right font-mono tabular-nums text-[var(--text-muted)]">
                        {formatExactInt(r.prompt_tokens)}
                      </td>
                      <td className="px-4 py-2 text-right font-mono tabular-nums text-[var(--text-muted)]">
                        {formatExactInt(r.completion_tokens)}
                      </td>
                      <td className="px-4 py-2 text-right font-mono font-semibold tabular-nums text-[var(--text-primary)]">
                        {formatExactInt(r.total_tokens)}
                      </td>
                      <td
                        className={`px-4 py-2 text-right font-mono tabular-nums ${
                          r.error_count > 0 ? "text-[var(--signal-warn-text)]" : "text-[var(--text-faint)]"
                        }`}
                      >
                        {formatExactInt(r.error_count)}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          ) : (
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[var(--text-muted)]">
                  <th className="text-left px-4 py-2.5">Horodatage</th>
                  <th className="text-left px-4 py-2.5">Utilisateur</th>
                  <th className="text-left px-4 py-2.5">Modèle</th>
                  <th className="text-right px-4 py-2.5">In / Out</th>
                  <th className="text-right px-4 py-2.5">Durée</th>
                  <th className="text-left px-4 py-2.5">HTTP</th>
                  <th className="text-left px-4 py-2.5">Request ID</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {entries.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="px-4 py-8 text-center text-[var(--text-muted)]"
                    >
                      {loading ? "Chargement…" : "Aucune requête correspondant aux filtres."}
                    </td>
                  </tr>
                ) : (
                  entries.map((r) => (
                    <tr
                      key={r.id}
                      className="hover:bg-[var(--bg-subtle)] transition-colors"
                    >
                      <td className="px-4 py-2 font-mono text-[11px] whitespace-nowrap text-[var(--text-muted)]">
                        {formatDateTime(r.timestamp)}
                      </td>
                      <td className="px-4 py-2 font-mono font-medium text-[var(--text-primary)]">
                        <a
                          href={userHref(r.username, linkPeriod)}
                          title={`Voir les statistiques de ${r.username}`}
                          className="underline-offset-2 hover:underline"
                        >
                          {r.username}
                        </a>
                      </td>
                      <td className="px-4 py-2 font-mono text-[var(--text-secondary)]">
                        {r.model}
                      </td>
                      <td className="px-4 py-2 text-right font-mono tabular-nums whitespace-nowrap text-[var(--text-secondary)]">
                        {formatExactInt(r.prompt_tokens)} /{" "}
                        {formatExactInt(r.completion_tokens)}
                      </td>
                      <td className="px-4 py-2 text-right font-mono tabular-nums whitespace-nowrap text-[var(--text-secondary)]">
                        {formatMs(r.duration_ms)}
                      </td>
                      <td className="px-4 py-2">
                        <Badge
                          tone={
                            r.status_code && r.status_code < 300
                              ? "ok"
                              : r.status_code && r.status_code < 500
                                ? "warn"
                                : "danger"
                          }
                          mono
                        >
                          {r.status_code ?? "?"}
                        </Badge>
                      </td>
                      <td className="px-4 py-2 font-mono text-[11px] text-[var(--text-faint)]">
                        {r.request_id ?? "—"}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
}
