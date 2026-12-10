import { useEffect, useState, type FormEvent } from "react";
import { Download, Filter, BarChart3, List } from "lucide-react";
import { api, ApiError } from "../lib/api";
import {
  downloadCsv,
  formatCompactNumber,
  formatDateTime,
  formatExactInt,
  formatMs,
} from "../lib/format";
import type { UsageEntry, UsageSummaryEntry } from "../types/api";
import { Badge } from "../components/Badge";

interface UsageViewProps {
  refreshTick: number;
  onNotify: (kind: "success" | "error" | "warning" | "info", msg: string) => void;
}

export function UsageView({ refreshTick, onNotify }: UsageViewProps) {
  const [tab, setTab] = useState<"summary" | "logs">("summary");
  const [username, setUsername] = useState("");
  const [fromDate, setFromDate] = useState("");
  const [toDate, setToDate] = useState("");
  const [limit, setLimit] = useState("200");

  const [summary, setSummary] = useState<UsageSummaryEntry[]>([]);
  const [entries, setEntries] = useState<UsageEntry[]>([]);
  const [loading, setLoading] = useState(true);

  function fetchUsage() {
    setLoading(true);
    const parsedLimit = Math.min(10000, Math.max(1, Number.parseInt(limit, 10) || 200));
    Promise.all([
      api
        .getUsageSummary({
          from_date: fromDate || undefined,
          to_date: toDate || undefined,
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
          username: username.trim() || undefined,
          from_date: fromDate || undefined,
          to_date: toDate || undefined,
          limit: parsedLimit,
        })
        .catch((err) => {
          onNotify(
            "error",
            err instanceof ApiError ? err.detail : "Erreur chargement journal usage."
          );
          return [];
        }),
    ])
      .then(([sum, logs]) => {
        setSummary(sum);
        setEntries(logs);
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
      onNotify("success", `Export CSV téléchargé (${entries.length} requêtes).`);
    }
  }

  return (
    <div className="space-y-5">
      {/* Filter Bar */}
      <form
        onSubmit={handleFilterSubmit}
        className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-12 gap-3 items-end"
      >
        <div className="lg:col-span-3">
          <label className="block text-[11px] font-medium text-slate-500 mb-1">
            Utilisateur (exact)
          </label>
          <input
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="Tous les utilisateurs"
            className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
          />
        </div>
        <div className="lg:col-span-3">
          <label className="block text-[11px] font-medium text-slate-500 mb-1">
            Date début (ISO)
          </label>
          <input
            type="date"
            value={fromDate}
            onChange={(e) => setFromDate(e.target.value)}
            className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
          />
        </div>
        <div className="lg:col-span-3">
          <label className="block text-[11px] font-medium text-slate-500 mb-1">
            Date fin (ISO)
          </label>
          <input
            type="date"
            value={toDate}
            onChange={(e) => setToDate(e.target.value)}
            className="w-full px-3 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
          />
        </div>
        <div className="lg:col-span-1">
          <label className="block text-[11px] font-medium text-slate-500 mb-1">
            Limite
          </label>
          <input
            type="number"
            min={1}
            max={10000}
            value={limit}
            onChange={(e) => setLimit(e.target.value)}
            className="w-full px-2.5 py-2 text-xs font-mono rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950"
          />
        </div>
        <div className="lg:col-span-2 flex gap-2">
          <button
            type="submit"
            disabled={loading}
            className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white cursor-pointer disabled:opacity-50"
          >
            <Filter className="w-3.5 h-3.5" />
            <span>Filtrer</span>
          </button>
        </div>
      </form>

      {/* Tabs + CSV Export */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl border border-slate-200 dark:border-slate-800 p-0.5 bg-white dark:bg-[#0f1523]">
          <button
            type="button"
            onClick={() => setTab("summary")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer ${
              tab === "summary"
                ? "bg-cyan-500/15 text-cyan-700 dark:text-cyan-300"
                : "text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>Résumé utilisateurs ({summary.length})</span>
          </button>
          <button
            type="button"
            onClick={() => setTab("logs")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer ${
              tab === "logs"
                ? "bg-cyan-500/15 text-cyan-700 dark:text-cyan-300"
                : "text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
            }`}
          >
            <List className="w-3.5 h-3.5" />
            <span>Journal requêtes ({entries.length})</span>
          </button>
        </div>

        <button
          type="button"
          onClick={handleExportCsv}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5 text-cyan-500" />
          <span>Exporter CSV</span>
        </button>
      </div>

      {/* Table */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0f1523] overflow-hidden">
        <div className="overflow-x-auto">
          {tab === "summary" ? (
            <table className="w-full text-xs">
              <thead className="bg-slate-50/90 dark:bg-slate-900/70 text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-200 dark:border-slate-800">
                <tr>
                  <th className="text-left px-4 py-3 font-semibold">Utilisateur</th>
                  <th className="text-right px-4 py-3 font-semibold">Requêtes</th>
                  <th className="text-right px-4 py-3 font-semibold">Prompt tok.</th>
                  <th className="text-right px-4 py-3 font-semibold">Completion tok.</th>
                  <th className="text-right px-4 py-3 font-semibold">Total tokens</th>
                  <th className="text-right px-4 py-3 font-semibold">Latence moy.</th>
                  <th className="text-left px-4 py-3 font-semibold">Dernière req.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/80">
                {summary.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                      {loading ? "Chargement…" : "Aucune donnée d'usage sur cette période."}
                    </td>
                  </tr>
                ) : (
                  summary.map((s) => (
                    <tr
                      key={s.username}
                      className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30"
                    >
                      <td className="px-4 py-3 font-mono font-semibold">{s.username}</td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums">
                        {formatExactInt(s.request_count)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-500">
                        {formatCompactNumber(s.total_prompt_tokens)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-500">
                        {formatCompactNumber(s.total_completion_tokens)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono font-semibold tabular-nums">
                        {formatCompactNumber(s.total_tokens)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums">
                        {formatMs(s.avg_duration_ms)}
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] text-slate-500 whitespace-nowrap">
                        {formatDateTime(s.last_request)}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          ) : (
            <table className="w-full text-xs">
              <thead className="bg-slate-50/90 dark:bg-slate-900/70 text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-200 dark:border-slate-800">
                <tr>
                  <th className="text-left px-4 py-3 font-semibold">Horodatage</th>
                  <th className="text-left px-4 py-3 font-semibold">Utilisateur</th>
                  <th className="text-left px-4 py-3 font-semibold">Modèle</th>
                  <th className="text-right px-4 py-3 font-semibold">In / Out</th>
                  <th className="text-right px-4 py-3 font-semibold">Durée</th>
                  <th className="text-left px-4 py-3 font-semibold">HTTP</th>
                  <th className="text-left px-4 py-3 font-semibold">Request ID</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/80">
                {entries.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                      {loading ? "Chargement…" : "Aucune requête correspondant aux filtres."}
                    </td>
                  </tr>
                ) : (
                  entries.map((r) => (
                    <tr
                      key={r.id}
                      className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30"
                    >
                      <td className="px-4 py-2.5 font-mono text-[11px] whitespace-nowrap text-slate-500">
                        {formatDateTime(r.timestamp)}
                      </td>
                      <td className="px-4 py-2.5 font-mono font-medium">{r.username}</td>
                      <td className="px-4 py-2.5 font-mono text-cyan-700 dark:text-cyan-300">
                        {r.model}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums whitespace-nowrap">
                        {formatExactInt(r.prompt_tokens)} / {formatExactInt(r.completion_tokens)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums whitespace-nowrap">
                        {formatMs(r.duration_ms)}
                      </td>
                      <td className="px-4 py-2.5">
                        <Badge
                          tone={
                            r.status_code && r.status_code < 300
                              ? "emerald"
                              : r.status_code && r.status_code < 500
                                ? "amber"
                                : "rose"
                          }
                        >
                          {r.status_code ?? "?"}
                        </Badge>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-slate-400">
                        {r.request_id ?? "—"}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
