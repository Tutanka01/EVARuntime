import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from "react";
import { ArrowDown, ChevronLeft, ChevronRight, Download, Image, Loader2, Radio, RotateCw, Search, TriangleAlert, Wrench, X } from "lucide-react";
import type { InsightPeriod, RequestRow } from "../../types/insights";
import { api, ApiError } from "../../lib/api";
import { downloadCsv, formatCompactNumber, formatDayShort, formatDecimal, formatExactInt, formatHourMinuteSecond, formatInterval, formatMs, formatTps, toEpoch } from "../../lib/format";
import { insights, useInsight, type RequestQuery } from "../../lib/insights";
import { endpointLabel, finishLabel } from "../../lib/labels";
import { setUrlParams, useUrlChoice, useUrlParam } from "../../lib/urlState";
import { userHref } from "../../lib/userUsage";
import { Badge } from "../Badge";
import { Button } from "../Button";
import { modelColor, PhaseBar, phaseSegments, ROLE, Swatch } from "../charts";
import { useSize } from "../charts/useSize";
import type { ToastKind } from "../Toast";
import { firstTokenMs, outcomeBadge, outcomeOf, totalMs, waitMs } from "./analysis";
import { RequestInspector } from "./RequestInspector";

export interface RequestExplorerProps {
  /** Fixe l'utilisateur et masque sa colonne. */
  username?: string;
  period: InsightPeriod;
  /** Bornes imposées par la vue parente (ex. PeriodBar d'une fiche utilisateur) : appliquées sans pastille supprimable. */
  lockedRange?: { from?: string; to?: string };
  /** Modèle imposé par la vue ; null : le filtre `model` de l'URL, réglable ici. */
  model: string | null;
  refreshTick: number;
  onNotify: (kind: ToastKind, message: string) => void;
}

const PAGE_SIZE = 50;
const EXPORT_PAGE = 200;
const EXPORT_MAX = 1000;
const PERIOD_MS: Record<InsightPeriod, number> = { "24h": 86_400_000, "7d": 7 * 86_400_000, "30d": 30 * 86_400_000 };
const PERIOD_TEXT: Record<InsightPeriod, string> = { "24h": "les dernières 24 h", "7d": "les 7 derniers jours", "30d": "les 30 derniers jours" };

const SORTS = ["recent", "duration", "ttft", "wait", "tokens"] as const;
type Sort = (typeof SORTS)[number];
const SORT_LABEL: Record<Sort, string> = {
  recent: "Plus récentes",
  duration: "Plus longues",
  ttft: "Premier token le plus tardif",
  wait: "Plus longue attente",
  tokens: "Plus de tokens",
};
const STATUSES = ["all", "ok", "error", "server_error", "client_error", "aborted"] as const;
const STATUS_LABEL = { all: "Toutes les issues", ok: "Réussies", error: "En erreur", server_error: "Erreurs serveur (5xx)", client_error: "Erreurs client (4xx)", aborted: "Abandons du client" } as const;
const ENDPOINTS = ["chat", "completions", "completion", "embeddings"];
const FINISHES = ["stop", "length", "tool_calls", "content_filter"];
const DURATIONS = [1_000, 5_000, 10_000, 30_000, 60_000, 300_000];

/** Paramètres d'URL propres au journal ; `period` et `model` sont communs aux vues d'analyse. */
const OWN_PARAMS = ["status", "endpoint", "finish", "min", "q", "username", "from", "to"] as const;

/** Un lien visant le journal précise au moins l'un d'eux. */
export const EXPLORER_PARAMS: readonly string[] = [...OWN_PARAMS, "sort", "request", "page"];

const epochParam = (value: string | null): number | null => (value && /^\d{11,}$/.test(value) ? Number(value) : toEpoch(value));

export function RequestExplorer({ username, period, lockedRange, model: forcedModel, refreshTick, onNotify }: RequestExplorerProps) {
  const [urlModel, setModel] = useUrlParam("model");
  const [status, setStatus] = useUrlChoice("status", STATUSES, "all");
  const [sort, setSort] = useUrlChoice<Sort>("sort", SORTS, "recent");
  const [endpoint, setEndpoint] = useUrlParam("endpoint");
  const [finish, setFinish] = useUrlParam("finish");
  const [minRaw, setMin] = useUrlParam("min");
  const [q, setQ] = useUrlParam("q");
  const [urlUser, setUrlUser] = useUrlParam("username");
  const [fromRaw] = useUrlParam("from");
  const [toRaw] = useUrlParam("to");
  const [pageRaw] = useUrlParam("page");
  const [requestRaw, setRequest] = useUrlParam("request");

  const model = forcedModel ?? urlModel;
  const modelLocked = forcedModel !== null && urlModel === null;
  const user = username ?? urlUser;
  const min = minRaw && /^\d+$/.test(minRaw) ? Number(minRaw) : null;
  const urlFrom = epochParam(fromRaw);
  const urlTo = epochParam(toRaw);
  const hasUrlRange = urlFrom !== null || urlTo !== null;
  const lockedFrom = lockedRange?.from ? toEpoch(lockedRange.from) : null;
  const lockedTo = lockedRange?.to ? toEpoch(lockedRange.to) : null;
  const from = hasUrlRange ? urlFrom : lockedFrom;
  const to = hasUrlRange ? urlTo : lockedTo;
  const page = Math.max(1, Number.parseInt(pageRaw ?? "1", 10) || 1);
  const requestId = requestRaw && /^\d+$/.test(requestRaw) ? Number(requestRaw) : null;

  // Le trafic continue pendant qu'on tourne les pages : la fin de la fenêtre est
  // figée en quittant la première, sinon des lignes se répètent d'une page à l'autre.
  const [frozenTo, setFrozenTo] = useState<number | null>(null);
  const filterKey = JSON.stringify([user, period, model, status, sort, endpoint, finish, min, q, from, to]);

  // Un filtre modifié ramène à la première page, sauf à l'arrivée par un lien.
  const lastKey = useRef(filterKey);
  const changed = lastKey.current !== filterKey;
  useEffect(() => {
    if (lastKey.current === filterKey) return;
    lastKey.current = filterKey;
    setFrozenTo(null);
    setUrlParams({ page: null }, { replace: true });
  }, [filterKey]);
  const currentPage = changed ? 1 : page;

  const query = useMemo<RequestQuery>(() => {
    const end = to ?? (currentPage > 1 ? frozenTo : null);
    const start = from ?? (end !== null ? end - PERIOD_MS[period] : null);
    return {
      period,
      from: start !== null ? new Date(start).toISOString() : undefined,
      to: end !== null ? new Date(end).toISOString() : undefined,
      model,
      username: user,
      endpoint,
      finish,
      status: status === "all" ? null : status,
      min_duration_ms: min,
      q,
      sort,
    };
  }, [period, from, to, currentPage, frozenTo, model, user, endpoint, finish, status, min, q, sort]);
  const queryKey = JSON.stringify(query);

  const list = useInsight(
    (s) => insights.requests({ ...query, offset: (currentPage - 1) * PAGE_SIZE, limit: PAGE_SIZE }, s),
    [queryKey, currentPage, refreshTick]
  );
  const items = list.data?.items ?? [];
  const total = list.data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  const top = useRef<HTMLDivElement | null>(null);
  function goTo(next: number) {
    if (currentPage === 1 && to === null) setFrozenTo(list.updatedAt ?? Date.now());
    if (next === 1) setFrozenTo(null);
    setUrlParams({ page: next > 1 ? String(next) : null });
    top.current?.scrollIntoView({ block: "start" });
  }

  const [exporting, setExporting] = useState(false);
  async function exportCsv() {
    setExporting(true);
    try {
      const wanted = Math.min(EXPORT_MAX, total);
      // Même gel de fenêtre que la pagination : pas de doublon entre deux lots.
      const end = query.to ?? new Date(list.updatedAt ?? Date.now()).toISOString();
      const start = query.from ?? new Date(Date.parse(end) - PERIOD_MS[period]).toISOString();
      const rows: RequestRow[] = [];
      while (rows.length < wanted) {
        const lot = await insights.requests({ ...query, from: start, to: end, offset: rows.length, limit: EXPORT_PAGE });
        rows.push(...lot.items);
        if (lot.items.length < EXPORT_PAGE) break;
      }
      exportRequests(rows.slice(0, EXPORT_MAX));
      onNotify(
        total > EXPORT_MAX ? "warning" : "success",
        total > EXPORT_MAX
          ? `Export limité aux ${formatExactInt(EXPORT_MAX)} premières requêtes du tri courant, sur ${formatExactInt(total)}.`
          : `Export CSV téléchargé (${formatExactInt(rows.length)} requêtes).`
      );
    } catch (err) {
      onNotify("error", err instanceof ApiError ? err.detail : "Export impossible : la gateway ne répond pas.");
    } finally {
      setExporting(false);
    }
  }

  const active =
    [status !== "all", endpoint, finish, min !== null, q, !username && urlUser, hasUrlRange, !modelLocked && urlModel].filter(Boolean).length;
  const clear = () =>
    setUrlParams({ ...Object.fromEntries(OWN_PARAMS.map((p) => [p, null])), ...(modelLocked ? {} : { model: null }), page: null });

  const index = items.findIndex((r) => r.id === requestId);
  const step = (delta: 1 | -1) => {
    const next = index < 0 ? undefined : items[index + delta];
    return next ? () => setRequest(String(next.id), { replace: true }) : null;
  };
  const open = (id: number) => setRequest(String(id));

  const [sizeRef, { width }] = useSize<HTMLDivElement>();
  const asTable = width === 0 || width >= 900;

  return (
    <div ref={top} className="scroll-mt-16">
      <div ref={sizeRef} className="min-w-0 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <Filters>
          <SearchBox value={q} onChange={setQ} placeholder="Début d'un identifiant" label="Chercher un identifiant de requête" mono />
          {!username && <UserBox value={urlUser} onChange={setUrlUser} />}
          {!modelLocked && <ModelSelect value={urlModel} onChange={setModel} />}
          <Choice label="Issue" value={status === "all" ? null : status} onChange={(v) => setStatus((v as typeof status) ?? "all")} all={STATUS_LABEL.all}>
            {STATUSES.slice(1).map((s) => (
              <option key={s} value={s}>{STATUS_LABEL[s]}</option>
            ))}
          </Choice>
          <Choice label="Route" value={endpoint} onChange={setEndpoint} all="Toutes les routes">
            {withCurrent(ENDPOINTS, endpoint).map((e) => (
              <option key={e} value={e}>{endpointLabel(e).label}</option>
            ))}
          </Choice>
          <Choice label="Raison de fin" value={finish} onChange={setFinish} all="Toutes les fins">
            {withCurrent(FINISHES, finish).map((f) => (
              <option key={f} value={f}>{finishLabel(f).label}</option>
            ))}
          </Choice>
          <Choice label="Durée minimale" value={min === null ? null : String(min)} onChange={setMin} all="Toute durée">
            {[...new Set([...DURATIONS, ...(min === null ? [] : [min])])].sort((a, b) => a - b).map((ms) => (
              <option key={ms} value={String(ms)}>{`≥ ${formatMs(ms)}`}</option>
            ))}
          </Choice>
          {!asTable && (
            <Choice label="Tri" value={sort} onChange={(v) => setSort((v as Sort) ?? "recent")}>
              {SORTS.map((s) => (
                <option key={s} value={s}>{SORT_LABEL[s]}</option>
              ))}
            </Choice>
          )}
        </Filters>

        <div className="flex min-h-10 flex-wrap items-center justify-between gap-x-3 gap-y-2 border-t border-[var(--border-subtle)] px-4 py-2">
          <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-[var(--text-secondary)]">
            <span aria-live="polite">
              <span className="font-semibold tabular-nums text-[var(--text-primary)]">{list.data ? formatExactInt(total) : "…"}</span>{" "}
              requête{total > 1 ? "s" : ""}
              {!lockedRange && !hasUrlRange && <> sur {PERIOD_TEXT[period]}</>}
              {sort !== "recent" && <> · {SORT_LABEL[sort].toLowerCase()} d&apos;abord</>}
            </span>
            {hasUrlRange && (
              <button
                type="button"
                onClick={() => setUrlParams({ from: null, to: null })}
                title="Retirer l'intervalle"
                className="inline-flex h-6 cursor-pointer items-center gap-1.5 rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 text-[11px] font-medium text-[var(--accent-text)] tabular-nums"
              >
                {intervalText(urlFrom, urlTo)}
                <X className="h-3 w-3" aria-hidden="true" />
              </button>
            )}
            {active > 0 && (
              <button type="button" onClick={clear} className="cursor-pointer text-[11px] font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
                Effacer {active > 1 ? `les ${active} filtres` : "le filtre"}
              </button>
            )}
          </div>
          <Button size="xs" onClick={exportCsv} disabled={exporting || total === 0} title={`Requêtes filtrées, ${formatExactInt(EXPORT_MAX)} au plus, dans l'ordre affiché`}>
            {exporting ? <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" /> : <Download className="h-3 w-3" aria-hidden="true" />}
            Exporter en CSV
          </Button>
        </div>

        {list.data && list.error && (
          <p role="status" className="flex items-center gap-2 border-t border-[var(--border-subtle)] px-4 py-2 text-[11px] text-[var(--signal-warn-text)]">
            <TriangleAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
            Dernière mise à jour échouée : {list.error}
            <button type="button" onClick={list.reload} className="cursor-pointer font-medium underline underline-offset-2">Réessayer</button>
          </p>
        )}

        <div className={`border-t border-[var(--border-subtle)] transition-opacity ${list.stale ? "opacity-50" : ""}`} aria-busy={list.loading || list.stale || undefined}>
          {list.loading ? (
            <div role="status" className="space-y-px p-4">
              <span className="sr-only">Chargement…</span>
              {Array.from({ length: 10 }, (_, i) => (
                <div key={i} className="eva-skeleton mb-2 h-9" />
              ))}
            </div>
          ) : !list.data ? (
            <div role="alert" className="flex flex-col items-center gap-2 px-4 py-14 text-center">
              <TriangleAlert className="h-4 w-4 text-[var(--signal-danger-text)]" aria-hidden="true" />
              <p className="text-xs font-medium text-[var(--text-primary)]">Journal indisponible</p>
              <p className="max-w-sm text-[11px] text-[var(--text-muted)]">{list.error}</p>
              <Button size="xs" onClick={list.reload}>
                <RotateCw className="h-3 w-3" aria-hidden="true" />
                Réessayer
              </Button>
            </div>
          ) : items.length === 0 ? (
            <Empty
              filtered={active > 0}
              pastEnd={total > 0}
              canWiden={period !== "30d" && !hasUrlRange && !lockedRange && !username}
              onWiden={() => setUrlParams({ period: "30d" })}
              onClear={clear}
              onFirstPage={() => goTo(1)}
            />
          ) : asTable ? (
            <Table items={items} sort={sort} onSort={setSort} showUser={!username} selected={requestId} onOpen={open} />
          ) : (
            <Cards items={items} showUser={!username} onOpen={open} />
          )}
        </div>

        {list.data && total > 0 && (
          <footer className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t border-[var(--border-subtle)] px-4 py-2 text-[11px] text-[var(--text-muted)]">
            <span className="flex flex-wrap gap-x-3 gap-y-1">
              <PhaseKey />
            </span>
            {pages > 1 && (
              <nav aria-label="Pages du journal" className="flex items-center gap-1.5">
                <Button size="xs" onClick={() => goTo(currentPage - 1)} disabled={currentPage <= 1} aria-label="Page précédente">
                  <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                </Button>
                <span className="px-1 tabular-nums">
                  {formatExactInt((currentPage - 1) * PAGE_SIZE + 1)} – {formatExactInt(Math.min(total, currentPage * PAGE_SIZE))} sur {formatExactInt(total)}
                </span>
                <Button size="xs" onClick={() => goTo(currentPage + 1)} disabled={currentPage >= pages} aria-label="Page suivante">
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Button>
              </nav>
            )}
          </footer>
        )}
      </div>

      <RequestInspector
        requestId={requestId}
        onClose={() => setRequest(null, { replace: true })}
        onPrevious={index < 0 ? undefined : step(-1)}
        onNext={index < 0 ? undefined : step(1)}
        position={index < 0 ? undefined : `${formatExactInt((currentPage - 1) * PAGE_SIZE + index + 1)} sur ${formatExactInt(total)}`}
      />
    </div>
  );
}

function intervalText(from: number | null, to: number | null): string {
  if (from !== null && to !== null) return formatInterval(from, to);
  const t = (from ?? to)!;
  return `${from !== null ? "depuis" : "jusqu'au"} ${formatDayShort(t)} ${formatHourMinuteSecond(t).slice(0, 5)}`;
}

const withCurrent = (known: readonly string[], current: string | null) => (current && !known.includes(current) ? [...known, current] : known);

// ── Filtres ───────────────────────────────────────────────────────────────────

function Filters({ children }: { children: ReactNode }) {
  return (
    <div role="search" aria-label="Filtrer le journal" className="flex flex-wrap items-center gap-2 px-4 py-3 max-sm:grid max-sm:grid-cols-2">
      {children}
    </div>
  );
}

const CONTROL =
  "h-8 w-full min-w-0 rounded-md border bg-[var(--bg-surface)] px-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] hover:border-[var(--text-muted)]";
const tint = (on: boolean) => (on ? "border-[var(--accent-border)] font-medium" : "border-[var(--border-subtle)]");

function Choice({
  label,
  value,
  onChange,
  all,
  children,
}: {
  label: string;
  value: string | null;
  onChange: (value: string | null) => void;
  /** Première option, qui retire le filtre. */
  all?: string;
  children: ReactNode;
}) {
  return (
    <select
      aria-label={label}
      title={label}
      value={value ?? ""}
      onChange={(e) => onChange(e.target.value || null)}
      className={`${CONTROL} cursor-pointer truncate sm:w-auto sm:max-w-40 ${tint(Boolean(all && value))}`}
    >
      {all && <option value="">{all}</option>}
      {children}
    </select>
  );
}

function ModelSelect({ value, onChange }: { value: string | null; onChange: (value: string | null) => void }) {
  const models = useInsight(() => api.listModels(), []);
  return (
    <Choice label="Modèle" value={value} onChange={onChange} all="Tous les modèles">
      {withCurrent(models.data?.map((m) => m.id) ?? [], value).map((m) => (
        <option key={m} value={m}>{m}</option>
      ))}
    </Choice>
  );
}

function UserBox({ value, onChange }: { value: string | null; onChange: (value: string | null) => void }) {
  const users = useInsight(() => api.listUsers(), []);
  return (
    <Choice label="Utilisateur" value={value} onChange={onChange} all="Tous les utilisateurs">
      {withCurrent((users.data ?? []).map((u) => u.username).sort((a, b) => a.localeCompare(b)), value).map((u) => (
        <option key={u} value={u}>{u}</option>
      ))}
    </Choice>
  );
}

/** Saisie appliquée à Entrée ou à la sortie du champ : une requête par recherche, pas par touche. */
function SearchBox({
  value,
  onChange,
  placeholder,
  label,
  mono,
}: {
  value: string | null;
  onChange: (value: string | null) => void;
  placeholder: string;
  label: string;
  mono?: boolean;
}) {
  const [text, setText] = useState(value ?? "");
  useEffect(() => setText(value ?? ""), [value]);
  const commit = () => {
    const next = text.trim() || null;
    if (next !== value) onChange(next);
  };
  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") commit();
  };
  return (
    <span className="relative inline-flex items-center max-sm:col-span-2 sm:w-44">
      <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-[var(--text-muted)]" aria-hidden="true" />
      <input
        type="search"
        aria-label={label}
        placeholder={placeholder}
        maxLength={128}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={onKeyDown}
        className={`${CONTROL} pl-8 ${mono && text ? "font-mono" : ""} ${tint(value !== null)}`}
      />
    </span>
  );
}

function Empty({
  filtered,
  pastEnd,
  canWiden,
  onWiden,
  onClear,
  onFirstPage,
}: {
  filtered: boolean;
  pastEnd: boolean;
  canWiden: boolean;
  onWiden: () => void;
  onClear: () => void;
  onFirstPage: () => void;
}) {
  return (
    <div className="flex flex-col items-center gap-2 px-4 py-14 text-center">
      <p className="text-xs font-medium text-[var(--text-primary)]">
        {pastEnd ? "Cette page n'existe plus" : filtered ? "Aucune requête ne correspond" : "Aucune requête sur la période"}
      </p>
      <p className="max-w-md text-[11px] leading-relaxed text-[var(--text-muted)]">
        {pastEnd
          ? "Le journal a changé depuis que ce lien a été copié."
          : "Une requête apparaît ici une fois terminée. Celles que la gateway refuse avant le modèle (clé, débit, quota) sont comptées dans la vue Fiabilité."}
      </p>
      <div className="flex flex-wrap justify-center gap-2 pt-1">
        {pastEnd && <Button size="xs" onClick={onFirstPage}>Première page</Button>}
        {!pastEnd && filtered && <Button size="xs" onClick={onClear}>Effacer les filtres</Button>}
        {!pastEnd && canWiden && <Button size="xs" onClick={onWiden}>Chercher sur 30 jours</Button>}
      </div>
    </div>
  );
}

// ── Lignes ────────────────────────────────────────────────────────────────────

const NO_PHASE = [
  { label: "File et chargement", color: ROLE.admission },
  { label: "Attente d'un slot", color: ROLE.wait },
  { label: "Lecture du prompt", color: ROLE.prompt },
  { label: "Génération", color: ROLE.generation },
];

function PhaseKey() {
  return NO_PHASE.map((p) => (
    <span key={p.label} className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
      <Swatch color={p.color} />
      {p.label}
    </span>
  ));
}

/** Où est passé le temps : composition de la durée, pas sa longueur. */
function MiniPhases({ r }: { r: RequestRow }) {
  if (r.slot_wait_ms === null || r.prompt_ms === null || r.generation_ms === null) {
    return <span className="text-[11px] text-[var(--text-faint)]">étapes non mesurées</span>;
  }
  return <PhaseBar compact segments={phaseSegments({ admission_ms: r.admission_ms, slot_wait_ms: r.slot_wait_ms, prompt_ms: r.prompt_ms, generation_ms: r.generation_ms })} ariaLabel="Étapes" />;
}

function Traits({ r }: { r: RequestRow }) {
  return (
    <span className="inline-flex items-center gap-1 text-[var(--text-muted)]">
      {r.stream && <Trait label="Réponse en flux"><Radio className="h-3 w-3" aria-hidden="true" /></Trait>}
      {r.has_tools && <Trait label="Avec outils"><Wrench className="h-3 w-3" aria-hidden="true" /></Trait>}
      {r.has_images && <Trait label="Avec images"><Image className="h-3 w-3" aria-hidden="true" /></Trait>}
    </span>
  );
}

function Trait({ label, children }: { label: string; children: ReactNode }) {
  return (
    <span title={label}>
      {children}
      <span className="sr-only">{label}</span>
    </span>
  );
}

function StatusBadge({ r }: { r: RequestRow }) {
  const badge = outcomeBadge(r);
  // Les réussites forment le fond : seul ce qui sort de l'ordinaire porte un badge.
  if (outcomeOf(r.status) === "ok" && r.finish_reason !== "length") {
    return (
      <span title={badge.title} className="text-xs text-[var(--text-muted)]">
        {badge.label}
      </span>
    );
  }
  return (
    <span title={badge.title}>
      <Badge tone={badge.tone}>{badge.label}</Badge>
    </span>
  );
}

// Une attente qui se remarque : plus d'une seconde et plus du quart du temps total.
const waitedLong = (r: RequestRow) => {
  const wait = waitMs(r) ?? 0;
  return wait >= 1000 && wait >= (totalMs(r) ?? 0) * 0.25;
};

const HEAD = "px-3 py-2 font-medium whitespace-nowrap";

interface SortHeadProps {
  id: Sort;
  sort: Sort;
  onSort: (s: Sort) => void;
  /** Largeur et alignement de la colonne. */
  className: string;
  children: ReactNode;
}

function SortHead({ id, sort, onSort, className, children }: SortHeadProps) {
  const on = sort === id;
  return (
    <th scope="col" aria-sort={on ? "descending" : "none"} className={`${HEAD} ${className}`}>
      <button
        type="button"
        onClick={() => onSort(id)}
        title={`Trier : ${SORT_LABEL[id].toLowerCase()}`}
        className={`inline-flex cursor-pointer items-center gap-1 hover:text-[var(--text-primary)] ${on ? "text-[var(--text-primary)]" : ""}`}
      >
        {children}
        <ArrowDown className={`h-3 w-3 ${on ? "" : "opacity-25"}`} aria-hidden="true" />
      </button>
    </th>
  );
}

function Table({
  items,
  sort,
  onSort,
  showUser,
  selected,
  onOpen,
}: {
  items: readonly RequestRow[];
  sort: Sort;
  onSort: (s: Sort) => void;
  showUser: boolean;
  selected: number | null;
  onOpen: (id: number) => void;
}) {
  const onRow = (e: MouseEvent, id: number) => {
    // Un lien garde son effet, et sélectionner du texte n'ouvre rien.
    if ((e.target as HTMLElement).closest("a, button") || window.getSelection()?.toString()) return;
    onOpen(id);
  };
  return (
    <table className="w-full table-fixed text-xs">
      <caption className="sr-only">Journal des requêtes. Le bouton de chaque ligne ouvre le détail.</caption>
      <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] text-[11px] text-[var(--text-muted)]">
        <tr>
          <SortHead id="recent" sort={sort} onSort={onSort} className="w-[9%] text-left">Fin</SortHead>
          <th scope="col" className={`${HEAD} w-[22%] text-left`}>{showUser ? "Utilisateur et modèle" : "Modèle"}</th>
          <th scope="col" className={`${HEAD} w-[13%] text-left`}>Issue</th>
          <SortHead id="duration" sort={sort} onSort={onSort} className="w-[8%] text-right">Durée</SortHead>
          <th scope="col" className={`${HEAD} w-[14%] text-left`}>Où passe le temps</th>
          <SortHead id="wait" sort={sort} onSort={onSort} className="w-[8%] text-right">Attente</SortHead>
          <SortHead id="ttft" sort={sort} onSort={onSort} className="w-[8.5%] text-right">1er token</SortHead>
          <SortHead id="tokens" sort={sort} onSort={onSort} className="w-[10%] text-right">Tokens</SortHead>
          <th scope="col" className={`${HEAD} text-right`}>Vitesse</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-[var(--border-subtle)]">
        {items.map((r) => (
          <tr
            key={r.id}
            onClick={(e) => onRow(e, r.id)}
            className={`cursor-pointer transition-colors hover:bg-[var(--bg-subtle)] ${selected === r.id ? "bg-[var(--accent-soft)]" : ""}`}
          >
            <td className="px-3 py-2">
              <button
                type="button"
                onClick={() => onOpen(r.id)}
                aria-label={`Détail de la requête terminée ${formatDayShort(r.ended_at)} à ${formatHourMinuteSecond(r.ended_at)}`}
                className="cursor-pointer rounded-sm text-left tabular-nums"
              >
                <span className="block text-[var(--text-primary)]">{formatHourMinuteSecond(r.ended_at)}</span>
                <span className="block text-[11px] whitespace-nowrap text-[var(--text-muted)]">{formatDayShort(r.ended_at)}</span>
              </button>
            </td>
            <td className="px-3 py-2">
              {showUser && (
                <a href={userHref(r.username)} className="block truncate font-medium text-[var(--text-primary)] underline-offset-2 hover:underline" title={`Fiche de ${r.username}`}>
                  {r.username}
                </a>
              )}
              <span className={`flex min-w-0 items-center gap-1.5 ${showUser ? "text-[11px] text-[var(--text-secondary)]" : "text-[var(--text-primary)]"}`}>
                <Swatch color={modelColor(r.model)} />
                <span className="truncate font-mono" title={r.model}>{r.model}</span>
                <Traits r={r} />
              </span>
            </td>
            <td className="px-3 py-2">
              <StatusBadge r={r} />
              {r.endpoint && r.endpoint !== "chat" && <span className="mt-0.5 block truncate text-[11px] text-[var(--text-muted)]">{endpointLabel(r.endpoint).label}</span>}
            </td>
            <td className="px-3 py-2 text-right font-semibold whitespace-nowrap tabular-nums text-[var(--text-primary)]">{formatMs(totalMs(r))}</td>
            <td className="px-3 py-2">
              <MiniPhases r={r} />
            </td>
            <td className={`px-3 py-2 text-right whitespace-nowrap tabular-nums ${waitedLong(r) ? "font-medium text-[var(--signal-warn-text)]" : "text-[var(--text-secondary)]"}`}>
              {formatMs(waitMs(r))}
            </td>
            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]">{formatMs(firstTokenMs(r))}</td>
            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]">
              <TokenFlow r={r} />
            </td>
            <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]">{formatTps(r.decode_tps)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function TokenFlow({ r }: { r: RequestRow }) {
  const cached = r.cached_tokens && r.prompt_tokens > 0 ? r.cached_tokens / r.prompt_tokens : null;
  if (r.prompt_tokens + r.completion_tokens === 0) return "—";
  return (
    <>
      <span title={`${formatExactInt(r.prompt_tokens)} tokens en entrée, ${formatExactInt(r.completion_tokens)} en sortie`}>
        {formatCompactNumber(r.prompt_tokens)} → {formatCompactNumber(r.completion_tokens)}
      </span>
      {cached !== null && <span className="block text-[11px] text-[var(--text-muted)]">{formatDecimal(Math.min(1, cached) * 100, 0)}&nbsp;% du cache</span>}
    </>
  );
}

function Cards({ items, showUser, onOpen }: { items: readonly RequestRow[]; showUser: boolean; onOpen: (id: number) => void }) {
  return (
    <ul className="divide-y divide-[var(--border-subtle)]">
      {items.map((r) => (
        <li key={r.id}>
          <button type="button" onClick={() => onOpen(r.id)} className="block w-full cursor-pointer space-y-1.5 px-4 py-3 text-left text-xs hover:bg-[var(--bg-subtle)]">
            <span className="flex items-center justify-between gap-3">
              <span className="min-w-0 truncate font-medium text-[var(--text-primary)]">{showUser ? r.username : r.model}</span>
              <span className="font-semibold whitespace-nowrap tabular-nums text-[var(--text-primary)]">{formatMs(totalMs(r))}</span>
            </span>
            <span className="flex items-center justify-between gap-3 text-[11px] text-[var(--text-muted)]">
              <span className="flex min-w-0 items-center gap-1.5">
                {showUser && (
                  <>
                    <Swatch color={modelColor(r.model)} />
                    <span className="truncate font-mono">{r.model}</span>
                  </>
                )}
                <Traits r={r} />
              </span>
              <span className="whitespace-nowrap tabular-nums">
                {formatDayShort(r.ended_at)} {formatHourMinuteSecond(r.ended_at)}
              </span>
            </span>
            <span className="block py-0.5"><MiniPhases r={r} /></span>
            <span className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[11px] tabular-nums text-[var(--text-secondary)]">
              <span className="flex flex-wrap gap-x-3">
                <span className={waitedLong(r) ? "font-medium text-[var(--signal-warn-text)]" : ""}>attente {formatMs(waitMs(r))}</span>
                <span>{formatCompactNumber(r.prompt_tokens)} → {formatCompactNumber(r.completion_tokens)} tok.</span>
                <span>{formatTps(r.decode_tps)}</span>
              </span>
              <StatusBadge r={r} />
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}

// ── Export ────────────────────────────────────────────────────────────────────

function exportRequests(rows: readonly RequestRow[]): void {
  const columns: [string, (r: RequestRow) => unknown][] = [
    ["id", (r) => r.id],
    ["request_id", (r) => r.request_id],
    ["started_at", (r) => new Date(r.started_at).toISOString()],
    ["ended_at", (r) => new Date(r.ended_at).toISOString()],
    ["username", (r) => r.username],
    ["key_prefix", (r) => r.key_prefix],
    ["model", (r) => r.model],
    ["node", (r) => r.node],
    ["endpoint", (r) => r.endpoint],
    ["status", (r) => r.status],
    ["finish_reason", (r) => r.finish_reason],
    ["prompt_tokens", (r) => r.prompt_tokens],
    ["cached_tokens", (r) => r.cached_tokens],
    ["completion_tokens", (r) => r.completion_tokens],
    ["admission_ms", (r) => r.admission_ms],
    ["slot_wait_ms", (r) => r.slot_wait_ms],
    ["prompt_ms", (r) => r.prompt_ms],
    ["generation_ms", (r) => r.generation_ms],
    ["ttft_ms", (r) => r.ttft_ms],
    ["duration_ms", (r) => r.duration_ms],
    ["decode_tps", (r) => r.decode_tps],
    ["prefill_tps", (r) => r.prefill_tps],
    ["draft_tokens", (r) => r.draft_tokens],
    ["draft_accepted", (r) => r.draft_accepted],
    ["stream", (r) => r.stream],
    ["has_tools", (r) => r.has_tools],
    ["has_images", (r) => r.has_images],
  ];
  downloadCsv(
    `evaruntime-requests-${new Date().toISOString().slice(0, 10)}.csv`,
    columns.map(([name]) => name),
    rows.map((r) => columns.map(([, read]) => read(r)))
  );
}
