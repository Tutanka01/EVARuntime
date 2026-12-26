import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, KeyRound, Pencil, Search, TrendingDown, TrendingUp, UserPlus, UserX } from "lucide-react";
import { Badge } from "../../components/Badge";
import { Button } from "../../components/Button";
import { InfoHint, StatStrip, StatTile } from "../../components/charts";
import { Switch } from "../../components/Switch";
import { formatAgo, formatCompactNumber, formatExactInt, formatInstant, formatPct, formatShortDate, toEpoch } from "../../lib/format";
import { keyAttentionLabel } from "../../lib/labels";
import { routeHref, setUrlParams, useUrlChoice } from "../../lib/urlState";
import { userHref } from "../../lib/userUsage";
import type { UserPeriodMetric, UserRecord } from "../../types/api";
import type { KeyAttention, PostureInsights } from "../../types/insights";

/** Part du quota à partir de laquelle un compte est à surveiller. */
const QUOTA_NEAR = 0.8;
/** Requêtes minimales pour qu'un taux d'échec veuille dire quelque chose. */
const MIN_REQUESTS = 20;
const FAILING = 0.05;

interface Row {
  user: UserRecord;
  tokens: number;
  requests: number;
  /** Variation du rythme quotidien : 7 derniers jours contre les 23 précédents. */
  trend: number | null;
  /** null : quota illimité. */
  quota: number | null;
  projected: number | null;
  last: number | null;
  failures: number;
  failureRatio: number | null;
  keys: KeyAttention[];
}

function buildRows(users: readonly UserRecord[], month: readonly UserPeriodMetric[], week: readonly UserPeriodMetric[], posture: PostureInsights | null): Row[] {
  const byMonth = new Map(month.map((m) => [m.username, m]));
  const byWeek = new Map(week.map((m) => [m.username, m]));
  const projected = new Map((posture?.quotas ?? []).map((q) => [q.username, q.projected_ratio]));
  return users.map((user) => {
    const m = byMonth.get(user.username);
    const tokens = m?.tokens_30d ?? 0;
    const recent = byWeek.get(user.username)?.total_tokens ?? 0;
    const before = Math.max(0, tokens - recent) / 23;
    return {
      user,
      tokens,
      requests: m?.request_count ?? 0,
      trend: before > 0 && (m?.request_count ?? 0) >= MIN_REQUESTS ? recent / 7 / before - 1 : null,
      // Le pourcentage servi par la liste est plafonné à 100 : le vrai rapport est recalculé.
      quota: user.monthly_token_limit > 0 ? tokens / user.monthly_token_limit : null,
      projected: projected.get(user.username) ?? null,
      last: toEpoch(m?.last_request ?? null),
      failures: m?.error_count ?? 0,
      failureRatio: m && m.request_count >= MIN_REQUESTS ? m.error_count / m.request_count : null,
      keys: (posture?.keys.attention ?? []).filter((k) => k.username === user.username),
    };
  });
}

const nearQuota = (r: Row) => r.user.is_active && r.quota !== null && (r.quota >= QUOTA_NEAR || (r.projected ?? 0) >= 1);
const failing = (r: Row) => (r.failureRatio ?? 0) >= FAILING;

const FILTERS = ["tous", "quotas", "cles", "echecs", "inactifs"] as const;
type Filter = (typeof FILTERS)[number];
const FILTER_TEXT: Record<Filter, string> = {
  tous: "Tous les comptes",
  quotas: "Quota à surveiller",
  cles: "Clés à revoir",
  echecs: "Échecs fréquents",
  inactifs: "Sans requête depuis 30 jours",
};
const MATCH: Record<Filter, (r: Row) => boolean> = {
  tous: () => true,
  quotas: nearQuota,
  cles: (r) => r.keys.length > 0,
  echecs: failing,
  inactifs: (r) => r.requests === 0,
};

const SORTS = ["tokens", "nom", "tendance", "quota", "dernier", "echecs", "cles"] as const;
type Sort = (typeof SORTS)[number];
const KEY_URGENCY: Record<KeyAttention["reason"], number> = { expired: 4, expires_soon: 3, dormant: 2, never_used: 1 };
const RANK: Record<Sort, (r: Row) => number> = {
  tokens: (r) => r.tokens,
  nom: () => 0,
  tendance: (r) => r.trend ?? -Infinity,
  quota: (r) => r.quota ?? -Infinity,
  dernier: (r) => r.last ?? -Infinity,
  echecs: (r) => r.failureRatio ?? -Infinity,
  // Le motif le plus urgent d'abord.
  cles: (r) => Math.max(0, ...r.keys.map((k) => KEY_URGENCY[k.reason])),
};

const COLUMNS: { id: Sort; label: string; right?: boolean; hint?: string }[] = [
  { id: "nom", label: "Compte" },
  { id: "tokens", label: "Tokens, 30 j", right: true },
  { id: "tendance", label: "Tendance", right: true, hint: "Tokens par jour sur les 7 derniers jours, comparés aux 23 jours précédents. Muet sous 20 requêtes." },
  { id: "quota", label: "Quota", hint: "Tokens des 30 derniers jours rapportés à la limite du compte. La projection tient 30 jours le rythme des 7 derniers." },
  { id: "dernier", label: "Dernière requête", right: true },
  { id: "echecs", label: "Échecs", right: true, hint: "Requêtes en erreur ou abandonnées par le client, sur 30 jours. Les refus de la gateway n'y sont pas : ouvrez la fiche du compte." },
  { id: "cles", label: "Clés" },
];

const plural = (n: number, one: string, many: string) => `${formatExactInt(n)} ${n > 1 ? many : one}`;

function keySummary(posture: PostureInsights): string {
  const k = posture.keys;
  const parts = [
    k.expired > 0 && plural(k.expired, "expirée", "expirées"),
    k.expires_soon > 0 && `${formatExactInt(k.expires_soon)} ${k.expires_soon > 1 ? "expirent" : "expire"} sous 30 jours`,
    k.dormant > 0 && plural(k.dormant, "dormante", "dormantes"),
    k.never_used > 0 && `${formatExactInt(k.never_used)} jamais ${k.never_used > 1 ? "utilisées" : "utilisée"}`,
  ].filter(Boolean);
  return parts.length > 0 ? parts.join(", ") : `${plural(k.active, "clé active", "clés actives")}, toutes en ordre`;
}

function QuotaCell({ row }: { row: Row }) {
  const { user, quota, projected } = row;
  if (quota === null) return <span className="text-[var(--text-muted)]">Illimité</span>;
  const fill = quota >= 1 ? "var(--signal-danger-text)" : quota >= QUOTA_NEAR ? "var(--signal-warn-text)" : "var(--accent)";
  const text = quota >= 1 ? "text-[var(--signal-danger-text)]" : quota >= QUOTA_NEAR ? "text-[var(--signal-warn-text)]" : "text-[var(--text-primary)]";
  return (
    <div className="w-36">
      <p className="flex items-baseline justify-between gap-2 tabular-nums">
        <span className={`font-medium ${text}`}>{formatPct(quota)}</span>
        <span className="text-[11px] text-[var(--text-muted)]">de {formatCompactNumber(user.monthly_token_limit)}</span>
      </p>
      <svg width="100%" height="5" className="mt-1 block" role="img" aria-label={`Quota consommé à ${formatPct(quota)}`}>
        <rect width="100%" height="5" rx="2.5" fill="var(--series-track)" />
        {quota > 0 && <rect width={`${Math.min(100, Math.max(2, quota * 100)).toFixed(1)}%`} height="5" rx="2.5" fill={fill} />}
      </svg>
      {quota >= 1 ? (
        <p className="mt-1 text-[11px] text-[var(--text-secondary)]">Épuisé : requêtes refusées</p>
      ) : (
        projected !== null && <p className="mt-1 text-[11px] tabular-nums text-[var(--text-muted)]">{formatPct(projected)} au rythme actuel</p>
      )}
    </div>
  );
}

function TrendCell({ value }: { value: number | null }) {
  if (value === null) return <span className="text-[var(--text-faint)]">—</span>;
  if (Math.abs(value) < 0.1) return <span className="text-[var(--text-muted)]">Stable</span>;
  const Icon = value > 0 ? TrendingUp : TrendingDown;
  return (
    <span className="inline-flex items-center gap-1 text-[var(--text-secondary)]">
      <Icon className="h-3 w-3" aria-hidden="true" />
      {value > 0 ? "+" : "−"}
      {formatPct(Math.abs(value))}
    </span>
  );
}

function SortHeader({ column, active, asc, onSort }: { column: (typeof COLUMNS)[number]; active: boolean; asc: boolean; onSort: () => void }) {
  const Icon = asc ? ArrowUp : ArrowDown;
  return (
    <th scope="col" aria-sort={active ? (asc ? "ascending" : "descending") : "none"} className={`px-3 py-2 first:pl-4 font-medium whitespace-nowrap ${column.right ? "text-right" : "text-left"}`}>
      <span className="inline-flex items-center gap-1">
        <button type="button" onClick={onSort} className={`inline-flex h-6 items-center gap-1 rounded hover:text-[var(--text-primary)] ${active ? "text-[var(--text-primary)]" : ""}`}>
          {column.label}
          <Icon className={`h-3 w-3 ${active ? "" : "opacity-25"}`} aria-hidden="true" />
        </button>
        {column.hint && <InfoHint label={column.label}>{column.hint}</InfoHint>}
      </span>
    </th>
  );
}

export interface UserListProps {
  users: readonly UserRecord[];
  month: readonly UserPeriodMetric[];
  week: readonly UserPeriodMetric[];
  posture: PostureInsights | null;
  loading: boolean;
  /** Une partie des chiffres n'a pas pu être lue : la liste reste utilisable. */
  error: string | null;
  onCreate: () => void;
  onOpenKeys: (u: UserRecord) => void;
  onEdit: (u: UserRecord) => void;
  onAnonymize: (u: UserRecord) => void;
}

export function UserList({ users, month, week, posture, loading, error, onCreate, onOpenKeys, onEdit, onAnonymize }: UserListProps) {
  const [query, setQuery] = useState("");
  // Comptes anonymisés (DEC-001) masqués par défaut : conservés en base, visibles à la demande.
  const [showAnon, setShowAnon] = useState(false);
  const [filter, setFilter] = useUrlChoice<Filter>("voir", FILTERS, "tous");
  const [sort] = useUrlChoice<Sort>("tri", SORTS, "tokens");
  const [order, setOrder] = useUrlChoice("sens", ["desc", "asc"] as const, "desc");

  const all = useMemo(() => buildRows(users, month, week, posture), [users, month, week, posture]);
  const live = useMemo(() => all.filter((r) => !r.user.anonymized_at), [all]);
  const anonCount = all.length - live.length;

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    const rank = RANK[sort];
    const dir = order === "asc" ? 1 : -1;
    return (showAnon ? all : live)
      .filter(MATCH[filter])
      .filter((r) => !q || [r.user.username, r.user.email, r.user.notes].some((t) => (t ?? "").toLowerCase().includes(q)))
      .sort((a, b) => {
        const byName = a.user.username.localeCompare(b.user.username, "fr");
        // Le nom se lit de A à Z par défaut, les chiffres du plus grand au plus petit.
        if (sort === "nom") return -dir * byName;
        const [x, y] = [rank(a), rank(b)];
        return x === y ? byName : dir * (x < y ? -1 : 1);
      });
  }, [all, live, showAnon, filter, sort, order, query]);

  const over = live.filter((r) => r.user.is_active && (r.quota ?? 0) >= 1).length;
  const near = live.filter(nearQuota).length;
  const failingCount = live.filter(failing).length;
  const used = live.filter((r) => r.requests > 0).length;
  const suspended = live.filter((r) => !r.user.is_active).length;
  const attention = posture ? posture.keys.attention.length : null;
  const ready = !loading || users.length > 0;
  const filterHref = (next: Filter) => routeHref("users", { voir: filter === next ? null : next });

  return (
    <div className="space-y-4">
      <StatStrip columns={4} label="Comptes à regarder">
        <StatTile
          label="Comptes actifs sur 30 jours"
          definition="Comptes non anonymisés qui ont envoyé au moins une requête prise en charge."
          value={ready ? used : null}
          unit="count"
          loading={!ready}
          detail={`sur ${formatExactInt(live.length)}${suspended > 0 ? `, dont ${plural(suspended, "suspendu", "suspendus")}` : ""}${live.length > used ? ` ; ${formatExactInt(live.length - used)} sans requête` : ""}`}
          href={live.length > used ? filterHref("inactifs") : undefined}
        />
        <StatTile
          label="Quotas à surveiller"
          definition="Comptes au-delà de 80 % de leur quota, ou qui le dépasseraient en gardant 30 jours le rythme des 7 derniers."
          value={ready ? near : null}
          unit="count"
          loading={!ready}
          detail={over > 0 ? `${plural(over, "épuisé", "épuisés")} : requêtes refusées` : "Aucun épuisé"}
          href={near > 0 ? filterHref("quotas") : undefined}
        />
        <StatTile
          label="Clés à revoir"
          definition="Clés expirées, qui expirent sous 30 jours, inutilisées depuis 90 jours, ou jamais utilisées 7 jours après leur création."
          value={attention}
          unit="count"
          loading={!ready || (posture === null && error === null)}
          detail={posture ? keySummary(posture) : "Non disponible"}
          href={attention ? filterHref("cles") : undefined}
        />
        <StatTile
          label="Échecs fréquents"
          definition="Comptes dont au moins 5 % des requêtes finissent en erreur ou abandonnées, à partir de 20 requêtes sur 30 jours."
          value={ready ? failingCount : null}
          unit="count"
          loading={!ready}
          detail={failingCount > 0 ? "5 % de requêtes en échec ou plus" : "Aucun compte au-dessus de 5 %"}
          href={failingCount > 0 ? filterHref("echecs") : undefined}
        />
      </StatStrip>

      {error && (
        <p role="alert" className="rounded-lg border border-[var(--signal-warn-border)] bg-[var(--signal-warn-soft)] px-3 py-2.5 first:pl-4 text-xs text-[var(--signal-warn-text)]">
          {error}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-2.5">
        <div className="relative min-w-0 flex-1 basis-56 sm:max-w-xs">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" aria-hidden="true" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Rechercher un compte"
            placeholder="Nom, email ou note"
            className="h-8 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] pr-3 pl-8 text-xs text-[var(--text-primary)] transition-colors placeholder:text-[var(--text-faint)] focus:border-[var(--border-focus)] focus:outline-none"
          />
        </div>
        <select
          value={filter}
          onChange={(e) => setFilter(FILTERS.find((f) => f === e.target.value) ?? "tous")}
          aria-label="Comptes affichés"
          className="h-8 rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2 text-xs text-[var(--text-primary)]"
        >
          {FILTERS.map((f) => (
            <option key={f} value={f}>
              {FILTER_TEXT[f]}
            </option>
          ))}
        </select>
        {anonCount > 0 && <Switch size="sm" checked={showAnon} onChange={setShowAnon} label={`Anonymisés (${anonCount})`} />}
        <span className="text-[11px] tabular-nums text-[var(--text-muted)]" role="status">
          {ready && plural(shown.length, "compte", "comptes")}
        </span>
        <Button variant="primary" size="sm" onClick={onCreate} className="sm:ml-auto">
          <UserPlus className="h-3.5 w-3.5" />
          <span>Nouvel utilisateur</span>
        </Button>
      </div>

      <section className="overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="relative overflow-x-auto">
          <table className="w-full text-xs">
            <caption className="sr-only">Comptes et leur activité sur 30 jours</caption>
            <thead>
              <tr className="border-b border-[var(--border-subtle)] text-[11px] text-[var(--text-muted)]">
                {COLUMNS.map((c) => (
                  <SortHeader
                    key={c.id}
                    column={c}
                    active={sort === c.id}
                    asc={(order === "asc") !== (c.id === "nom")}
                    onSort={() => {
                      if (sort === c.id) setOrder(order === "desc" ? "asc" : "desc");
                      else setUrlParams({ sens: null, tri: c.id === "tokens" ? null : c.id });
                    }}
                  />
                ))}
                <th scope="col" className="px-3 py-2">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {shown.length === 0 ? (
                <tr>
                  <td colSpan={COLUMNS.length + 1} className="px-4 py-12 text-center text-[var(--text-muted)]">
                    {!ready ? (
                      "Chargement des comptes…"
                    ) : live.length === 0 && filter === "tous" && !query ? (
                      "Aucun compte. Créez-en un, puis générez sa première clé."
                    ) : (
                      <span className="inline-flex flex-wrap items-center justify-center gap-2.5">
                        Aucun compte ne correspond.
                        <Button
                          size="xs"
                          onClick={() => {
                            setQuery("");
                            setFilter("tous");
                          }}
                        >
                          Tout afficher
                        </Button>
                      </span>
                    )}
                  </td>
                </tr>
              ) : (
                shown.map((r) => <UserRow key={r.user.id} row={r} onOpenKeys={onOpenKeys} onEdit={onEdit} onAnonymize={onAnonymize} />)
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function UserRow({ row, onOpenKeys, onEdit, onAnonymize }: { row: Row } & Pick<UserListProps, "onOpenKeys" | "onEdit" | "onAnonymize">) {
  const u = row.user;
  const isAnon = Boolean(u.anonymized_at);
  const keyBadges = row.keys.map((k) => {
    const label = keyAttentionLabel(k.reason);
    return (
      <a key={k.key_prefix} href={userHref(u.username, undefined, "quota")} title={label.explain}>
        <Badge tone={label.tone}>{label.label}</Badge>
      </a>
    );
  });
  return (
    <tr
      // Confort souris ; au clavier, le nom est un vrai lien.
      onClick={(e) => {
        if ((e.target as HTMLElement).closest("a, button")) return;
        if (window.getSelection()?.toString()) return;
        window.location.hash = userHref(u.username);
      }}
      className={`group cursor-pointer transition-colors hover:bg-[var(--bg-canvas)] ${isAnon ? "opacity-60" : ""}`}
    >
      <td className="px-3 py-2.5 first:pl-4 align-top">
        <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <a href={userHref(u.username)} className="font-semibold text-[var(--text-primary)] underline-offset-2 group-hover:underline">
            {u.username}
          </a>
          {isAnon ? <Badge tone="neutral">Anonymisé RGPD</Badge> : !u.is_active && <Badge tone="warn">Suspendu</Badge>}
        </span>
        <span className="block max-w-32 truncate sm:max-w-48 text-[11px] text-[var(--text-muted)]" title={[u.email, u.notes, `créé le ${formatShortDate(u.created_at)}`].filter(Boolean).join(" · ")}>
          {u.notes || u.email || `créé le ${formatShortDate(u.created_at)}`}
        </span>
        {/* Sur un petit écran, la colonne des clés est hors champ. */}
        {row.keys.length > 0 && <span className="mt-1 flex flex-wrap gap-1 md:hidden">{keyBadges}</span>}
      </td>
      <td className="px-3 py-2.5 first:pl-4 text-right align-top tabular-nums whitespace-nowrap">
        <span className="font-medium text-[var(--text-primary)]">{formatCompactNumber(row.tokens)}</span>
        <span className="block text-[11px] text-[var(--text-muted)]">{plural(row.requests, "requête", "requêtes")}</span>
      </td>
      <td className="px-3 py-2.5 first:pl-4 text-right align-top tabular-nums whitespace-nowrap">
        <TrendCell value={row.trend} />
      </td>
      <td className="px-3 py-2.5 first:pl-4 align-top">
        <QuotaCell row={row} />
      </td>
      <td className="px-3 py-2.5 first:pl-4 text-right align-top whitespace-nowrap text-[var(--text-secondary)]" title={row.last ? formatInstant(row.last) : undefined}>
        {row.last ? formatAgo(row.last) : <span className="text-[var(--text-muted)]">Aucune sur 30 j</span>}
        <span className="block text-[11px] text-[var(--text-muted)]">max. {u.rpm_limit}/min</span>
      </td>
      <td className="px-3 py-2.5 first:pl-4 text-right align-top tabular-nums whitespace-nowrap">
        {row.failures === 0 ? (
          <span className="text-[var(--text-faint)]">0</span>
        ) : (
          <a href={userHref(u.username, undefined, "echecs")} className={`underline-offset-2 hover:underline ${failing(row) ? "font-medium text-[var(--signal-warn-text)]" : "text-[var(--text-secondary)]"}`}>
            {row.failureRatio === null ? plural(row.failures, "échec", "échecs") : formatPct(row.failureRatio)}
          </a>
        )}
      </td>
      <td className="px-3 py-2.5 first:pl-4 align-top">
        <span className="flex flex-wrap gap-1">{keyBadges}</span>
      </td>
      <td className="py-2 pr-4 pl-2 align-top whitespace-nowrap">
        <div className="flex items-center justify-end gap-1">
          <Button variant="ghost" size="xs" onClick={() => onOpenKeys(u)} title="Gérer les clés" aria-label={`Gérer les clés de ${u.username}`} className="px-1.5">
            <KeyRound className="h-3.5 w-3.5" />
          </Button>
          {!isAnon && (
            <>
              <Button variant="ghost" size="xs" onClick={() => onEdit(u)} title="Modifier le compte" aria-label={`Modifier ${u.username}`} className="px-1.5">
                <Pencil className="h-3.5 w-3.5" />
              </Button>
              <Button variant="danger-ghost" size="xs" onClick={() => onAnonymize(u)} title="Anonymiser (RGPD)" aria-label={`Anonymiser ${u.username}`} className="px-1.5">
                <UserX className="h-3.5 w-3.5" />
              </Button>
            </>
          )}
        </div>
      </td>
    </tr>
  );
}
