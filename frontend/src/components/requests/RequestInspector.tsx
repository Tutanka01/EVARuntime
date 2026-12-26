import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown, ChevronUp, Copy, Lightbulb, RotateCw, TriangleAlert, X } from "lucide-react";
import type { Num, RequestDetail, RequestRow } from "../../types/insights";
import { formatDecimal, formatExactInt, formatInstant, formatMs, formatPct, formatTps } from "../../lib/format";
import { insights, useInsight } from "../../lib/insights";
import { endpointLabel, finishLabel, httpLabel } from "../../lib/labels";
import { userHref } from "../../lib/userUsage";
import { Badge } from "../Badge";
import { Button } from "../Button";
import { formatUnit, InfoHint, modelColor, PhaseBar, ROLE, Swatch, Waterfall, type Segment, type UnitName } from "../charts";
import { useEscapeLayer } from "../Modal";
import { firstTokenMs, outcomeBadge, outcomeOf, packLanes, peakActive, readTokens, timelineSteps, totalMs, verdict, waitMs, type Span } from "./analysis";

export interface RequestInspectorProps {
  /** null : panneau fermé. */
  requestId: number | null;
  onClose: () => void;
  /** Requête précédente ou suivante de la liste d'où l'on vient ; null au bout, absent sans liste. */
  onPrevious?: (() => void) | null;
  onNext?: (() => void) | null;
  /** « 12 sur 50 » */
  position?: string;
}

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex="0"]';

/** Tout ce que la gateway sait d'une requête, sans jamais montrer son contenu. */
export function RequestInspector({ requestId, onClose, onPrevious, onNext, position }: RequestInspectorProps) {
  const open = requestId !== null;
  const titleId = useId();
  const panel = useRef<HTMLDivElement | null>(null);
  const body = useRef<HTMLDivElement | null>(null);
  const detail = useInsight((s) => insights.request(requestId ?? 0, s), [requestId], { enabled: open });
  // Le panneau garde la requête affichée pendant le chargement de la suivante.
  const shown = open && detail.data ? detail.data : null;

  useEscapeLayer(open, onClose);

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    panel.current?.focus({ preventScroll: true });
    const { overflow } = document.body.style;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = overflow;
      // La ligne d'origine a pu disparaître avec un changement de page.
      if (previous?.isConnected) previous.focus({ preventScroll: true });
    };
  }, [open]);

  useEffect(() => {
    body.current?.scrollTo({ top: 0 });
  }, [requestId]);

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Tab") {
      const items = [...(panel.current?.querySelectorAll<HTMLElement>(FOCUSABLE) ?? [])].filter((el) => el.offsetParent !== null);
      const first = items[0];
      const last = items[items.length - 1];
      if (!first || !last) return;
      const active = document.activeElement;
      if (e.shiftKey && (active === first || active === panel.current)) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && active === last) {
        e.preventDefault();
        first.focus();
      }
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "j" && onNext) onNext();
    if (e.key === "k" && onPrevious) onPrevious();
  }

  if (!open) return null;
  const r = shown?.request;
  const badge = r && outcomeBadge(r);

  return createPortal(
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      onKeyDown={onKeyDown}
      onClick={(e) => e.target === e.currentTarget && onClose()}
      className="fixed inset-0 z-50 flex justify-end bg-black/55 backdrop-blur-[2px]"
    >
      <div
        ref={panel}
        tabIndex={-1}
        className="eva-shadow-drawer flex h-full w-full max-w-2xl flex-col border-l border-[var(--border-strong)] bg-[var(--bg-surface)] outline-none"
      >
        <header className="flex items-start justify-between gap-3 border-b border-[var(--border-subtle)] px-4 py-3 sm:px-5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
              <h2 id={titleId} className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
                Requête
              </h2>
              {badge && (
                <span title={badge.title}>
                  <Badge tone={badge.tone} dot>
                    {badge.label}
                  </Badge>
                </span>
              )}
              {position && <span className="text-[11px] tabular-nums text-[var(--text-muted)]">{position}</span>}
            </div>
            {r && (
              <p className="mt-1 text-xs text-[var(--text-secondary)]">
                Arrivée {formatInstant(r.started_at, true)}
                {totalMs(r) !== null && <> · {formatMs(totalMs(r))} au total</>}
              </p>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1">
            {(onPrevious !== undefined || onNext !== undefined) && (
              <>
                <IconButton label="Requête précédente (K)" onClick={onPrevious ?? undefined}>
                  <ChevronUp className="h-4 w-4" aria-hidden="true" />
                </IconButton>
                <IconButton label="Requête suivante (J)" onClick={onNext ?? undefined}>
                  <ChevronDown className="h-4 w-4" aria-hidden="true" />
                </IconButton>
              </>
            )}
            <IconButton label="Fermer" onClick={onClose}>
              <X className="h-4 w-4" aria-hidden="true" />
            </IconButton>
          </div>
        </header>

        <div ref={body} className={`flex-1 overflow-y-auto transition-opacity ${detail.stale ? "opacity-50" : ""}`}>
          {detail.error && !detail.refreshing ? (
            <div role="alert" className="flex flex-col items-center gap-2 px-6 py-16 text-center">
              <TriangleAlert className="h-4 w-4 text-[var(--signal-danger-text)]" aria-hidden="true" />
              <p className="text-xs font-medium text-[var(--text-primary)]">{detail.error}</p>
              <p className="max-w-sm text-[11px] leading-relaxed text-[var(--text-muted)]">
                Une requête disparaît du journal quand la durée de conservation est dépassée.
              </p>
              <Button size="xs" onClick={detail.reload}>
                <RotateCw className="h-3 w-3" aria-hidden="true" />
                Réessayer
              </Button>
            </div>
          ) : shown ? (
            <Detail detail={shown} />
          ) : (
            <div role="status" className="space-y-4 p-5">
              <span className="sr-only">Chargement…</span>
              <div className="eva-skeleton h-20" />
              <div className="eva-skeleton h-44" />
              <div className="eva-skeleton h-32" />
            </div>
          )}
        </div>
      </div>
    </div>,
    document.body
  );
}

function IconButton({ label, onClick, children }: { label: string; onClick?: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={!onClick}
      onClick={onClick}
      className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-md text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)] disabled:cursor-not-allowed disabled:opacity-35"
    >
      {children}
    </button>
  );
}

function Section({ title, hint, children }: { title: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <section className="border-t border-[var(--border-subtle)] px-4 py-4 sm:px-5">
      <h3 className="mb-3 flex items-center gap-2 text-[13px] font-semibold tracking-tight text-[var(--text-primary)]">
        {title}
        {hint && <InfoHint label={title}>{hint}</InfoHint>}
      </h3>
      {children}
    </section>
  );
}

const TONE_BAR = {
  neutral: "border-l-[var(--text-faint)]",
  accent: "border-l-[var(--accent)]",
  ok: "border-l-[var(--signal-ok)]",
  info: "border-l-[var(--signal-info)]",
  warn: "border-l-[var(--signal-warn)]",
  danger: "border-l-[var(--signal-danger)]",
} as const;

function Detail({ detail }: { detail: RequestDetail }) {
  const { request: r, concurrent, typical } = detail;
  const found = useMemo(() => verdict(detail), [detail]);
  const steps = useMemo(() => timelineSteps(r), [r]);
  const total = Math.max(1, totalMs(r) ?? 0, ...steps.map((s) => s.start + s.duration));
  const first = firstTokenMs(r);

  return (
    <>
      <div className="px-4 py-4 sm:px-5">
        <div className={`rounded-md border border-l-[3px] border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3.5 py-3 ${TONE_BAR[found.tone]}`}>
          <p className="text-[13px] font-semibold text-[var(--text-primary)]">{found.headline}</p>
          {found.causes.length > 0 && (
            <ul className="mt-1.5 space-y-1 text-xs leading-relaxed text-[var(--text-secondary)]">
              {found.causes.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          )}
          {found.action && (
            <p className="mt-2 flex items-start gap-1.5 text-xs leading-relaxed text-[var(--text-primary)]">
              <Lightbulb className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
              {found.action}
            </p>
          )}
        </div>
      </div>

      <Section
        title="Où est passé le temps"
        hint="De l'arrivée de la requête à sa fin. L'attente d'un slot est la durée totale moins la lecture du prompt et la génération, mesurées par le modèle."
      >
        <Waterfall
          ariaLabel="Chronologie de la requête"
          steps={steps}
          total={total}
          marks={first !== null ? [{ at: first, label: "Premier token" }] : []}
        />
        <Neighbours spans={concurrent} from={r.started_at} total={total} />
      </Section>

      {outcomeOf(r.status) === "ok" && <Comparison r={r} typical={typical} />}

      <Section title="Tokens">
        <Tokens r={r} />
      </Section>

      <Facts r={r} />
    </>
  );
}

// ── Requêtes simultanées ──────────────────────────────────────────────────────

const LANES_MAX = 14;

/** Les autres requêtes du modèle, sur la même échelle de temps que la chronologie. */
function Neighbours({ spans, from, total }: { spans: readonly (Span & { id: number })[]; from: number; total: number }) {
  const lanes = useMemo(() => packLanes(spans), [spans]);
  const to = from + total;
  const peak = peakActive(spans, from, to);
  if (spans.length === 0) {
    return <p className="mt-4 text-xs text-[var(--text-secondary)]">Aucune autre requête en cours sur ce modèle pendant ce temps.</p>;
  }
  const pct = (t: number) => Math.min(100, Math.max(0, ((t - from) / total) * 100));
  const shown = lanes.slice(0, LANES_MAX);
  return (
    <div className="mt-4">
      <div className="flex flex-wrap items-center gap-x-2 text-xs">
        <span className="font-medium text-[var(--text-primary)]">
          {peak > 1 ? `Jusqu'à ${formatExactInt(peak)} autres requêtes en même temps` : "Une autre requête en même temps"}
        </span>
        <InfoHint label="requêtes simultanées">
          Requêtes du même modèle qui calculaient pendant celle-ci, sur la même échelle de temps. Leur auteur n&apos;est pas montré : elles
          expliquent une lenteur, elles ne désignent personne. Les fins sont enregistrées à la seconde près.
        </InfoHint>
      </div>
      <svg
        width="100%"
        height={shown.length * 8 + 2}
        role="img"
        aria-label={`${formatExactInt(spans.length)} requêtes du même modèle recouvrent celle-ci, ${formatExactInt(peak)} au plus au même instant.`}
        className="mt-2 block"
      >
        <rect width="100%" height="100%" rx="3" fill="var(--series-track)" fillOpacity="0.4" />
        {shown.map((lane, row) =>
          lane.map((s) => {
            const x = pct(s.started_at);
            return (
              <rect
                key={s.id}
                x={`${x.toFixed(2)}%`}
                y={row * 8 + 2}
                width={`${Math.max(0.4, pct(s.ended_at) - x).toFixed(2)}%`}
                height="6"
                rx="2"
                fill="var(--series-neutral)"
                stroke="var(--bg-surface)"
              />
            );
          })
        )}
      </svg>
      {lanes.length > shown.length && (
        <p className="mt-1 text-[11px] text-[var(--text-muted)]">{formatExactInt(lanes.length - shown.length)} lignes de plus non dessinées.</p>
      )}
    </div>
  );
}

// ── Comparaison ───────────────────────────────────────────────────────────────

interface Compared {
  label: string;
  unit: UnitName;
  value: Num;
  usual: Num;
  /** Sens favorable d'une valeur haute ; null : ni bon ni mauvais. */
  higherIsBetter: boolean | null;
}

function Comparison({ r, typical }: { r: RequestRow; typical: RequestDetail["typical"] }) {
  const rows: Compared[] = [
    // Comme les médianes : depuis que le modèle est prêt, hors file et chargement.
    { label: "Durée", unit: "ms", value: r.duration_ms, usual: typical.duration_ms, higherIsBetter: false },
    { label: "Premier token", unit: "ms", value: r.ttft_ms, usual: typical.ttft_ms, higherIsBetter: false },
    { label: "Attente", unit: "ms", value: waitMs(r), usual: typical.wait_ms, higherIsBetter: false },
    { label: "Vitesse de génération", unit: "tps", value: r.decode_tps, usual: typical.decode_tps, higherIsBetter: true },
    { label: "Taille du prompt", unit: "tokens", value: r.prompt_tokens || null, usual: typical.prompt_tokens, higherIsBetter: null },
  ];
  if (rows.every((row) => row.value === null || row.usual === null)) return null;
  return (
    <Section
      title="Face aux autres requêtes du modèle"
      hint="Médiane des requêtes réussies de ce modèle sur les 7 derniers jours. Durée et premier token comptés depuis que le modèle est prêt ; l'attente réunit file, chargement et slot."
    >
      <table className="w-full text-xs">
        <thead className="text-[11px] text-[var(--text-muted)]">
          <tr>
            <th scope="col" className="pb-1.5 text-left font-medium">Mesure</th>
            <th scope="col" className="w-1/4 pb-1.5 text-left font-medium max-sm:hidden">
              <span className="sr-only">Position face à la médiane</span>
            </th>
            <th scope="col" className="pb-1.5 text-right font-medium">Ici</th>
            <th scope="col" className="pb-1.5 pl-3 text-right font-medium">Médiane</th>
            <th scope="col" className="pb-1.5 pl-3 text-right font-medium">Écart</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-[var(--border-subtle)]">
          {rows.map((row) => (
            <ComparedRow key={row.label} {...row} />
          ))}
        </tbody>
      </table>
      {(r.admission_ms ?? 0) >= 100 && (
        <p className="mt-2 text-[11px] leading-relaxed text-[var(--text-muted)]">
          Durée et premier token sont comptés ici une fois le modèle prêt, sans les {formatMs(r.admission_ms)} de file et de chargement.
        </p>
      )}
    </Section>
  );
}

function ComparedRow({ label, unit, value, usual, higherIsBetter }: Compared) {
  const known = value !== null && usual !== null;
  const top = known ? Math.max(value, usual) * 1.08 || 1 : 1;
  const ratio = known && usual > 0 ? value / usual : null;
  // Quelques millisecondes d'écart ne sont ni une avance ni un retard.
  const negligible = known && unit === "ms" && Math.abs(value - usual) < 100;
  const near = negligible || (ratio !== null && ratio > 0.8 && ratio < 1.25);
  const good = higherIsBetter === null || near || !known ? null : value > usual === higherIsBetter;
  const text = !known
    ? "—"
    : near
      ? "comparable"
      : ratio === null
        ? `+${formatUnit(unit, value)}`
        : ratio >= 2
          ? ratio > 100 ? "> × 100" : `× ${formatDecimal(ratio, ratio < 10 ? 1 : 0)}`
          : `${ratio > 1 ? "+" : "−"}${formatDecimal(Math.abs(ratio - 1) * 100, 0)}\u00a0%`;
  return (
    <tr>
      <th scope="row" className="py-2 pr-3 text-left font-normal text-[var(--text-secondary)]">{label}</th>
      <td className="py-2 pr-3 max-sm:hidden">
        {known && (
          <svg width="100%" height="12" aria-hidden="true" className="block">
            <rect y="3" width="100%" height="6" rx="3" fill="var(--series-track)" />
            <rect y="3" width={`${((value / top) * 100).toFixed(1)}%`} height="6" rx="3" fill={good === false ? "var(--signal-warn)" : ROLE.primary} />
            <line x1={`${((usual / top) * 100).toFixed(1)}%`} x2={`${((usual / top) * 100).toFixed(1)}%`} y1="0" y2="12" stroke="var(--text-primary)" strokeWidth="2" />
          </svg>
        )}
      </td>
      <td className="py-2 text-right font-semibold whitespace-nowrap tabular-nums text-[var(--text-primary)]">{formatUnit(unit, value)}</td>
      <td className="py-2 pl-3 text-right whitespace-nowrap tabular-nums text-[var(--text-secondary)]">{formatUnit(unit, usual)}</td>
      <td
        className={`py-2 pl-3 text-right whitespace-nowrap tabular-nums ${
          good === false ? "font-medium text-[var(--signal-warn-text)]" : good ? "text-[var(--signal-ok-text)]" : "text-[var(--text-muted)]"
        }`}
      >
        {text}
        {good !== null && <span className="sr-only">{good ? ", mieux" : ", moins bien"}</span>}
      </td>
    </tr>
  );
}

// ── Tokens ────────────────────────────────────────────────────────────────────

function Tokens({ r }: { r: RequestRow }) {
  const segments: Segment[] = [
    { id: "cached", label: "Repris du cache", value: r.cached_tokens, color: ROLE.cache, hint: "Déjà lus, gratuits" },
    { id: "read", label: r.cached_tokens === null ? "Entrée" : "Entrée lue", value: readTokens(r), color: ROLE.prompt, hint: r.prefill_tps !== null ? `à ${formatTps(r.prefill_tps)}` : undefined },
    { id: "out", label: "Réponse", value: r.completion_tokens, color: ROLE.generation, hint: r.decode_tps !== null ? `à ${formatTps(r.decode_tps)}` : undefined },
  ];
  if (r.prompt_tokens + r.completion_tokens === 0) {
    return <p className="text-xs text-[var(--text-secondary)]">Aucun token compté : la requête n&apos;est pas allée jusqu&apos;au bout du modèle.</p>;
  }
  return (
    <div className="space-y-3">
      <PhaseBar segments={segments} unit="tokens" ariaLabel="Répartition des tokens" />
      {r.draft_tokens !== null && r.draft_tokens > 0 && r.draft_accepted !== null && (
        <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
          <InfoHint label="décodage spéculatif" trigger="Décodage spéculatif">
            Le modèle propose plusieurs tokens d&apos;avance, puis vérifie. Un token accepté est du temps gagné ; un token rejeté, du calcul perdu.
          </InfoHint>{" "}
          : {formatExactInt(r.draft_accepted)} tokens acceptés sur {formatExactInt(r.draft_tokens)} proposés (
          {formatPct(r.draft_accepted / r.draft_tokens)}).
        </p>
      )}
    </div>
  );
}

// ── Faits ─────────────────────────────────────────────────────────────────────

const yesNo = (v: boolean | null) => (v === null ? "non mesuré" : v ? "oui" : "non");

function Facts({ r }: { r: RequestRow }) {
  const route = endpointLabel(r.endpoint);
  const http = httpLabel(r.status);
  const finish = finishLabel(r.finish_reason);
  const cut = r.finish_reason === null && outcomeOf(r.status) !== "ok";
  return (
    <Section title="Contexte">
      <dl className="grid gap-x-6 gap-y-3 text-xs sm:grid-cols-2">
        <Fact label="Utilisateur">
          <a href={userHref(r.username)} className="font-medium text-[var(--accent-text)] underline-offset-2 hover:underline">
            {r.username}
          </a>
          {r.key_prefix && <span className="ml-2 font-mono text-[11px] text-[var(--text-muted)]">clé {r.key_prefix}…</span>}
        </Fact>
        <Fact label="Modèle">
          <a href={`#/models/${encodeURIComponent(r.model)}`} className="inline-flex max-w-full items-center gap-1.5 text-[var(--accent-text)] underline-offset-2 hover:underline">
            <Swatch color={modelColor(r.model)} />
            <span className="min-w-0 font-mono break-all">{r.model}</span>
          </a>
          {r.node && r.node !== "local" && <span className="ml-2 text-[11px] text-[var(--text-muted)]">nœud {r.node}</span>}
        </Fact>
        <Fact label="Réponse HTTP">
          {r.status ?? "—"} · {http.label}
        </Fact>
        <Fact label="Fin de la génération" note={cut || r.finish_reason === "stop" ? undefined : finish.explain}>
          {cut ? "Interrompue avant la fin" : finish.label}
        </Fact>
        <Fact label="Route">
          <span title={route.explain}>{route.label}</span>
        </Fact>
        <Fact label="Options">
          Flux : {yesNo(r.stream)} · Outils : {yesNo(r.has_tools)} · Images : {yesNo(r.has_images)}
        </Fact>
        {r.request_id && (
          <div className="sm:col-span-2">
            <Fact label="Identifiant" note="À donner à qui cherche cette requête dans les journaux de la gateway.">
              <CopyId id={r.request_id} />
            </Fact>
          </div>
        )}
      </dl>
    </Section>
  );
}

function Fact({ label, note, children }: { label: string; note?: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-[11px] text-[var(--text-muted)]">{label}</dt>
      <dd className="mt-0.5 min-w-0 text-[var(--text-primary)]">{children}</dd>
      {note && <dd className="mt-0.5 text-[11px] leading-snug text-[var(--text-muted)]">{note}</dd>}
    </div>
  );
}

function CopyId({ id }: { id: string }) {
  const [copied, setCopied] = useState(false);
  const copy = useCallback(() => {
    navigator.clipboard?.writeText(id).then(
      () => {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1500);
      },
      () => {}
    );
  }, [id]);
  return (
    <span className="inline-flex max-w-full items-center gap-1">
      <span className="min-w-0 font-mono text-[11px] break-all select-all">{id}</span>
      <IconButton label={copied ? "Copié" : "Copier l'identifiant"} onClick={copy}>
        {copied ? <Check className="h-3.5 w-3.5" aria-hidden="true" /> : <Copy className="h-3.5 w-3.5" aria-hidden="true" />}
      </IconButton>
    </span>
  );
}
