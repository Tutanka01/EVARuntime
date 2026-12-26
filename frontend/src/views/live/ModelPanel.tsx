import type { ReactNode } from "react";
import { ModelStateBadge, TechTag } from "../../components/Badge";
import { InfoHint, modelColor, Swatch } from "../../components/charts";
import { formatDecimal, formatExactInt, formatPct, formatSeconds, formatTps } from "../../lib/format";
import type { LiveModel, Num } from "../../types/insights";
import { generating, modelHref, plural } from "./diagnosis";
import { DraftProfile } from "./DraftProfile";
import { SlotGrid } from "./SlotGrid";

/** Quand le modèle quittera la mémoire, s'il doit la quitter. */
export function unloadText(model: LiveModel): string {
  const { idle_timeout_seconds: timeout, idle_seconds: idle } = model;
  if (!timeout) return "Reste en mémoire même sans requête";
  if (!model.slots_busy && idle !== null && idle > 0) {
    const left = timeout - idle;
    return left > 0 ? `Déchargé dans ${formatSeconds(left)} sans nouvelle requête` : "Déchargement imminent";
  }
  return `Déchargé après ${formatSeconds(timeout)} sans requête`;
}

function Speed({ label, definition, value, detail }: { label: string; definition: string; value: Num; detail: string }) {
  return (
    <div className="min-w-0">
      <div className="text-[11px] text-[var(--text-secondary)]">
        <InfoHint label={label} trigger={label}>
          {definition}
        </InfoHint>
      </div>
      <p className={`mt-0.5 text-[1.375rem] leading-8 font-semibold tracking-tight whitespace-nowrap tabular-nums ${value === null ? "text-[var(--text-faint)]" : "text-[var(--text-primary)]"}`}>
        {value === null ? "—" : formatDecimal(value, value >= 99.95 ? 0 : 1)}
        {value !== null && <span className="text-xs font-medium text-[var(--text-secondary)]">&nbsp;tok/s</span>}
      </p>
      <p className="text-[11px] leading-snug text-[var(--text-muted)]">{detail}</p>
    </div>
  );
}

function Row({ label, definition, children }: { label: string; definition: ReactNode; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1 text-xs">
      <dt className="min-w-0 text-[var(--text-secondary)]">
        <InfoHint label={label} trigger={label}>
          {definition}
        </InfoHint>
      </dt>
      <dd className="text-right font-medium tabular-nums text-[var(--text-primary)]">{children}</dd>
    </div>
  );
}

export function ModelPanel({ model, showNode }: { model: LiveModel; showNode: boolean }) {
  const active = generating(model);
  const reading = model.slots.filter((s) => s.phase === "prompt").length;
  const ready = model.state === "ready";
  const deferred = model.requests_deferred ?? 0;
  const pool = model.context_total_tokens;
  const shared = pool !== null && model.ctx_per_request !== null && model.slots_total !== null && model.slots_total > 1 && model.ctx_per_request * model.slots_total > pool;

  return (
    <article aria-label={model.id} className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b border-[var(--border-subtle)] px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <Swatch color={modelColor(model.id)} />
          <h3 className="min-w-0 truncate font-mono text-xs font-semibold text-[var(--text-primary)]">
            <a href={modelHref(model.id)} className="underline-offset-[3px] hover:underline">
              {model.id}
            </a>
          </h3>
          {showNode && <TechTag>{model.node}</TechTag>}
          {!ready && <ModelStateBadge state={model.state} />}
        </div>
        <p className="text-[11px] tabular-nums text-[var(--text-muted)]">
          {ready && model.uptime_seconds !== null && `En mémoire depuis ${formatSeconds(model.uptime_seconds)} · `}
          {ready ? unloadText(model) : "Les requêtes attendent la fin de l'opération"}
        </p>
      </header>

      {ready && (
        <div className="grid gap-x-6 gap-y-4 p-4 lg:grid-cols-[minmax(0,1fr)_17rem]">
          <div className="min-w-0 space-y-3.5">
            <div className="grid grid-cols-2 gap-4">
              <Speed
                label="Débit total"
                definition="Tokens générés par seconde par tout le modèle : la somme de ce que produisent ses slots."
                value={model.decode_tps}
                detail={
                  active > 0
                    ? `${plural(active, "génération")} en cours`
                    : reading > 0
                      ? `${plural(reading, "prompt")} en lecture`
                      : model.decode_tps
                        ? "une réponse vient de se terminer"
                        : "aucune génération en cours"
                }
              />
              <Speed
                label="Vitesse pour une requête"
                definition="Ce que voit un utilisateur : tokens par seconde d'une seule réponse, en moyenne sur celles qui se sont terminées ces deux dernières minutes."
                value={model.per_request_tps}
                detail={model.per_request_tps === null ? "aucune réponse terminée depuis 2 min" : "réponses des 2 dernières minutes"}
              />
            </div>
            <SlotGrid model={model} />
            {deferred > 0 && (
              <p className="text-xs font-medium text-[var(--signal-warn-text)]">{plural(deferred, "requête attend", "requêtes attendent")} un slot libre.</p>
            )}
          </div>

          <div className="min-w-0 space-y-4 lg:border-l lg:border-[var(--border-subtle)] lg:pl-6">
            <dl>
              <Row label="Lecture des prompts" definition="Tokens d'entrée évalués par seconde, tous slots confondus. Zéro quand aucun prompt n'est en cours de lecture.">
                {formatTps(model.prefill_tps)}
              </Row>
              <Row label="Prompt repris du cache" definition="Part des tokens d'entrée déjà connus du modèle, donc non recalculés, ces deux dernières minutes. Plus elle est haute, plus le premier token arrive vite.">
                {formatPct(model.cache_hit_ratio)}
              </Row>
              <Row
                label="Contexte occupé"
                definition={
                  shared
                    ? "Tokens tenus par les requêtes en cours, face au contexte total. Les slots se partagent ce total : une seule requête peut le remplir."
                    : "Tokens tenus par les requêtes en cours, face au contexte total, réparti à parts égales entre les slots."
                }
              >
                {formatExactInt(model.context_used_tokens)}
                <span className="font-normal text-[var(--text-muted)]"> / {formatExactInt(pool)}</span>
              </Row>
              <Row label="Plus longue requête" definition="Le plus grand contexte atteint par une requête depuis le chargement du modèle, et le plafond d'une requête.">
                {formatExactInt(model.longest_sequence)}
                <span className="font-normal text-[var(--text-muted)]"> / {formatExactInt(model.ctx_per_request)}</span>
              </Row>
              {model.tokens_per_decode !== null && (
                <Row label="Tokens par passe de calcul" definition="Tokens produits à chaque passe du modèle, toutes requêtes confondues : il monte quand plusieurs réponses avancent ensemble et quand le draft est accepté.">
                  {formatDecimal(model.tokens_per_decode, 1)}
                </Row>
              )}
            </dl>
            <DraftProfile model={model} />
          </div>
        </div>
      )}
    </article>
  );
}
