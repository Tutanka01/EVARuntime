import { kpiProps, StatStrip, StatTile } from "../../components/charts";
import { formatCompactNumber, formatMs, formatPct } from "../../lib/format";
import type { Insight } from "../../lib/insights";
import { routeHref } from "../../lib/urlState";
import type { OverviewInsights } from "../../types/insights";

const DAY = { period: "24h", model: null } as const;

/** Les dernières 24 h face aux 24 h d'avant. Une latence ne porte que sur les réussites. */
export function KpiStrip({ overview }: { overview: Insight<OverviewInsights> }) {
  const k = overview.data?.kpis;
  const loading = overview.loading;
  return (
    <StatStrip columns={4} label="Indicateurs des dernières 24 heures">
      <StatTile
        label="Requêtes"
        definition="Requêtes parvenues à un modèle sur les dernières 24 heures, quelle que soit leur issue. Les refus sont comptés à part."
        unit="count"
        format={formatCompactNumber}
        sparkKind="bar"
        {...kpiProps(k?.requests)}
        detail={k && k.active_users.value !== null ? `${formatCompactNumber(k.active_users.value)} utilisateurs` : undefined}
        href={routeHref("usage", DAY)}
        loading={loading}
      />
      <StatTile
        label="Tokens"
        definition={
          <>
            Entrée et sortie additionnées, sur les mêmes 24 heures.
            {k?.cache_hit_ratio.value != null && ` ${formatPct(k.cache_hit_ratio.value)} de l'entrée a été reprise du cache, donc non recalculée.`}
          </>
        }
        unit="tokens"
        format={formatCompactNumber}
        sparkKind="bar"
        {...kpiProps(k?.tokens)}
        detail={k ? `Entrée ${formatCompactNumber(k.prompt_tokens.value)}, sortie ${formatCompactNumber(k.completion_tokens.value)}` : undefined}
        href={routeHref("usage", DAY)}
        loading={loading}
      />
      <StatTile
        label="Disponibilité"
        definition="Part des requêtes servies parmi celles qui auraient dû l'être : réussites, face aux erreurs serveur et aux refus faute de capacité. Les abandons et les erreurs du client n'y comptent pas."
        unit="ratio"
        goodWhen="up"
        {...kpiProps(k?.availability)}
        href={routeHref("reliability", DAY)}
        loading={loading}
      />
      <StatTile
        label="Refus"
        definition="Requêtes arrêtées par la gateway avant d'atteindre un modèle : clé, débit, quota, capacité."
        unit="count"
        format={formatCompactNumber}
        goodWhen="down"
        sparkKind="bar"
        {...kpiProps(k?.refused)}
        href={routeHref("reliability", DAY)}
        loading={loading}
      />
      <StatTile
        label="Premier token"
        definition="Temps médian jusqu'au premier token, attente d'un slot comprise, sur les réussites en streaming. Le chargement éventuel du modèle n'y est pas compté : il apparaît dans l'attente."
        unit="ms"
        goodWhen="down"
        {...kpiProps(k?.ttft_p50_ms)}
        detail={k && k.ttft_p95_ms.value !== null ? `1 sur 20 dépasse ${formatMs(k.ttft_p95_ms.value)}` : undefined}
        href={routeHref("performance", DAY)}
        loading={loading}
      />
      <StatTile
        label="Attente (p95)"
        definition="Temps passé à attendre un modèle ou un slot avant tout calcul : 95 % des requêtes réussies attendent moins que cette valeur."
        unit="ms"
        goodWhen="down"
        {...kpiProps(k?.wait_p95_ms)}
        href={routeHref("capacity", DAY)}
        loading={loading}
      />
      <StatTile
        label="Vitesse d'une réponse"
        definition="Médiane des tokens par seconde d'une seule réponse réussie, telle qu'un utilisateur la voit défiler."
        unit="tps"
        goodWhen="up"
        {...kpiProps(k?.decode_tps_p50)}
        href={routeHref("performance", DAY)}
        loading={loading}
      />
      <StatTile
        label="Repris du cache"
        definition="Part des tokens d'entrée déjà connus du modèle, donc non recalculés. Plus elle est haute, plus le premier token arrive vite."
        unit="ratio"
        goodWhen="up"
        {...kpiProps(k?.cache_hit_ratio)}
        href={routeHref("performance", DAY)}
        loading={loading}
      />
    </StatStrip>
  );
}
