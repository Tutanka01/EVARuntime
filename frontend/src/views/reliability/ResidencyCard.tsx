import { useMemo } from "react";
import { formatExactInt, toEpoch } from "../../lib/format";
import { eventLabel } from "../../lib/labels";
import { ChartCard, modelColor, Swimlane, swimlaneTable, type Lane } from "../../components/charts";
import type { ReliabilityCardProps } from "./Outcomes";

const MARKED = new Set(["crashed", "load_failed", "evicted"]);

/** Quand chaque modèle était prêt à répondre, et ce qui l'a fait sortir de la mémoire. */
export function ResidencyCard({ state }: ReliabilityCardProps) {
  const d = state.data;
  const lanes = useMemo<Lane[]>(
    () =>
      (d?.residency ?? []).map((r) => ({
        id: r.model,
        label: r.model,
        color: modelColor(r.model),
        segments: r.segments,
        markers: (d?.events ?? []).flatMap((e) => {
          if (e.model_id !== r.model || !MARKED.has(e.kind)) return [];
          const at = toEpoch(e.created_at);
          if (at === null) return [];
          const label = eventLabel(e.kind, e.data);
          return [{ at, label: `${label.label} : ${e.model_id}`, tone: label.tone }];
        }),
      })),
    [d]
  );
  const evicted = [...(d?.per_model ?? [])].sort((a, b) => b.evictions - a.evictions)[0];
  const evictions = (d?.per_model ?? []).reduce((acc, m) => acc + m.evictions, 0);
  const subtitle =
    !d || lanes.length === 0
      ? null
      : evictions > 0 && evicted
        ? `${formatExactInt(evictions)} éviction${evictions > 1 ? "s" : ""} pour faire de la place${evictions > 1 && evicted.evictions > 1 ? `, dont ${formatExactInt(evicted.evictions)} de ${evicted.model}` : ` : ${evicted.model}`}. Le prochain appel paie le rechargement.`
        : "Aucune éviction : les modèles utilisés tiennent ensemble en mémoire.";
  return (
    <ChartCard
      title="Présence en mémoire"
      subtitle={subtitle}
      definition="Périodes où chaque modèle était chargé, relevées par la télémétrie. Triangle rouge : arrêt brutal ou chargement raté ; triangle orange : éviction. Teinte pâle : présent une partie du temps seulement. Quand le modèle est absent, une requête attend son chargement."
      state={state}
      empty={lanes.length === 0 && { title: "Aucune présence relevée", detail: "La télémétrie est désactivée, vient de démarrer, ou aucun modèle n'a été chargé sur la période." }}
      csvName="fiabilite-memoire"
      table={() => swimlaneTable(lanes)}
      height="sm"
    >
      {d && <Swimlane ariaLabel="Présence des modèles en mémoire" lanes={lanes} from={d.from} to={d.to} activeLabel="en mémoire" syncGroup="fiabilite" />}
    </ChartCard>
  );
}
