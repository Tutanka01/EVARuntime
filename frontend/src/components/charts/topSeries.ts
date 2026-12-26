import type { ChartSeries } from "./Cartesian";
import { ROLE, type ChartColor } from "./palette";

interface TopSeriesOptions {
  /** Couleur stable d'une clé : `modelColor` pour des modèles. */
  color: (key: string, index: number) => ChartColor;
  label?: (key: string) => string;
  kind?: ChartSeries["kind"];
  /** Séries nommées avant « Autres ». */
  max?: number;
}

/**
 * Points `{ clé: quantité }` (`by_model`, `by_reason`) → séries empilables,
 * les plus grosses d'abord, le reste réuni en « Autres ».
 */
export function topSeries(
  points: readonly Readonly<Record<string, number>>[],
  { color, label = (k) => k, kind = "bar", max = 6 }: TopSeriesOptions
): ChartSeries[] {
  const totals = new Map<string, number>();
  for (const p of points) {
    for (const [key, value] of Object.entries(p)) totals.set(key, (totals.get(key) ?? 0) + value);
  }
  const keys = [...totals.keys()].sort((a, b) => totals.get(b)! - totals.get(a)! || a.localeCompare(b));
  const named = keys.length > max + 1 ? keys.slice(0, max) : keys;
  const rest = keys.slice(named.length);
  const series = named.map<ChartSeries>((key, i) => ({
    id: key,
    label: label(key),
    color: color(key, i),
    kind,
    data: points.map((p) => p[key] ?? 0),
  }));
  if (rest.length > 0) {
    series.push({
      id: "__others__",
      label: `Autres (${rest.length})`,
      color: ROLE.neutral,
      kind,
      data: points.map((p) => rest.reduce((acc, key) => acc + (p[key] ?? 0), 0)),
    });
  }
  return series;
}
