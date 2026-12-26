import { createContext, useContext } from "react";

/** Hauteur du tracé, axes compris. */
export type PlotHeight = "xs" | "sm" | "md" | "lg";

export const HEIGHT_CLASS: Record<PlotHeight, string> = {
  xs: "h-24",
  sm: "h-36",
  md: "h-56",
  lg: "h-72",
};

export const MIN_HEIGHT_CLASS: Record<PlotHeight, string> = {
  xs: "min-h-24",
  sm: "min-h-36",
  md: "min-h-56",
  lg: "min-h-72",
};

export interface ChartContextValue {
  /** Séries masquées depuis la légende. */
  hidden: ReadonlySet<string>;
  /** Série mise en avant au survol de la légende. */
  highlight: string | null;
  height: PlotHeight;
}

/** Fourni par ChartCard : légende, hauteur et tracé restent d'accord sans câblage. */
export const ChartContext = createContext<ChartContextValue>({
  hidden: new Set(),
  highlight: null,
  height: "md",
});

export const useChartContext = () => useContext(ChartContext);
