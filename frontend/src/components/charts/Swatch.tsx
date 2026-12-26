import type { ChartColor } from "./palette";

export type SwatchShape = "rect" | "line" | "band" | "dash" | "dot";

/** Repère de couleur d'une légende, de la même forme que la marque du graphe. */
export function Swatch({ color, shape = "rect" }: { color: ChartColor; shape?: SwatchShape }) {
  return (
    <svg width="12" height="10" viewBox="0 0 12 10" aria-hidden="true" className="shrink-0">
      {shape === "rect" && <rect x="1" y="0" width="10" height="10" rx="2.5" fill={color} />}
      {shape === "dot" && <circle cx="6" cy="5" r="4" fill={color} />}
      {shape === "band" && <rect x="0" y="0" width="12" height="10" rx="2" fill={color} fillOpacity="0.22" />}
      {(shape === "line" || shape === "dash") && (
        <path d="M1 5H11" stroke={color} strokeWidth="2.5" strokeLinecap="round" strokeDasharray={shape === "dash" ? "2.5 4" : undefined} />
      )}
    </svg>
  );
}
