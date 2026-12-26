import type { Num } from "../../types/insights";
import { ROLE, type ChartColor } from "./palette";
import { areaPath, linePath, segments, type Point } from "./scale";

interface SparklineProps {
  data: readonly Num[];
  color?: ChartColor;
  /** Tendance à lire (« en hausse sur 24 h ») ; décorative sans texte. */
  label?: string;
  /** Taille par classes ; largeur du conteneur par défaut. */
  className?: string;
  /** Barres pour des quantités (requêtes), ligne pour des mesures (latence). */
  kind?: "line" | "bar";
  /** Commun à plusieurs lignes d'un tableau, pour les comparer. */
  max?: number;
}

const W = 100;
const H = 28;

/** Courbe miniature sans axe : une forme, jamais une valeur à relever. */
export function Sparkline({ data, color = ROLE.primary, label, className = "h-7 w-full", kind = "line", max: forced }: SparklineProps) {
  const measured = data.filter((v): v is number => v !== null && Number.isFinite(v));
  const role = label ? { role: "img", "aria-label": label } : { "aria-hidden": true };

  if (measured.length === 0) {
    return (
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className={className} {...role}>
        <path d={`M0 ${H - 3}H${W}`} stroke="var(--border-strong)" strokeDasharray="2 3" vectorEffect="non-scaling-stroke" />
      </svg>
    );
  }

  const safeForced = forced !== undefined && Number.isFinite(forced) ? forced : undefined;

  if (kind === "bar") {
    const high = Math.max(safeForced ?? 0, ...measured.map((v) => Math.max(0, v)));
    const slot = W / data.length;
    return (
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className={className} {...role}>
        {data.map((v, i) => {
          // `null` = non mesuré (vide), distinct d'un `0` mesuré (repère de piste).
          if (v === null || !Number.isFinite(v)) return null;
          const clamped = Math.max(0, v);
          const h = clamped > 0 && high > 0 ? Math.min(H - 2, Math.max(1.5, (clamped / high) * (H - 2))) : 1;
          return (
            <rect
              key={i}
              x={i * slot + slot * 0.12}
              y={H - h}
              width={slot * 0.76}
              height={h}
              fill={clamped > 0 ? color : "var(--series-track)"}
            />
          );
        })}
      </svg>
    );
  }

  // Une ligne montre une variation : elle part du minimum (ou de zéro si un plafond est imposé).
  const low = safeForced !== undefined ? Math.min(0, ...measured) : Math.min(...measured);
  const high = Math.max(safeForced ?? -Infinity, ...measured);
  const flat = high === low;
  const x = (i: number) => (data.length > 1 ? 2 + (i / (data.length - 1)) * (W - 4) : W / 2);
  const y = (v: number) => (flat ? H / 2 : H - 3 - ((v - low) / (high - low)) * (H - 6));

  const point = (i: number, v: number): Point => ({ x: x(i), y: y(v) });
  const line = segments(data, point);
  let last = data.length - 1;
  while (last > 0 && (data[last] === null || !Number.isFinite(data[last]!))) last -= 1;
  const lastVal = data[last];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className={`overflow-visible ${className}`} {...role}>
      <path d={areaPath(line, line.map((s) => s.map((p) => ({ x: p.x, y: H }))))} fill={color} fillOpacity="0.1" />
      <path d={linePath(line)} fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
      {/* Trait de longueur nulle à bout rond : un disque, même quand le SVG s'étire. */}
      {lastVal !== null && lastVal !== undefined && Number.isFinite(lastVal) && (
        <path d={`M${x(last)} ${y(lastVal)}h0`} stroke={color} strokeWidth="5" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
      )}
    </svg>
  );
}
