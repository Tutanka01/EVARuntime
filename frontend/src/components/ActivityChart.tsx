import { useEffect, useMemo, useRef } from "react";
import {
  BarController,
  BarElement,
  CategoryScale,
  Chart,
  Legend,
  LinearScale,
  Tooltip,
  type ChartDataset,
  type Plugin,
} from "chart.js";
import { formatCompactNumber, formatExactInt } from "../lib/format";

Chart.register(BarController, BarElement, CategoryScale, LinearScale, Tooltip, Legend);

export interface ActivityPoint {
  key: string;
  /** Graduation de l'axe. */
  label: string;
  /** Intitulé complet, dans l'infobulle. */
  title: string;
  /** Jours UTC couverts par la barre. */
  from: string;
  to: string;
  requests: number;
  errors: number;
  prompt: number;
  completion: number;
  peakRpm?: number;
}

export type ActivityMode = "tokens" | "requests" | "rate";

// Paires validées (luminance, daltonisme, contraste) contre la surface de chaque
// thème : le ton le plus marqué porte la génération, le plus discret le prompt.
const COLORS = {
  light: {
    surface: "#ffffff",
    prompt: "#818cf8",
    completion: "#4338ca",
    danger: "#dc2626",
    limit: "#52525b",
    grid: "rgba(9, 9, 11, 0.06)",
    tooltipBorder: "rgba(9, 9, 11, 0.2)",
  },
  dark: {
    surface: "#111113",
    prompt: "#4f46e5",
    completion: "#818cf8",
    danger: "#ef4444",
    limit: "#a1a1aa",
    grid: "rgba(255, 255, 255, 0.06)",
    tooltipBorder: "rgba(255, 255, 255, 0.14)",
  },
} as const;

const TEXT = "#71717a";
const MONO = "ui-monospace, monospace";

/** Trait pointillé de la limite, sur toute la largeur du tracé et nommé. */
function limitLine(limit: number, color: string): Plugin<"bar"> {
  return {
    id: "limitLine",
    afterDatasetsDraw(chart) {
      const { ctx, chartArea, scales } = chart;
      const y = scales.y?.getPixelForValue(limit);
      if (y === undefined || y < chartArea.top - 1 || y > chartArea.bottom) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(chartArea.left, y);
      ctx.lineTo(chartArea.right, y);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = `10px ${MONO}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(`limite actuelle ${limit}/min`, chartArea.right, y - 3);
      ctx.restore();
    },
  };
}

interface ActivityChartProps {
  points: ActivityPoint[];
  mode: ActivityMode;
  theme: "dark" | "light";
  ariaLabel: string;
  /** Limite de débit, tracée en mode « rate » quand le pic s'en approche. */
  rpmLimit?: number;
  onSelect?: (point: ActivityPoint) => void;
}

/** Barres d'activité ; remplit son conteneur, qui doit être positionné. */
export function ActivityChart({ points, mode, theme, ariaLabel, rpmLimit = 0, onSelect }: ActivityChartProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;
  const clickable = onSelect !== undefined;
  // Clé de contenu : un rafraîchissement aux mêmes données ne rejoue pas l'animation.
  const contentKey = useMemo(() => JSON.stringify(points), [points]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || points.length === 0) return;

    const c = COLORS[theme];
    const at = (items: { dataIndex: number }[]) => points[items[0]?.dataIndex ?? -1];
    const bar = (label: string, data: number[], color: string) => ({
      label,
      data,
      backgroundColor: color,
      hoverBackgroundColor: color,
      borderWidth: 0,
      maxBarThickness: 24,
      stack: "s",
    });
    // Segment du haut arrondi, et décollé de 2 px du bas (couleur de surface).
    const rounded = { borderRadius: { topLeft: 3, topRight: 3 }, borderSkipped: false as const };
    const top = {
      ...rounded,
      borderWidth: { top: 0, left: 0, right: 0, bottom: 2 },
      borderColor: c.surface,
    };

    let datasets: ChartDataset<"bar", number[]>[];
    if (mode === "tokens") {
      datasets = [
        bar("Prompt", points.map((p) => p.prompt), c.prompt),
        { ...bar("Completion", points.map((p) => p.completion), c.completion), ...top },
      ];
    } else if (mode === "requests") {
      datasets = [
        bar("Réussies", points.map((p) => p.requests - p.errors), c.completion),
        { ...bar("Erreurs", points.map((p) => p.errors), c.danger), ...top },
      ];
    } else {
      datasets = [{ ...bar("Pic", points.map((p) => p.peakRpm ?? 0), c.completion), ...rounded }];
    }

    // La limite n'entre dans l'échelle que si le pic s'en approche : tracée à
    // 1000/min au-dessus d'un pic à 5, elle écraserait toutes les barres.
    const peak = Math.max(0, ...points.map((p) => p.peakRpm ?? 0));
    const showLimit = mode === "rate" && rpmLimit > 0 && peak >= rpmLimit / 4;

    const chart = new Chart(canvas, {
      type: "bar",
      data: { labels: points.map((p) => p.label), datasets },
      plugins: showLimit ? [limitLine(rpmLimit, c.limit)] : [],
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        onHover: (event, elements) => {
          const target = event.native?.target;
          if (clickable && target instanceof HTMLElement) {
            target.classList.toggle("cursor-pointer", elements.length > 0);
          }
        },
        onClick: (_event, elements) => {
          const point = points[elements[0]?.index ?? -1];
          if (point) onSelectRef.current?.(point);
        },
        plugins: {
          legend: {
            // Une seule série : le titre de la carte la nomme déjà.
            display: datasets.length > 1,
            position: "top",
            align: "end",
            labels: {
              color: TEXT,
              boxWidth: 8,
              boxHeight: 8,
              usePointStyle: true,
              pointStyle: "circle",
              padding: 14,
              font: { size: 11, weight: 500 },
            },
          },
          tooltip: {
            backgroundColor: "#18181b",
            borderColor: c.tooltipBorder,
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: "#f4f4f5",
            bodyColor: "#d4d4d8",
            footerColor: "#a1a1aa",
            titleFont: { family: MONO, size: 11, weight: 600 },
            bodyFont: { family: MONO, size: 11 },
            footerFont: { family: MONO, size: 11, weight: 400 },
            boxPadding: 4,
            callbacks: {
              title: (items) => at(items)?.title ?? "",
              label: (item) =>
                ` ${item.dataset.label} : ${formatExactInt(Number(item.raw))}${mode === "rate" ? " req/min" : ""}`,
              footer: (items) => {
                const p = at(items);
                if (!p) return "";
                return mode === "tokens"
                  ? `${formatExactInt(p.prompt + p.completion)} tokens · ${formatExactInt(p.requests)} req.`
                  : `${formatExactInt(p.requests)} requêtes`;
              },
            },
          },
        },
        scales: {
          x: {
            stacked: true,
            border: { display: false },
            grid: { display: false },
            ticks: { color: TEXT, font: { family: MONO, size: 10 }, maxRotation: 0, autoSkipPadding: 14 },
          },
          y: {
            stacked: true,
            beginAtZero: true,
            suggestedMax: showLimit ? rpmLimit * 1.1 : undefined,
            border: { display: false },
            grid: { color: c.grid },
            ticks: {
              color: TEXT,
              font: { family: MONO, size: 10 },
              precision: 0,
              maxTicksLimit: 5,
              callback: (v) => formatCompactNumber(Number(v)),
            },
          },
        },
      },
    });
    return () => chart.destroy();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [contentKey, mode, theme, rpmLimit, clickable]);

  // Canvas absolu : sa taille ne repousse pas le conteneur (boucle de resize).
  return <canvas ref={canvasRef} className="absolute inset-0" role="img" aria-label={ariaLabel} />;
}
