import type { ToastKind } from "../components/Toast";
import type { GatewayStatus } from "../types/api";

/** Reçu d'App par chaque vue d'analyse. Période et modèle, eux, viennent de l'URL (lib/urlState). */
export interface ViewProps {
  theme: "dark" | "light";
  /** Change à chaque « Actualiser » : à mettre dans les `deps` de useInsight. */
  refreshTick: number;
  onNotify: (kind: ToastKind, message: string) => void;
  /** Sondé toutes les 15 s par App ; null avant la première réponse. */
  status: GatewayStatus | null;
}
