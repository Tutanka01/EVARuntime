/** Mesures d'une réponse : les durées vues d'ici, les tokens et la vitesse vus du serveur. */

export const decimal = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 });

export function duration(ms) {
  if (ms < 59_950) return `${decimal.format(ms / 1000)} s`;
  const total = Math.round(ms / 1000);
  return `${Math.floor(total / 60)} min ${total % 60} s`;
}

/** `first` et `wrote` : arrivée du premier token, puis du premier mot de la réponse (0 si aucun). */
export function measure({ sent, first, wrote, end, usage, timings }) {
  const answer = wrote || end;
  return {
    total: end - sent,
    // Sur un seul token, llama-server divise par une durée presque nulle.
    speed: timings?.predicted_n > 1 && timings.predicted_per_second > 0 ? timings.predicted_per_second : null,
    phases: [
      { name: "start", label: "Attente", ms: first - sent },
      { name: "think", label: "Réflexion", ms: answer - first },
      { name: "write", label: "Écriture", ms: end - answer },
    ].filter((phase) => phase.ms >= 50), // en dessous, on lirait « 0 s »
    generated: usage?.completion_tokens ?? null,
    read: usage?.prompt_tokens ?? null,
    cached: timings?.cache_n || null,
  };
}
