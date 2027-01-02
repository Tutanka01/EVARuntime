const decimal = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 });
const integer = new Intl.NumberFormat("fr-FR");

function duration(ms) {
  if (ms < 59_950) return `${decimal.format(ms / 1000)} s`;
  const total = Math.round(ms / 1000);
  return `${Math.floor(total / 60)} min ${total % 60} s`;
}

/** Durée vue du navigateur ; vitesse et tokens du serveur, absents d'une réponse arrêtée. */
export function measures(ms, usage, timings) {
  const parts = [];
  // Sur un seul token, llama-server divise par une durée presque nulle.
  if (timings?.predicted_n > 1 && timings.predicted_per_second > 0) parts.push(`${decimal.format(timings.predicted_per_second)} tokens/s`);
  if (usage?.completion_tokens) parts.push(`${integer.format(usage.completion_tokens)} tokens`);
  parts.push(duration(ms));
  return parts;
}
