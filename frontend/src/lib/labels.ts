import type { BadgeTone } from "../components/Badge";
import { eventKindMeta } from "./events";

/**
 * Libellés humains des codes de l'API : un nom court, ce que cela veut dire, et
 * quoi faire quand une action existe. Un code inconnu s'affiche tel quel.
 */
export interface Label {
  label: string;
  explain: string;
  /** Première action utile ; absent quand il n'y a rien à faire. */
  action?: string;
  tone: BadgeTone;
}

type LabelMap = Record<string, Label>;

const lookup = (map: LabelMap, code: string, explain: string): Label =>
  map[code] ?? { label: code, explain, tone: "neutral" };

// ── Refus prononcés avant le modèle ───────────────────────────────────────────

const REFUSALS: LabelMap = {
  auth_missing: {
    label: "Clé absente",
    explain: "La requête n'avait pas d'en-tête Authorization.",
    action: "Configurer la clé API dans le client. Isolé, c'est souvent un robot ou une sonde.",
    tone: "neutral",
  },
  auth_invalid: {
    label: "Clé refusée",
    explain: "Clé inconnue, révoquée ou expirée, ou compte désactivé.",
    action: "Vérifier les clés expirées et en émettre une nouvelle si l'utilisateur est légitime.",
    tone: "warn",
  },
  rate_limit: {
    label: "Débit dépassé",
    explain: "L'utilisateur a envoyé plus de requêtes par minute que sa limite.",
    action: "Relever sa limite par minute, ou espacer les appels côté client.",
    tone: "warn",
  },
  quota: {
    label: "Quota épuisé",
    explain: "Le quota de tokens du compte, sur 30 jours glissants, est atteint ou déjà réservé.",
    action: "Relever le quota, ou attendre que les anciennes consommations sortent des 30 jours.",
    tone: "warn",
  },
  bad_request: {
    label: "Requête invalide",
    explain: "Corps illisible, paramètre hors limites ou requête trop volumineuse.",
    action: "Corriger l'appel côté client : le message d'erreur renvoyé nomme le champ.",
    tone: "neutral",
  },
  model_unknown: {
    label: "Modèle inconnu",
    explain: "Le nom demandé n'existe pas dans le registre.",
    action: "Corriger le nom côté client, ou ajouter le modèle au registre.",
    tone: "neutral",
  },
  model_disabled: {
    label: "Modèle désactivé",
    explain: "Le modèle existe mais il est désactivé dans le registre.",
    action: "Le réactiver, ou orienter les clients vers un autre modèle.",
    tone: "neutral",
  },
  capability: {
    label: "Capacité absente",
    explain: "Le modèle ne sait pas faire ce qui est demandé (images, outils, embeddings…).",
    action: "Choisir un modèle adapté, ou déclarer la capacité si elle est réellement prise en charge.",
    tone: "neutral",
  },
  queue_full: {
    label: "File pleine",
    explain: "Trop de requêtes attendaient déjà une place en mémoire.",
    action: "Pic de charge : vérifier la vue Capacité avant d'agrandir la file.",
    tone: "danger",
  },
  queue_timeout: {
    label: "Attente expirée",
    explain: "La requête a attendu une place trop longtemps et a été abandonnée.",
    action: "Réduire le nombre de modèles en concurrence pour la mémoire, ou en garder un chargé.",
    tone: "danger",
  },
  model_reserved: {
    label: "Modèle réservé",
    explain: "Le modèle est réservé par un benchmark ou par le labo de performance.",
    action: "Attendre la fin de l'essai, ou l'annuler depuis la fiche du modèle.",
    tone: "info",
  },
  no_capacity: {
    label: "Mémoire insuffisante",
    explain: "Aucun modèle ne pouvait être déchargé pour faire de la place.",
    action: "Vérifier la mémoire réservée par les modèles et leurs requêtes en cours.",
    tone: "danger",
  },
  load_failed: {
    label: "Chargement échoué",
    explain: "llama-server n'a pas démarré pour ce modèle.",
    action: "Ouvrir le journal du modèle : la cause est dans son dernier événement.",
    tone: "danger",
  },
  internal: {
    label: "Erreur interne",
    explain: "La gateway a échoué avant de joindre le modèle.",
    action: "Consulter les journaux de la gateway avec l'identifiant de requête.",
    tone: "danger",
  },
};

export const refusalLabel = (code: string): Label =>
  lookup(REFUSALS, code, "Refus prononcé avant que la requête n'atteigne un modèle.");

// ── Raisons de fin d'une génération ───────────────────────────────────────────

const FINISH_REASONS: LabelMap = {
  stop: { label: "Réponse complète", explain: "Le modèle a terminé de lui-même, ou sur une séquence d'arrêt.", tone: "ok" },
  length: {
    label: "Tronquée",
    explain: "La limite de tokens ou la fin du contexte a coupé la réponse.",
    action: "Relever max_tokens côté client, ou le contexte par requête du modèle.",
    tone: "warn",
  },
  tool_calls: { label: "Appel d'outil", explain: "Le modèle a rendu la main pour exécuter un outil.", tone: "info" },
  function_call: { label: "Appel de fonction", explain: "Ancienne forme d'un appel d'outil.", tone: "info" },
  content_filter: { label: "Filtrée", explain: "La réponse a été arrêtée par un filtre de contenu.", tone: "warn" },
  aborted: { label: "Abandonnée", explain: "Le client est parti avant la fin de la génération.", tone: "neutral" },
};

export const finishLabel = (code: string | null): Label =>
  code === null
    ? { label: "Non mesurée", explain: "Requête antérieure à cette mesure, ou sans génération.", tone: "neutral" }
    : lookup(FINISH_REASONS, code, "Raison de fin rapportée par le modèle.");

// ── Routes ────────────────────────────────────────────────────────────────────

const ENDPOINTS: LabelMap = {
  "/v1/chat/completions": { label: "Conversation", explain: "Route OpenAI des échanges par messages.", tone: "accent" },
  // Codes courts du journal d'usage (live_stats.ENDPOINTS).
  "/v1/chat": { label: "Conversation", explain: "Route OpenAI des échanges par messages (/v1/chat/completions).", tone: "accent" },
  "/v1/completions": { label: "Complétion", explain: "Route OpenAI de complétion de texte brut.", tone: "accent" },
  "/v1/completion": { label: "Complétion native", explain: "Route native de llama.cpp, sans gabarit de conversation.", tone: "accent" },
  "/v1/embeddings": { label: "Embeddings", explain: "Vecteurs de recherche sémantique : aucun token généré.", tone: "accent" },
  "/v1/tokenize": { label: "Tokenisation", explain: "Découpe un texte en tokens, sans génération.", tone: "neutral" },
  "/v1/detokenize": { label: "Détokenisation", explain: "Reconstitue un texte depuis ses tokens.", tone: "neutral" },
  "/v1/models": { label: "Liste des modèles", explain: "Catalogue visible par les clients.", tone: "neutral" },
  "/v1/capacity": { label: "Capacité", explain: "Disponibilité annoncée aux clients.", tone: "neutral" },
};

/** Accepte la route complète ou son suffixe (« chat/completions »). */
export function endpointLabel(endpoint: string | null): Label {
  if (!endpoint) return { label: "Route non mesurée", explain: "Requête antérieure à cette mesure.", tone: "neutral" };
  return ENDPOINTS[`/v1/${endpoint.replace(/^\/?(v1\/)?/, "")}`] ?? lookup({}, endpoint, "Route de la gateway.");
}

// ── Événements de la flotte ───────────────────────────────────────────────────

const EVENTS: Record<string, Pick<Label, "explain" | "action">> = {
  load_ok: { explain: "Le modèle est en mémoire et répond." },
  load_failed: {
    explain: "llama-server n'a pas démarré ou n'a pas répondu à temps.",
    action: "Lire le détail de l'événement, puis vérifier fichier, options et mémoire.",
  },
  crashed: {
    explain: "Le processus du modèle s'est arrêté sans qu'on le demande.",
    action: "Chercher un manque de mémoire, puis comparer avec le dernier changement de configuration.",
  },
  evicted: {
    explain: "Déchargé pour faire de la place à un autre modèle.",
    action: "Répété, il dit que les modèles utilisés ne tiennent pas ensemble en mémoire.",
  },
  idle_unloaded: { explain: "Déchargé après un temps sans requête : le prochain appel paiera le chargement." },
  config_changed: { explain: "Les réglages du modèle ont changé : comparer les mesures avant et après ce repère." },
};

export function eventLabel(kind: string, data?: Record<string, unknown> | null): Label {
  const meta = eventKindMeta(kind, data as Parameters<typeof eventKindMeta>[1]);
  return { explain: "Événement du cycle de vie d'un modèle.", ...EVENTS[kind], ...meta };
}

// ── Codes HTTP ────────────────────────────────────────────────────────────────

const STATUSES: LabelMap = {
  "200": { label: "Réussie", explain: "Réponse complète.", tone: "ok" },
  "400": { label: "Requête invalide", explain: "Le modèle ou la gateway a rejeté le contenu de l'appel.", action: "Corriger l'appel côté client.", tone: "warn" },
  "401": { label: "Non authentifiée", explain: "Clé absente ou refusée.", action: "Vérifier la clé du client.", tone: "warn" },
  "403": { label: "Accès refusé", explain: "Compte désactivé ou accès administrateur refusé.", action: "Vérifier l'état du compte et les droits.", tone: "warn" },
  "404": { label: "Modèle inconnu", explain: "Le nom demandé n'est pas servi (inconnu ou désactivé).", action: "Corriger le nom côté client.", tone: "warn" },
  "409": { label: "Conflit", explain: "Le modèle est réservé ou en transition.", action: "Réessayer dans un instant.", tone: "warn" },
  "413": { label: "Trop volumineuse", explain: "Le corps de la requête dépasse la limite acceptée.", action: "Réduire l'entrée ou les images jointes.", tone: "warn" },
  "422": { label: "Paramètres invalides", explain: "Un champ manque ou n'a pas le bon type.", action: "Corriger l'appel côté client.", tone: "warn" },
  "429": { label: "Limite atteinte", explain: "Débit, quota ou capacité dépassés.", action: "Voir la raison du refus pour savoir quelle limite relever.", tone: "warn" },
  "499": { label: "Abandon du client", explain: "Le client a fermé la connexion avant la fin ; ce n'est pas une panne.", action: "En nombre, chercher une attente trop longue ou un délai client trop court.", tone: "info" },
  "500": { label: "Erreur interne", explain: "Exception non prévue.", action: "Consulter les journaux de la gateway.", tone: "danger" },
  "502": { label: "Erreur du modèle", explain: "llama-server a répondu une erreur ou coupé la connexion.", action: "Chercher un crash dans les événements du modèle.", tone: "danger" },
  "503": { label: "Indisponible", explain: "Aucune place ou modèle hors service.", action: "Vérifier la capacité et l'état du modèle.", tone: "danger" },
  "504": { label: "Délai dépassé", explain: "Le modèle n'a pas répondu à temps.", action: "Regarder l'attente et la longueur des réponses.", tone: "danger" },
};

export function httpLabel(status: number | null): Label {
  // Lignes anciennes : enregistrées avant la colonne, toujours des réussites.
  if (status === null) return { label: "Statut non enregistré", explain: "Requête ancienne, comptée comme réussie.", tone: "neutral" };
  const known = STATUSES[String(status)];
  if (known) return known;
  if (status < 400) return { label: "Réussie", explain: "Réponse complète.", tone: "ok" };
  return status < 500
    ? { label: "Erreur client", explain: "L'appel ne pouvait pas aboutir tel quel.", tone: "warn" }
    : { label: "Erreur serveur", explain: "La gateway ou le modèle a échoué.", tone: "danger" };
}

// ── Issues d'une requête (OutcomeCounts) ──────────────────────────────────────

export const OUTCOME_LABELS = {
  ok: { label: "Réussies", explain: "Requêtes servies jusqu'au bout.", tone: "ok" },
  aborted: { label: "Abandons", explain: "Client parti avant la fin (499) : ni une réussite, ni une panne.", tone: "info" },
  client_error: { label: "Erreurs client", explain: "Appel rejeté par le modèle (4xx) : à corriger côté client.", tone: "warn" },
  refused: { label: "Refus", explain: "Arrêtées par la gateway avant le modèle : clé, débit, quota, capacité.", tone: "accent" },
  server_error: { label: "Erreurs serveur", explain: "La gateway ou le modèle a échoué (5xx).", tone: "danger" },
} satisfies Record<string, Label>;

// ── Bridage du GPU ────────────────────────────────────────────────────────────

const THROTTLES: LabelMap = {
  thermal: { label: "Température", explain: "Le GPU ralentit pour ne pas surchauffer.", action: "Vérifier ventilation, température ambiante et poussière.", tone: "danger" },
  hw_thermal: { label: "Température (matériel)", explain: "Protection thermique du matériel : ralentissement fort.", action: "Vérifier le refroidissement sans attendre.", tone: "danger" },
  power_cap: { label: "Limite de puissance", explain: "Le GPU est à sa limite de consommation : normal en pleine charge.", action: "Rien à corriger, sauf si la limite a été abaissée volontairement.", tone: "info" },
  hw_slowdown: { label: "Ralentissement matériel", explain: "Fréquences réduites par le matériel (chaleur ou alimentation).", action: "Vérifier l'alimentation et le refroidissement.", tone: "danger" },
  power_brake: { label: "Frein d'alimentation", explain: "L'alimentation externe demande de réduire la consommation.", action: "Vérifier l'alimentation électrique du serveur.", tone: "danger" },
  hw_power_brake: { label: "Frein d'alimentation", explain: "L'alimentation externe demande de réduire la consommation.", action: "Vérifier l'alimentation électrique du serveur.", tone: "danger" },
  sync_boost: { label: "Fréquences liées", explain: "Les GPU d'un groupe s'alignent sur le plus lent.", tone: "neutral" },
  applications_clocks: { label: "Fréquences fixées", explain: "Fréquences imposées par un réglage d'administration.", action: "À vérifier si la vitesse est plus basse qu'attendu.", tone: "neutral" },
  display_clocks: { label: "Affichage", explain: "Fréquences limitées par l'affichage branché.", tone: "neutral" },
};

export const throttleLabel = (code: string): Label =>
  lookup(THROTTLES, code, "Raison de bridage rapportée par le pilote du GPU.");

// ── Clés API à surveiller ─────────────────────────────────────────────────────

const KEY_ATTENTION: LabelMap = {
  expired: { label: "Expirée", explain: "Encore active dans la base mais refusée à chaque appel.", action: "La révoquer, ou en émettre une nouvelle.", tone: "danger" },
  expires_soon: { label: "Expire bientôt", explain: "Les appels seront refusés à l'échéance.", action: "Prévenir l'utilisateur et préparer la suivante.", tone: "warn" },
  never_used: { label: "Jamais utilisée", explain: "Créée mais aucun appel reçu.", action: "La révoquer si elle n'est pas attendue.", tone: "neutral" },
  dormant: { label: "Dormante", explain: "Aucun appel depuis longtemps : un accès oublié reste un accès.", action: "Demander si elle sert encore, sinon la révoquer.", tone: "neutral" },
};

export const keyAttentionLabel = (code: string): Label =>
  lookup(KEY_ATTENTION, code, "Clé à vérifier.");

// ── Phases d'un slot ──────────────────────────────────────────────────────────

export const SLOT_PHASE_LABELS = {
  idle: { label: "Libre", explain: "Prêt à prendre une requête.", tone: "neutral" },
  prompt: { label: "Lit le prompt", explain: "Évalue l'entrée : aucun token n'est encore produit.", tone: "info" },
  generation: { label: "Génère", explain: "Produit la réponse, token par token.", tone: "accent" },
} satisfies Record<string, Label>;
