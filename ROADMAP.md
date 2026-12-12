# EVARuntime — feuille de route et plan de référence

> Document public de direction et de priorisation.
> Dernière mise à jour : 12 décembre 2026.
>
> Ce document rassemble la vision produit, les résultats de l’audit du dépôt,
> les limites connues, l’architecture cible et le plan de travail. Il ne
> remplace pas la documentation d’exploitation : [architecture](docs/architecture.md),
> [API](docs/api.md), [déploiement](docs/deployment.md) et
> [observabilité](docs/observability.md) décrivent le comportement courant.

## 1. Thèse du projet

EVARuntime est un gateway d’inférence local-first, compatible avec l’API
OpenAI, destiné à des GPU privés et partagés.

La proposition de valeur n’est pas de battre vLLM ou SGLang sur le débit brut.
Elle est de fournir un plan de contrôle compréhensible et vérifiable qui sait :

- charger un modèle uniquement quand il est nécessaire ;
- ne jamais évincer un modèle qui traite une requête ;
- libérer réellement la mémoire GPU lorsqu’elle n’est plus utile ;
- fonctionner en local ou sur plusieurs nœuds sans imposer Kubernetes ;
- garder prompts, modèles, clés, journaux et opérations dans l’organisation ;
- mesurer les temps, la mémoire, la consommation électrique et les échecs ;
- prouver quel artefact et quelle version de runtime ont servi une requête.

La phrase de positionnement recommandée est :

> **Le runtime d’inférence privé pour une flotte de GPU hétérogènes :
> explicite sur ses états, frugal sur ses ressources et vérifiable sur ses
> coûts.**

## 2. Politique de suivi

Il n’existe qu’une source de vérité par type d’information :

| Besoin | Source canonique |
|---|---|
| Fonctionnement livré | `README.md` et `docs/` |
| Direction produit et jalons | `ROADMAP.md` |
| Décision d’architecture | `docs/decisions/ADR-*.md` ou une RFC GitHub |
| Travail actionnable | GitHub Issues et GitHub Project |
| Incident ou vulnérabilité | Issue dédiée ou GitHub Security Advisory |
| Historique d’audit et d’implémentation | Descriptions de PR et historique Git |

Une idée ne devient pas automatiquement une issue. Elle devient une issue
lorsqu’elle possède un périmètre, un responsable possible, des critères
d’acceptation et un plan de vérification. Les sujets encore incertains sont
des RFC/Discussions. Les petites étapes restent une checklist dans une epic.

Le dépôt doit conserver peu d’issues ouvertes mais bien triées. Le nombre
d’issues n’est pas un indicateur de mauvaise qualité ; les indicateurs utiles
sont la clarté des priorités, l’âge des issues critiques, les preuves de test
et la qualité des releases.

## 3. État actuel

### Ce qui est déjà solide

- machine d’états locale `UNLOADED → LOADING → READY → UNLOADING` ;
- chargements concurrents d’un même modèle coalescés ;
- `pin()`/`unpin()` jusqu’à la fin réelle d’un stream ;
- éviction LRU des modèles inactifs ;
- admission combinant budget VRAM, ports et queue bornée ;
- registre YAML validé, chemins contraints et écritures atomiques ;
- SQLite WAL, migrations versionnées et anonymisation des utilisateurs ;
- subprocesses `llama-server` possédés par le gateway ;
- readiness structurelle centralisée par `gateway/readiness.py` ;
- installation en une commande et commande d'exploitation `evaruntime` (`eva`),
  sur Linux et macOS ;
- `doctor`, bootstrap plan/apply, smoke test et runbooks de déploiement ;
- mode cluster avec scheduler, health checks, réconciliation et failover ;
- dépendances verrouillées, audit CVE et tests d’invariants nombreux.

### Vérification locale du 23 novembre 2026

| Composant | Résultat |
|---|---:|
| Tests gateway | 3039 réussis, 3 ignorés pour dépendances d’environnement (Python 3.14 local, et Python 3.11 avec les dépendances verrouillées de la CI) |
| Tests node agent | 127 réussis |
| Ruff gateway et node agent | OK |
| GPU physique / nginx réel / runtime amont épinglé | Non démontré dans cet audit |
| Modèle distribué sur plusieurs nœuds | Non supporté actuellement |

Le projet peut donc revendiquer un socle logiciel et un chemin llama.cpp
local sérieux. Il ne doit pas encore revendiquer une qualification complète
de production GPU ou de serving distribué.

## 4. Défauts à traiter avant l’expansion

Les points ci-dessous sont issus d’une inspection du code et ne sont pas tous
couverts par les tests actuels. Les numéros sont des identifiants de suivi
proposés ; ils peuvent être regroupés dans les epics GitHub.

| ID | Priorité | Constat | Conséquence | Acceptation minimale |
|---|:---:|---|---|---|
| `SEC-018` | P1 | `llama-server` tourne sous le même UID que la gateway ou l’agent | Un backend compromis lit `/proc/<parent>/environ` et l’EnvironmentFile, donc `ADMIN_SECRET` et `AGENT_SECRET`. `AGENT_SECRET` étant partagé par tout le cluster, un backend compromis sur un seul nœud pilote tous les agents : le rayon d’impact est le cluster entier | UID dédié au backend, ou EnvironmentFile en 600 et parent non dumpable, vérifié sur une pile réelle |
| `SEC-019` | P2 | Une `INTERNAL_API_KEY` courte mais non placeholder reste acceptée en mode local | Clé devinable sur le loopback, alors que le node-agent exige 32 caractères | Générer ou refuser une clé de moins de 32 caractères |
| `SEC-020` | P3 | Le 422 du node-agent pour un chemin hors allowlist cite le chemin et les répertoires autorisés | Détail de l’arborescence d’un nœud visible des routes admin | Message sans chemin, détail dans le journal de l’agent |
| `SEC-021` | P2 | Le proxy relaie tel quel le corps JSON du client à `llama-server` : seuls `max_tokens` et ses variantes sont bornés. Des champs propres à llama.cpp passent donc (`id_slot`, `n_cache_reuse`, `cache_prompt`, `n_probs`…) | Un client peut viser le slot d'un autre client et évincer son préfixe en cache, ou activer le décalage du KV que le registre n'expose pas ; constat par lecture de code, sans test | Liste d'autorisation ou de refus des champs non OpenAI, décidée par ADR (compatibilité des clients existants), avec tests |
| `CLU-001` ✅ | P0 | `ClusterManager.unload_model()` ignore l’échec booléen de `_do_unload()` | L’admin peut annoncer une VRAM libérée alors que l’ancien serveur tourne toujours | Erreur typée/503, placement conservé et état `unload_uncertain` |
| `SEC-ART-001` ✅ | P0 | Le SHA-256 est vérifié au démarrage, mais pas à chaque transition vers `LOADING` | Un GGUF peut être remplacé après le démarrage puis chargé sans nouvelle attestation | Vérification fail-closed juste avant chaque chargement |
| `CLU-002` ✅ | P0 | Le hash d'un gros GGUF est synchrone dans le seul event loop du node agent | `/health`, unload et heartbeat peuvent être bloqués pendant plusieurs minutes | Hash hors event loop, single-flight et cache attesté |
| `COR-013` ✅ | P0 | Une réponse upstream 4xx/5xx est relayée comme stream HTTP 200 | Les clients OpenAI reçoivent une enveloppe invalide ou du JSON brut dans du SSE | Statut et enveloppe d’erreur traités avant le premier octet |
| `ACC-001` ✅ | P0 | La journalisation d’usage est après le `finally` du générateur SSE | Une déconnexion peut libérer le pin sans enregistrer l’usage partiel | Un seul résultat terminal, y compris `client_cancelled` |
| `ACC-002` ✅ | P0 | Les tâches `fire_and_forget` ne sont pas drainées au shutdown | Les derniers usages peuvent être perdus lors d’un redémarrage | Queue bornée et flush avec deadline |

✅ = corrigé avec tests. Lot 1 de l'épic #39 : pré-flight du statut upstream, résultat
terminal unique protégé par bouclier anyio, drain borné `SHUTDOWN_BACKGROUND_FLUSH_SECONDS`.
Lot 2 : attestation GGUF fail-closed à chaque transition `LOADING` (SEC-ART-001) et
hachage hors event loop avec single-flight et cache attesté (CLU-002) — module partagé
`gateway/integrity.py`, utilisé par le gateway et le node agent.
Lot 3 : registre et configuration stricts (REG-001, REG-002, CFG-001) — types YAML
et schémas admin identiques, `vision` exige `mmproj` + `mmproj_sha256`, invariants
croisés de configuration refusés au démarrage (gateway et node agent).
Lot 4 : protocole cluster identifié (CLU-001, CLU-003, CLU-005) — `deployment_digest`
et `generation_id` obligatoires sur le fil, `operation_id` avec deadline négociée et
polling `GET /agent/operations/{id}`, unload non confirmé exposé 503 avec état
`unload_uncertain`. Gateway et node agent doivent être déployés ensemble.
| `CLU-003` ✅ | P0 | L’idempotence du node agent dépend seulement de `model.id` | Une nouvelle définition peut continuer à servir une ancienne génération | `deployment_digest` et `generation_id` obligatoires |
| `CLU-005` ✅ | P0 | Le timeout cluster fixe est inférieur aux chargements de certains modèles | L’orchestrateur abandonne alors que l’agent continue, créant des doublons | `operation_id`, progression et deadline négociée |
| `CFG-001` ✅ | P0 | VRAM, ports, quotas et timeouts peuvent prendre des valeurs incohérentes | Échecs tardifs et interprétation accidentelle d’un quota négatif | Validation de bornes et invariants croisés au démarrage |
| `SEC-006` | P0 production | Le data-plane cluster reconstruit des URLs HTTP | Sur un réseau partagé ou non maîtrisé, prompts et secret interne peuvent transiter en clair | En développement, HTTP autorisé uniquement sur un LAN privé avec firewall limité à l'orchestrateur et avertissement explicite ; en production, profil fail-closed sans data-plane chiffré (proxy HTTPS, mTLS ou WireGuard). Aujourd'hui `install-agent.sh` ne crée les règles de firewall que si `--orchestrator-cidr` est fourni et qu'ufw est actif (sinon un simple avertissement) : l'hypothèse « LAN filtré » n'est donc pas appliquée |
| `TST-004` | P0 | La recette sur vrai runtime/GPU/GGUF/nginx n’est pas archivée ; le parcours `install.sh` → `evaruntime setup` n’a tourné que contre des faux (`nvidia-smi`, archives, gateway) | Le chemin installé jusqu’au premier token reste une hypothèse | Rapport reproductible signé par environnement, dont l’installation en une commande sur Ubuntu 24.04 + NVIDIA et sur Mac Apple Silicon |
| `TST-005` | P0 | Les tests cluster utilisent surtout des fakes in-process | Les sockets, délais, streams, pannes et processus réels ne sont pas prouvés | E2E avec vrais agents/processus et injections de panne |
| `REG-001` ✅ | P1 | Le parseur YAML accepte des types invalides ou trop permissifs | Le contrat YAML diffère du contrat admin | Schémas stricts et erreurs identiques |
| `REG-002` ✅ | P1 | `vision` n’exige pas structurellement un projector | Une configuration apparemment valide échoue à la première image | `vision` exige `mmproj` et son intégrité |
| `PORT-001` | P1 | Les ports occupés sont détectés mais restent réallouables | Échecs répétés et réutilisation d’un port orphelin | États `available/owned/quarantined` |
| `GPU-002` ✅ | P1 | La sonde VRAM agrège tous les GPU de l’hôte | Une charge hors `CUDA_VISIBLE_DEVICES` fausse la capacité EVA | Mesure par UUID et périmètre configuré |
| `OBS-001` | P1 | La latence persistée exclut queue et cold start | Les SLO et rapports sont optimistes | `total_ms`, `queue_ms`, `load_ms`, `backend_ms` séparés |
| `OBS-002` | P1 | `usage_log` ne compte pas tous les résultats terminaux | Le taux d’erreur paraît meilleur qu’il ne l’est | Un outcome par requête, indépendant de la facturation |
| `QUOTA-001` | P1 | Le quota est lu puis crédité après coup | Des requêtes concurrentes peuvent dépasser la limite | Réservation atomique, remboursement/ajustement documenté |
| `API-001` | P1 | Le champ `stream` n’est pas strictement booléen | `"false"` peut sélectionner le chemin SSE | Booléen uniquement, erreur 400 avant chargement |
| `API-002` | P1 | `stream_options` du client est écrasé | Incompatibilité avec certains SDK OpenAI | Fusion contrôlée et tests de compatibilité |
| `PERF-002` | P1 | Des métriques `*_total` sont des fenêtres glissantes | Elles peuvent diminuer, ce qui viole Prometheus | Counters monotones ou renommage en gauges 24 h |
| `PERF-008` | P2 | Le nettoyage du rate limiter n’est pas planifié | Accumulation possible d’identités inactives | Tâche périodique bornée et testée |

`SEC-006` ne doit pas compliquer ni bloquer l'installation locale, qui reste le
mode par défaut. Un cluster de développement peut fonctionner sur un LAN privé
si les ports du data-plane sont filtrés pour n'accepter que l'orchestrateur et
si l'absence de chiffrement est signalée clairement. L'exigence fail-closed
s'applique au profil de production, avant toute qualification du cluster comme
apte à transporter des prompts sensibles.

Première tranche de l'épic #40 : `GPU-002` est corrigé. La sonde partagée
conserve l'UUID de chaque GPU, respecte l'ordre et le périmètre de
`CUDA_VISIBLE_DEVICES`, publie un état explicite lorsque la mesure est
indisponible et refuse d'assimiler une instance MIG à son GPU parent. Le
gateway local et les node-agents utilisent le même contrat ; les métriques
protégées restent bornées aux GPU visibles et la VRAM physique libre borne
l'admission lorsqu'une mesure valide existe, avec repli non bloquant sur la
configuration dans les environnements sans `nvidia-smi`.

Les issues GitHub historiques déjà ouvertes sont à conserver :

- [#30 — Gérer la priorité CPU des processus llama-server](https://github.com/Tutanka01/EVARuntime/issues/30) ;
- [#32 — Purger les identités éphémères de smoke test](https://github.com/Tutanka01/EVARuntime/issues/32).

### Backlog déjà identifié dans l’ancien tracker

Ces éléments viennent de l’ancien tracker, retiré du dépôt et consultable par
`git log -- codex-analyse.md`. Ils restent dans la
roadmap, mais doivent être traités comme des sous-tâches d’une epic plutôt que
comme une nouvelle forêt d’issues :

| Référence | Sujet | Epic cible |
|---|---|---|
| `COR-003` | Formaliser une lease atomique entre admission, pin et réponse | Reliability |
| `COR-008` | Enveloppe d’erreur OpenAI stable sur tous les chemins | Reliability |
| `COR-010` | Révocation par préfixe sans interprétation wildcard SQL | Reliability |
| `COR-012` | Réservation atomique des quotas | Reliability |
| `COR-018` | Ne pas annoncer READY pour un modèle d’un nœud offline/stale — `status()`, `health` et `is_model_loaded()` partagent désormais le même filtre (nœud online, modèle non suspect) et un nœud n'est `online` qu'après son premier health réussi. Reste la fenêtre avant le seuil offline (`CLUSTER_HEALTH_FAILURES_TO_OFFLINE` × `CLUSTER_HEALTH_INTERVAL`), atténuée par les signalements d'échec backend | Cluster |
| `COR-019` ✅ | Queue d’admission cohérente en mode cluster — livrée le 12 décembre 2026 : un placement refusé pour la seule capacité attend comme en local (mêmes réglages `CAPACITY_QUEUE_*`, mêmes exceptions, 503 + `Retry-After`) ; un échec de chargement sur tous les nœuds reste un échec franc, sans `Retry-After` | Cluster |
| `PERF-002` | Corriger la sémantique des Counters 24 h | Observabilité |
| `PERF-003` | Benchmarker les performances SQLite WAL et la rétention | Observabilité |
| `PERF-004` | Contrat tools/reasoning/streaming entre client et backend | Runtime abstraction |
| `PERF-005` | Déporter les mutations admin longues en jobs asynchrones | Lifecycle |
| `PERF-006` | Profiler le temps de chargement et le pic VRAM par modèle | Cold starts |
| `PERF-007` | Documenter et tester les limites réseau/NAT du cluster | Cluster |
| `PERF-008` | Planifier le nettoyage des entrées rate limiter obsolètes | Reliability |
| `SEC-005` | Manifeste d’intégrité et provenance pour tous les artefacts | Reliability |
| `SEC-006` | Protection du data-plane cluster | Cluster |
| `SEC-007` | SBOM, provenance des releases et runtime immuable | Lifecycle |
| `TST-002` | Seuil de couverture et mutation testing ciblé | Reliability |
| `TST-003` | Tests CLI et lifespan/shutdown | Lifecycle |
| `TST-004` | Petit GGUF et vrai runtime sur matériel de staging | Preuve terrain |
| `TST-005` | E2E cluster avec vrais sockets/processus | Cluster |
| `OPS-001` | Profils matériels officiellement supportés | GPU/énergie |
| `OPS-002` | Exercice de restauration off-host et rétention des backups | Lifecycle |
| `OPS-003` | Releases immuables et rollback vérifiable | Lifecycle |
| `OPS-004` ✅ | Request ID propagé (réponse, journal d'accès, `usage_log`, backend) | Observabilité |

`OPS-004` est livré avec une réserve explicite : l'identifiant de requête
n'est **pas** ajouté aux labels Prometheus, contrairement à ce que suggérait
l'intitulé « corrélé aux métriques ». Un label par requête est une cardinalité
non bornée, et Prometheus n'est pas un journal. La corrélation passe par
l'en-tête `X-Request-Id`, le journal d'accès et `usage_log.request_id` ; voir
`docs/observability.md` § 6.

Le contrat OpenAPI est désormais versionné dans `docs/openapi.json` et
comparé en CI : une route, un champ ou une enveloppe d'erreur ne peuvent plus
changer sans que le diff du contrat apparaisse dans la revue.

### Compléments cluster à ne pas perdre

Le cluster doit aussi rendre opérables les capacités actuellement seulement
présentes dans les modèles de données ou dans les tests :

- ✅ `draining` pour préparer la maintenance d’un nœud (`nodes.yaml`, routes
  `/admin/cluster/nodes/{id}/drain`, console) ;
- drain d’un modèle cohérent avec le mode local ;
- distinction entre panne de nœud, artefact absent, incompatibilité et manque
  de capacité ;
- inventaire des artefacts présents par digest avant placement ;
- plusieurs réplicas et routage selon charge, queue et cache ;
- epoch/lease/fencing contre le split-brain ;
- ✅ négociation de version du protocole agent : `NODE_PROTOCOL_VERSION`
  annoncé par l'agent, égalité stricte ; un agent d'un autre protocole est mis
  hors service sans être compté offline. Pas de liste de capabilities (inutile
  tant que gateway et agents se déploient ensemble, agents d'abord) ;
- agrégation des métriques par `(node, deployment, model)` sans écrasement ;
- ✅ câblage réel de `pin_to_node` (champ du registre, hors digest de
  déploiement).

### Audit performance et qualité du 23 novembre 2026

Un audit de lecture, mesuré sur une base de test puis corrigé dans la foulée,
a porté sur le chemin chaud, le mode cluster, l'outillage bootstrap/admin et
les arbres de déploiement. Chaque correctif a son test de régression, et
chaque lot a été relu par un relecteur indépendant de celui qui l'a écrit.

Corrigé :

- **Cluster.** `CLU-001` était marqué corrigé à tort sur deux points :
  `unload_uncertain` n'avait aucune sortie quand le nœud confirmait le modèle
  encore prêt, et l'unload admin d'une copie sans placement ne déchargeait
  rien tout en annonçant la VRAM libérée. Les deux le sont désormais. Sont
  aussi corrigés : pins perdus lors d'un re-placement ou d'un heartbeat
  périmé (un modèle en plein stream pouvait être évincé), VRAM et ports
  comptés deux fois pendant et après un chargement, échec propre à un modèle
  compté comme panne de nœud, réservations de chargement jamais purgées,
  opération d'agent périmée annoncée prête sur un port réattribué, drapeau
  `evicting` bloqué après annulation, budget de temps d'unload
  (`CLUSTER_UNLOAD_TIMEOUT`). Le fake des tests implémente maintenant le
  protocole d'opérations : la suite passe par le chemin de production, et les
  chemins de chargement hérités sont supprimés.
- **Chemin chaud.** Réglages SQLite de session appliqués à toutes les
  connexions (`synchronous=NORMAL` ne l'était qu'à la migration), connexions
  longues par rôle pour l'authentification, le quota et les écritures, index
  couvrant pour le quota (migration 3), `last_used` écrit au plus une fois par
  clé et par minute, statistiques du dashboard bornées à 7 jours, un événement
  SSE relayé en une seule écriture, annulation de la requête amont quand le
  client d'une requête non streamée se déconnecte (ligne d'usage 499), JSON
  volumineux traité par tranches pour ne plus figer les autres flux, sonde de
  santé progressive au chargement, `report_backend_failure` réservé aux
  backends réellement injoignables.
- **Bootstrap et admin.** `bootstrap-apply` valide le registre avec
  `ALLOWED_MODEL_DIRS` du service (absolu, non vide) au lieu de
  `--models-dir` seul ; client HTTP de la recette qui garde le statut d'une
  réponse non JSON ; éditeur de `models.yaml` sans repli de ligne, qui remplace
  les valeurs multi-lignes en entier et refuse toute retouche qui perdrait un
  commentaire ; reprise automatique d'un rollback bootstrap refusé ; `fsync`
  avant le renommage d'un GGUF téléchargé et un seul hachage par exécution ;
  purge des sauvegardes du registre ordonnée par date ; validation de chemin
  qui échoue fermée quand la résolution lève.
- **Admission VRAM mesurée.** Défaut trouvé en production le jour du
  déploiement, introduit avec l'admission par UUID : la VRAM libre mesurée
  n'était rafraîchie que toutes les 60 s. Après l'éviction d'un modèle, la
  mesure annonçait encore un GPU plein, la gateway évinçait d'autres modèles
  sans nécessité puis faisait attendre la requête tout le timeout de la queue
  (120 s) avant un `503`. La gateway re-sonde désormais dès que seule la
  mesure bloque, et à intervalle court tant que le GPU reste occupé.
- **Déploiement et GPU.** `smoke_test.sh` et `llm-gateway-backup.sh` n'existent
  plus que dans `deploy/` ; `doctor`, l'inventaire bootstrap et l'attestation
  de calibration utilisent le résolveur `CUDA_VISIBLE_DEVICES` de la sonde
  d'exécution, donc rendent le même verdict.

Reste ouvert, constaté pendant ce travail :

| ID | Priorité | Constat | Conséquence | Acceptation minimale |
|---|:---:|---|---|---|
| `OPS-013` | P1 | Toute migration de schéma, même un simple index comme la migration 3, rend fatal le rollback automatique de code d'`update.sh` : l'ancien code refuse une base plus récente que lui | Une recette en échec après mise à jour laisse le service arrêté jusqu'à restauration manuelle de la sauvegarde `.pre-migration` | Rollback qui restaure aussi la base, ou migrations rétro-compatibles déclarées comme telles et tolérées par l'ancien code |
| `PERF-009` | P2 | Le traitement JSON par tranches ne découpe que les tableaux de premier niveau. Le relais sans réencodage est livré (12 décembre 2026) : reste le décodage, toujours nécessaire pour lire `usage` | Une réponse d'embeddings sans pooling de 5,4 Mo fige encore la boucle pendant son décodage (environ la moitié des 58 ms) | Découpage des tableaux imbriqués au décodage, ou lecture de `usage` sans décodage complet |
| `PERF-010` | P2 | Les gains SQLite sont mesurés sur macOS, sans `fsync` réel | Le gain de `synchronous=NORMAL` sur Linux n'est pas chiffré | Mesure sur le matériel de staging (à joindre à `TST-004`) |
| `CLU-006` | P2 | Une opération d'agent encore en attestation, donc sans manager, survit à un `unload-all` et peut charger son modèle ensuite | Modèle rechargé après un déchargement global ; l'inventaire le réadopte | `unload-all` annule aussi les opérations sans manager |
| `GPU-003` | P3 | Un identifiant MIG n'est pas confronté à `nvidia-smi -L` ; `production.py::read_vram` garde sa propre analyse de `nvidia-smi` | Une faute de frappe dans un UUID MIG n'est qu'un avertissement de `doctor` | Vérification des UUID MIG, dernière analyse dupliquée supprimée |
| `TST-008` | P2 | `ruff` ne vérifie que E et F ; ni typage ni couverture en CI ; la suite gateway attend plus qu'elle ne calcule | 77 `except` trop larges et 59 fonctions trop complexes ne sont pas surveillés | Règles `B`, `ASYNC` et `RUF006` activées par paliers ; décision sur un vérificateur de types et sur `pytest-xdist` (dépendances à verrouiller) |
| `COR-031` | P3 | `_build_applier_config` (plus de 300 lignes, 28 paramètres) vit dans le module CLI ; `bootstrap_sync_model` porte trois machines d'état | Logique de câblage difficile à tester sans Typer | Câblage déplacé dans `bootstrap/production.py`, handler découpé |

`OBS-002` reste ouvert, mais plus réduit : le chemin non streamé écrit
désormais une ligne d'usage (zéro token) quand le backend répond 502 ou 504
(12 décembre 2026).

### Audit du mode cluster du 12 décembre 2026

Audit de lecture du mode cluster (orchestrateur et node-agent), corrigé dans la
foulée ; chaque correctif a son test de régression. Comportement décrit dans
[`docs/architecture.md`](docs/architecture.md) (« Durcissement de
l'orchestrateur » et « Durcissement du node-agent »).

Corrigé :

- **Placement et routes.** Un chargement resté en suspens ne prend plus la
  route d'une copie saine (adopté comme doublon évictable), un chargement repris
  puis échoué est mémorisé, un nœud occupé est attendu 1 s puis contourné (attente
  bornée, 503 générique sans alternative), une URL `llama-server` réattribuée
  invalide l'ancienne entrée, `is_model_loaded()` suit le filtre de `status()`.
- **Unload.** `unload` répond 409 pendant un chargement en attente (l'agent
  refuse aussi), sans `unload_uncertain` ni VRAM libérée ; `unload-all` ne laisse
  plus son drapeau levé et un 4xx d'agent ne compte plus vers l'état offline.
- **Santé.** Un nœud n'est `online` qu'après son premier health ; le heartbeat
  n'attend plus l'`operation_lock` (réconciliation différée puis rejouée) ; le
  polling d'un chargement tolère 5 statuts transitoires.
- **Observabilité et usage.** Doublons exposés `model@node`, échantillons non
  finis ignorés ; une ligne `usage_log` pour un 502/504 non streamé.
- **`nodes.yaml` strict** (clés, userinfo/query/fragment, port, doublons).
- **Node-agent.** Authentification avant lecture du corps (1 MiB, 413, un seul
  `Authorization`, plus de 422 non authentifié), ports en FIFO, renvoi d'un load
  rattaché au chargement actif, crash détecté sans attendre le watchdog,
  avertissement d'expiration du certificat dans le préflight.

Constaté pendant ce travail, puis corrigé le même jour (section suivante).
`COR-018`, `SEC-006` et `SEC-018` restent ouverts (lignes plus haut) :

| ID | Priorité | Constat | Conséquence | Acceptation minimale |
|---|:---:|---|---|---|
| `CLU-007` ✅ | P1 | Un nœud qui disparaît sans RST laisse les requêtes pendues jusqu'au timeout de lecture de 600 s, modèle pinné ; un `llama-server` vivant mais bloqué n'est jamais détecté (le heartbeat ne sonde que le plan de contrôle) ; aucune nouvelle tentative sur une autre copie avant le premier octet | Clients bloqués dix minutes, modèle non évinçable pendant ce temps, panne partielle invisible | Sonde de santé du data-plane ou comptage des timeouts de lecture consécutifs, et une nouvelle tentative sur une autre copie tant qu'aucun octet n'a été envoyé. **Livré** : keepalive TCP (≈ 30 s), sonde `/health` du data-plane, une nouvelle tentative avant le premier octet |
| `SEC-022` ✅ | P2 | `ClusterLoadUncertainError` place l'identifiant du nœud et de l'opération dans le corps du 503 renvoyé aux clients `/v1` | Topologie interne visible d'un utilisateur ordinaire | Message client générique, détail au journal. **Livré** pour tous les 503 de chargement en cluster |
| `CLU-008` ✅ | P2 | L'idle unload n'existe pas en mode cluster : l'agent force `idle_unload_enabled=False` et `IDLE_TIMEOUT_SECONDS` de l'agent est une configuration morte | VRAM de modèles inactifs jamais libérée, réglage par modèle sans effet | Idle unload piloté par la gateway et respectueux des réglages par modèle ; configuration morte retirée. **Livré** |
| `SEC-023` ✅ | P2 | Aucun chemin de rotation d'`AGENT_SECRET` : secret unique et partagé, donc rotation = panne simultanée | Un secret divulgué ne peut être changé sans coupure | L'agent accepte le secret courant et le suivant, procédure documentée ; secrets par nœud ensuite. **Livré** : `AGENT_SECRET_NEXT` et preuve `preflight.py --check-health --use-next-secret` ; les secrets par nœud restent à faire |
| `OPS-032` ✅ | P2 | L'unité de l'agent a `OOMPolicy=stop` : un `llama-server` tué par le noyau arrête tous les modèles du nœud ; un préflight `ExecStartPre` en échec relance l'unité sans fin (`RestartSec=5s` sans `StartLimit` explicite ne rejoint jamais la limite par défaut) ; `update-agent.sh` arrête tous les modèles sans drain ni contrôle des requêtes actives | Une OOM isolée coupe tout le nœud, une erreur de configuration boucle en silence, une mise à jour interrompt des générations | Politique OOM par modèle ou justifiée, `StartLimit*` explicites, drain ou refus de mise à jour tant que des requêtes sont actives. **Livré** : `OOMPolicy=continue` justifié, `StartLimitIntervalSec=300`/`StartLimitBurst=10`, `update-agent.sh` attend la fin des générations (`--drain-timeout`, `--force`), non vérifié sur un hôte systemd réel |
| `CLU-009` ✅ | P2 | Un unload pendant un chargement est refusé (409) au lieu d'annuler le chargement | L'opérateur doit réessayer après plusieurs minutes pour désactiver ou modifier un modèle en cours de chargement | Annulation propre d'un chargement, ou unload mis en file derrière lui. **Livré** : `cancel_loading` côté agent, utilisé par l'unload admin |

### Durcissement cluster du 12 décembre 2026

Correctifs des constats ci-dessus et des compléments cluster, chacun avec ses
tests de régression ; comportement décrit dans
[`docs/architecture.md`](docs/architecture.md), [`docs/admin.md`](docs/admin.md)
et [`docs/deployment.md`](docs/deployment.md).

- **Data-plane.** Keepalive TCP sur le client d'inférence, sonde `/health` de
  chaque copie dans le heartbeat (`CLUSTER_DATA_PLANE_PROBE_TIMEOUT`,
  `CLUSTER_DATA_PLANE_FAILURES`), une nouvelle tentative sur un autre placement
  avant le premier octet, messages client génériques en cluster.
- **Cycle de vie.** Idle unload piloté par la gateway, queue d'admission
  cluster, drain opérable, `pin_to_node`, annulation d'un chargement par
  l'unload admin, garde de protocole (`NODE_PROTOCOL_VERSION = 2`).
- **Node-agent et déploiement.** Rotation d'`AGENT_SECRET`, unité durcie,
  mise à jour qui attend la fin des générations et échoue fermée si l'activité
  est inconnue, réglages idle morts retirés.
- **Console.** Drain/reprise d'un nœud, protocole incompatible signalé,
  `pin_to_node` éditable, file d'admission cluster affichée.

Trouvé et corrigé pendant la revue indépendante :

- **Python 3.11 (préexistant, CI de `dev` rouge depuis `85865fb`).**
  `asyncio.wait_for` y rend le résultat au lieu de lever `CancelledError`
  quand l'appelant est annulé au tour où l'attente se termine (corrigé en
  3.12). Debian 12 est concernée. Effets : polling de chargement cluster qui
  ignore l'annulation en gardant ses locks, attente de capacité (locale et
  cluster) qui évince et charge pour un client parti, annulation CLU-009
  perdue côté agent. Tout le code produit passe par `gateway/aio_compat.wait_for` ;
  un garde AST interdit `asyncio.wait_for` ailleurs.
- **Pin de garde du stream (préexistant).** Le délai de 30 s du pin de garde
  courait pendant le pré-flight : des en-têtes amont lents (file de slots,
  prefill) faisaient tomber le pin d'une copie en plein travail.
- **Digest de déploiement.** `idle_timeout_seconds`, lu par la seule gateway,
  sort du digest comme `pin_to_node` : le modifier ne recharge plus la copie.
- **Node-agent.** Un nettoyage de chargement n'est plus jamais réinterrompu
  (un `llama-server` qui ignore SIGTERM restait vivant, port rendu) ; la garde
  de mise à jour ne passe plus sur un 401 ou une erreur TLS.

Notes de mise à jour :

- mettre à jour les node-agents **avant** la gateway : une gateway à jour met
  hors service un agent qui annonce un autre protocole ;
- une copie dont le modèle définit `idle_timeout_seconds` est vue une fois
  comme une ancienne génération et rechargée après la mise à jour ;
- la première mise à jour d'un agent vers cette version exécute l'ancien
  `update-agent.sh` : faire `git pull` d'abord pour bénéficier de la garde.

Reste ouvert :

| ID | Priorité | Constat | Conséquence | Acceptation minimale |
|---|:---:|---|---|---|
| `CLU-010` | P2 | Le node-agent ne compte plus la VRAM d'un manager en cours d'arrêt (`UNLOADING`) | Pendant les 10 à 25 s d'un arrêt, un autre modèle peut être admis alors que l'ancien processus tient encore sa VRAM | Compter la VRAM d'un manager jusqu'à la récolte de son processus |
| `CLU-011` | P3 | Une requête déjà en cours sur un `llama-server` vivant mais bloqué n'est pas interrompue : la sonde ne fait que retirer la route | Le client attend jusqu'au timeout de lecture (600 s), copie pinnée | Interrompre les requêtes d'une copie déclarée morte, ou délai d'inactivité de stream |
| `CLU-012` | P3 | Pas de quarantaine après l'annulation admin d'un chargement | Une requête qui attendait déjà le verrou du modèle peut relancer le chargement juste après ; l'unload l'attend puis décharge | Quarantaine courte du modèle, ou annulation des attentes |

La politique systemd (`StartLimit*`, `OOMPolicy=continue`) et
`update-agent.sh` de bout en bout restent à vérifier sur un hôte Linux réel
(`TST-004`, `TST-005`).

### Installation en une commande (8 décembre 2026)

Livré (comportement décrit dans
[`docs/deployment.md`](docs/deployment.md#installation-en-une-commande-recommandée)
et [`docs/admin.md`](docs/admin.md#la-commande-evaruntime)) :

- **`install.sh` à la racine.** Script POSIX lancé par `curl … | sh`. Il
  vérifie les prérequis avant toute modification et propose d'installer ce qui
  manque. Il clone la référence demandée (`--ref`, défaut `main`) dans un
  checkout conservé, lance l'installeur de la plateforme, puis
  `evaruntime setup`. Relancé, il ne touche pas une installation complète et
  reprend une installation incomplète (configuration présente, commande
  `evaruntime` absente).
- **Commande `evaruntime` (alias `eva`).** Lanceur généré par l'installeur.
  - Sous Linux, il se relance via `sudo` ; les commandes qui ouvrent la base
    prennent l'identité `llmservice`.
  - Il pilote systemd ou launchd (`gateway/ops.py`) et lance `update`,
    `uninstall` et `smoke`.
  - `update.sh` le rafraîchit ; `uninstall.sh` (nouveau sous Linux) ne retire
    que ce qui lui appartient et conserve les données sauf `--purge` ; il ne
    supprime jamais le répertoire des modèles ni le runtime `llama.cpp`.
- **`evaruntime setup`.**
  - Runtime : `llama-server` officiel épinglé (`b13079`), taille et SHA-256
    vérifiés, sélection CUDA 13.5 / 12.8 / Metal / CPU selon le pilote, la
    compute capability et la glibc. `runtime build` compile le même tag ;
    `setup` le propose lui-même (`y`, ou `--yes`) quand aucun binaire officiel
    ne tourne sur l'hôte.
  - Modèle : le plus gros modèle du catalogue approuvé qui tient dans le budget.
    Dans un terminal, le catalogue est affiché avant la question ; la réponse
    est un numéro, un identifiant ou un dépôt Hugging Face, et une réponse
    refusée est redemandée.
  - Modèle hors catalogue : `setup --model` et `models pull` acceptent
    `org/nom[:quantisation]` (`gateway/bootstrap/hub.py`). Révision et SHA-256
    relevés au moment du choix puis imposés au téléchargement ; conversion GGUF
    de l'éditeur ou de `ggml-org` seulement, un tiers devant être désigné par
    l'opérateur ; licence des model cards, jamais tenue pour permissive si elle
    est inconnue. Dépôts rangés par sous-dossier (un dossier par quantisation,
    shards compris) : téléchargés depuis leur chemin, écrits à plat ; la
    quantisation se désigne aussi par son dossier (`:UD-Q4_K_XL`).
  - Téléchargements (runtime et modèle) : barre d'avancement (octets, débit,
    temps restant).
  - Proxy sortant : `DOWNLOAD_PROXY`, sinon le `https_proxy` de l'opérateur,
    par tunnel `CONNECT` (runtime, modèles, API Hugging Face) ; annoncé avant
    de servir. Un `https_proxy` suivi est posé en `DOWNLOAD_PROXY` pour le
    service, que systemd laisse sans le proxy de la VM : la console Hugging
    Face passe ainsi par le même chemin, et l'affiche.
  - Activation : premier token prouvé avant activation, par le protocole
    `bootstrap-sync` de `bootstrap-apply`.
  - Premier utilisateur et sa clé, affichée une seule fois.
  - `models list` et `models pull` donnent les mêmes garanties pour la suite.
  - Choix de la quantisation : l'en-tête GGUF est lu à distance (premiers Mo,
    jamais les poids) pour le coût du cache KV par token ; chaque quantisation
    reçoit sa mémoire estimée au contexte servi et son contexte max dans le
    budget, et la plus fidèle qui tient est conseillée (`hub.Sizing`).
- **Hugging Face depuis la console.** Modèles & Tuning → Hugging Face, ou
  `/admin/hub/*` (`gateway/hub_pull.py`) : même résolution, même épinglage et
  même téléchargeur que `models pull`, contexte choisi par l'opérateur, refus
  avant tout octet téléchargé (révision changée, budget, licence non acceptée),
  téléchargement de fond avec avancement, annulation et reprise, enregistrement
  `enabled: false`. La gateway n'écrit que dans `<modèles>/hub`, créé au nom du
  service par `install.sh` et `update.sh` ; `/models` reste en lecture seule
  pour lui. Décrit dans
  [`docs/admin.md`](docs/admin.md#télécharger-un-modèle-depuis-hugging-face).
- **Installeurs de plateforme.**
  - Le service est démarré en fin d'installation, sur un registre vide.
  - `TOTAL_VRAM_GB` est mesuré.
  - nginx devient opt-in (`--nginx`). Un vhost modifié localement n'est jamais
    écrasé, et un site invalide n'est jamais laissé actif.

Corrigé :

- `COR-032` — la CLI lisait `.env` dans le répertoire courant et ignorait en
  silence l'EnvironmentFile du service : quotas, base et chemins par défaut du
  code. `config.py` lit désormais `$EVARUNTIME_ENV_FILE`, et la CLI refuse un
  fichier absent ou illisible (code 2).
- `COR-033` — l'éditeur de registre produisait un YAML invalide en ajoutant une
  entrée à `models: []`, la forme même du registre neuf. Il rouvre désormais la
  clé avant d'ajouter l'entrée.
- `COR-034` — `setup` resélectionnait toujours le binaire officiel, même après
  un `runtime build` réussi : sur un hôte où ce binaire est refusé (glibc
  < 2.39, pilote < 570, Jetson), il s'arrêtait à l'étape runtime. Avec
  `--backend auto`, il garde désormais un `current` du tag épinglé qui passe
  encore les vérifications.
- `COR-035` — sur un GPU à mémoire unifiée (GB10 / DGX Spark, Lenovo PGX),
  `nvidia-smi` ne rapporte pas `memory.total` et l'inventaire de `setup`
  écartait le GPU : « aucun GPU NVIDIA détecté » sur un hôte dont le GPU
  fonctionne. Un GPU seul sans `memory.total` entre désormais dans le profil
  avec la RAM de l'hôte, et reçoit le binaire CUDA 13.5 arm64 (`doctor` et la
  sonde d'admission traitaient déjà ce cas).
- `COR-036` — sur GB10, le filtre seccomp de l'unité systemd (`~@resources`)
  tuait `llama-server` par `SIGSYS` dès qu'un slot passait à un autre prompt
  (appel `mbind`) : chaque second benchmark échouait, et ce déclencheur n'est
  pas propre au benchmark. `mbind` est désormais la seule exception
  réautorisée, gardée par `test_deploy_syscall_filter.py`. Un arrêt par signal
  est nommé dans le journal (`code -31, signal SIGSYS`), avec sa cause probable
  pour l'opérateur et l'admin.
- `OPS-015` — après `eva uninstall` sans `--purge`, la configuration conservée
  faisait répondre « déjà installé » à `install.sh`, alors que la commande
  `evaruntime` avait été retirée. Le script reconnaît désormais une installation
  inachevée (configuration sans commande `evaruntime`) et la reprend.
- macOS :
  - `TOTAL_VRAM_GB` valait la RAM totale. Il vaut désormais le plafond « wired »
    de Metal : `iogpu.wired_limit_mb`, sinon 65 % de la RAM.
  - `doctor-macos.sh` a les mêmes codes de sortie que `doctor`, et refuse
    `--json`, annoncé mais jamais implémenté.

Reste ouvert, constaté pendant ce travail (la preuve sur matériel réel est suivie
par `TST-004`, plus haut) :

| ID | Priorité | Constat | Conséquence | Acceptation minimale |
|---|:---:|---|---|---|
| `OPS-014` | P1 | Aucun tag de release : `install.sh` suit `main` par défaut et `--ref` n'a rien de stable à viser | Deux installations du même jour peuvent différer ; pas d'artefact signé à vérifier | Tags versionnés, `install.sh` servi depuis le tag, somme de contrôle publiée |
| `OPS-016` | P2 | macOS : `update.sh` ne fait ni `git pull` ni retour arrière ; il n'a pas de `--help`, donc `eva update --help` échoue | Une mise à jour ratée sur Mac se répare à la main | Parité avec le gate et le rollback de l'`update.sh` Linux |
| `OPS-017` | P2 | macOS : l'installeur exige encore `brew install llama.cpp` dans son aide et avertit s'il manque, et son `--dry-run` ne vérifie aucun prérequis | Message contradictoire avec `setup`, qui pose le runtime épinglé | Texte et avertissement retirés ; `--dry-run` qui contrôle les prérequis comme sous Linux |
| `OPS-018` | P2 | macOS : le budget prudent (65 % de la RAM, moins 4 Go et 10 %) ne correspond pas aux commentaires du catalogue (« Mac 16 Go » pour le 4B, « Mac 24 Go » pour gpt-oss, « Mac 36 Go » pour le 27B) | Un Mac 16 Go ne se voit proposer qu'un modèle de recette | Commentaires alignés sur la règle, ou budget mesuré (`recommendedMaxWorkingSetSize`) |
| `OPS-019` | P2 | Deux diagnostics : `doctor` (Python) sous Linux, `doctor-macos.sh` sous macOS. Le message de `evaruntime doctor` sur Mac annonce encore que le script accepte `--json`, qu'il refuse désormais | Vérifications et sorties divergentes selon la plateforme | Un seul `doctor`, avec sortie JSON sur les deux plateformes |
| `OPS-020` | P2 | La gateway n'écoute que sur `127.0.0.1` ; exposer le service passe par `install.sh --nginx` et des éditions manuelles du vhost | Mise en réseau moins guidée que l'installation | Commande dédiée (`eva expose`) : nom DNS, certificat, vhost, vérification |
| `OPS-021` | P3 | `setup` enregistre l'estimation mémoire du catalogue, sans calibration (seul `bootstrap-apply` calibre) | `vram_gb` approximatif pour l'admission | `eva models calibrate`, ou calibration intégrée à `setup` |
| `OPS-022` | P3 | Installation Linux en root seulement (pas de mode utilisateur) ; macOS en LaunchDaemon système, sous le compte de l'opérateur | `sudo` indispensable, y compris pour un essai | Mode sans privilèges (unité systemd utilisateur, LaunchAgent) |
| `OPS-023` | P3 | Pas d'installation hors ligne : il faut GitHub, PyPI, Hugging Face et un Python système | Hôtes isolés non couverts | Paquet autonome (Python embarqué, runtime et modèle) |
| `OPS-024` | P3 | Les noms système restent hérités : `llm-gateway.service`, `llmservice`, `/etc/llm-gateway`, `/opt/llm-gateway` | Deux vocabulaires (EVARuntime, llm-gateway) pour un même produit | Migration de noms avec reprise de l'existant, décidée par ADR |
| `OPS-025` | P2 | Modèle hors catalogue (`org/nom`) : pas de dépôt privé ni gated (aucun jeton envoyé), pas d'embeddings ; le projecteur multimodal (`mmproj`) n'est apparié que s'il est publié dans le même dépôt que les poids (vérifié sur son en-tête distant, préfixé du dépôt sur disque) ; un slot, et contexte fixé à 8 192 tokens par la CLI (la console le laisse choisir dans le budget) | Ces modèles se déclarent encore à la main ; un gros modèle est servi avec un contexte court | Jeton limité à l'hôte du Hub pour les dépôts privés, projecteur pris dans un dépôt voisin, contexte choisi selon le budget |
| `OPS-026` | P2 | Modèle hors catalogue : révision et SHA-256 épinglés au premier usage, sans revue ; une republication en amont sous le même nom de fichier est refusée comme « fichier divergent », sans commande de mise à jour | L'intégrité protège le transport, pas la provenance ; mettre à jour un modèle demande de déplacer le fichier à la main | Révision conservée dans le manifeste et réutilisée, `eva models update` explicite |
| `OPS-027` ✅ | P2 | GPU à mémoire unifiée (GB10, Jetson) : `install.sh` dérive désormais `TOTAL_VRAM_GB` de la RAM hôte (80 % via `deploy_gpu_unified_vram_budget`) au lieu de plafonner à `48.0`, et le build CUDA active `-DGGML_CUDA_FA_ALL_QUANTS=ON` | Résolu | Vérifié par tests unitaires (`test_model_registry_tuning.py`, `test_deploy_trees_parity.py`) |
| `OPS-028` | P2 | Proxy sortant : HTTP sans identifiants seulement ; `bootstrap-apply` l'ignore ; `install.sh` lancé par `sudo` perd `https_proxy` (clone Git, puis `setup`) si `sudoers` ne le conserve pas ; une installation antérieure à l'écriture automatique de `DOWNLOAD_PROXY` laisse la console Hugging Face en direct jusqu'au prochain `setup`/`models pull` (ou une saisie à la main) | Proxy authentifié non couvert ; premier lancement par un compte non root à préparer à la main | Identifiants lus hors URL et jamais journalisés, même réglage pour `bootstrap-apply`, proxy transmis par `install.sh` |
| `OPS-029` | P2 | Presets de tuning : `mtp` est proposé dès que l'en-tête GGUF déclare une tête MTP (`nextn_predict_layers` ou tenseurs `mtp`), sans vérifier que le llama-server épinglé sait l'exécuter pour cette architecture ; `jinja: false` ne désactive pas Jinja (actif par défaut côté llama-server). Les flags émis, eux, sont vérifiés contre le binaire épinglé (`test_llama_server_flags_pinned.py`) | Un preset MTP sur une architecture non prise en charge fait échouer le chargement (« failed to create MTP context ») | Preset MTP validé sur un vrai GGUF MTP par architecture, ou repli sur `ngram-mod` ; `jinja` à trois états si la désactivation devient nécessaire |
| `OPS-030` | P3 | Console Hugging Face : pas de recette du premier token (le modèle est enregistré désactivé, activé à la main) ; estimation KV conservatrice pour la fenêtre glissante (Gemma 3) et l'attention hybride, comptées comme un cache plein ; historique des jobs en mémoire, perdu au redémarrage (le partiel, lui, reste) | Un modèle peut être activé sans preuve ; une quantisation qui tiendrait peut être annoncée « ne tient pas » | Recette du premier token lancée par la gateway avant activation ; KV par couche selon le motif SWA de l'architecture |
| `OPS-031` ✅ | P3 | llama-server impossible à lancer (binaire absent ou non exécutable) : l'`OSError` de `create_subprocess_exec` sortait brute, en 500 sur `POST /admin/models/{id}/load` et `/v1`, et même en 403 « modèle désactivé » pour un binaire non exécutable (`PermissionError`). Elle devient un `ModelLoadError` : 503, message client générique, diagnostic admin qui renvoie vers `LLAMA_SERVER_BIN` sans chemin | Résolu | `test_load_spawn_failure.py` |

### Conseiller de configuration par modèle (11 décembre 2026)

Constat de départ : les réglages restaient des profils statiques (`tuning.py`),
la console ne proposait ni draft compatible ni technique d'accélération, et
plusieurs métriques affichaient « — » sans explication. Livré (comportement
décrit dans [`docs/architecture.md`](docs/architecture.md#conseiller-de-configuration-advisor)
et [`docs/admin.md`](docs/admin.md#diagnostic-et-conseils-par-modèle)) :

- **Diagnostic par modèle** (`GET /admin/models/{id}/advice`, espace de travail
  `#/models/<id>` de la console). Il croise l'en-tête GGUF, la configuration,
  le relevé du dernier chargement, les métriques live et le trafic des 7
  derniers jours. Chaque constat porte une sévérité, une confiance (mesuré,
  calculé, heuristique) et, s'il y a lieu, le diff exact à appliquer, avec son
  effet mémoire recalculé. Exemples : contexte découpé par slot alors que le
  trafic dépasse la part d'un slot, `vram_gb` sous-déclaré, cache KV `q8_0`,
  échantillonnage qui écrase celui de l'éditeur, draft incompatible (bloquant).
- **Mémoire mesurée.** Le journal de chargement de llama-server est relevé
  buffer par buffer et par périphérique (`load_report.py`). L'empreinte affichée
  dit, poste par poste, ce qui est mesuré, calculé ou estimé.
- **Drafts vérifiés avant téléchargement.** La règle de compatibilité de
  llama.cpp est appliquée aux en-têtes GGUF : fichiers locaux, et dépôts
  d'éditeurs sur Hugging Face, dont l'en-tête est lu à distance. Un pull
  `purpose: "draft"` range le fichier sans l'enregistrer comme modèle.
  `draft_cache_type_k/v` (`--spec-draft-type-k/-v`) quantise le cache du draft,
  dimensionné au contexte de la cible et en f16 par défaut.
- **Métriques au nom du runtime épinglé** (`llama_metrics.py`). Débit en
  cluster, taux d'acceptation du draft et occupation lisaient des séries que
  b13079 ne publie plus, et restaient vides. L'occupation KV est remplacée par
  les slots occupés par passe, la plus longue séquence et le cache de prompt ;
  trois jauges Prometheus en plus.

- **Performance mesurée, plus seulement conseillée** (ADV-002, ADV-003 ; détails
  dans [`docs/admin.md`](docs/admin.md#mesure-de-performance-et-labo) et
  [`docs/architecture.md`](docs/architecture.md#mesure-de-performance-et-labo-perf_workload-perf_lab)).
  Le constat « Pas encore de mesure réelle » proposait « Charger pour mesurer »,
  qui ne lançait aucune mesure de vitesse et restait sans effet sur un modèle
  déjà chargé. Désormais :
  - une charge déterministe commune (`perf_workload.py`) : échauffement,
    génération répétée avec dispersion, prompts de taille exacte dont la
    médiane du trafic, concurrence sur tous les slots, interférence comptée ;
  - le benchmark 1-clic l'utilise sans couper le service, depuis la carte
    *Performance* de l'espace de travail ou l'action *Mesurer maintenant* ;
  - un labo (`perf_lab.py`) réserve le modèle (clients en 503 + `Retry-After`,
    drain sans interruption sauf `force`), mesure la configuration actuelle
    contre des variantes jamais écrites au registre, et juge au-delà du bruit
    mesuré : A/B depuis chaque conseil de vitesse, auto-tune par coordonnées
    (speculative, experts MoE, cache KV, Flash Attention, batch, threads,
    slots) avec une recommandation à appliquer ;
  - benchmarks, expériences et relevés mémoire persistés (migration SQLite 4).

- **Incidents qui survivent à l'incident** (détails dans
  [`docs/admin.md`](docs/admin.md#journal-des-incidents-dun-modèle)). Le
  diagnostic d'un échec de chargement ne vivait que dans un toast de 5 s, celui
  d'un crash sur une instance détruite aussitôt. Désormais :
  - journal par modèle (migration SQLite 5) : chargements, échecs avec leur
    diagnostic assaini, crashs avec code de sortie et cause probable, évictions,
    déchargements d'inactivité, changements de configuration, avec leur origine
    (console, requête `/v1`, benchmark, labo, watchdog) ;
  - carte *Incidents récents* et badge persistant dans la liste des modèles
    jusqu'à acquittement ; notifications d'erreur qui restent affichées jusqu'à
    fermeture, avec un bouton *Copier* ;
  - compteurs Prometheus `eva_model_load_failures_total`,
    `eva_model_crashes_total`, `eva_model_evictions_total` ;
  - règles `stability.*` du diagnostic : crashs répétés (cause d'après le
    signal), échecs de chargement répétés, évictions LRU répétées.

- **Mesure plus difficile à tromper** (détails dans
  [`docs/architecture.md`](docs/architecture.md#mesure-de-performance-et-labo-perf_workload-perf_lab)).
  Le labo comparait chaque variante à une référence mesurée une seule fois, en
  début de série : une dérive thermique passait pour un gain ou une perte.
  Désormais :
  - la configuration actuelle est remesurée en fin de série (essai *contrôle*) ;
    la dérive constatée élargit le seuil de décision et retire une
    recommandation qu'elle suffit à expliquer ;
  - un verdict trop proche du seuil déclenche une seconde passe, mise en commun ;
  - garde de fidélité : chaque variante régénère des prompts synthétiques en
    décodage glouton ; au-delà du bruit de la référence, elle est marquée
    « réponses modifiées » et l'auto-tune ne la retient pas ;
  - scénario de conversation à cache de prompt actif : une variante qui casse
    la réutilisation du préfixe est signalée, et écartée par l'auto-tune ;
  - objectif « latence » pondéré par la part du prompt réellement servie par le
    cache dans le trafic ; concurrence de mesure prise au p95 du trafic.
- **Forme du trafic par requête** (migration SQLite 6, ADV-006). `usage_log`
  garde quatre nombres de plus par requête, lus dans les `timings` de
  llama-server : tokens servis par le cache de prompt, durée du prompt, durée de
  génération, délai du premier token. Aucun contenu. Le conseiller en tire le
  taux de cache, l'attente réelle d'un slot et une concurrence qui ne compte
  plus l'attente. Nouveaux constats : `throughput.prompt_cache_low` (prompts
  longs presque entièrement recalculés) et `measurement.config_change` (vitesse,
  attente et erreurs comparées avant et après le dernier changement de
  configuration). `throughput.slots` ne se déclenche plus sur un pic reconstruit
  quand personne n'attend.
- **Mémoire et speculative** :
  - `llama_params.cache_ram_mib` (`--cache-ram`) : le cache de prompt de
    llama-server (8192 Mio par défaut, en RAM de l'hôte) n'était ni réglable ni
    affiché. Il apparaît dans l'empreinte, hors budget VRAM, et le constat
    `memory.prompt_cache_ram` le borne sur une machine à mémoire unifiée ;
  - `context.reduced_at_load` : contexte réellement alloué inférieur au
    contexte demandé ;
  - `speculative.type` accepte `eagle3` et `dflash` ; le conseil de draft
    s'appuie sur le seuil de rentabilité (taux d'acceptation, coût relatif du
    draft) au lieu d'un seuil fixe ; la promesse de gain non mesurée de
    `tuning.py` est retirée.

- **Optimisation qui tourne seule, sans jamais écrire** (détails dans
  [`docs/admin.md`](docs/admin.md#mesure-de-performance-et-labo)) :
  - auto-tune planifié (`AUTOTUNE_SCHEDULE_*`, désactivé par défaut,
    `perf_scheduler.py`) : lancé quand la gateway est inactive, à une heure
    creuse d'après le trafic des 7 derniers jours, sur le modèle mesuré le moins
    récemment. Il cède dès qu'un client demande le modèle (ce client reçoit une
    fois 503 + `Retry-After`). La recommandation reste à appliquer à la main ;
  - `idle_timeout_seconds` par modèle (0 = jamais déchargé pour inactivité), et
    deux constats tirés du journal : `stability.idle_thrash` (déchargements
    d'inactivité suivis d'un retour à froid) et
    `context.oversized_under_pressure` (contexte au moins deux fois plus grand
    que la plus grosse requête, sur un modèle évincé à répétition) ;
  - fiches de configuration mesurées (`config_cards.py`) : export JSON d'une
    configuration et de ses mesures, sans chemin, identifiant de modèle ni
    identité de l'hôte ; une fiche importée n'est qu'une variante A/B à mesurer
    localement.

Reste ouvert :

| ID | Priorité | Constat | Conséquence | Acceptation minimale |
|---|:---:|---|---|---|
| `ADV-001` | P2 | Conseiller en mode local seulement (501 en cluster) : le relevé de chargement et l'inventaire des fichiers ne remontent pas des node agents | Pas de diagnostic pour les modèles placés sur des nœuds | Relevé et inventaire exposés par le node agent, même réponse qu'en local |
| `ADV-011` | P3 | Journal des événements en cluster : seuls les chargements vus par la gateway sont journalisés ; crashs, évictions et inactivité sur un nœud restent dans les journaux du node-agent | Un modèle placé sur un nœud qui crashe n'a ni badge ni constat `stability.*` | Événements du node-agent remontés par le protocole de nœud et journalisés par la gateway |
| `ADV-012` | P3 | Le taux d'acceptation du draft est lu à l'instant du diagnostic et repart de zéro à chaque redémarrage de llama-server. L'attente de slot, elle, est désormais enregistrée par requête (migration 6) | Une baisse d'acceptation passée n'apparaît pas dans le diagnostic | Taux d'acceptation échantillonné et gardé sur une fenêtre glissante |
| `ADV-002` ✅ | P2 | Relevé de chargement gardé en mémoire, perdu à chaque redémarrage | Résolu : table `load_reports`, réhydratée au démarrage | `test_perf_api.py` |
| `ADV-003` ✅ | P2 | Gains de vitesse non chiffrés : un conseil d'accélération renvoyait vers un benchmark manuel | Résolu : action `ab_test` sur chaque conseil de vitesse, labo A/B et auto-tune | `test_perf_lab.py`, `test_model_reservation.py` |
| `ADV-004` | P3 | Dépôts EAGLE-3/DFlash écrits en dur (`advisor/drafts.py`, vérifiés le 11 décembre 2026). Drafts classiques : la table des familles est complétée par une recherche Hub filtrée par éditeur et famille (`advisor/discovery.py`, `test_advisor_discovery.py`) | Une nouvelle tête EAGLE-3/DFlash n'est pas proposée tant que la table n'est pas mise à jour ; la découverte de drafts dépend des métadonnées de l'en-tête (`general.base_model.*`, `general.organization`, `general.basename`, `general.size_label`) et ne trouve rien pour un GGUF qui les omet | Revue de la table EAGLE-3/DFlash à chaque montée du pin llama.cpp |
| `ADV-005` | P3 | Trois modèles mémoire coexistent : `tuning.py` (profils), `hub_pull.py` (estimation avant téléchargement) et `advisor/memory.py` (le seul qui sait remplacer le calcul par la mesure) | Deux écrans peuvent annoncer des empreintes différentes pour une même configuration | Profils et estimation Hub calculés par `advisor/memory.py` |
| `ADV-006` ✅ | P3 | La concurrence était reconstruite à partir de la durée de bout en bout des requêtes, attente comprise | Résolu : durées de prompt et de génération enregistrées par requête (migration 6), attente de slot déduite, concurrence reconstruite sur l'intervalle actif | `test_advisor_usage.py`, `test_stream_proxy.py`, `test_non_stream_proxy.py` |
| `ADV-007` | P3 | Pas encore de conseil pour `--moe-cache-mib`, ni pour les checkpoints de contexte et le cache SWA complet | Ces réglages restent à connaître et à poser à la main | Règles dédiées, vérifiées contre le llama-server épinglé |
| `ADV-008` | P2 | Labo de performance et benchmark en mode local seulement (501 en cluster) : la réservation exclusive et les essais n'existent pas côté node agent | Pas de mesure ni d'auto-tune pour les modèles placés sur des nœuds | Réservation, chargement d'essai et charge de mesure exposés par le node agent, même contrat qu'en local |
| `ADV-009` | P3 | Charge synthétique : le gain des speculative n-gramme n'est pas reproduit (le texte synthétique ne se répète pas comme du code ou du RAG). La réutilisation de préfixe est mesurée par le scénario de conversation, et la garde de fidélité détecte une sortie modifiée sans juger sa qualité | `ngram-*` reste exclu de l'auto-tune et mesuré en A/B avec réserve ; une variante « réponses modifiées » n'est pas notée meilleure ou pire | Profil de répétition du trafic (sans contenu) rejoué par la charge ; évaluation de qualité optionnelle sur un jeu fourni par l'opérateur |
| `ADV-010` | P3 | Une expérience réserve le modèle pendant toute sa durée (503 + `Retry-After`). L'auto-tune planifié la place en heure creuse et cède au premier client ; une expérience manuelle garde le modèle jusqu'au bout | Le premier client d'une mesure planifiée attend un rechargement ; pas de mesure possible sur un modèle sollicité en continu | Essais sur un second port quand le budget VRAM le permet, le modèle en service restant chargé |
| `ADV-013` | P2 | Non exercé sur un vrai runtime : l'effet de `--cache-ram`, le lancement de `--spec-type draft-eagle3`/`draft-dflash`, le déterminisme de la passe de fidélité sur GPU et `cache_n` dans les `timings`. Tout est testé contre le faux serveur et contre la liste de drapeaux épinglée | Un écart du runtime réel n'apparaîtrait qu'en production (fidélité : plancher de bruit plus haut, donc garde moins sensible ; cache : champs vides, donc constats muets) | Campagne sur un hôte GPU et un hôte à mémoire unifiée, résultats consignés dans `docs/deployment.md` |
| `ADV-014` | P3 | Seuils du conseiller posés sans trafic réel : attente significative à 1 s (p95), baisse de 10 % après un changement de configuration, cache de prompt « bas » sous 20 %, tolérance de fidélité de 5 points | Faux positifs ou silences possibles sur un trafic atypique | Seuils revus sur les données du pilote terrain (jalon R1) |
| `ADV-015` | P3 | `--cache-reuse` (réutilisation par décalage du KV) n'est pas exposé au registre : il touche au durcissement du context shift | Les clients dont le préfixe change en tête de prompt recalculent tout | Revue de sécurité du décalage KV, puis réglage par modèle et règle dédiée |
| `ADV-016` | P3 | Le routage ignore le cache de prompt : pas d'affinité de slot par préfixe, pas de préchauffage du prompt système après un chargement, pas de sauvegarde de slot entre deux chargements | Après une éviction ou un redémarrage, chaque conversation recalcule tout son préfixe | RFC puis ADR : une sauvegarde de slot contient du contexte utilisateur (durée de conservation, cloisonnement par clé, effacement DEC-001) ; dépend de `SEC-021` |
| `ADV-017` | P3 | L'application d'une recommandation reste manuelle, y compris après un auto-tune planifié ; l'éviction LRU ne tient compte ni du coût de rechargement ni des heures d'usage de chaque modèle | Un gain mesuré la nuit attend un opérateur ; un modèle long à charger peut être évincé avant un modèle rapide | Décision produit (ADR) sur une application automatique bornée et réversible ; éviction pondérée par le coût de retour mesuré |
| `ADV-018` | P3 | Labo : un second `cancel()` reçu pendant la libération de la réservation peut interrompre la fin de `_execute` (persistance du run). Relevé par lecture de code, non reproduit ; les mesures planifiées n'annulent qu'une fois | Une expérience annulée deux fois de suite peut manquer à l'historique | Fin d'expérience protégée de l'annulation, avec test |

La suggestion MTP reprend la limite d'`OPS-029` : la présence d'une tête MTP dans
le GGUF ne prouve pas que le runtime épinglé sait l'exécuter pour cette
architecture.

### Latence de la gateway (12 décembre 2026)

Revue du temps ajouté par la gateway elle-même, hors qualité des modèles.
Comportement décrit dans [`docs/architecture.md`](docs/architecture.md) et
[`docs/deployment.md`](docs/deployment.md). Livré, chaque point avec ses tests :

- **Démarrage à froid.** La sonde `/health` d'un chargement est réveillée par
  la ligne `model loaded` de llama-server (jusqu'à 1 s gagnée par chargement) ;
  plafond de la sonde ramené à 0,5 s. `PRELOAD_MODELS` charge des modèles au
  démarrage, sans éviction, pour le premier appel après un redémarrage ou une
  mise à jour.
- **Threads HTTP de llama-server.** Plancher `parallel + 4` : avec
  `threads_http` ≤ `parallel` (défaut 4 pour 4 slots, 2 dans les profils de
  `tuning.py`), une sonde ou une connexion keep-alive au repos faisait
  attendre une requête avant sa lecture.
- **Relais sans décodage.** llama-server est lancé avec `--alias` ; un chunk
  SSE sans `usage` ni `timings` et déjà sous l'identifiant public repart sans
  `json.loads`/`json.dumps`, et un corps non streamé dans ce cas sans
  réencodage.
- **Middleware ASGI pur** pour le journal d'accès et `X-Request-Id`, à la place
  de `BaseHTTPMiddleware` (une tâche et un canal mémoire par chunk streamé).
- **Quota en mémoire.** La somme de 30 jours (15 ms pour 800 000 lignes),
  refaite avant chaque requête d'un compte limité, est relue au plus toutes
  les 60 s et augmentée par chaque ligne d'usage ; elle ne peut que
  surestimer.
- **Déploiement.** uvicorn `--timeout-keep-alive 75` (au-dessus des 60 s de
  l'upstream nginx). `client_body_buffer_size` reste à 128k : nginx lit le
  corps avant l'authentification, un tampon plus grand amplifierait un envoi
  lent anonyme.

Reste ouvert :

| ID | Priorité | Constat | Conséquence | Acceptation minimale |
|---|:---:|---|---|---|
| `PERF-011` | P2 | Gains non chiffrés sur GPU : aucune mesure avant/après de ces changements sur le matériel de staging | Ordres de grandeur estimés, pas mesurés | Campagne TTFT et latence bout en bout avant/après (à joindre à `TST-004`), dépend d'`OBS-001` |
| `PERF-012` | P2 | `kv_unified: false` (défaut) avec `parallel: 4` donne vraisemblablement à chaque slot un quart de `ctx_size` sur le runtime épinglé (non vérifié) | Prompts longs refusés et cache de prompt moins réutilisé | Vérifier `n_ctx_seq` dans le relevé de chargement, puis décider du défaut avec le labo |
| `PERF-013` | P3 | Une éviction attend jusqu'à 10 s la sortie de llama-server après SIGTERM, sous le verrou de capacité, et les évictions se suivent une à une | Un chargement à froid qui doit libérer plusieurs modèles attend leur arrêt successif | Grâce courte pour un modèle sans requête active, ou attente de sortie hors du verrou en gardant la VRAM comptée |
| `PERF-014` | P3 | En cluster, l'orchestrateur interroge l'opération de chargement d'un nœud toutes les 0,2 s | Environ 100 ms de plus par chargement à froid distant | Attente longue (long-poll) côté node agent |

## 5. Vision produit

### Pilier A — Warm Fleet

Le projet peut rendre compatible deux comportements qui semblent opposés :
libérer la VRAM et éviter de recalculer tout le contexte.

Objectifs :

- snapshot KV optionnel au déchargement ;
- restore refusé si la signature modèle/runtime ne correspond pas ;
- budget disque, TTL et LRU des snapshots ;
- routage vers le nœud qui possède déjà un préfixe chaud ;
- session pinning explicite ;
- comparaison publique TTFT cold, warm et restored.

Ce chantier est à traiter comme une optimisation expérimentale. Il nécessite
un format de snapshot stable, des limites de confidentialité par tenant et
une stratégie de purge. Les API de slots et de sauvegarde de llama.cpp sont
évolutives : le build doit être épinglé et testé à chaque mise à jour.

### Pilier B — Tokens par watt

EVARuntime doit exposer non seulement « combien de tokens », mais aussi :

- combien de watts pendant l’inférence ;
- combien de joules par runtime et par modèle ;
- combien de joules par requête réussie, avec un niveau de confiance ;
- quelle puissance est consommée à l’idle ;
- quels GPU sont limités par température ou puissance.

L’énergie attribuée à une requête reste une estimation lorsque plusieurs
requêtes sont batchées. Les compteurs bruts par GPU doivent toujours être
conservés à côté de l’allocation estimée.

### Pilier C — Local-first explicite

Une éventuelle escalade vers un moteur ou un fournisseur externe doit être :

- désactivée par défaut ;
- autorisée par politique de clé ou de groupe ;
- plafonnée en coût ;
- expliquée dans l’audit ;
- impossible lorsque la politique est `local-only`.

Ce chantier est secondaire. Il ne faut pas transformer EVARuntime en proxy
universel multi-fournisseurs.

## 6. État de l’art des moteurs

| Moteur | Rôle recommandé | Artefacts | Cycle de vie | Distribution | Décision |
|---|---|---|---|---|---|
| **llama.cpp** | Backend universel, GGUF, machines hétérogènes, CPU/GPU, Apple Silicon | GGUF | Arrêt complet fiable ; mmap ; cache local | Split layer/row ; tensor expérimental ; RPC expérimental | Backend par défaut |
| **vLLM** | Haut débit, batching continu, modèles HF/Safetensors, GPU dédiés | Safetensors, AWQ, GPTQ, FP8 ; GGUF expérimental | Sleep niveau 1 ou 2, wake, process group | TP, PP, DP, EP et multi-nœud | Premier backend secondaire |
| **SGLang** | Agentique, préfixes réutilisés, structured output, MoE | HF/Safetensors et formats supportés par version | HiCache, warmup et chargement avancé | TP/PP/DP/EP, prefill/decode désagrégé | Backend expérimental |
| **TensorRT-LLM/Triton** | Parc NVIDIA homogène et optimisation spécialisée | Artefacts NVIDIA | Très performant mais plus lourd à opérer | TP/EP/MPI | Spike séparé, pas le socle |

Le support GGUF dans vLLM reste décrit comme expérimental et potentiellement
plus lent que ses formats natifs : prévoir un artefact GGUF pour llama.cpp et
un artefact Safetensors/HF pour vLLM.

La documentation vLLM actuelle décrit un **Sleep Mode** : le niveau 1 déporte
les poids en RAM et supprime le KV cache ; le niveau 2 supprime poids et KV de
la mémoire GPU. Les endpoints HTTP nécessitent toutefois le mode développement
et ne doivent pas être exposés directement :
[vLLM Sleep Mode](https://docs.vllm.ai/en/latest/features/sleep_mode/).

L’ancienne conclusion selon laquelle vLLM ne peut pas rendre sa VRAM n’est donc
plus valide.

Sources moteur :

- [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) ;
- [llama.cpp multi-GPU](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) ;
- [llama.cpp RPC](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md) ;
- [vLLM data parallel](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/) ;
- [vLLM GGUF](https://docs.vllm.ai/en/latest/features/quantization/gguf/) ;
- [SGLang installation et multi-nœud](https://docs.sglang.io/docs/get-started/install) ;
- [SGLang expert parallelism](https://docs.sglang.io/docs/advanced_features/expert_parallelism).

Le RPC llama.cpp est explicitement présenté comme fragile et non sécurisé.
Il doit rester limité à un laboratoire sur réseau isolé, en particulier à la
lumière de l’[avis de sécurité associé](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-j8rj-fmpv-wcxw).

## 7. Architecture cible

### 7.1 Contrat de backend

Le domaine ne doit plus connaître `llama_url()` ni construire directement une
commande propre à un moteur.

```python
class BackendDriver(Protocol):
    def capabilities(self) -> BackendCapabilities: ...
    def validate(self, deployment, allocation) -> ValidationResult: ...
    def estimate_resources(self, deployment, profile) -> ResourceEstimate: ...
    async def prepare(self, instance) -> PreparedArtifact: ...
    async def start(self, instance, allocation) -> BackendHandle: ...
    async def wait_ready(self, handle) -> ReadinessResult: ...
    async def drain(self, handle, deadline) -> None: ...
    async def sleep(self, handle, level) -> None: ...
    async def wake(self, handle) -> None: ...
    async def stop(self, handle) -> None: ...
    async def metrics(self, handle) -> BackendMetrics: ...
```

Les capacités doivent être versionnées et négociées : streaming, tools,
reasoning, JSON schema, embeddings, vision, speculative decoding, sleep,
TP, PP, EP, cache KV et métriques disponibles.

### 7.2 Registre backend-neutral

```yaml
id: qwen-72b

artifacts:
  llamacpp:
    format: gguf
    path: /models/qwen-72b-q4.gguf
    sha256: ...
  vllm:
    format: safetensors
    path: /models/qwen-72b-hf
    revision: immutable-digest

runtime_profiles:
  - name: llamacpp-local
    engine: llamacpp
    resources:
      gpu_count: 1
  - name: vllm-tp4
    engine: vllm
    parallelism:
      tensor_parallel: 4
      pipeline_parallel: 1
    resources:
      gpu_count: 4
      min_vram_gb_per_gpu: 70

lifecycle:
  idle_action: sleep_cpu
  idle_ttl_seconds: 900
  min_residency_seconds: 300

placement:
  replicas: 1
  min_ready: 0
```

Les paramètres propres à un moteur doivent être namespacés et allowlistés.
Les tableaux arbitraires de flags CLI ne sont pas acceptables dans une API
admin.

### 7.3 Desired state et observed state

La vérité durable doit distinguer :

- ce que l’opérateur demande ;
- ce que les nœuds observent réellement ;
- la génération exacte à laquelle un endpoint appartient.

États recommandés :

```text
PENDING → PREFETCHING → VERIFYING → RESERVING → LOADING → WARMING → READY
READY → DRAINING → SLEEPING → WAKING → READY
READY → DRAINING → UNLOADING → UNLOADED
Tout état peut devenir FAILED ou UNKNOWN.
```

Chaque opération doit porter `operation_id`, `deployment_id`, `generation_id`,
`deployment_digest`, `controller_epoch` et une deadline. Le résultat d’une
opération arrivée en retard ne doit jamais écraser une génération plus récente.

### 7.4 ReplicaGroup et gang scheduling

L’unité de placement future n’est plus `model → node`, mais :

```text
ModelDeployment
 ├── ReplicaGroup A
 │    ├── rank 0 → node-1 / GPU-0,1
 │    └── rank 1 → node-2 / GPU-0,1
 └── ReplicaGroup B
      └── node-3 / GPU-0,1,2,3
```

La réservation doit être atomique : sélectionner tous les GPU, réserver avec
TTL, préparer les artefacts, lancer tous les rangs, attendre leur readiness,
publier le leader, puis rollback collectif si un rang échoue.

## 8. Stratégie multi-GPU et multi-nœud

### Étape 1 — llama.cpp intra-nœud

Ajouter une allocation par GPU UUID et les paramètres `device`, `split_mode`,
`tensor_split` et `main_gpu`. Qualifier d’abord le mode `layer`. Le mode
`tensor` reste expérimental et ne doit jamais être choisi silencieusement.

### Étape 2 — vLLM TP mono-nœud

Réserver plusieurs GPU sur un seul nœud, laisser vLLM posséder ses workers et
présenter le groupe comme une seule instance au gateway.

### Étape 3 — réplicas TP

Ajouter `min_replicas`, `max_replicas`, anti-affinité, routage par charge,
drain et failover.

### Étape 4 — TP/PP entre nœuds

Privilégier TP à l’intérieur d’un hôte NVLink/NVSwitch, puis PP entre hôtes.
Ne valider TP inter-nœud qu’avec une fabric réseau adaptée, typiquement
InfiniBand/RDMA. Une panne d’un seul rang doit rendre tout le groupe non
routable et déclencher un remplacement collectif.

### Ce qu’il ne faut pas faire maintenant

Ne pas utiliser `--rpc` de llama.cpp comme mécanisme de production pour
« additionner » des GPU de machines différentes. Il faut d’abord un protocole
authentifié, une transaction de groupe, un cache d’artefacts cohérent, du
fencing et des tests de panne réseau.

## 9. Cold start et gestion mémoire

Une durée unique de chargement ne suffit pas. Mesurer séparément :

```text
capacity_wait
artifact_prefetch
artifact_verify
disk_read
cpu_to_gpu
process_start
distributed_rendezvous
jit_compile
cuda_graph_capture
warmup
functional_probe
time_to_first_token
```

Fonctionnalités prioritaires :

- cache local NVMe adressé par digest ;
- prefetch sans réservation GPU ;
- vérification single-flight ;
- checkpoints shardés par profil ;
- préchauffage planifié ;
- hystérésis `min_residency` ;
- historique du coût de chargement par modèle/nœud ;
- jobs admin asynchrones avec progression ;
- politiques `kill`, `sleep_cpu`, `sleep_discard`, `keep_warm`.

Le scheduler peut ensuite minimiser :

```text
queue_delay + cold_start_cost + eviction_cost + topology_penalty + energy_cost
```

## 10. Énergie et observabilité

### Télémétrie énergétique

Pour NVIDIA, utiliser DCGM comme source brute lorsque disponible :

- `DCGM_FI_DEV_POWER_USAGE` ;
- `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION` ;
- température, clocks, utilisation mémoire/GPU ;
- ECC, Xid et causes de throttling.

Source : [métriques DCGM Exporter](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html).

Métriques EVARuntime proposées :

```text
eva_gpu_power_watts{node,gpu_uuid}
eva_gpu_energy_joules_total{node,gpu_uuid}
eva_runtime_energy_joules_total{deployment,generation}
eva_runtime_idle_baseline_watts
eva_energy_per_output_token_joules
eva_energy_per_successful_request_joules
eva_power_throttling_seconds_total
```

Les labels ne doivent jamais contenir prompt, utilisateur, email ou request ID.

### SLI/SLO

Par modèle, backend, profil matériel et classe de charge :

- TTFT p50/p95/p99 ;
- ITL/TPOT et latence bout en bout ;
- temps de queue ;
- tokens entrée/sortie ;
- requêtes actives et en attente ;
- cause d’attente et préemptions ;
- utilisation et hit ratio du KV cache ;
- acceptance speculative ;
- phases de cold start et wake ;
- OOM, crash, timeout, annulation et disconnect ;
- goodput sous SLO ;
- joules par requête/token.

Séparer les SLO `warm`, `wake` et `cold`. Ne pas comparer une requête
interactive courte à un batch long sans publier la classe de charge.

## 11. Plan GitHub maintenable

Le projet public devrait exposer environ sept epics, et non une quarantaine de
micro-issues :

1. [**Reliability hardening**](https://github.com/Tutanka01/EVARuntime/issues/39) — exactitude des états, intégrité, streaming,
   quotas et configuration ;
2. [**GPU inventory & energy**](https://github.com/Tutanka01/EVARuntime/issues/40) — UUID, VRAM réelle, DCGM et coûts ;
3. [**Cold starts & lifecycle**](https://github.com/Tutanka01/EVARuntime/issues/41) — prefetch, warmup, sleep/wake et cache ;
4. [**Runtime abstraction**](https://github.com/Tutanka01/EVARuntime/issues/42) — `BackendDriver`, capabilities et registre v2 ;
5. [**vLLM single-node**](https://github.com/Tutanka01/EVARuntime/issues/43) — Safetensors, TP local, process group et métriques ;
6. [**Replicas & cluster scheduling**](https://github.com/Tutanka01/EVARuntime/issues/44) — ReplicaGroup, réplicas, drain et
   failover ;
7. [**SGLang/distributed experiments**](https://github.com/Tutanka01/EVARuntime/issues/45) — HiCache, TP/PP/EP et prefill/decode.

Une epic doit contenir : objectif, hors périmètre, liens vers la roadmap,
critères de sortie et checklist. Les sous-issues sont créées uniquement au
moment où elles sont prêtes à être développées.

Labels recommandés :

```text
area:lifecycle  area:cluster  area:engine  area:energy
area:security   area:observability  area:docs
priority:critical  priority:high  priority:medium  priority:low
type:bug  type:feature  type:rfc  type:ops
```

Definition of Done commune : code, tests positifs/négatifs/concurrents,
documentation, métriques, rollback sûr, CI verte et cohérence local/cluster.

## 12. Jalons

### R0 — vérité opérationnelle

Corriger CLU-001, SEC-ART-001, CLU-002, COR-013, ACC-001, ACC-002, CFG-001 et
CLU-003. Aucune opération ne doit annoncer un état non confirmé.

Progression (épic #39) : COR-013, ACC-001 et ACC-002 sont corrigés (lot 1 —
erreurs OpenAI avant premier octet, résultat terminal unique sous déconnexion,
drain borné au shutdown) ; SEC-ART-001 et CLU-002 le sont (lot 2 — attestation
GGUF fail-closed à chaque chargement, hachage hors event loop, single-flight,
cache attesté) ; REG-001, REG-002 et CFG-001 le sont (lot 3 — registre et
schémas admin stricts, projecteur vision obligatoire et attesté, invariants de
configuration au démarrage) ; CLU-001, CLU-003 et CLU-005 le sont (lot 4 —
protocole cluster identifié : digest/génération/opération obligatoires, polling
d'opération, unload incertain exposé 503). Le jalon R0 est complet ; restent
hors R0 : SEC-006, TST-004, TST-005 (R1). CLU-001 n'a réellement été complet
que le 23 novembre 2026 : voir « Audit performance et qualité » en section 4.

### R1 — preuve terrain et cluster qualifié

Exécuter TST-004/TST-005 ; la première tranche de mesure matérielle par UUID
(`GPU-002`) est livrée. TST-004 couvre aussi le parcours `install.sh` →
`evaruntime setup`, jamais exécuté sur du matériel réel (section 4,
« Installation en une commande »). Pour le data-plane,
autoriser le développement sur LAN privé filtré avec un avertissement clair,
mais rendre le chiffrement obligatoire et fail-closed dans le profil de
production. Versionner le protocole (fait en décembre 2026 :
`NODE_PROTOCOL_VERSION = 2`) et séparer les erreurs d'artefact et de santé.

### R2 — qualité de service

Ajouter préfetch, réplicas, routage conscient de la charge et métriques de
goodput. Livrés en décembre 2026 : queue d'admission cluster, drain opérable
et `pin_to_node`.

### R3 — abstraction runtime

Extraire `LlamaCppDriver`, publier le registre backend-neutral et ajouter un
fake backend contractuel.

### R4 — vLLM et énergie

Livrer vLLM mono-nœud, TP local, sleep/wake privé, DCGM, benchmarks cold/warm
et coûts énergétiques.

### R5 — modèles distribués

Livrer ReplicaGroup, gang scheduling, TP/PP/EP, rendez-vous sécurisé, rollback
collectif et chaos tests réseau.

### R6 — SGLang et optimisations avancées

Qualifier SGLang, HiCache, speculative decoding et éventuellement
prefill/decode désagrégé. Chaque optimisation doit être activée uniquement
pour un profil mesuré.

## 13. Calendrier recommandé

### 0–30 jours

- fermer les défauts P0 de vérité opérationnelle ;
- produire la preuve GPU/nginx/GGUF ;
- mettre en place les epics GitHub ;
- corriger le tracker historique et les textes vLLM obsolètes.

### 30–90 jours

- `BackendDriver` et extraction llama.cpp ;
- inventaire GPU réel ;
- opérations longues ;
- registre v2 ;
- backend vLLM externe mono-GPU ;
- contrat OpenAI exécuté sur chaque backend.

### 3–6 mois

- vLLM TP mono-nœud ;
- réplicas ;
- sleep/wake ;
- cache NVMe ;
- energy telemetry ;
- benchmark public reproductible.

### 6–12 mois

- ReplicaGroup ;
- TP/PP multi-nœud ;
- EP MoE ;
- fencing et HA du control-plane ;
- SGLang qualifié ;
- cache hiérarchique et prefill/decode uniquement si les mesures le justifient.

## 14. Hors périmètre volontaire

EVARuntime ne doit pas essayer de devenir :

- un proxy universel de dizaines de fournisseurs cloud ;
- un concurrent direct de vLLM/SGLang sur leurs kernels ;
- une plateforme Kubernetes complète ;
- un produit desktop grand public ;
- une solution SaaS qui contredit le local-first ;
- un système distribué multi-hôte avant d’avoir des opérations mono-nœud
  attestées, idempotentes et observables.

## 15. Documents à maintenir

- `README.md` : promesse publique, quick start et statut de maturité ;
- `ROADMAP.md` : vision, limites, jalons et priorités ;
- `docs/vision.md` : thèse produit courte et différenciation ;
- `docs/architecture.md` : architecture livrée et invariants ;
- `docs/api.md` : contrat OpenAI ;
- `docs/deployment.md` : installation et rollback ;
- `docs/observability.md` : sondes et métriques ;
- `docs/decisions/ADR-*.md` : décisions stables.

Tout futur agent doit commencer par `ROADMAP.md`. Le dépôt ne conserve pas de
rapport d’audit : les constats vont dans cette roadmap, les issues et les PR.

## 16. Références techniques

- [vLLM Sleep Mode](https://docs.vllm.ai/en/latest/features/sleep_mode/) ;
- [vLLM data parallel deployment](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/) ;
- [vLLM disaggregated prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill/) ;
- [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) ;
- [llama.cpp multi-GPU](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) ;
- [llama.cpp RPC](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md) ;
- [SGLang documentation](https://docs.sglang.io/) ;
- [DCGM Exporter metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html) ;
- [Zeus energy measurement](https://github.com/ml-energy/zeus) ;
- [MLPerf Power methodology](https://docs.mlcommons.org/inference/power/).
