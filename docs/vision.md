# EVARuntime — Vision produit

> Résumé stratégique du positionnement et de la direction produit.
> Le plan détaillé, les preuves de test, les limites connues et les jalons sont maintenus dans [ROADMAP.md](../ROADMAP.md).

---

## Le constat

Déployer un LLM privé sur un poste individuel est résolu. **Exploiter un parc restreint de GPU partagés pour une équipe, un laboratoire ou une organisation ne l’est pas.**

Aujourd’hui, les équipes sont coincées entre deux extrêmes :

- **Les outils mono-utilisateur** (serveurs bruts, outils desktop) : rapides à lancer, mais sans gouvernance multi-utilisateur, sans quotas, sans audit exploitable et sans véritable discipline de production.
- **Les plateformes cloud-native lourdes** (Kubernetes, opérateurs GPU, proxies séparés, bases externes, stacks observabilité complètes) : puissantes à très grande échelle, mais disproportionnées dès qu’il s’agit d’opérer 1 à 8 serveurs GPU en interne.

Et partout, le même gaspillage persiste : des dizaines de gigaoctets de VRAM immobilisés par des modèles inactifs pendant que d’autres chercheurs, développeurs ou entraînements attendent.

---

## Notre ambition

Faire d’**EVARuntime** le **plan de contrôle de référence pour l’inférence LLM souveraine sur GPU partagés** : un runtime sobre, explicite et auditable qui sait répondre à tout moment à cinq questions vitales :

1. **Où** tourne chaque modèle et **dans quel état** précis (`UNLOADED`, `LOADING`, `READY`, `UNLOADING`) ?
2. **Combien de VRAM** occupe-t-il réellement — et quand sera-t-elle libérée ?
3. **Qui** a consommé combien de tokens, sous quels quotas, sans jamais exposer un prompt dans les journaux ?
4. **Quel binaire exact et quel artefact vérifié** (SHA-256) ont servi cette réponse ?
5. **Combien de temps et d’énergie** a coûté cette génération ?

---

## Pourquoi EVARuntime est différent

EVARuntime ne réinvente pas un énième moteur CUDA. **Il gouverne les meilleurs moteurs d’inférence derrière un plan de contrôle local-first, léger et vérifiable** :

- **Souveraineté par défaut** : prompts, poids, clés API et journaux restent strictement dans l’organisation.
- **Élasticité sans compromis sur les requêtes actives** : chargement à la demande, épinglage strict des streams en cours et libération réelle de la mémoire GPU dès l’inactivité.
- **Chaîne d’approvisionnement attestée** : runtimes épinglés, chemins contraints et intégrité SHA-256 vérifiée avant exécution.
- **Gouvernance prête pour les organisations** : clés hashées, limites de débit, quotas mensuels, audit complet et anonymisation RGPD sans perte de traçabilité comptable.
- **Zéro dette d’infrastructure** : pas de Kubernetes imposé ; un socle FastAPI + SQLite WAL + `systemd`/`launchd` compréhensible et réparable en incident.
- **Mesures comparables entre moteurs** : latence décomposée (file, cold start, génération), capacité réelle et bientôt coût énergétique.

---

## Trois piliers de différenciation à long terme

### 1. Warm Fleet — réveiller vite, sans gaspiller la VRAM
Conserver la valeur des sessions et préfixes utiles sans bloquer en permanence les poids sur le GPU : snapshots KV optionnels, restauration vérifiée, routage conscient du cache (*cache-aware routing*) et épinglage de session.
*Statut : chantier exploratoire — soumis à qualification stricte des formats de snapshot, de l’isolation multi-tenant et du coût disque.*

### 2. Tokens par watt — faire de l’énergie une métrique de service
Traiter la consommation électrique au même niveau que le TTFT et le débit : puissance à vide, énergie par runtime, estimation par requête, joules par token, température et throttling thermique. Les compteurs matériels bruts par GPU restent la référence ; toute attribution à une requête batchée est explicitement marquée comme estimation.

### 3. Local-first explicite — souveraineté non négociable
Tout le trafic reste local par défaut. Si une escalade vers un fournisseur externe est un jour autorisée, elle sera strictement opt-in, encadrée par politique, plafonnée en coût et tracée dans l’audit. EVARuntime n’a pas vocation à devenir un proxy cloud générique.

---

## Stratégie multi-moteurs

La compatibilité OpenAI est un **contrat porté par EVARuntime**, pas un détail délégué à chaque moteur. Chaque backend doit passer le même contrat sur les erreurs, le streaming, les tools, le reasoning, les sorties structurées et la télémétrie :

- **`llama.cpp`** *(livré — backend par défaut)* : idéal pour GGUF, les parcs hétérogènes, NVIDIA, Apple Silicon et les GPU partagés.
- **`vLLM`** *(prochain backend à qualifier)* : pour Safetensors, le batching soutenu à haut débit et le tensor parallelism mono-nœud.
- **`SGLang`** *(à évaluer)* : charges agentiques, partage intensif de préfixes, architectures MoE.
- **`TensorRT-LLM / Triton`** *(veille spécialisée)* : exploration ciblée NVIDIA, hors socle généraliste.

---

## Pour qui nous construisons EVARuntime

1. **Universités et laboratoires de recherche** partageant des GPU entre entraînement, expérimentation et services LLM internes.
2. **Organisations publiques et acteurs souverains** soumis à des exigences strictes de résidence des données, de traçabilité et de conformité RGPD.
3. **Équipes plateforme de PME et ETI** disposant de quelques serveurs GPU et refusant la complexité opérationnelle d’une pile Kubernetes complète.

---

## Ce qui arrive ensuite

- **Déjà livré aujourd’hui** : le socle complet `llama.cpp` (local et multi-nœuds, cycle de vie, épinglage, scheduling VRAM, quotas, intégrité SHA-256, CLI `eva`, installation en une commande, dashboard et 3 100+ tests automatisés).
- **Prochains jalons** : comptage énergétique (*Tokens par watt*), backend `vLLM`, réplicas, *Warm Fleet* (snapshots KV) et sharding d’un grand modèle sur plusieurs nœuds — suivis dans [ROADMAP.md](../ROADMAP.md).
