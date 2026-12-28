# Guide de déploiement — EVARuntime local et multi-nœuds

Ce document couvre deux parcours distincts : le produit **local mono-nœud**,
sûr et choisi par défaut, et l'**orchestrateur cluster**, explicitement opt-in.
Le premier lance `llama-server` sur l'hôte gateway; le second ne requiert aucun
GPU local et pilote des node-agents installés séparément.

| Votre besoin | Commencez ici |
|---|---|
| Installer sur Linux (GPU NVIDIA) ou sur un Mac Apple Silicon | [Installation en une commande](#installation-en-une-commande-recommandée) |
| Exploiter une installation au quotidien | [La commande `eva`](#au-quotidien--la-commande-eva) |
| Installer pas à pas, avec votre propre runtime ou vos GGUF | [Installation manuelle (avancée)](#installation-manuelle-avancée) |
| Référence complète d'un hôte de production | [Table des matières](#table-des-matières) |
| Plusieurs nœuds GPU | [Section 13](#13-déploiement-multi-nœuds-optionnel--avancé) |
| Mettre à jour une installation existante | [Section 11](#11-mise-à-jour) |
| Retrouver une variable d'environnement | [Section 18](#18-référence-de-configuration-variables-denvironnement) |

## Installation en une commande (recommandée)

Une commande amène un hôte neuf jusqu'au premier token. Ensuite, tout
s'exploite avec une seule commande, `evaruntime` (alias court `eva`).

```bash
curl -fsSL https://raw.githubusercontent.com/Tutanka01/EVARuntime/main/install.sh | sh
```

À la fin, la gateway tourne en service, un modèle a produit un premier token
en streaming, et la clé API de votre premier utilisateur s'affiche **une seule
fois** dans le terminal.

### Prérequis

| | Linux | macOS |
|---|---|---|
| Matériel | x86_64 ou aarch64 avec GPU NVIDIA et son pilote (`nvidia-smi` doit répondre) | Mac Apple Silicon (arm64) |
| Système | systemd. Les binaires CUDA officiels exigent glibc ≥ 2.39 (Ubuntu 24.04) | macOS 14+ |
| Compte | un utilisateur avec `sudo` (ou root) | votre session, **pas** root : `sudo` est demandé quand il le faut |
| Logiciels | `git` et un Python ≥ 3.11 avec `venv` **du système** (`/usr/bin` ou `/usr/local/bin` ; un interpréteur conda, pyenv ou uv du `PATH` n'est jamais retenu) : s'ils manquent, le script propose de les installer (`apt-get` ou `dnf` ; sur Ubuntu 22.04, `python3.11 python3.11-venv`) | Homebrew ([brew.sh](https://brew.sh)) ; `git` et Python ≥ 3.11 proposés via `brew` s'ils manquent |
| Réseau | HTTPS sortant vers `github.com` (code, runtime) et `huggingface.co` (modèles) | idem |
| Disque | ~4 Go libres sous `/opt/llama.cpp` pour un runtime CUDA, plus la taille du modèle sous `/models` | la taille du modèle |

Sans GPU NVIDIA, `--allow-no-gpu` permet un essai sur CPU. Pilote trop ancien
ou Ubuntu 22.04 : voir [Dépannage](#dépannage-de-linstallation) ; avec un GPU
NVIDIA et une glibc plus ancienne que 2.39, le script le signale dès ses
vérifications.

### La commande et ses options

```bash
# Interactif : le script pose ses questions dans le terminal
curl -fsSL https://raw.githubusercontent.com/Tutanka01/EVARuntime/main/install.sh | sh

# Sans aucune question : modèle recommandé, premier utilisateur « alice »
curl -fsSL https://raw.githubusercontent.com/Tutanka01/EVARuntime/main/install.sh | sh -s -- --yes --user alice
```

| Option | Effet |
|---|---|
| `--yes` | Non interactif : paquets manquants installés, modèle recommandé, licences permissives acceptées. |
| `--model ID` | Modèle à installer : identifiant du [catalogue](#modèles-proposés), ou dépôt Hugging Face `org/nom[:quantisation]` ([hors catalogue](#un-modèle-hors-catalogue-dépôt-hugging-face)). |
| `--user NOM` | Premier utilisateur à créer (défaut : votre login). |
| `--ref REF` | Branche ou tag à installer (défaut : `main`). |
| `--allow-no-gpu` | Linux sans GPU NVIDIA : essai sur CPU seulement. |
| `--no-setup` | Installe le service sans lancer `evaruntime setup`. |
| `--dry-run` | Vérifie les prérequis et affiche le plan, sans rien modifier ni demander root. |

Variables d'environnement : `EVARUNTIME_REF` (comme `--ref`),
`EVARUNTIME_REPO` (dépôt Git ou chemin local), `EVARUNTIME_SRC_DIR`
(répertoire du checkout, chemin absolu).

### Ce qui se passe

1. **Vérifications, avant toute modification.** Plateforme, installation
   existante ([relance](#relancer-la-commande)), GPU NVIDIA sous Linux ou
   Homebrew sous macOS, `git` et Python. S'il manque un paquet, le script
   affiche la commande exacte (`apt-get`, `dnf` ou `brew`) et demande avant de
   la lancer. Avec un GPU NVIDIA et une glibc plus ancienne que 2.39, il
   prévient que les runtimes CUDA officiels exigent Ubuntu 24.04 ou plus récent
   et que `setup` proposera de compiler `llama.cpp` sur l'hôte, ce qui demande
   le toolkit CUDA (`nvcc`). Il affiche ensuite le plan ; `--dry-run` s'arrête là.
2. **Code source.** Clone superficiel de la référence demandée dans
   `/usr/local/src/evaruntime` (Linux) ou
   `~/Library/Application Support/evaruntime/src` (macOS). Ce checkout reste en
   place : `eva update` repart de lui.
3. **Service.** L'installeur de la plateforme
   (`gateway/deploy/install.sh --mode local` ou
   `gateway/deploy-macos/install.sh --mode local`) pose le code et son
   environnement Python, génère la configuration et ses secrets (jamais
   affichés), mesure le budget mémoire GPU, crée un registre de modèles vide,
   installe la commande `evaruntime` et démarre le service. `/health` répond ;
   `/ready` reste rouge tant qu'aucun modèle n'est prouvé. nginx n'est pas
   configuré ([HTTPS plus tard](#exposer-la-gateway-en-https)).
4. **`evaruntime setup`.** Les questions d'abord (modèle, licence, premier
   utilisateur), puis tout le reste sans intervention, une ligne ✓ ou ✗ par
   étape :
   - **runtime `llama.cpp` épinglé `b13468`** : binaire officiel du projet
     llama.cpp, taille et SHA-256 vérifiés avant extraction. Le choix est
     automatique : CUDA 13.5 si le pilote est ≥ 580 et chaque GPU de compute
     capability ≥ 7.5, sinon CUDA 12.8 si le pilote est ≥ 570 (x86_64
     seulement) ; Metal sur Mac ; CPU si l'absence de GPU est assumée. Un GPU
     à mémoire unifiée (GB10 / DGX Spark, Lenovo PGX), pour lequel `nvidia-smi`
     ne rapporte pas `memory.total`, est reconnu comme les autres et reçoit le
     binaire CUDA 13.5 arm64. Avant de basculer `current`,
     `llama-server --list-devices` doit montrer le GPU (CUDA, Metal ou
     Vulkan) : un binaire qui ne le verrait pas n'est jamais mis en service.
     Si aucun binaire officiel ne peut tourner sur l'hôte (pilote, glibc,
     architecture), `setup` le dit dès les questions et propose de compiler ce
     même tag sur place (`y` pour accepter ; `--yes` vaut accord) ;
   - **modèle** : téléchargé depuis Hugging Face à une révision figée,
     SHA-256 vérifié ;
   - **preuve** : le modèle est enregistré *désactivé*, la recette du premier
     token (`smoke_test.sh`) le charge et génère, puis il est activé. Un modèle
     dont le premier token n'est pas prouvé n'est jamais servi ;
   - **premier utilisateur** et sa clé API, affichée une seule fois.

Le script n'exécute rien tant qu'il n'est pas entièrement téléchargé : un
transfert interrompu ne lance aucune étape.

### Derrière un proxy sortant

`setup`, `runtime install`, `models pull` et la console d'administration
(bouton Hugging Face) téléchargent le runtime, les modèles et les fiches
Hugging Face par un proxy HTTP quand un proxy est désigné, dans cet ordre :

1. `DOWNLOAD_PROXY=http://hôte:port` dans `/etc/llm-gateway/env` — à préférer :
   il survit à `sudo`, qui efface `https_proxy`, et c'est le seul que le
   service voit ;
2. sinon le `https_proxy` (ou `HTTPS_PROXY`) de l'environnement du processus :
   celui de la commande, que `git` et `pip` suivent déjà pendant
   l'installation — pour le service, seulement ce que systemd lui transmet.

Le proxy retenu et son origine sont affichés avant tout téléchargement.

**Le service ne voit pas le proxy de la VM.** systemd ne transmet au service ni
`/etc/environment`, ni `/etc/profile.d/*`, ni le shell de l'opérateur : seul
`/etc/llm-gateway/env` compte. Aussi, quand `setup`, `runtime install` ou
`models pull` suivent un `https_proxy` de l'environnement et que
`DOWNLOAD_PROXY` est absent ou vide, ils l'y écrivent (atomiquement, mode et
propriétaire conservés, rien d'autre ne bouge) et le disent ; une valeur déjà
posée n'est jamais remplacée. `setup` et `runtime install` redémarrent alors le
service ; `models pull` ne le fait pas, pour ne pas décharger les modèles
servis, et demande un `evaruntime restart`. La console affiche le chemin
réellement emprunté (« via le proxy … » ou « connexion directe ») ; en direct,
un nom introuvable ou une connexion impossible renvoient vers
`DOWNLOAD_PROXY`. Chaque
connexion passe par un tunnel `CONNECT` : le certificat de GitHub ou de Hugging
Face est vérifié de bout en bout et l'empreinte SHA-256 épinglée reste exigée,
le proxy ne voit qu'un flux chiffré. En direct, EVARuntime refuse une
destination qui résout vers une adresse privée ; derrière un proxy, c'est lui
qui résout les noms, et ce contrôle lui revient.

```bash
# Hôte déjà installé :
echo 'DOWNLOAD_PROXY=http://proxy.example.org:3128' | sudo tee -a /etc/llm-gateway/env
sudo evaruntime setup
```

Limites : proxy HTTP seulement (`http://`, pas `https://` ni SOCKS), sans
identifiants — une valeur inutilisable arrête la commande et le dit, sans
l'afficher. `bootstrap-apply` ne passe pas encore par le proxy. En service, la
gateway ne l'emploie que pour le bouton Hugging Face de la console
(`/admin/hub/*`) ; ses autres appels restent internes.

### Ce que vous obtenez

```text
EVARuntime est prêt.
  Modèle      : qwen3.5-4b-q4_k_m
  URL de base : http://127.0.0.1:8000/v1
  Utilisateur : alice

Dans votre shell :
  export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
  # clé API affichée UNE SEULE FOIS — copiez-la maintenant
  export OPENAI_API_KEY=llmgw-…

Premier token en streaming :
  curl -N "$OPENAI_BASE_URL/chat/completions" \
    -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
    -d '{"model": "qwen3.5-4b-q4_k_m", "stream": true, "messages": [{"role": "user", "content": "Bonjour !"}]}'
```

Le modèle et le nom dépendent de vos réponses. Collez les deux `export` puis le
`curl` : les tokens arrivent en streaming. La clé n'est écrite que sur le
terminal ; sans terminal, aucune clé n'est émise et
`eva create-key <nom>` en crée une.

| | Linux | macOS |
|---|---|---|
| Commande | `/usr/local/bin/evaruntime` et `eva` | `$(brew --prefix)/bin/evaruntime` et `eva` |
| Service | `llm-gateway.service` (systemd), compte `llmservice` | `com.evaruntime.gateway` (LaunchDaemon), sous votre compte |
| Configuration et secrets | `/etc/llm-gateway/env` | `~/.config/evaruntime/env` |
| Code installé | `/opt/llm-gateway` | `~/Library/Application Support/evaruntime/gateway` |
| Checkout source | `/usr/local/src/evaruntime` | `~/Library/Application Support/evaruntime/src` |
| Runtime | `/opt/llama.cpp/current/llama-server` | `~/Library/Application Support/evaruntime/llama.cpp/current/llama-server` |
| Modèles | `/models` | `~/Library/Application Support/evaruntime/models` |
| Base, registre | `/var/lib/llm-gateway` | `~/Library/Application Support/evaruntime/data` |
| Journaux | `eva logs` (journald) | `eva logs` (`…/evaruntime/logs/gateway*.log`) |

La gateway écoute sur `127.0.0.1:8000` seulement. L'alias `eva` n'est créé que
s'il ne masque aucune commande existante ; sinon, utilisez `evaruntime`.

### Modèles proposés

`setup` ne télécharge que des modèles du catalogue approuvé
(`gateway/bootstrap/catalog.yaml`) : révision et SHA-256 épinglés, licence
affichée et acceptée avant tout téléchargement. Tous sont sous Apache-2.0.

| ID | Fichier | Mémoire estimée | Contexte |
|---|---:|---:|---|
| `smollm2-360m-instruct-q8_0` | 0,39 Go | 1,6 Go | recette d'installation |
| `qwen2.5-0.5b-instruct-q4_k_m` | 0,49 Go | 1,6 Go | recette d'installation |
| `qwen3.5-4b-q4_k_m` | 3,03 Go | 5,3 Go | 1 slot × 16 384 tokens |
| `gpt-oss-20b-mxfp4` | 12,11 Go | 16,6 Go | 2 slots × 16 384 tokens |
| `qwen3.8-27b-q4_k_m` | 19,40 Go | 25,7 Go | 2 slots × 16 384 tokens |
| `qwen3.8-27b-q8_0` | 28,60 Go | 38,4 Go | 2 slots × 32 768 tokens |

Sans `--model`, `setup` recommande le **plus gros modèle dont l'estimation tient
dans le budget** de l'hôte (le plus petit sur CPU). Ce budget est
`TOTAL_VRAM_GB`, moins `VRAM_OVERHEAD_GB` et `VRAM_SAFETY_MARGIN` :

- Linux : somme des `memory.total` de `nvidia-smi` (48 Go si la mesure échoue :
  l'installeur le signale), moins 2 Go et 5 % — soit 5,6 Go pour une carte
  8 Go, 20,8 pour 24 Go, 43,6 pour 48 Go ;
- macOS : `iogpu.wired_limit_mb` s'il est réglé, sinon 65 % de la RAM, moins
  4 Go et 10 %. C'est prudent : un Mac 16 Go ne reçoit qu'un modèle de recette.
  Pour relever ce plafond, voir [OOM mémoire unifiée](#oom-mémoire-unifiée-limite-wired).

Dans un terminal, `setup` **affiche ce tableau avant de demander le modèle** :
taille, estimation, licence et adéquation (`Adapté`) de chaque entrée, `★` sur
la recommandation. La réponse est Entrée (la recommandation), un numéro de la
liste, un identifiant, ou un dépôt Hugging Face. Une réponse refusée est
redemandée ; rien n'est perdu.

`eva models list` affiche le même tableau, avec l'état de chaque entrée et les
modèles installés hors catalogue. `eva models pull <ID>` ajoute un modèle plus
tard, avec les mêmes garanties. Pendant un téléchargement, une barre indique les
octets reçus, le débit et le temps restant.

#### Un modèle hors catalogue (dépôt Hugging Face)

`setup` et `models pull` acceptent aussi un dépôt Hugging Face public :

```bash
eva setup --model Qwen/Qwen3.5-0.8B          # ou tapez-le à la question « Modèle à installer »
eva models pull Qwen/Qwen3.5-0.8B:Q8_0       # une quantisation précise
eva models pull unsloth/Qwen3.5-0.8B-GGUF    # un dépôt GGUF désigné explicitement
eva models pull unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL   # quantisation rangée en sous-dossier
```

Un dépôt qui range chaque quantisation dans son dossier (`UD-Q4_K_XL/…`,
`BF16/…`, souvent en shards) est lu comme les autres. La quantisation se
désigne par son libellé (`Q4_K_XL`), par son dossier (`UD-Q4_K_XL`, la forme
que propose Hugging Face pour llama.cpp), par le nom de son premier fichier,
ou par l'URL du dossier (`…/tree/main/UD-Q4_K_XL`). Les fichiers sont
téléchargés depuis leur chemin dans le dépôt, mais écrits à plat dans le
répertoire des modèles, sous leur nom : les shards d'une série restent voisins,
comme llama-server les attend. Sont écartés des quantisations : les têtes MTP
(`mtp-…`, dossier `MTP/`), les brouillons DFlash, les projecteurs (`mmproj`,
proposés à part, voir ci-dessous), les matrices d'importance, un même nom de
fichier publié dans deux dossiers (ambigu une fois à plat), et tout chemin qui
n'est pas une suite de noms simples (trois dossiers au plus).

| Vous donnez | EVARuntime retient |
|---|---|
| un dépôt qui contient des GGUF | ce dépôt |
| un modèle de base (safetensors) | la conversion de son éditeur (`org/nom-GGUF`), sinon celle de `ggml-org` (mainteneurs de llama.cpp) |
| un modèle de base sans conversion de ces deux sources | rien d'office : les conversions de tiers sont listées, et vous en désignez une |

Sans quantisation nommée et sans terminal (`--yes`, script), c'est `Q4_K_M`,
sinon la première présente parmi `Q4_K_S`, `Q4_0`, `Q5_K_M`, `Q5_K_S`, `Q6_K`,
`Q8_0`, `MXFP4`, sinon la plus petite. Dans un terminal, les quantisations du
dépôt sont affichées avec leur mémoire estimée au contexte servi, le plus grand
contexte qui tient dans le budget, et une **★ conseillée** proposée par défaut :
la plus fidèle qui tient (F16/BF16 jamais d'office, quantisations sous ~3 bits
signalées « dégradée »).

Ce qui reste garanti, et ce qui ne l'est plus :

- **Intégrité** : la révision (commit) et le SHA-256 de chaque fichier sont
  relevés sur l'API publique au moment du choix, puis imposés au
  téléchargement. Personne ne les a revus, contrairement à ceux du catalogue :
  c'est une confiance au premier usage, et la CLI l'affiche.
- **Licence** : celle que déclarent les model cards, pour le modèle de base et
  pour le GGUF. Vous l'acceptez comme pour le catalogue. Une licence absente ou
  inconnue d'EVARuntime est traitée comme non permissive : `--yes` la refuse.
- **Preuve** : même enregistrement désactivé, même recette du premier token
  avant activation.
- **Mémoire** : avant téléchargement, l'en-tête GGUF est lu à distance sur ses
  premiers mégaoctets (jamais les poids) : il donne le coût du cache KV par
  token, donc `(poids + KV f16 × contexte + 1 Gio) × 1,2` pour chaque
  quantisation. En-tête illisible : estimation d'après la taille des fichiers.
  Après téléchargement, l'estimation est refaite sur le fichier vérifié. Le
  modèle est enregistré avec un contexte de 8 192 tokens (moins si le modèle en
  accepte moins) et un slot ; ajustez `llama_params` dans le
  [registre](#6-registre-des-modèles-modelsyaml) au besoin. L'estimation du KV
  est conservatrice pour les architectures à fenêtre glissante (Gemma 3) ou à
  attention hybride : elle compte le cache plein sur toutes les couches.

**Vision.** Si le dépôt publie un projecteur multimodal (`mmproj-*.gguf`), la
CLI propose de l'installer (« Activer la vision ? », oui par défaut) ; sans
terminal ou avec `--yes`, il est installé d'office. `--vision` l'exige (erreur
si le dépôt n'en a pas), `--no-vision` garde le texte seul. Le projecteur est
choisi en F16, sinon BF16, Q8_0, F32, sinon le plus petit ; il est téléchargé
avec les poids (même révision, SHA-256 imposé), écrit sous un nom préfixé du
dépôt (`unsloth-gemma-3-4b-it-gguf-mmproj-F16.gguf`) pour que deux modèles
vision cohabitent, puis inscrit en `mmproj_path`/`mmproj_sha256` avec la
capability `vision`. Avant le téléchargement, son en-tête est lu à distance :
s'il produit des embeddings d'une autre dimension que le modèle texte, ou s'il
n'est pas un projecteur d'images, il est écarté (refusé avec `--vision`), car
llama-server refuserait le couple. Sa taille entre dans l'estimation mémoire.
Chaque image consomme des centaines de tokens : prévoyez le contexte en
conséquence. Une entrée du catalogue garde le contenu revu du catalogue.

Limites : pas de dépôt privé ni gated (aucun jeton n'est envoyé), pas de modèle
d'embeddings, et un projecteur publié dans un autre dépôt que les poids n'est
pas apparié. Dans ces cas, déclarez le modèle à la main.

#### Depuis la console d'administration

**Modèles → Hugging Face** fait le même parcours depuis le navigateur
(API : [`/admin/hub/*`](admin.md#télécharger-un-modèle-depuis-hugging-face)) :
estimation de chaque quantisation au contexte choisi, quantisation conseillée,
licence à accepter par une case, puis téléchargement de fond avec avancement,
annulation et reprise d'un partiel. Mêmes choix de dépôt, même épinglage
révision + SHA-256, même téléchargeur que la CLI. Différences voulues :

- **Emplacement** : la gateway n'écrit que dans `<répertoire des modèles>/hub`
  (`/models/hub` par défaut). Sous Linux, `/models` reste `root:llmservice`
  750, en lecture seule pour le service ; `install.sh` et `update.sh` créent
  `hub/` au nom de `llmservice` (`LLM_GATEWAY_MODELS_DIR` si vos modèles vivent
  ailleurs). Sans ce dossier, la console l'indique et renvoie vers
  `sudo evaruntime update` ou `evaruntime models pull`.
- **Preuve** : pas de recette du premier token. Le modèle est enregistré
  désactivé ; activez-le depuis la console, puis lancez un benchmark pour
  mesurer sa VRAM réelle.
- **Contexte** : choisi dans la console (borné par celui du modèle) ; refusé
  avant tout téléchargement si l'estimation dépasse le budget d'un hôte.
- **Vision** : un interrupteur, activé par défaut quand le dépôt publie un
  projecteur compatible, et le choix du projecteur (★ conseillé, badge
  compatible / incompatible / non vérifié). Un projecteur incompatible ne peut
  pas être choisi ; l'estimation de chaque quantisation compte le projecteur.
- **Proxy** : celui du service, `DOWNLOAD_PROXY` de `/etc/llm-gateway/env`
  ([détails](#derrière-un-proxy-sortant)) — jamais le `https_proxy` de la VM,
  que systemd ne transmet pas. La console affiche « via le proxy … » ou
  « connexion directe ».
- Un téléchargement à la fois ; mode local seulement (en cluster, les modèles
  vivent sur les nœuds).

### Vérifier avant d'exécuter, figer une version

```bash
# Le plan seul, sans rien modifier
curl -fsSL https://raw.githubusercontent.com/Tutanka01/EVARuntime/main/install.sh | sh -s -- --dry-run

# Chemin prudent : télécharger, lire, puis exécuter
curl -fsSLo install.sh https://raw.githubusercontent.com/Tutanka01/EVARuntime/main/install.sh
less install.sh
sh install.sh
```

Sans `--ref`, l'installation suit `main`. `--ref` accepte une branche ou un
tag ; sur un tag, `eva update` redéploie exactement cette version, sans
`git pull`. Pour lire le script de la même version que le code installé,
téléchargez-le depuis cette référence
(`https://raw.githubusercontent.com/Tutanka01/EVARuntime/<REF>/install.sh`) et
lancez-le avec `--ref <REF>`.

### Dépannage de l'installation

**« Aucun pilote NVIDIA détecté »** — installez le pilote puis redémarrez
(sur Ubuntu : `sudo ubuntu-drivers install && sudo reboot`), ou ajoutez
`--allow-no-gpu` pour un essai sur CPU, avec le plus petit modèle.

**Le runtime officiel est refusé.** Pilote NVIDIA sous 570, glibc plus
ancienne que 2.39 (Ubuntu 22.04, Jetson/JetPack 6) ou architecture sans binaire
publié : `setup` en donne la raison avant toute autre question et propose de
compiler le même tag sur l'hôte. Il vérifie d'abord la chaîne de compilation
(`git`, `cmake`, compilateur C++, `nvcc` pour CUDA) et liste ce qui manque, avec
la commande d'installation ; rien n'est compilé sans un `y` — ou `--yes`. Un
`--backend` explicite n'est jamais remplacé par une compilation, et sans
terminal ni `--yes` rien n'est demandé : `setup` s'arrête alors à l'étape
« Runtime llama.cpp b13468 », comme lorsqu'un binaire installé ne voit pas le
GPU à `llama-server --list-devices` (bibliothèques CUDA, pilote). Après une mise
à jour du pilote ou de l'OS, relancez `eva setup`. La compilation se lance aussi
à la main ; `setup` garde ensuite le runtime compilé tant qu'il passe les mêmes
vérifications (version, GPU visible) et poursuit avec le modèle et le premier
utilisateur.

```bash
eva runtime build             # compile llama.cpp b13468 (CUDA, Metal ou CPU) ; liste ce qui manque
eva setup                     # runtime compilé conservé, puis modèle, premier token, utilisateur
```

`eva runtime install` et `eva setup --backend …` resélectionnent, eux, le
binaire officiel.

**Un téléchargement expire (`Connection timed out`).** L'hôte sort sans doute
par un proxy : voir [Derrière un proxy sortant](#derrière-un-proxy-sortant).

**`nvidia-smi` est présent mais échoue** — le pilote est cassé : réparez-le.
Aucun repli silencieux vers le CPU n'est fait sur un hôte qui a un GPU.

**GPU à mémoire unifiée (GB10 / DGX Spark, Lenovo PGX, Jetson).** `nvidia-smi`
n'y rapporte pas `memory.total` : l'installeur ne peut pas mesurer le budget et
écrit `TOTAL_VRAM_GB=48.0` en le signalant. La mémoire du GPU est la RAM de
l'hôte, partagée avec le système : réglez `TOTAL_VRAM_GB` à la main dans
`/etc/llm-gateway/env` (voir « Budget VRAM sur GB10 » dans
[`architecture.md`](architecture.md)), puis `eva restart`. `setup` reconnaît ce
GPU et borne sa recommandation par ce budget.

<a id="relancer-la-commande"></a>**Relancer la commande** — sans risque :

- installation complète (configuration et commande `evaruntime` présentes) : le
  script ne change rien, sort en code `0` et indique les deux suites possibles,
  `sudo evaruntime setup` (reprend un `setup` interrompu, en sautant les étapes
  terminées) et `sudo evaruntime update` ;
- installation incomplète (configuration présente, commande `evaruntime`
  absente — transfert interrompu, ou `eva uninstall` sans `--purge`) : le
  script la reprend, installeur de la plateforme puis `setup`, sur la
  configuration et les secrets conservés.

**`setup` s'est arrêté** — corrigez la cause affichée et relancez `eva setup`.
Ce qui est fait est sauté : runtime déjà en place, modèle présent et vérifié,
utilisateur existant (aucune nouvelle clé ; `eva create-key <nom>`).

**La recette du premier token échoue** — le modèle reste enregistré mais
désactivé, et la fin de la sortie de la recette s'affiche. Diagnostic :
`eva logs -n 200` et `eva doctor` ; une fois corrigé, `eva models pull <ID>`
prouve et active le modèle.

**Pas de terminal** (provisioning automatisé) — sans `--yes`, l'étape `setup`
n'est pas lancée et le résumé affiche la commande à exécuter ; avec `--yes`,
elle s'exécute sans question.

### Au quotidien : la commande `eva`

| Commande | Rôle |
|---|---|
| `eva status` | service, `/health`, `/ready`, runtime, budget mémoire et registre |
| `eva logs -f` | journal du service (`-n 200` pour plus d'historique) |
| `eva start`, `eva stop`, `eva restart` | pilote le service ; `start` et `restart` attendent `/health` |
| `eva models list` | catalogue, adéquation à l'hôte, modèles installés et activés |
| `eva models pull <ID>` | ajoute un modèle du catalogue ou d'un dépôt Hugging Face (`org/nom[:quantisation]`) : licence, téléchargement, premier token, activation |
| `eva add-user <nom>`, `eva create-key <nom>` | nouvel utilisateur et sa clé API |
| `eva doctor` | diagnostic de l'hôte et de la configuration |
| `eva smoke` | recette du premier token de bout en bout |
| `eva update` | mise à jour depuis le checkout |
| `eva runtime update [--check]`, `eva runtime rollback` | met à jour `llama.cpp` vers la dernière release officielle (ou revient à `previous`) ; sous Linux, aussi déclenchable depuis la console |
| `eva uninstall` | désinstallation |
| `eva version` | versions de la gateway, du checkout et de `llama-server` |

Sous Linux, `eva` se relance via `sudo` (votre mot de passe peut être demandé)
et les commandes qui ouvrent la base prennent l'identité `llmservice`. Sous
macOS, `eva` tourne sous votre compte et ne demande `sudo` que pour piloter
launchd. `eva --help` liste toutes les commandes ; référence complète :
[guide administrateur](admin.md#la-commande-evaruntime).

### Mettre à jour et désinstaller

```bash
eva update               # met à jour depuis le checkout (options : eva update --help sous Linux)
eva uninstall            # demande confirmation ; conserve configuration, base, modèles et runtime
eva uninstall --purge    # supprime aussi l'état d'EVARuntime, après une seconde confirmation
```

- **Linux** : `eva update` lance `gateway/deploy/update.sh` depuis le checkout :
  `git pull --ff-only` (sauf checkout figé sur un tag), `doctor`, redémarrage,
  `/ready`, recette du premier token, et retour automatique à la version
  précédente en cas d'échec ([§11](#11-mise-à-jour)).
- **macOS** : `eva update` lance `gateway/deploy-macos/update.sh` : `git pull
  --ff-only` (sauf `--no-pull` ou checkout figé), redémarrage, `/ready`, recette
  du premier token, et retour automatique à la version précédente en cas d'échec.
- `eva uninstall` retire le service (et, sous Linux, les unités
  `evaruntime-runtime-update.path` et `evaruntime-runtime-update.service`), le
  code installé et la commande `evaruntime`. `--purge` supprime en plus l'état
  propre à EVARuntime : configuration et secrets, données (base, registre,
  sauvegardes, canal `runtime-update`), journaux et, sous Linux, le compte
  `llmservice`. Les chemins sont lus dans l'installation réelle.
- Même avec `--purge`, le répertoire des modèles, le runtime llama.cpp et le
  checkout source ne sont **jamais** supprimés : le script affiche leurs chemins
  et la commande pour les retirer à la main.

### Exposer la gateway en HTTPS

La gateway n'écoute qu'en local. Pour des clients sur d'autres machines,
posez nginx devant elle, avec un certificat TLS pour votre nom DNS
([§7](#7-certificat-tls)).

**Linux** :

```bash
sudo apt install nginx
sudo install -m 0644 <certificat.pem> /etc/ssl/certs/llm-gateway.crt
sudo install -m 0600 <cle-privee.pem> /etc/ssl/private/llm-gateway.key
sudo bash /usr/local/src/evaruntime/gateway/deploy/install.sh --mode local --nginx
sudoedit /etc/nginx/sites-available/llm-gateway    # server_name, plages IP de /admin/
sudo nginx -t && sudo systemctl reload nginx
```

Relancer l'installeur est sans risque : configuration, registre et secrets
sont conservés. Un vhost modifié localement n'est jamais écrasé (la version
livrée va dans `llm-gateway.new`), et un site qui échoue à `nginx -t` n'est
jamais laissé actif : l'installeur affiche alors la commande d'activation.
Détails : [§8](#8-configuration-nginx) et [§16](#16-durcissement-nginx-anti-slowloris-et-concurrence).

**macOS** : `brew install nginx`, puis `eva update --nginx` dépose
`deploy-macos/nginx.conf.macOS` dans `$(brew --prefix)/etc/nginx/servers/` s'il
n'y a pas déjà de vhost ; activez ensuite la recette TLS commentée en fin de
fichier ([reverse-proxy optionnel](#reverse-proxy-optionnel-nginx--homebrew)).

## Installation manuelle (avancée)

Les deux parcours ci-dessous posent la même installation pas à pas, depuis un
checkout que vous choisissez : utiles pour comprendre chaque pièce, pour
apporter votre propre build `llama-server` ou vos propres GGUF, ou quand la
[commande en une ligne](#installation-en-une-commande-recommandée) ne convient
pas. Les installeurs se terminent service démarré et commande `evaruntime`
posée ; `evaruntime setup` reste le moyen le plus court d'atteindre le premier
token. Le checkout d'où vous lancez l'installeur est inscrit dans la commande
`evaruntime` : `eva update` repart de lui, ne le placez pas dans `/tmp`.

### Déploiement macOS (Apple Silicon)

> **Note importante** : Le mode cluster n'est PAS supporté sur macOS. Seul le mode local (mono-nœud) est fonctionnel.

EVARuntime peut être déployé sur Mac avec puce Apple Silicon (M2/M3/M4). L'installation utilise `launchd` au lieu de `systemd` et `Homebrew` pour les dépendances.

#### Prérequis

- **macOS 14+ (Sonoma)** minimum sur un Mac avec puce Apple Silicon — c'est le plancher affirmé par l'en-tête de `gateway/deploy-macos/install.sh` ; le déploiement de référence validé tourne sous **macOS 26** sur Mac Studio M2 Ultra
- **Homebrew** installé ([https://brew.sh](https://brew.sh)) et Python 3.11+
- **llama.cpp** : rien à préparer. `evaruntime setup` (ou
  `evaruntime runtime install`) pose le binaire Metal officiel épinglé sous
  `~/Library/Application Support/evaruntime/llama.cpp/current/llama-server` et y
  pointe `LLAMA_SERVER_BIN`. Les mises à jour et retours arrière passent par
  la CLI uniquement (`evaruntime runtime update [--check]` et
  `evaruntime runtime rollback`, qui redémarrent le LaunchDaemon) : il n'y a
  pas d'unité de mise à jour console sous macOS, et la console affiche la
  commande CLI équivalente. Pour employer votre propre build (Homebrew ou
  compilation), voir le [guide de compilation macOS](build-llama-cpp-macos.md).

#### Architecture macOS vs Linux

| Composant | Linux (Ubuntu) | macOS |
|-----------|---------------|-------|
| Gestionnaire de service | systemd (`systemctl`) | launchd (`launchctl`) |
| Commande d'exploitation | `/usr/local/bin/evaruntime` (+ `eva`) | `$(brew --prefix)/bin/evaruntime` (+ `eva`) |
| Répertoire d'installation | `/opt/llm-gateway` | `~/Library/Application Support/evaruntime/gateway` |
| Données | `/var/lib/llm-gateway` | `~/Library/Application Support/evaruntime/data` |
| Logs | `/var/log/llm-gateway` | `~/Library/Application Support/evaruntime/logs` |
| Configuration | `/etc/llm-gateway/env` | `~/.config/evaruntime/env` |
| Modèles | `/models` | `~/Library/Application Support/evaruntime/models` |
| Runtime llama.cpp | `/opt/llama.cpp` | `~/Library/Application Support/evaruntime/llama.cpp` |
| GPU | CUDA (NVIDIA) | Metal (Apple Silicon natif) |
| Reverse-proxy | nginx (systemd, opt-in `--nginx`) | nginx (Homebrew, optionnel) |

##### Parité des deux arborescences (issue #29)

`gateway/deploy/` **fait foi** pour toute partie commune : un correctif appliqué
à un fichier présent dans les deux arbres doit être répliqué dans
`deploy-macos/`, sauf divergence explicitement déclarée.

Cette règle est appliquée par un garde automatique,
`gateway/tests/test_deploy_trees_parity.py`, exécuté à chaque CI (job
`gateway`) et lançable à la main :

```bash
cd gateway && python -m pytest tests/test_deploy_trees_parity.py -v
```

`smoke_test.sh` et `llm-gateway-backup.sh` ont une **source unique** dans
`gateway/deploy/` : ils ne différaient que par leurs chemins par défaut, qu'ils
choisissent désormais à l'exécution (`uname -s` : `Darwin` → `~/.config/evaruntime/env`
et `~/Library/Application Support/evaruntime/…`, sinon `/etc/llm-gateway/env` et
`/var/lib/llm-gateway/…` ; `LLM_GATEWAY_CONFIG_DIR`, `--env-file`, `DB_PATH` et
`BACKUP_DIR` restent prioritaires). `deploy-macos/` n'en a aucune copie :
`deploy-macos/install.sh` et `update.sh` les installent depuis `deploy/` dans
`~/Library/Application Support/evaruntime/gateway/deploy/`, avec le
`deploy-mode-lib.sh` que la recette source, et `deploy-macos/update.sh` exécute
`deploy/smoke_test.sh`. Relance en incident sur macOS (utilisateur courant, sans
`sudo`) :

```bash
bash "$HOME/Library/Application Support/evaruntime/gateway/deploy/smoke_test.sh"
```

Pour les sept fichiers encore présents dans les deux arbres, le garde maintient
un manifeste à deux politiques : **fonctions partagées** (libs divergentes par
nature dont les fonctions communes restent comparées) et **divergence
déclarée** (`install.sh`, `update.sh`, … — justification écrite dans le
manifeste). Il vérifie aussi les invariants transverses : aucune copie d'un
script à source unique ne réapparaît dans `deploy-macos/`, les deux installeurs
livrent ces scripts et leurs libs depuis `deploy/`, les deux `update.sh`
exécutent `deploy/smoke_test.sh`, le signal SEC-002 (`DEPLOY_HARDENING_KEYS`)
est porté par les deux copies, aucun chemin Linux ne réside dans
`deploy-macos/`, et les scripts des deux arbres passent `bash -n`.

En cas d'échec du garde : porter le changement sur l'autre copie, ou — si la
divergence est devenue légitime — la déclarer dans le manifeste avec sa
justification. Tout nouveau fichier dupliqué doit être déclaré : un fichier
commun non répertorié fait échouer la CI. Un fichier qui ne différerait que par
ses chemins plateformes doit passer en source unique plutôt qu'être recopié.

Les fichiers de **rôle équivalent mais de nom différent** — `deploy/nginx.conf`
(référence) et `deploy-macos/nginx.conf.macOS` — échappent au mécanisme par nom
(intersection des noms de fichiers) : ils sont appariés à part dans
`PAIRES_SEMANTIQUES` et comparés sur leurs **invariants communs** — rédaction
du journal d'accès (SEC-016), timeouts dérivés du registre (COR-009),
`client_max_body_size`, statuts 429, `Connection ""`, aucun `http2` actif — pas
à la ligne. Leurs divergences légitimes restent tolérées (TLS actif côté Linux
et recette commentée côté macOS, allowlist admin, chemins Homebrew) ; un écart
de timeout ou de rédaction entre les deux confs fait échouer la CI. Un contrôle
positif de mutation réinjecte les défauts d'origine de la copie macOS (timeout
court, `$request` brut, « Connection "upgrade" ») et prouve que le garde les
voit.

#### Installation depuis un checkout

```bash
git clone https://github.com/Tutanka01/EVARuntime.git "$HOME/src/EVARuntime"
cd "$HOME/src/EVARuntime/gateway/deploy-macos"

# 1. Afficher le plan (sans vérifier les prérequis ni modifier l'hôte)
bash install.sh --dry-run

# 2. Installer (SEUL mode supporté sur macOS) : service chargé, commande evaruntime posée
bash install.sh --mode local

# 3. Runtime Metal épinglé, premier modèle, premier utilisateur et sa clé
evaruntime setup

# 4. Diagnostic
evaruntime doctor
```

Le checkout est inscrit dans la commande `evaruntime` : gardez-le en place,
`eva update` repart de lui. L'installeur avertit encore « llama-server
introuvable » et suggère `brew install llama.cpp` : inutile si vous lancez
`evaruntime setup`, qui pose le runtime épinglé.

#### Obtenir un premier modèle

`evaruntime setup`, puis `eva models pull <ID>` pour les suivants, téléchargent
un modèle du [catalogue](#modèles-proposés), le vérifient, l'enregistrent et
prouvent son premier token avant de l'activer. Rien d'autre à faire.

Pour un modèle hors catalogue publié sur Hugging Face,
`eva models pull org/nom[:quantisation]` suit le même parcours
([détails](#un-modèle-hors-catalogue-dépôt-hugging-face)). Pour tout autre GGUF,
posez-le dans `~/Library/Application Support/evaruntime/models/` (la CLI Hugging
Face actuelle est `hf` ; `huggingface-cli` a été retirée de huggingface_hub
v1.0), puis déclarez-le comme ci-dessous.

#### Activer un modèle sur Mac — le double geste obligatoire

Un modèle déclaré à la main exige **deux modifications cohérentes**, sinon la
gateway **refuse de démarrer** (validation fail-closed documentée au
[§5](#les-trois-durcissements-posés-par-linstallateur)) :

1. **Le registre** — `~/Library/Application Support/evaruntime/data/models.yaml`
   est vide à l'installation (`models: []`). Remplacez la liste vide par votre
   entrée :

   ```yaml
   models:
     - id: "mon-modele-q4_k_m"
       path: "/Users/<user>/Library/Application Support/evaruntime/models/mon-modele-q4_k_m.gguf"
       vram_gb: 1.0
       enabled: true
       capabilities: [text_generation, streaming]
       llama_params:
         n_gpu_layers: 999    # tout offloader vers Metal (plafonné automatiquement)
         ctx_size: 4096
         parallel: 1
         flash_attn: true
   ```

2. **L'allowlist** — chaque entrée du registre (activée ou non) doit résider
   dans un répertoire listé par `ALLOWED_MODEL_DIRS` du fichier
   `~/.config/evaruntime/env`. Une installation neuve n'y inscrit que le
   répertoire des modèles standard :

   - GGUF posé dans `~/Library/Application Support/evaruntime/models/` → rien à
     faire ;
   - GGUF posé **ailleurs** (disque externe, dossier personnel…) → ajouter le
     répertoire parent **à la main** dans `~/.config/evaruntime/env`, sinon le
     démarrage échoue :

     ```ini
     ALLOWED_MODEL_DIRS=/Users/<user>/Library/Application Support/evaruntime/models,/Volumes/inference/gguf
     ```

Après ces deux gestes, validez, redémarrez, puis prouvez le premier token :

```bash
evaruntime doctor
evaruntime restart
evaruntime smoke --model mon-modele-q4_k_m
```

#### Commandes disponibles

##### install.sh — Installation complète

```bash
bash gateway/deploy-macos/install.sh --mode local [--dry-run]
```

**Options :**
- `--mode local` : Gateway mono-nœud (SEUL mode supporté sur macOS)
- `--dry-run` : Affiche le plan sans modifier le système (les prérequis ne sont
  vérifiés que par l'exécution réelle, ou par `install.sh --dry-run` à la racine
  du dépôt)

Fin d'installation : service chargé dans launchd (il démarre aussitôt),
registre vide, `TOTAL_VRAM_GB` dérivé du plafond « wired » de Metal
(`iogpu.wired_limit_mb` s'il est réglé, sinon 65 % de la RAM), commande
`evaruntime` et alias `eva` posés dans `$(brew --prefix)/bin`.

> **Note** : Le mode cluster n'est PAS supporté sur macOS. Toute tentative d'installer en mode cluster échouera.

##### update.sh — Mise à jour

```bash
eva update [--nginx] [--no-pull]   # équivaut à : bash <checkout>/gateway/deploy-macos/update.sh …
```

Le script exécute `git pull --ff-only` (sauf `--no-pull` ou checkout figé sur un
tag), sauvegarde le code, le venv, le plist et la configuration dans
`~/Library/Application Support/evaruntime/backup/` (trois dernières
sauvegardes), synchronise le code, redémarre le service en laissant finir les
[réponses en cours](#réponses-en-cours-pendant-un-arrêt), attend `/ready` puis
lance la recette du premier token. Un échec restaure la version précédente. La
commande `evaruntime` n'est rafraîchie qu'une fois la version validée.

Le plist installé est complété s'il lui manque les réglages d'arrêt propre
(`--timeout-graceful-shutdown`, `ExitTimeOut`) ; un port, un hôte ou des valeurs
que vous avez choisis sont conservés. Cette première mise à jour s'arrête encore
avec l'ancien plist : launchd coupe les réponses qui dépassent 20 s.

La mise à jour préserve :
- `~/.config/evaruntime/env` (hors clés de mode explicitement demandées)
- `~/Library/Application Support/evaruntime/data/gateway.db` (base de données)
- `~/Library/Application Support/evaruntime/models/` (modèles GGUF)

##### Reverse-proxy optionnel (nginx — Homebrew)

La gateway écoute en clair sur `127.0.0.1:8000` ; pour la mettre derrière nginx
(port 80, HTTPS local, poste partagé) :

```bash
brew install nginx
eva update --nginx
```

`--nginx` dépose `deploy-macos/nginx.conf.macOS` dans
`$(brew --prefix)/etc/nginx/servers/llm-gateway` seulement si aucun vhost n'y
existe ; un vhost présent et différent est conservé, la version livrée étant
écrite dans `~/.config/evaruntime/nginx-llm-gateway.conf.new`. Si `nginx -t`
échoue, le vhost déposé est aussitôt retiré.

La copie macOS réplique les invariants du conf de référence
(`gateway/deploy/nginx.conf`, [§8](#8-configuration-nginx) et
[§16](#16-durcissement-nginx-anti-slowloris-et-concurrence)) : journal d'accès
rédigé `eva_redacted` — aucun `username` ni email en clair (SEC-016) —
`error_log crit` sur `/admin/`, timeouts 900 s dérivés du registre (COR-009) sur
l'inférence et `/admin/`, anti-slowloris, `limit_conn` bornant les streams SSE,
`client_max_body_size 10m`, `Connection ""` (keepalive upstream).

Trois divergences sont volontaires, déclarées dans l'en-tête du fichier : TLS
inactif par défaut (recette HTTPS commentée en fin de fichier), `/admin/`
restreint à `127.0.0.1` (poste de développement, là où Linux autorise les plages
RFC1918 du réseau privé), chemins Homebrew
(`/opt/homebrew/var/log/nginx/llm-gateway-*.log`). La parité de ces invariants
est gardée par `tests/test_deploy_trees_parity.py` (paires sémantiques) :
toute divergence de timeout ou de rédaction entre les deux confs échoue en CI.

##### uninstall.sh — Désinstallation propre

```bash
eva uninstall [--yes] [--purge]   # équivaut à : bash gateway/deploy-macos/uninstall.sh
```

Le script affiche ce qu'il va retirer et **demande confirmation avant toute
action**, arrêt du service compris : un refus ne modifie rien. Il retire le
service launchd, le code et son venv, la commande `evaruntime` et l'alias `eva`
s'ils sont à EVARuntime. Il conserve la configuration (secrets), la base, les
journaux et les sauvegardes. Les modèles GGUF, le runtime llama.cpp et le
checkout source ne sont jamais supprimés, même avec `--purge` : leurs chemins
sont affichés avec la commande pour les retirer à la main.

**Options :**
- `--yes` : aucune question (vaut aussi pour la confirmation de `--purge`)
- `--purge` : supprime **aussi** configuration, base, registre, sauvegardes et
  journaux, après une seconde confirmation qui liste les chemins

Les anciennes options sont acceptées : `--force` vaut `--yes` ; `--keep-data`
et `--keep-config` décrivent désormais le comportement par défaut.

##### doctor-macos.sh — Diagnostic complet

```bash
eva doctor                     # équivaut à : bash gateway/deploy-macos/doctor-macos.sh
```

Vérifie l'état complet de l'installation et signale les problèmes potentiels.
Codes de sortie, les mêmes que `evaruntime doctor` sous Linux : `0` conforme,
`1` au moins un contrôle en échec, `2` erreur d'usage, `3` avertissements
seulement. Sortie texte seulement : `--json` est refusé (code `2`).

##### Variables d'override des chemins

Les scripts macOS lisent des variables d'environnement optionnelles pour
déplacer les répertoires standards. Exportez-les **avant** d'invoquer le script
(`EVARUNE_DATA_DIR=/… bash install.sh --mode local`) ; les changer entre deux
exécutions produit des installations divergentes.

| Variable | Défaut | Lue par |
|---|---|---|
| `EVARUNE_INSTALL_DIR` | `~/Library/Application Support/evaruntime/gateway` | `install.sh`, `update.sh`, `uninstall.sh`, `doctor-macos.sh` |
| `EVARUNE_DATA_DIR` | `~/Library/Application Support/evaruntime/data` | `install.sh`, `update.sh`, `uninstall.sh`, `doctor-macos.sh` |
| `EVARUNE_LOG_DIR` | `~/Library/Application Support/evaruntime/logs` | `install.sh`, `update.sh`, `uninstall.sh`, `doctor-macos.sh` |
| `EVARUNE_CONFIG_DIR` | `~/.config/evaruntime` | `install.sh` |
| `EVARUNE_MODELS_DIR` | `~/Library/Application Support/evaruntime/models` | `install.sh`, `uninstall.sh`, `doctor-macos.sh` |

Une variable liée au runtime lui-même : `LLAMA_BIN` désigne le chemin de
`llama-server` écrit dans le fichier env **au moment où `install.sh` génère la
configuration initiale** (défaut `$(brew --prefix)/bin/llama-server`). C'est
ensuite la clé `LLAMA_SERVER_BIN` du fichier `~/.config/evaruntime/env` qui
fait foi : `evaruntime setup` et `evaruntime runtime install` la pointent sur
`~/Library/Application Support/evaruntime/llama.cpp/current/llama-server`. Pour
pointer vers un build compilé depuis les sources, voir le [guide de compilation
macOS](build-llama-cpp-macos.md).

#### Gestion du service

Le service est géré automatiquement par `install.sh` et `update.sh`. Au
quotidien, passez par `eva`, qui demande `sudo` pour launchd :

```bash
eva status     # état launchd, /health, /ready, runtime, registre
eva stop       # sudo launchctl bootout system/com.evaruntime.gateway
eva start      # sudo launchctl bootstrap system /Library/LaunchDaemons/com.evaruntime.gateway.plist
eva restart    # sudo launchctl kickstart -k system/com.evaruntime.gateway
```

`start` et `restart` attendent que `/health` réponde. `stop` passe par
`bootout` : le plist pose `KeepAlive=true`, un processus simplement tué
serait relancé aussitôt.

#### Consulter les logs

```bash
eva logs -f    # suit gateway.log et gateway-error.log (fichiers déclarés par le plist)

# Logs en temps réel
tail -f "$HOME/Library/Application Support/evaruntime/logs/gateway.log"

# Erreurs uniquement
tail -f "$HOME/Library/Application Support/evaruntime/logs/gateway-error.log"
```

> **Attention** : ne mettez pas le tilde entre guillemets simples
> (`tail -f "~/Library/…"`) — dans ce cas `~` n'est pas étendu par le shell et
> `tail` cherche un fichier littéralement nommé `~/Library/…`. Les guillemets
> doubles autour de `$HOME` fonctionnent, ou sans guillemets si vous acceptez
> d'échapper l'espace.

#### Dépannage macOS

##### Metal est-il réellement utilisé ?

Un modèle peut tourner sur CPU sans aucune erreur — seul le débit s'effondre
(bottle Homebrew sans backend Metal, shader non compilé, couches non offlées).
Au chargement du modèle, les logs de `llama-server` doivent contenir :

```text
load_tensors: offloaded N/N layers to GPU     ← toutes les couches sur GPU
ggml_metal_init: picking default device: Apple M2 Ultra
ggml_metal_init: recommendedMaxWorkingSetSize = XXXXX MB
```

Si la ligne `offloaded` montre `0/N` ou si aucune ligne `ggml_metal_*`
(`ggml_metal_device_init`/`ggml_metal_library_init` selon la version) apparaît,
Metal n'est pas actif. Diagnostic complet, comparaison CPU/GPU et correction :
[guide de compilation macOS](build-llama-cpp-macos.md), section
« Vérifier que Metal est réellement utilisé ».

##### OOM mémoire unifiée (limite wired)

Sur Apple Silicon, macOS plafonne la mémoire que le GPU peut verrouiller
(« wired ») à environ 65–75 % de la RAM unifiée selon la machine. Symptôme
typique : allocation refusée ou crash de `llama-server` alors que le Moniteur
d'activité montre de la RAM libre ; le log annonce un
`recommendedMaxWorkingSetSize` nettement inférieur à la RAM installée.

```bash
# Valeur courante (0 = défaut système ≈ 65–75 % de la RAM)
sysctl iogpu.wired_limit_mb

# Exemple : relever le plafond à 112 Go sur une machine 128 Go
sudo sysctl iogpu.wired_limit_mb=114688

# Retour au défaut système
sudo sysctl iogpu.wired_limit_mb=0
```

Le réglage est immédiat mais **non persistant au redémarrage**, il ne crée pas
de mémoire et ne doit pas être poussé à 100 % de la RAM : macOS a besoin d'un
résident garanti (8–16 Go selon la configuration). Surveillez la pression
mémoire après changement.

Deuxième cause fréquente côté gateway : le budget d'admission
(`TOTAL_VRAM_GB`, `VRAM_OVERHEAD_GB`, `VRAM_SAFETY_MARGIN` dans
`~/.config/evaruntime/env`) dépasse ce que le plafond wired autorise. Une
installation neuve pose `TOTAL_VRAM_GB` à `iogpu.wired_limit_mb` s'il est réglé,
sinon à 65 % de la RAM (borne basse du défaut système), et ne le recalcule
jamais ensuite. Après un `sudo sysctl iogpu.wired_limit_mb=…`, alignez
`TOTAL_VRAM_GB` à la main sur le nouveau plafond (ou sur
`recommendedMaxWorkingSetSize` des logs), puis `eva restart` ;
`eva models list` recalcule alors les modèles adaptés. Réduire
`ctx_size`/`parallel` dans `models.yaml` reste le premier levier.

##### Port 8000 occupé

macOS n'embarque pas `ss` : utilisez `lsof`.

```bash
lsof -i :8000 -n -P
# COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME
# Python  12345 user   12u  IPv4  …      TCP 127.0.0.1:8000 (LISTEN)

kill <PID>          # processus parasite, puis relancer le service
```

##### Service launchd en boucle de redémarrage

Le plist pose `KeepAlive=true` : dès que le processus meurt, launchd le
relance. Un défaut au démarrage (allowlist, registre invalide, secret manquant)
donne donc une boucle silencieuse. Lire l'erreur exacte dans le fichier pointé
par `StandardErrorPath` :

```bash
tail -50 "$HOME/Library/Application Support/evaruntime/logs/gateway-error.log"

launchctl list com.evaruntime.gateway   # PID "-" = le processus ne tient pas
```

Corrigez la cause affichée (voir aussi
[doctor-macos.sh](#doctor-macossh--diagnostic-complet)), puis relancez :

```bash
eva restart    # ou : sudo launchctl kickstart -k system/com.evaruntime.gateway
```

### Déploiement local — premier token (Linux)

Ce parcours s'applique à une machine Linux équipée d'au moins un GPU NVIDIA :
la gateway et `llama-server` tournent sur le même hôte. Il pose chaque pièce à
la main — votre propre build de `llama.cpp`, un modèle déclaré à la main — et
atteint le même état que la [commande en une
ligne](#installation-en-une-commande-recommandée). Deux raccourcis existent :
`sudo evaruntime runtime install` remplace l'étape 3 par le binaire officiel
épinglé, `sudo evaruntime models pull <ID>` remplace l'étape 5 pour un modèle
du catalogue. Le parcours de production épinglé de
[§4](#parcours-production-complet--mode-local) reste utile ensuite.

Les chemins ne changent pas d'une étape à l'autre :

| Élément | Chemin |
|---|---|
| Checkout EVARuntime | `/opt/src/EVARuntime` |
| Sources llama.cpp | `/opt/src/llama.cpp` |
| Binaire lu par la gateway | `/opt/llama.cpp/current/llama-server` |
| GGUF | `/models/` |
| Configuration | `/etc/llm-gateway/env` |
| Registre actif | `/var/lib/llm-gateway/models.yaml` |

#### Étape 1 — vérifier le GPU et le compilateur CUDA

```bash
uname -m
nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap \
  --format=csv,noheader
command -v nvcc
nvcc --version
```

`nvidia-smi` doit lister le ou les GPU destinés à l'inférence, et `nvcc` doit
provenir du toolkit CUDA compatible avec leur pilote. La [section 2](#2-installation-de-llamacpp)
calcule ensuite l'architecture CUDA à transmettre à CMake : ne la fixez pas à
une valeur propre à un autre GPU.

#### Étape 2 — préparer les dépendances et le checkout

   ```bash
   sudo apt update
   sudo apt install -y \
     build-essential cmake ninja-build git libcurl4-openssl-dev \
     python3 python3-venv python3-pip sqlite3

   sudo install -d -m 0755 /opt/src
   sudo chown "$USER":"$(id -gn)" /opt/src

   # Uniquement si votre réseau impose un proxy sortant :
   # export http_proxy=http://proxy.example.net:3128
   # export https_proxy=http://proxy.example.net:3128
   # `sudo -E` à l'étape 4 transmet ces deux variables à pip.

   git clone https://github.com/Tutanka01/EVARuntime.git /opt/src/EVARuntime
   ```

#### Étape 3 — compiler `llama.cpp` avant d’installer la gateway

`install.sh` installe la gateway, mais ne télécharge ni ne compile
`llama-server`. Si vous n'avez pas besoin de votre propre build, sautez cette
étape : après l'étape 4, `sudo evaruntime runtime install` pose le binaire
officiel épinglé (`b13468`, SHA-256 vérifié). Sinon, ne passez pas à l’étape
suivante tant que le dernier `test` ci-dessous ne réussit pas.

```bash
export CUDACXX="$(command -v nvcc)"
test -x "$CUDACXX"

CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
  | awk '{gsub(/\./, ""); print}' | sort -u | paste -sd ';' -)"
test -n "$CUDA_ARCHITECTURES"

git clone https://github.com/ggml-org/llama.cpp.git /opt/src/llama.cpp
cd /opt/src/llama.cpp

cmake -S . -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDACXX" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target llama-server --parallel "$(nproc)"

RELEASE="manual-$(git rev-parse --short HEAD)"
sudo install -d -m 0755 "/opt/llama.cpp/releases/$RELEASE"
sudo install -m 0755 build/bin/llama-server \
  "/opt/llama.cpp/releases/$RELEASE/llama-server"
sudo ln -sfn "releases/$RELEASE" /opt/llama.cpp/.current-new
sudo mv -Tf /opt/llama.cpp/.current-new /opt/llama.cpp/current

test -x /opt/llama.cpp/current/llama-server
/opt/llama.cpp/current/llama-server --version
```

La [section 2](#2-installation-de-llamacpp) détaille les cas de build avancés,
mais cette étape suffit pour l’installation locale initiale.

#### Étape 4 — installer le socle gateway

L'installateur crée le service et ses secrets, mesure `TOTAL_VRAM_GB`, crée un
registre vide, pose la commande `evaruntime` (alias `eva`) et démarre la
gateway : `/health` répond, `/ready` attend un modèle prouvé.

   ```bash
   export EVA_SRC=/opt/src/EVARuntime
   bash "$EVA_SRC/gateway/deploy/install.sh" --mode local --dry-run
   sudo -E bash "$EVA_SRC/gateway/deploy/install.sh" --mode local

   sudo evaruntime status
   ```

#### Étape 5 — télécharger un petit modèle de recette

Raccourci : `sudo evaruntime models pull qwen2.5-0.5b-instruct-q4_k_m`
télécharge ce modèle du catalogue, le vérifie, l'enregistre et prouve son
premier token avant de l'activer — les étapes 5 et 6 en une commande.

À la main, déclarez uniquement ce modèle comme activé pour le premier test :

   ```bash
   sudo python3 -m venv /opt/src/hf-venv
   sudo -E /opt/src/hf-venv/bin/python -m pip install --upgrade pip huggingface-hub

   sudo install -d -m 0750 -o llmservice -g llmservice \
     /var/lib/llm-gateway/huggingface /models/qwen2.5-0.5b

   sudo -u llmservice env HF_HOME=/var/lib/llm-gateway/huggingface \
     http_proxy="${http_proxy:-}" https_proxy="${https_proxy:-}" \
     /opt/src/hf-venv/bin/hf download \
     Qwen/Qwen2.5-0.5B-Instruct-GGUF \
     --include '*q4_k_m*' \
     --local-dir /models/qwen2.5-0.5b

   sudo find /models/qwen2.5-0.5b -maxdepth 1 -type f -name '*.gguf' -print
   ```

   Ouvrez `/etc/llm-gateway/env` avec `sudoedit`. `install.sh` y a écrit
   `TOTAL_VRAM_GB` (somme des `memory.total` des GPU, en Gio) et
   `CUDA_VISIBLE_DEVICES` (ces mêmes GPU) ; si la mesure a échoué (pilote qui
   affiche `N/A`), il a laissé 48.0 et l'a signalé : mettez la capacité
   annoncée par le constructeur. Vérifiez ensuite :

   ```ini
   LLAMA_SERVER_BIN=/opt/llama.cpp/current/llama-server
   TOTAL_VRAM_GB=<capacité VRAM de la machine>
   VRAM_OVERHEAD_GB=2.0
   VRAM_SAFETY_MARGIN=0.05
   ALLOWED_MODEL_DIRS=/models
   DEFAULT_MODEL_ID=qwen2.5-0.5b-instruct-q4_k_m
   CUDA_VISIBLE_DEVICES=0
   ```

   Remplacez le contenu de `/var/lib/llm-gateway/models.yaml` par le registre
   minimal suivant. Le nom dans `path` doit être exactement celui affiché par
   `find` :

   ```yaml
   models:
     - id: "qwen2.5-0.5b-instruct-q4_k_m"
       path: "/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf"
       description: "Modèle de recette"
       vram_gb: 1.0
       enabled: true
       capabilities: [text_generation, streaming]
       llama_params:
         n_gpu_layers: 999
         ctx_size: 4096
         parallel: 1
         batch_size: 512
         ubatch_size: 256
         cache_type_k: "q8_0"
         cache_type_v: "q8_0"
         flash_attn: true
         threads: 8
         threads_http: 2
   ```

#### Étape 6 — démarrer et prouver le premier token

   ```bash
   sudo evaruntime restart          # relit env et registre, attend /health
   curl -i http://127.0.0.1:8000/ready

   sudo evaruntime smoke --model qwen2.5-0.5b-instruct-q4_k_m
   ```

`/ready` contrôle la structure ; seul `smoke_test.sh` charge le GGUF et prouve
le premier token SSE. Ajoutez TLS/nginx uniquement après ce succès local.

#### Première requête authentifiée

`smoke_test.sh` a prouvé un premier token avec une **clé éphémère**, créée puis
révoquée par la recette. Pour un usage réel, créez un utilisateur et
une clé API **pérennes**, puis adressez la première requête *authentifiée* sur
le chemin local direct `http://127.0.0.1:8000`.

> **Deux secrets distincts — à ne jamais confondre.**
> - `ADMIN_SECRET` (généré par `install.sh`, présent dans `/etc/llm-gateway/env`)
>   est le secret **administratif** : il protège les routes `/admin/*`
>   (utilisateurs, clés, modèles, statut). Ce n'est **pas** une clé
>   d'inférence.
> - Les routes `/v1/*` (lister les modèles, générer) s'authentifient avec la
>   **clé API d'un utilisateur**, au format `llmgw-…`. C'est elle qu'un client
>   envoie dans `Authorization: Bearer …`. Utiliser `ADMIN_SECRET` sur
>   `/v1/chat/completions` est rejeté en `401`.

La commande `evaruntime` passe par `sudo` puis prend l'identité du compte de
service `llmservice` avant d'ouvrir la base :

```bash
# 1. Créer un utilisateur (remplacez <username>, ex. : alice)
sudo evaruntime add-user <username>

# 2. Créer une clé API pour cet utilisateur.
#    La clé brute (llmgw-…) n'est affichée QU'UNE SEULE FOIS ; le serveur
#    n'en conserve que l'empreinte SHA-256. Copiez-la immédiatement.
sudo evaruntime create-key <username> --name local
```

```bash
# 3. Exporter la clé pour les exemples qui suivent (remplacez <votre_cle>)
export EVA_API_KEY="<votre_cle>"
```

```bash
# 4. Lister les modèles accessibles avec cette clé.
#    Chaque entrée porte un champ "id" : c'est CET identifiant (celui déclaré
#    dans models.yaml) qu'il faut envoyer dans "model" — pas le nom du fichier
#    .gguf, qui est le champ "path".
curl -fsS http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $EVA_API_KEY" | python3 -m json.tool

# 5. Première génération authentifiée — remplacez <model_id> par l'"id" listé
#    à l'étape 4 (pour le modèle de recette ci-dessus :
#    qwen2.5-0.5b-instruct-q4_k_m)
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $EVA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model_id>",
    "messages": [{"role": "user", "content": "Dis bonjour"}]
  }' | python3 -m json.tool
```

> **Le premier appel charge le modèle en VRAM — il peut être long.**
> Un modèle activé n'est pas maintenu en mémoire en permanence : la première
> requête qui le cible le **charge** (quelques secondes pour le modèle de
> recette, ~60–90 s pour un gros modèle de plusieurs dizaines de Go). Les
> requêtes suivantes sont nettement plus rapides, puis le modèle se décharge
> après `IDLE_TIMEOUT_SECONDS` sans requête. Ne prenez pas cette attente pour
> une erreur : la gateway met les requêtes concurrentes en file d'attente
> pendant le chargement. Le détail de ce comportement est dans
> [docs/api.md §10](api.md#10-comportement-au-premier-appel).

---

## Table des matières

- [Installation en une commande (recommandée)](#installation-en-une-commande-recommandée)
- [Installation manuelle (avancée)](#installation-manuelle-avancée) :
  [macOS](#déploiement-macos-apple-silicon),
  [Linux, premier token](#déploiement-local--premier-token-linux)

1. [Prérequis](#1-prérequis)
2. [Installation de llama.cpp](#2-installation-de-llamacpp)
3. [Téléchargement des modèles](#3-téléchargement-des-modèles)
4. [Installation du gateway](#4-installation-du-gateway)
5. [Configuration](#5-configuration)
6. [Registre des modèles (models.yaml)](#6-registre-des-modèles-modelsyaml)
7. [Certificat TLS](#7-certificat-tls)
8. [Configuration nginx](#8-configuration-nginx)
9. [Démarrage et vérification](#9-démarrage-et-vérification)
10. [Dashboard de monitoring](#10-dashboard-de-monitoring)
11. [Mise à jour](#11-mise-à-jour)
12. [Dépannage](#12-dépannage)
13. [Déploiement multi-nœuds (optionnel)](#13-déploiement-multi-nœuds-optionnel--avancé)
14. [Sauvegardes SQLite et restauration](#14-sauvegardes-sqlite-et-restauration)
15. [Durcissement systemd et profils mémoire](#15-durcissement-systemd-et-profils-mémoire)
16. [Durcissement nginx](#16-durcissement-nginx-anti-slowloris-et-concurrence)
17. [Rotation des logs journald](#17-rotation-des-logs-journald)
18. [Référence de configuration (variables d'environnement)](#18-référence-de-configuration-variables-denvironnement)

---

## 1. Prérequis

### Système

| Composant | Version minimale | Notes |
|-----------|-----------------|-------|
| Ubuntu | 22.04 LTS | 24.04 aussi supporté. Le runtime CUDA officiel posé par `evaruntime setup` exige glibc ≥ 2.39, donc Ubuntu 24.04 ; ailleurs, `evaruntime runtime build` |
| Python | 3.11+ | `python3 --version` |
| CUDA toolkit | 12.x | Seulement pour compiler `llama-server` (build manuel ou `evaruntime runtime build`) en mode local et sur chaque node-agent ; inutile avec le runtime officiel et sur l'orchestrateur cluster |
| Pilotes NVIDIA | 535+ | `nvidia-smi` sur les hôtes d'inférence, pas sur l'orchestrateur. Runtime officiel : 570+ (CUDA 12.8), 580+ et compute capability ≥ 7.5 (CUDA 13.5) |
| nginx | 1.18+ | Optionnel (`install.sh --nginx`). `apt install nginx`. La conf livrée est valide de 1.18 à 1.29 ; **HTTP/2 est activé automatiquement** par `install.sh`/`update.sh` dans la forme qu'accepte la version installée — [§8](#8-configuration-nginx) |
| Espace disque | 100 GB+ sur nœud GPU | À dimensionner sur la somme des GGUF activés (le seul profil MiniMax pèse ~248 GB). L'orchestrateur ne stocke que code, DB et registre |
| RAM hôte | 64 GB+ sur nœud GPU (128 GB = hôte de référence) | **Dépend des modèles activés** : un modèle `cpu_moe: true` garde ses experts FFN en RAM hôte. Table de dimensionnement en [§15](#15-durcissement-systemd-et-profils-mémoire). 4 GB suffisent sur l'orchestrateur cluster |

### Commandes exigées par les scripts de déploiement

Les préflights refusent de continuer si l'une de ces commandes manque. La liste
est **exhaustive** et **tenue à jour mécaniquement** : chaque script déclare ses
dépendances dans un tableau bash unique (`INSTALL_REQUIRED_COMMANDS`,
`AGENT_REQUIRED_COMMANDS`, …) et `gateway/tests/test_deploy_required_commands.py`
dérive de ces tableaux la liste qui doit figurer ci-dessous. Une dépendance
ajoutée à un script sans être documentée ici fait échouer la CI.

| Commande | Exigée par | Paquet Debian/Ubuntu |
|---|---|---|
| `awk` | `install.sh`, `update.sh` | `mawk` ou `gawk` (présent) |
| `chmod`, `chown`, `cp`, `id`, `mkdir`, `mktemp`, `mv`, `timeout` | `install.sh`, `update.sh` | `coreutils` (présent) |
| `find` | `install.sh`, `update.sh` | `findutils` (présent) |
| `python3` | tous | `python3` (≥ 3.11) |
| `systemctl` | tous | `systemd` (présent) |
| `useradd` | `install.sh` | `passwd` (présent) |
| `usermod` | `install.sh` **mode local** | `passwd` (présent) |
| `nvidia-smi` | `install.sh` / `update.sh` **mode local** | pilote NVIDIA — contournable par `--allow-no-gpu`, voir [§4](#4-installation-du-gateway) |
| `curl` | `update.sh` | `curl` — **à installer** |
| `git` | `update.sh`, `update-agent.sh` (sans `--no-pull`) | `git` — **à installer** |
| `rsync` | `install-agent.sh`, `update-agent.sh` | `rsync` — **à installer**, absent d'une Debian 13 minimale |
| `openssl` | `install-agent.sh` | `openssl` — **à installer** si absent |

Commandes **optionnelles** : absentes, elles ne bloquent pas l'installation mais
désactivent une fonction, et le script le dit.

| Commande | Fonction perdue si absente | Paquet |
|---|---|---|
| `nginx` | reverse-proxy TLS non configuré ([§8](#8-configuration-nginx)) | `nginx` |
| `sqlite3` | timer de sauvegarde quotidienne **non armé** ([§11](#11-mise-à-jour)) | `sqlite3` |
| `ufw` | aucune règle firewall créée sur le nœud ; à faire dans le firewall réseau | `ufw` |

```bash
# Orchestrateur / gateway mono-nœud
sudo apt install -y curl git sqlite3 nginx

# CHAQUE nœud GPU, avant install-agent.sh
sudo apt install -y rsync openssl
```

### Vérifications initiales

```bash
# Sur le serveur local ou CHAQUE node-agent (pas sur l'orchestrateur cluster)
# vérifier que le GPU est reconnu
nvidia-smi

# Résultat attendu : au moins un GPU NVIDIA apparaît sans erreur.

# Vérifier Python
python3 --version   # doit afficher 3.11 ou supérieur

# Si Python 3.11 absent :
sudo apt install python3.11 python3.11-venv python3.11-dev
```

### Planifier avant d'installer

`evaruntime setup` est le parcours court : runtime épinglé par EVARuntime,
modèle du catalogue, premier token prouvé, sans plan à relire. Les trois couches
ci-dessous restent la voie où vous épinglez et relisez tout vous-même (matrice
runtime, calibration, seuil TTFT). Elles sont volontairement séparées ; deux
écrivent, mais pas au même moment ni avec la même autorité :

| Couche | Commande | Privilèges | Effet sur l'hôte |
|---|---|---|---|
| Planification | `evaruntime bootstrap-plan` | lecture seule | **aucun** — produit un document |
| Installation du socle | `bash gateway/deploy/install.sh` | `root` | utilisateur système, venv, systemd, secrets, commande `evaruntime` (nginx avec `--nginx`) |
| Application relue | `evaruntime bootstrap-apply … --apply` | `root` sur le parcours supporté | runtime, modèles, registre, preuves et raccord de l'EnvironmentFile |

`install.sh` reste la seule voie supportée pour poser le **service**. Sur une
machine neuve il accepte que `llama-server` soit encore absent : `/health` et
les routes d'administration démarrent, tandis que `/ready` reste honnêtement
rouge jusqu'à l'application du plan. `bootstrap-apply` pose ensuite le runtime
sous `/opt/llama.cpp/current/llama-server`, télécharge le modèle, le calibre et
prouve le premier token à travers le chemin public.

`bootstrap-plan` inventorie l'hôte, résout quel `llama-server` conviendrait,
filtre le catalogue de modèles approuvés et rend cette séquence — **sans rien
télécharger, compiler ni écrire**. Le seul sous-processus qu'il puisse lancer
est `llama-server --version`, et seulement si on lui fournit `--llama-bin`.

L'intérêt pratique : le plan se lit, se discute et se colle dans un ticket avant
qu'une machine ne soit touchée, et il dit *pourquoi* chaque choix a été fait —
là où un installeur ne dit que ce qu'il a fait.

```bash
# Sur l'hôte cible, après installation du socle (§4). La planification ne fait
# que lire ; `evaruntime` passe par sudo pour lire la configuration du service.
sudo evaruntime bootstrap-plan --models-dir /models
```

Sans `--pin-version`/`--pin-commit`, le plan sort **bloqué** et ne propose aucune
étape : le planificateur refuse d'inventer un numéro de build. Référence complète
des options et des exit codes :
[guide administrateur, section 9](admin.md#9-planificateur-damorçage--bootstrap-plan).

Épingler la version ne suffit pas à rendre le plan **applicable** : la matrice
d'artefacts livrée avec EVARuntime ne porte aucune empreinte et aucune URL
d'archive, de sorte que seule la voie du build local y est éligible. Pour que
`bootstrap-apply` installe réellement un runtime, fournissez votre propre matrice
avec `--runtime-variants`, à partir du modèle commenté installé avec le service :

```bash
sudo install -d -m 0755 /etc/evaruntime
sudo install -m 0644 \
  /opt/llm-gateway/deploy/runtime-variants.yaml.example \
  /etc/evaruntime/runtime-variants.yaml
sudoedit /etc/evaruntime/runtime-variants.yaml
# relever les vraies empreintes — le fichier refuse de se charger tant que les
# marqueurs REMPLACER y figurent
sudo evaruntime bootstrap-plan --json --strict \
    --pin-version b6210 --pin-commit <sha_git> --min-build 6120 \
    --runtime-variants /etc/evaruntime/runtime-variants.yaml \
    --models-dir /models > /tmp/plan.json
```

Le fichier **remplace** la matrice livrée : redéclarez-y la variante
`local-build` si vous voulez conserver cette voie. Champs, contrôles et méthode
de relevé : [guide administrateur, section 9](admin.md#épingler-son-runtime----runtime-variants).

Si `--models-dir` contient déjà les GGUF du catalogue et qu'un manifeste de
provenance les atteste, le plan **ne propose pas de les retélécharger** : l'étape
`download_model` disparaît, le volume annoncé est décompté, et seule la
vérification d'empreinte subsiste. Un fichier présent dont la **taille** diffère
de celle épinglée bloque le plan au lieu d'être écrasé. Le détail des trois cas —
et pourquoi le plan n'a jamais à hacher les fichiers pour conclure — est dans le
[guide administrateur, section 9](admin.md#artefacts-déjà-présents-sur-lhôte).

Les sections 2 et 3 qui suivent décrivent la procédure manuelle de secours
(compilation de llama.cpp, téléchargement des GGUF). Le parcours de production
automatisé et copiable se trouve en [§4](#parcours-production-complet--mode-local).

---

## 2. Installation de llama.cpp

Sur une installation posée par `install.sh`, le chemin court est
`sudo evaruntime runtime install` : binaire officiel épinglé (`b13468`), taille
et SHA-256 vérifiés, publié sous `/opt/llama.cpp/releases/` derrière le lien
`current`. Quand ce binaire ne peut pas tourner (pilote, glibc, architecture),
`sudo evaruntime runtime build` compile le même tag sur l'hôte et le publie au
même endroit.

La procédure ci-dessous compile `llama-server` à la main, au commit de votre
choix, avec le toolkit CUDA et l'architecture détectés sur l'hôte. Elle publie
ensuite le binaire sous le chemin atomique lu par la gateway.

```bash
# Dépendances de compilation
sudo apt install -y build-essential cmake ninja-build git libcurl4-openssl-dev

# CUDACXX doit désigner le toolkit CUDA adapté au pilote et au GPU.
export CUDACXX="$(command -v nvcc)"
test -x "$CUDACXX"

# CMake accepte une liste séparée par des points-virgules pour des GPU variés.
CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
  | awk '{gsub(/\./, ""); print}' | sort -u | paste -sd ';' -)"
test -n "$CUDA_ARCHITECTURES"
printf 'Architectures CUDA : %s\n' "$CUDA_ARCHITECTURES"

sudo install -d -m 0755 /opt/src
sudo chown "$USER":"$(id -gn)" /opt/src
git clone https://github.com/ggml-org/llama.cpp.git /opt/src/llama.cpp
cd /opt/src/llama.cpp

# Compiler et ne construire que le serveur.
cmake -S . -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDACXX" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF

cmake --build build --target llama-server --parallel "$(nproc)"

# Publier une release immuable derrière le même lien que bootstrap-apply.
RELEASE="manual-$(git rev-parse --short HEAD)"
sudo install -d -m 0755 "/opt/llama.cpp/releases/$RELEASE"
sudo install -m 0755 build/bin/llama-server \
  "/opt/llama.cpp/releases/$RELEASE/llama-server"
sudo ln -sfn "releases/$RELEASE" /opt/llama.cpp/.current-new
sudo mv -Tf /opt/llama.cpp/.current-new /opt/llama.cpp/current

# Vérifier l'installation
/opt/llama.cpp/current/llama-server --version
```

> **Note :** La compilation prend 5 à 15 minutes selon la machine.
> La commande déduit `CMAKE_CUDA_ARCHITECTURES` depuis `nvidia-smi`. Si le
> toolkit choisi ne reconnaît pas l'architecture annoncée, installez un toolkit
> CUDA plus récent, définissez `CUDACXX` vers son `nvcc`, puis reconfigurez.
>
> La voie manuelle ne fabrique pas le manifeste de provenance de
> `bootstrap-apply`. Elle exige donc une attestation et une mise à jour manuelles
> de `LLAMA_SERVER_MIN_BUILD` avant production.

---

## 3. Téléchargement des modèles

Pour un modèle du [catalogue approuvé](#catalogue-de-modèles-approuvés-amorçage),
`sudo evaruntime models pull <ID>` fait tout : licence, téléchargement à
révision figée et SHA-256 vérifié, enregistrement désactivé, premier token
prouvé, activation (`eva models list` pour choisir). La même commande accepte
un dépôt Hugging Face public, `sudo evaruntime models pull org/nom[:quantisation]`
([hors catalogue](#un-modèle-hors-catalogue-dépôt-hugging-face)). Les
téléchargements ci-dessous restent la voie libre, pour tout autre GGUF : dépôt
privé ou gated, projecteur multimodal, embeddings.

Le gateway supporte plusieurs modèles simultanément. Chaque modèle est un fichier
`.gguf` indépendant. Télécharger ceux que vous souhaitez proposer, puis les déclarer
dans le [registre des modèles](#6-registre-des-modèles-modelsyaml).

En mode local, exécuter ces commandes sur le gateway. En mode cluster, les
exécuter sur chaque nœud GPU éligible (ou monter un stockage partagé) et conserver
strictement les mêmes chemins absolus; l'orchestrateur ne télécharge aucun GGUF.

```bash
# Installer huggingface-cli
pip3 install huggingface-hub

# Créer le répertoire des modèles
sudo mkdir -p /models
```

### Modèle principal — Llama 3.3 70B Q4_K_M (~42 GB)

Qualité élevée ; vérifier qu'environ 42 Go de VRAM sont disponibles avant de
l'activer.

```bash
huggingface-cli download bartowski/Llama-3.3-70B-Instruct-GGUF \
  --include "*Q4_K_M*" \
  --local-dir /models/

ls -lh /models/*.gguf
# → Llama-3.3-70B-Instruct-Q4_K_M.gguf  ~42G
```

### Modèle léger — Llama 3.1 8B Q4_K_M (~5 GB)

Idéal en complément du 70B : faible consommation VRAM, démarrage rapide.
Peut tourner en parallèle du 70B si le budget VRAM le permet.

```bash
huggingface-cli download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
  --include "*Q4_K_M*" \
  --local-dir /models/

# → Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf  ~5G
```

### Modèles vision (multimodaux)

Les modèles capables de traiter des images (LLaVA, Qwen2-VL, InternVL, etc.)
nécessitent **deux fichiers GGUF** : le modèle principal et le **projecteur multimodal**
(`mmproj`). Sans le fichier mmproj, llama-server retourne HTTP 500 sur toute
requête contenant une image, même si la capability `vision` est déclarée.

```bash
# Exemple avec LLaVA 1.6 Mistral 7B
huggingface-cli download bartowski/llava-v1.6-mistral-7b-GGUF \
  --include "*Q4_K_M*" "*mmproj*" \
  --local-dir /models/

ls -lh /models/llava*
# → llava-v1.6-mistral-7b-Q4_K_M.gguf          ~4.4G   ← modèle principal
# → llava-v1.6-mistral-7b-mmproj-f16.gguf       ~0.6G   ← projecteur CLIP (requis)
```

Le `mmproj_path` est déclaré dans `models.yaml` — voir section 6 pour la structure complète.

> **Note :** Avec llama.cpp ≥ mai 2025, le flag `-hf org/repo` télécharge le mmproj
> automatiquement depuis HuggingFace. Pour les fichiers locaux (notre cas), le champ
> `mmproj_path` et son `mmproj_sha256` sont **toujours obligatoires** pour vision.

### Budget VRAM — planification

| Modèle | Fichier | Poids VRAM | KV cache | Total estimé |
|--------|---------|------------|----------|--------------|
| Llama 3.3 70B Q4_K_M | `Llama-3.3-70B-Instruct-Q4_K_M.gguf` | ~38–40 GB | ~2.5 GB (4 slots × 8K, Q8) | ~42 GB |
| Llama 3.1 8B Q4_K_M | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | ~4.5 GB | ~1 GB (8 slots × 8K, Q8) | ~5.5 GB |
| LLaVA 1.6 Mistral 7B Q4_K_M | `llava-v1.6-mistral-7b-Q4_K_M.gguf` + mmproj | ~4.4 GB + 0.6 GB mmproj | ~1 GB | ~6 GB |

**Exemple pour un GPU de 48 Go :**
- Budget net disponible = 48 − 2 (overhead) − 2.4 (marge 5%) = **43.6 GB**
- 70B seul : 42 GB ≤ 43.6 GB ✓
- 70B + 8B simultanément : 42 + 5.5 = 47.5 GB > 43.6 GB → éviction LRU automatique

> **La VRAM n'est pas la seule contrainte.** Les modèles MoE déclarés avec
> `cpu_moe: true` (`--cpu-moe`) laissent leurs experts FFN **en RAM hôte** : ils
> ne consomment presque pas de VRAM, mais exigent des dizaines — voire des
> centaines — de gigaoctets de RAM, et cette RAM est comptée dans le cgroup
> systemd du service. Avant d'activer un modèle, consulter la table
> « modèle → RAM hôte requise → VRAM requise » de
> [§15](#15-durcissement-systemd-et-profils-mémoire).

### Catalogue de modèles approuvés (amorçage)

Les téléchargements ci-dessus sont manuels et libres. Le planificateur
d'amorçage, lui, ne propose que ce qui figure dans un **catalogue de modèles
approuvés** : `gateway/bootstrap/catalog.yaml`.

Ce fichier **n'est pas le registre opérationnel**. `models.yaml` décrit ce que
*cette* installation sert, avec des chemins locaux et des `vram_gb` calibrés ; le
catalogue décrit ce que le bootstrap a le **droit** de proposer au téléchargement.
Les deux ne se recouvrent jamais et n'ont pas le même cycle de vie : le registre
est une conséquence du catalogue, jamais l'inverse.

Chaque entrée distingue explicitement :

| Champ | Ce qu'il fixe |
|---|---|
| `license.base_model` | licence du **modèle de base** (dépôt d'origine) |
| `license.fine_tune` | licence du **fine-tune / de la quantisation GGUF** publiée |
| `license.redistribution_allowed` | droit de recopier le GGUF vers un miroir interne |
| `license.gated` | dépôt exigeant une acceptation nominative et un jeton |
| `license.operator_acceptance_required` | acceptation explicite avant tout téléchargement |
| `source.revision` | SHA de commit **de 40 caractères** — une branche n'est pas une révision, elle bouge |
| `source.files[].sha256` | empreinte de chaque fichier de l'ensemble |
| `resources` | **estimations** conservatrices, jamais des mesures |

La licence du **logiciel de téléchargement** (`huggingface_hub`, Apache-2.0) est
commune à toutes les entrées et vit au niveau du catalogue. Une licence dont
l'identifiant n'est pas connu du chargeur fait **échouer le chargement** : on ne
devine pas une licence.

**Règle fail-closed.** Une entrée dont la révision ou l'un des SHA-256 vaut `null`
est chargée, listée et visible — mais marquée `pending` et **écartée de toute
planification de téléchargement**, avec un constat bloquant qui dit comment
l'épingler. L'entrée reste dans le catalogue à dessein : la faire disparaître
priverait l'opérateur de l'information qui lui permet de la corriger. Une entrée
bloquée est un désagrément ; un SHA inventé transforme la vérification
d'intégrité en théâtre.

Deux entrées sont livrées, toutes deux Apache-2.0 de bout en bout, non gated, et
destinées à la recette du premier token — **pas à la production** :

| Identifiant | Dépôt | Quantisation | Taille |
|---|---|---|---|
| `qwen2.5-0.5b-instruct-q4_k_m` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | Q4_K_M | ~0,46 Go |
| `smollm2-360m-instruct-q8_0` | `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` | Q8_0 | ~0,36 Go |

La seconde vient d'un éditeur distinct pour que la recette du premier token ne
dépende pas de la disponibilité d'un unique dépôt.

Leurs révisions et empreintes sont **réelles** : relevées le 2026-07-31 sur l'API
publique Hugging Face et recoupées avec l'en-tête `X-Linked-Etag`. Pour les
revérifier — lecture publique, aucun jeton requis :

```bash
# Révision (champ `sha`) et empreinte de chaque fichier (`siblings[].lfs.sha256`)
curl -s "https://huggingface.co/api/models/<repo_id>?blobs=true" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); \
      print(d["sha"]); \
      [print(s["rfilename"], s.get("lfs",{}).get("sha256"), s.get("size")) \
       for s in d["siblings"]]'

# Recoupement : les deux endpoints doivent donner le même SHA-256
curl -sI "https://huggingface.co/<repo_id>/resolve/<revision>/<fichier>" | grep -i x-linked-etag
```

Les fichiers d'une entrée forment un **ensemble indivisible** : shards GGUF et
projecteur `mmproj` se téléchargent ensemble ou pas du tout. Le chargeur refuse
une série de shards incomplète ou non contiguë, et un `mmproj` manquant quand le
runtime le déclare nécessaire.

Enfin, les valeurs de `resources` ne doivent jamais être recopiées telles quelles
dans le `vram_gb` du registre : ce sont des estimations, que seule une
calibration par chargement réel remplace par des pics observés — voir
[Estimé contre mesuré](architecture.md#estimé-contre-mesuré).

---

## 4. Installation du gateway

### Choisir le parcours

| Mode | Quand l'utiliser | Hôte gateway | Nœuds GPU |
|------|-------------------|--------------|-----------|
| `local` | un serveur GPU autonome | gateway + SQLite + `llama-server` (+ nginx avec `--nginx`) | aucun agent |
| `cluster` | plusieurs serveurs GPU | orchestrateur + SQLite, sans accès GPU (+ nginx avec `--nginx`) | un `node_agent` par serveur |

Le mode local est le seul défaut implicite d'une installation neuve ; c'est
aussi celui que pose la [commande en une
ligne](#installation-en-une-commande-recommandée). En production, toujours
écrire le mode dans la commande et commencer par le plan non destructif. Clonez
dans un répertoire **durable** : l'installeur inscrit ce checkout dans la
commande `evaruntime`, et `eva update` repart de lui.

```bash
# Cloner le projet (checkout conservé)
sudo git clone https://github.com/Tutanka01/EVARuntime.git /usr/local/src/evaruntime

# Parcours A — mono-nœud
bash /usr/local/src/evaruntime/gateway/deploy/install.sh --mode local --dry-run
sudo bash /usr/local/src/evaruntime/gateway/deploy/install.sh --mode local

# Parcours B — orchestrateur multi-nœuds
bash /usr/local/src/evaruntime/gateway/deploy/install.sh --mode cluster --dry-run
sudo bash /usr/local/src/evaruntime/gateway/deploy/install.sh --mode cluster
```

| Option | Effet |
|---|---|
| `--mode local\|cluster` | mode à installer (`--cluster` reste accepté comme alias) |
| `--allow-mode-change` | autorise le changement de mode d'une installation existante |
| `--allow-no-gpu` | mode local sans GPU NVIDIA (voir ci-dessous) |
| `--nginx` | pose aussi le vhost nginx ([§8](#8-configuration-nginx)) ; sans elle, rien n'est écrit sous `/etc/nginx` |
| `--dry-run` | préflight complet, en lecture seule |

`--dry-run` ne requiert pas root et n'exécute ni écriture, ni `pip`, ni `git`,
ni `systemctl` : il liste **tous** les points bloquants en une passe et sort en
code `1` s'il y en a un.

#### Installer en mode local sur un hôte sans GPU — `--allow-no-gpu`

En mode local, le préflight exige `nvidia-smi` et **refuse** l'installation s'il
est absent. Ce refus est délibéré : un gateway local sans GPU ne peut rien
offloader. Il existe pourtant des cas légitimes — banc CPU, recette de bout en
bout, maquette d'intégration — et le contournement pratiqué jusqu'ici consistait
à éditer le script, ce qui ne laissait **aucune trace** : ni dans la
configuration, ni dans le diagnostic.

```bash
# Refusé : l'hôte n'a pas de GPU et rien ne l'assume
sudo bash install.sh --mode local
# → le message liste les trois conduites à tenir possibles

# Accepté : l'absence de GPU est ASSUMÉE, et tracée
sudo bash install.sh --mode local --allow-no-gpu
```

L'option écrit `ALLOW_NO_GPU=true` dans `/etc/llm-gateway/env`. Conséquences :

- `evaruntime doctor` rapporte `gpu_inventory` en **`skip` / `gpu_absence_declared`**
  — « pas de GPU, par décision » — au lieu de **`warn` / `nvidia_smi_unavailable`**
  — « GPU attendu mais absent ». Deux diagnostics distincts, deux verdicts
  distincts : le premier ne colore pas le rapport, le second reste un signal ;
- si un GPU apparaît plus tard alors que la clé est encore là, doctor le signale
  en `warn` / `gpu_waiver_stale` : une renonciation ne doit pas survivre au
  matériel qui la justifiait. Retirez la clé, ou relancez `install.sh` sans
  l'option — l'installateur remet `ALLOW_NO_GPU=false` dès qu'il détecte un GPU ;
- rien d'autre ne change : aucun offload GPU, `TOTAL_VRAM_GB` et les attentes de
  latence sont à adapter à la main.

`update.sh` relit cette décision avant son préflight : en mode local,
`nvidia-smi` reste obligatoire par défaut, mais une installation portant déjà
`ALLOW_NO_GPU=true` reste mise à jour sans nouvelle option ni modification du
script. Sans cette trace persistée, la mise à jour conserve le refus historique
et explique comment déclarer le banc CPU par `install.sh --allow-no-gpu`.

En mode cluster, l'option est sans objet — l'orchestrateur n'a jamais de GPU
local — et le script le dit.

Le script effectue automatiquement :

1. Création de l'utilisateur système `llmservice` (sans shell, sans home)
2. Ajout au groupe `render,video` pour l'accès GPU
3. Création des répertoires (`/opt/llm-gateway`, `/var/lib/llm-gateway`, `/var/log/llm-gateway`, `/etc/llm-gateway`)
4. Copie du code source (`gateway`, `cluster/`, `bootstrap/` avec son
   catalogue et `advisor/`) et création du virtualenv Python
5. Installation des dépendances Python
6. **Génération automatique des secrets** (`INTERNAL_API_KEY`, `ADMIN_SECRET`)
   dans `/etc/llm-gateway/env`, avec `TOTAL_VRAM_GB` mesuré (somme des
   `memory.total` de `nvidia-smi`, en Gio ; 48.0 et un avertissement si la
   mesure échoue) et `CUDA_VISIBLE_DEVICES` sur tous les GPU
7. Création d'un registre **vide** (`models: []`) dans
   `/var/lib/llm-gateway/models.yaml` (writable par le service pour les
   mutations admin atomiques; les secrets restent sous `/etc`)
8. Enregistrement du service systemd et activation
9. Initialisation de la base de données SQLite
10. Installation de la commande `/usr/local/bin/evaruntime` et de son alias
    `eva` (si aucun `eva` n'existe déjà)
11. En mode local, démarrage du service : `/health` répond, `/ready` attend un
    modèle prouvé. En cluster, le service est activé mais pas démarré : la
    topologie et `AGENT_SECRET` doivent d'abord être renseignés

À la fin du script, les prochaines étapes sont affichées — en mode local,
`sudo evaruntime setup`. Les secrets générés ne le sont pas, pour ne pas finir
dans un journal de provisioning.

> **Important :** lire l'`ADMIN_SECRET` dans le fichier protégé :
> `sudo grep '^ADMIN_SECRET=' /etc/llm-gateway/env`.

L'installateur conserve tout fichier `env`, `models.yaml` ou `nodes.yaml`
existant. Il déduplique uniquement les clés de mode qu'il gère et ne régénère
jamais un secret déjà configuré. Une ancienne installation dont le registre
est sous `/etc/llm-gateway/models.yaml` est copiée sans suppression vers
`/var/lib/llm-gateway/models.yaml`; le reste de `env` demeure inchangé.

### Parcours production complet — mode local

Ce parcours est la référence « machine neuve → premier token ». Il n'emploie
aucun fichier secret intermédiaire et ne demande aucune édition manuelle de
`models.yaml`. Remplacez les valeurs entre chevrons ; ne recopiez jamais une
empreinte d'exemple.

1. Poser le socle, sans exiger un runtime déjà présent :

   ```bash
   sudo install -d -m 0755 /opt/src
   sudo chown "$USER":"$(id -gn)" /opt/src
   git clone https://github.com/Tutanka01/EVARuntime.git /opt/src/EVARuntime
   sudo bash /opt/src/EVARuntime/gateway/deploy/install.sh --mode local
   ```

   Une installation neuve livre un registre vide et démarre le service :
   `/health` répond avant les artefacts ; `/ready` reste non prêt tant que le
   runtime et un modèle n'ont pas été prouvés.

2. Épingler l'archive runtime et produire un plan strict :

   ```bash
   sudo install -d -m 0755 /etc/evaruntime
   sudo install -m 0644 \
     /opt/llm-gateway/deploy/runtime-variants.yaml.example \
     /etc/evaruntime/runtime-variants.yaml
   sudoedit /etc/evaruntime/runtime-variants.yaml

   sudo evaruntime bootstrap-plan --json --strict \
     --pin-version <bNNNNN> \
     --pin-commit <sha_git_du_tag> \
     --min-build <premier_build_corrige> \
     --runtime-variants /etc/evaruntime/runtime-variants.yaml \
     --models-dir /models \
     --model qwen2.5-0.5b-instruct-q4_k_m \
     > /tmp/evaruntime-plan.json
   ```

   Le code attendu est `0`. Un code `1`, `2`, `3` ou `4` doit être traité avant
   l'application ; avec `--strict`, un avertissement n'est pas accepté comme
   dette implicite de production.

3. Configurer TLS et nginx ([§7](#7-certificat-tls),
   [§8](#8-configuration-nginx) : relancer `install.sh --mode local --nginx`),
   puis vérifier le mono-worker déjà démarré :

   ```bash
   sudo evaruntime status
   curl -fsS http://127.0.0.1:8000/health
   ```

   À ce stade, un `/ready` non-200 est normal : le lien runtime et les GGUF ne
   sont pas encore publiés.

4. Déclarer une seule fois les arguments relus, simuler, puis appliquer :

   ```bash
   BOOTSTRAP_ARGS=(
     --allowed-root /opt/llama.cpp
     --allowed-root /models
     --allowed-root /var/lib/llm-gateway
     --allowed-root /etc/llm-gateway
     --models-dir /models
     --registry /var/lib/llm-gateway/models.yaml
     --runtime-root /opt/llama.cpp
     --calibration-report-dir /var/lib/llm-gateway/calibration
     --base-url https://<fqdn-production>
     --admin-url http://127.0.0.1:8000
     --env-file /etc/llm-gateway/env
     --vram-budget-gb <budget_vram_net>
     --accept-license qwen2.5-0.5b-instruct-q4_k_m
     --license-reference <ticket-technique>
     --ttft-threshold-ms <seuil_valide>
     --ttft-gate
   )

   # Simulation : aucune mutation ; le code 3 est attendu par contrat.
   sudo evaruntime bootstrap-apply \
     /tmp/evaruntime-plan.json "${BOOTSTRAP_ARGS[@]}"

   # Application réelle et rapport archivable, sans secret sur argv/stdout.
   sudo evaruntime bootstrap-apply \
     /tmp/evaruntime-plan.json --apply --json "${BOOTSTRAP_ARGS[@]}" \
     > /tmp/evaruntime-install-report.json
   ```

   Avant toute mutation, la CLI recoupe trois chemins : `--registry` doit être
   le `MODELS_CONFIG_PATH` du service, le runtime publié doit être son
   `LLAMA_SERVER_BIN`, et `--min-build` doit être strictement positif. Le
   registre est validé avec `ALLOWED_MODEL_DIRS` de ce même fichier (pas avec
   `--models-dir` seul), et `--models-dir` doit s'y trouver. Le secret
   admin est lu depuis `--env-file`; `/etc/llm-gateway/admin.secret` n'existe pas
   et n'est pas nécessaire. Après succès complet, la CLI publie atomiquement
   `LLAMA_SERVER_BIN` et `LLAMA_SERVER_MIN_BUILD` dans le même EnvironmentFile,
   sans changer ni afficher les secrets. Une mutation observée avant la bascule
   fait échouer l'écriture au lieu d'être écrasée.

5. Archiver, redémarrer sous le plancher désormais persistant et revalider :

   ```bash
   sudo install -o root -g llmservice -m 0640 \
     /tmp/evaruntime-install-report.json \
     /var/lib/llm-gateway/evaruntime-install-report.json
   sudo evaruntime restart

   sudo evaruntime doctor --strict
   sudo evaruntime smoke --base-url https://<fqdn-production> --json
   ```

Le rapport JSON, le fichier `runtime-variants.yaml`, la révision Git déployée et
les sorties `doctor`/smoke constituent ensemble la preuve de déploiement. Ne
prononcez pas la production sur le seul code de sortie de `install.sh`.

---

## 5. Configuration

Le fichier de configuration se trouve dans `/etc/llm-gateway/env`.
C'est là que vivent **tous les secrets et paramètres globaux** — jamais dans le code source.
Les paramètres spécifiques à chaque modèle (taille de contexte, nombre de slots, etc.)
se trouvent dans `models.yaml` (voir section 6).

```bash
sudo nano /etc/llm-gateway/env
```

### Les trois durcissements posés par l'installateur

`install.sh` écrit trois réglages de sécurité dans le fichier généré. Ils y sont
**visibles et commentés** : un réglage absent du fichier n'existe pas pour
l'exploitant.

| Clé | Valeur posée | Ce qu'elle protège |
|---|---|---|
| `ALLOWED_MODEL_DIRS` | le répertoire de modèles créé par l'installateur **plus** les répertoires déclarés par le registre livré | seuls des `.gguf` de ces répertoires peuvent être déclarés dans `models.yaml` — barrière contre un chemin arbitraire injecté par l'API admin |
| `CORS_ALLOW_ORIGINS` | **vide** = aucune origine navigateur | `*` autoriserait n'importe quelle page web à parler à la gateway. L'API est consommée par des clients serveur, que CORS ne concerne pas, et le dashboard admin est servi depuis la même origine |
| `LLAMA_SERVER_MIN_BUILD` | `0` (aucun enforcement) | plancher de version `llama-server` contre GHSA-8947-pfff-2f3c. **À relever** : `doctor` le signale à chaque exécution tant qu'il vaut 0 |

Deux pièges d'exploitation :

- **`ALLOWED_MODEL_DIRS` est validée sur TOUTES les entrées de `models.yaml`,
  activées ou non.** Une seule entrée hors allowlist et le service **refuse de
  démarrer**. C'est pour cela que la valeur posée est dérivée du registre que
  l'installateur pose, et non écrite en dur. Restreignez-la dès que vos chemins
  réels sont fixés, puis validez avec `evaruntime doctor` avant de démarrer.
- **`update.sh` ne pose pas ces clés sur une installation antérieure.** Il les
  **signale** en préflight : ajouter `CORS_ALLOW_ORIGINS=` d'autorité couperait
  un client navigateur existant au milieu d'une mise à jour. À vous de trancher,
  clé par clé.

### Paramètres critiques à vérifier

```bash
# ── Registre des modèles ──────────────────────────────────────────────────────
# Chemin vers le fichier YAML listant tous les modèles disponibles
MODELS_CONFIG_PATH=/var/lib/llm-gateway/models.yaml

# Lien atomique publié par setup, runtime install/build et bootstrap-apply. Ne
# pointez pas le service vers une release horodatée : `current` est le contrat
# de bascule et de rollback.
LLAMA_SERVER_BIN=/opt/llama.cpp/current/llama-server

# ── Budget VRAM ────────────────────────────────────────────────────────────────
# Mesuré par install.sh (somme des memory.total de nvidia-smi ; 48.0 si la
# mesure échoue). À corriger si une partie de la VRAM est réservée à autre chose.
TOTAL_VRAM_GB=48.0
VRAM_OVERHEAD_GB=2.0        # réservé pour le contexte CUDA et le framework
VRAM_SAFETY_MARGIN=0.05     # 5% de marge de sécurité supplémentaire

# ── Pool de ports multi-modèles ───────────────────────────────────────────────
# Chaque llama-server chargé occupe un port de ce pool
BASE_LLAMA_PORT=8081
MAX_LOADED_MODELS=5         # taille max du pool (ports 8081–8085)

# ── Modèle par défaut ─────────────────────────────────────────────────────────
# ID du modèle utilisé quand le client ne précise pas de champ "model"
# Laisser vide pour utiliser automatiquement le premier modèle activé
DEFAULT_MODEL_ID=llama-3.3-70b-instruct

# ── Répertoires autorisés pour les fichiers .gguf ─────────────────────────────
# Liste séparée par des virgules, ou tableau JSON ["/models","/data/models"].
# Vide = pas de restriction — à ne pas laisser tel quel en production.
ALLOWED_MODEL_DIRS=/models

# ── GPU ────────────────────────────────────────────────────────────────────────
CUDA_VISIBLE_DEVICES=0          # index du GPU (0 = premier)

# ── Comportement idle (commun à tous les modèles) ────────────────────────────
IDLE_TIMEOUT_SECONDS=300        # décharger après 5 min sans requête
# Un modèle peut avoir son propre délai : `idle_timeout_seconds` dans models.yaml
# (0 = jamais déchargé pour inactivité). En cluster, l'orchestrateur applique
# les mêmes règles (IDLE_* et CAPACITY_QUEUE_* valent pour les deux modes).
PRELOAD_MODELS=                 # modèles chargés au démarrage (CSV), sans éviction
# ↑ Augmenter si les utilisateurs reviennent souvent (ex: 600 pour 10 min)
# ↓ Diminuer pour économiser l'électricité (ex: 120 pour 2 min)

# ── Queue d'admission VRAM ────────────────────────────────────────────────────
# Attend une libération VRAM/port au lieu de retourner 503 immédiatement.
CAPACITY_QUEUE_ENABLED=true
CAPACITY_QUEUE_TIMEOUT_SECONDS=120
CAPACITY_QUEUE_MAX_WAITERS=100
CAPACITY_QUEUE_RETRY_AFTER_SECONDS=10

# ── Borne de génération par requête ──────────────────────────────────────────
# Nombre maximal de tokens demandables en une requête (max_tokens,
# max_completion_tokens ou n_predict). 0 = aucune borne (comportement historique).
# Un client qui dépasse reçoit un 400 explicite ; une requête de génération sans
# borne reçoit cette limite (finish_reason: length). Utile sur un GPU partagé : une
# génération non bornée immobilise un slot pendant le timeout d'inférence (600 s).
MAX_NEW_TOKENS_PER_REQUEST=0

# ── Rétention RGPD ────────────────────────────────────────────────────────────
# usage_log : suppression au-delà de N jours, au démarrage puis toutes les 24 h
# (0 = désactivé). Sauvegardes pre-migration : N plus récentes conservées (≥ 1).
USAGE_RETENTION_DAYS=365
MIGRATION_BACKUPS_TO_KEEP=2

# ── Télémétrie de la console ──────────────────────────────────────────────────
# Relevé GPU, hôte et llama-server toutes les N secondes (2 à 60) ; agrégats par
# minute gardés N jours (0 = jamais purgés). Voir docs/observability.md §7.
TELEMETRY_ENABLED=true
TELEMETRY_INTERVAL_SECONDS=5
TELEMETRY_RETENTION_DAYS=30

# ── Secrets (générés par install.sh — ne pas modifier manuellement) ───────────
# IMPORTANT : les routes /admin répondent 503 tant qu'ADMIN_SECRET est vide,
# laissé à une valeur d'exemple CHANGE_ME_* ou plus court que 32 caractères.
# La clé interne est transmise à llama-server via la variable d'environnement
# LLAMA_API_KEY (jamais en argument de commande, qui serait visible via ps).
INTERNAL_API_KEY=<généré>
ADMIN_SECRET=<généré>

# ── CORS ──────────────────────────────────────────────────────────────────────
# Origines navigateur autorisées (séparées par des virgules, ou tableau JSON).
# "*" par défaut ; en production, restreindre aux domaines clients connus.
# Une valeur vide n'autorise aucune origine — ce n'est pas un joker implicite.
# CORS_ALLOW_ORIGINS=https://app.example.com
```

---

## 6. Registre des modèles (models.yaml)

Le fichier `models.yaml` est la **source de vérité** pour tous les modèles disponibles.
Il est installé dans `/var/lib/llm-gateway/models.yaml`.

```bash
sudoedit /var/lib/llm-gateway/models.yaml
```

### Structure

```yaml
models:
  - id: "llama-3.3-70b-instruct"          # identifiant unique (regex: ^[a-z0-9][a-z0-9._-]{0,62}$)
    path: "/models/Llama-3.3-70B-Instruct-Q4_K_M.gguf"   # chemin absolu vers le .gguf
    description: "Llama 3.3 70B Instruct, Q4_K_M — modèle principal"
    vram_gb: 42.0                          # estimation VRAM totale (poids + KV cache)
    enabled: true                          # false = invisible aux clients
    capabilities:
      - text_generation
      - tool_calls
      - streaming
    llama_params:
      n_gpu_layers: 999                    # offload toutes les couches sur GPU
      ctx_size: 32768                      # taille de contexte (tokens)
      parallel: 4                          # slots parallèles (utilisateurs simultanés)
      batch_size: 4096
      ubatch_size: 512
      cache_type_k: "q8_0"               # KV cache quantisé : -50% VRAM, qualité identique
      cache_type_v: "q8_0"
      flash_attn: true                     # Flash Attention 2 si le build le prend en charge
      threads: 8
      threads_http: 4

  - id: "llama-3.1-8b-instruct"
    path: "/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    description: "Llama 3.1 8B Instruct, Q4_K_M — modèle léger"
    vram_gb: 5.5
    enabled: false                         # activer quand le fichier .gguf est disponible
    capabilities:
      - text_generation
      - streaming
    llama_params:
      n_gpu_layers: 999
      ctx_size: 32768
      parallel: 8
      batch_size: 2048
      ubatch_size: 512
      cache_type_k: "q8_0"
      cache_type_v: "q8_0"
      flash_attn: true
      threads: 4
      threads_http: 2

  # Exemple de modèle vision — deux fichiers requis
  - id: "llava-7b"
    path: "/models/llava-v1.6-mistral-7b-Q4_K_M.gguf"
    mmproj_path: "/models/llava-v1.6-mistral-7b-mmproj-f16.gguf"   # OBLIGATOIRE si vision
    mmproj_sha256: "<64 caractères hexadécimaux>"                  # OBLIGATOIRE si vision
    description: "LLaVA 1.6 Mistral 7B — vision + texte"
    vram_gb: 6.0
    enabled: false
    capabilities:
      - text_generation
      - vision
      - streaming
    llama_params:
      n_gpu_layers: 999
      ctx_size: 8192
      parallel: 4
      batch_size: 2048
      ubatch_size: 512
      cache_type_k: "q8_0"
      cache_type_v: "q8_0"
      flash_attn: true
      threads: 4
      threads_http: 2
```

> **Avant de passer un modèle à `enabled: true` :** vérifier la RAM **hôte**
> requise, pas seulement la VRAM. Un modèle avec `cpu_moe: true` garde ses experts
> FFN résidents en RAM et cette RAM est comptée dans le cgroup systemd du service.
> Table de dimensionnement et procédure d'activation :
> [§15.1](#151-couple-modelsyaml--limites-mémoire-systemd). `minimax-m2.7` est
> livré `enabled: false` pour cette raison (~236 Go de RAM hôte requis).

> **Modèles vision — règle absolue :** si `vision` est dans `capabilities`,
> `mmproj_path` doit pointer vers le projecteur CLIP et `mmproj_sha256` doit porter
> son empreinte SHA-256. Le registre refuse toute définition vision incomplète.

### Vérification d'intégrité des artefacts

`sha256` reste optionnel pour le GGUF principal. `mmproj_sha256` est obligatoire
pour un projecteur utilisé par une capability `vision`.

```yaml
  - id: "llama-3.3-70b-instruct"
    path: "/models/Llama-3.3-70B-Instruct-Q4_K_M.gguf"
    sha256: "3f2a...<64 hex>"   # empreinte attendue (64 caractères hexadécimaux)
    # ...
```

Calculer l'empreinte d'un GGUF :

```bash
sha256sum /models/Llama-3.3-70B-Instruct-Q4_K_M.gguf
sha256sum /models/llava-v1.6-mistral-7b-mmproj-f16.gguf
```

Comportement :

- **`sha256` absent sur un modèle texte** → aucune vérification du GGUF principal ;
- **présent** → au démarrage, puis **à chaque transition vers LOADING**
  (gateway, fail-closed juste avant le lancement de llama-server — SEC-ART-001),
  l'attestation du SHA-256 réel du fichier est contrôlée. Un écart bloque le
  chargement du modèle : RuntimeError 503 côté gateway — le détail (chemin,
  empreintes) reste dans les journaux, le message client ne les expose pas —
  et HTTP 422 côté node-agent avant réservation de port. Protection contre un
  artefact substitué ou corrompu après le démarrage. Le même mécanisme couvre
  obligatoirement le projecteur des modèles vision.

> **Coût :** hacher un GGUF de plusieurs Go prend plusieurs secondes. Le hachage
> est exécuté hors event loop et un **cache attesté** (identité fichier :
> taille, mtime, inode, ctime + empreinte déclarée) évite de re-hacher un fichier
> inchangé : un GGUF non modifié n'est normalement haché qu'une fois par
> processus, tant que son entrée reste dans le cache borné, même après
> plusieurs cycles chargement/déchargement. Toute mutation du fichier (taille,
> mtime, ctime, inode) force une re-vérification. Le hachage est hors event loop, mais
> la première requête qui déclenche un chargement à froid peut attendre cette
> attestation ; elle n'est pas recalculée pour les requêtes d'un modèle déjà
> READY. À réserver aux modèles critiques.
>
> **Limite TOCTOU :** l'attestation et l'ouverture du chemin par
> `llama-server` ne constituent pas une opération atomique. Le re-stat refuse
> les mutations observées pendant le hachage ; le répertoire des modèles doit
> aussi être protégé contre les écritures non autorisées.

### Activer un modèle

```bash
# 1. Vérifier que le fichier .gguf est présent
ls -lh /models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf

# 2. Éditer le registre
sudoedit /var/lib/llm-gateway/models.yaml
# → passer enabled: false à enabled: true pour le modèle voulu

# 3. Redémarrer le gateway pour recharger le registre
sudo systemctl restart llm-gateway
```

### Ajouter un nouveau modèle

```bash
# 1. Télécharger le fichier .gguf
huggingface-cli download bartowski/Qwen2.5-32B-Instruct-GGUF \
  --include "*Q4_K_M*" --local-dir /models/

# 2. Ajouter une entrée dans models.yaml (respecter la structure ci-dessus)
sudoedit /var/lib/llm-gateway/models.yaml

# 3. Redémarrer
sudo evaruntime restart

# 4. Vérifier que le modèle est bien détecté, puis prouver son premier token
sudo evaruntime status
sudo evaruntime smoke --model <id>
```

Pour un modèle du catalogue approuvé, `sudo evaruntime models pull <ID>`
remplace ces quatre étapes et n'active le modèle qu'après son premier token.

> **Alternative API REST :** Les modèles peuvent aussi être enregistrés à chaud
> via `POST /admin/models` sans redémarrer le service (voir le guide administrateur).

### Sécurité du registre

Le registre est validé au démarrage :
- Les `id` doivent correspondre à `^[a-z0-9][a-z0-9._-]{0,62}$` (pas de `/`, `..`, etc.)
- Les `path` doivent être absolus et se terminer par `.gguf`
- Le `mmproj_path`, s'il est fourni, subit les mêmes validations que `path`
- Si `ALLOWED_MODEL_DIRS` est configuré, les chemins (`path` et `mmproj_path`) doivent être sous ces répertoires

---

## 7. Certificat TLS

L'accès HTTPS est **obligatoire** — les clés API transitent dans les headers.
Utilisez un nom DNS dont vous contrôlez le certificat, par une autorité de
certification publique (ACME) ou par la PKI de votre organisation.

```bash
# Installer le certificat et la clé émis pour votre nom DNS.
sudo install -m 0644 /chemin/vers/certificat.pem /etc/ssl/certs/llm-gateway.crt
sudo install -m 0600 /chemin/vers/cle-privee.pem /etc/ssl/private/llm-gateway.key
sudo chmod 600 /etc/ssl/private/llm-gateway.key
sudo chmod 644 /etc/ssl/certs/llm-gateway.crt
```

Renouvelez le certificat avant son expiration selon la procédure de votre AC ou
de votre PKI.

---

## 8. Configuration nginx

La gateway écoute sur `127.0.0.1:8000` seulement : nginx est le seul accès
distant. Il est **opt-in** : `install.sh` ne touche à `/etc/nginx` qu'avec
`--nginx`. Installez nginx et le certificat (§7), puis relancez l'installeur
— configuration, registre et secrets sont conservés :

```bash
sudo apt install nginx
sudo bash /usr/local/src/evaruntime/gateway/deploy/install.sh --mode local --nginx
```

Il pose `/etc/nginx/sites-available/llm-gateway` et l'active si `nginx -t`
passe ; sinon le fichier reste posé mais désactivé, et le script affiche la
commande d'activation. Un vhost déjà modifié localement n'est jamais écrasé
(voir [Mettre à jour la configuration nginx](#mettre-à-jour-la-configuration-nginx)).
Adaptez ensuite le vhost :

```bash
# Adapter le nom de domaine dans la config
sudo nano /etc/nginx/sites-available/llm-gateway

# Remplacer gateway.example.com par votre domaine réel.
# Vérifier les plages IP autorisées dans la section /admin/ :
#   allow 10.0.0.0/8;      ← adapter si besoin
#   allow 192.168.0.0/16;

# Tester la configuration
sudo nginx -t

# Activer et recharger
sudo ln -sf /etc/nginx/sites-available/llm-gateway \
            /etc/nginx/sites-enabled/llm-gateway
sudo nginx -s reload
```

### HTTP/2 : activé automatiquement, dans la forme qu'accepte votre nginx

Aucune écriture de la directive HTTP/2 n'est acceptée par l'ensemble du socle
supporté :

| Version nginx | `listen … ssl http2` | `http2 on;` |
|---------------|----------------------|-------------|
| 1.18 (Ubuntu 22.04 LTS) | fonctionne, sans avertissement | **`unknown directive` — nginx refuse de démarrer** |
| 1.24 (Ubuntu 24.04 LTS) | fonctionne, sans avertissement | **`unknown directive` — nginx refuse de démarrer** |
| ≥ 1.25.1 (Debian 13, nginx.org) | **déprécié — warning à chaque `nginx -t` et à chaque reload** | forme recommandée |

Le fichier `deploy/nginx.conf` est donc livré dans la seule forme valide partout
— un `listen` nu, sans HTTP/2 — pour qu'une copie manuelle ne casse jamais rien.

Mais `install.sh` et `update.sh` ne s'en tiennent pas là : ils lisent `nginx -v`
et **écrivent la forme adaptée à la version installée** (`deploy/nginx-lib.sh`).
Vous conservez donc HTTP/2 sur les deux LTS supportées *et* un `nginx -t`
silencieux sur les versions récentes. Les scripts annoncent leur choix :

```
[INFO] nginx 1.24.0 — HTTP/2 : listen … ssl http2
```

Sur un doute (version illisible, nginx absent), les scripts retombent
délibérément sur la forme sans HTTP/2 : un avertissement cosmétique est
préférable à un nginx qui refuse de démarrer.

**Copie manuelle de la conf** — si vous déployez `deploy/nginx.conf` à la main
plutôt que par les scripts, vous obtenez HTTP/1.1. Sur nginx ≥ 1.25.1,
décommentez `http2 on;` ; en dessous, ajoutez `http2` aux deux lignes `listen`.
Le streaming SSE, `proxy_buffering off` et les timeouts longs se comportent à
l'identique dans les deux cas — HTTP/2 n'apporte ici que le multiplexage de
plusieurs requêtes sur une même connexion cliente.

`nginx -t` ne doit produire **aucun** avertissement, quelle que soit la version :
un warning de dépréciation à chaque reload finit par masquer les vrais.

---

## 9. Démarrage et vérification

### Démarrer le service

En mode local, `install.sh` a déjà démarré le service. Pour le (re)démarrer
après une modification de configuration :

```bash
sudo evaruntime restart        # reset-failed + restart, puis attend /health (90 s au plus)
sudo systemctl status llm-gateway
```

Résultat attendu :

```
● llm-gateway.service - LLM Inference Gateway (FastAPI)
     Loaded: loaded (/etc/systemd/system/llm-gateway.service; enabled)
     Active: active (running) since ...
    Process: ExecStart=/opt/llm-gateway/venv/bin/uvicorn main:app ...
   Main PID: 12345 (uvicorn)
```

### Valider que le service SERT, pas seulement qu'il répond

`systemctl status` et `/health` ne prouvent que la liveness, `/ready` que la
readiness structurelle. Pour prouver qu'un token sort réellement du chemin
public, lancer la recette du premier token :

```bash
sudo evaruntime smoke --base-url https://gateway.example.com
```

Elle crée une clé éphémère, charge le modèle, génère, vérifie le log d'usage
puis révoque la clé. Détails, options et exit codes :
[Recette du premier token](#recette-du-premier-token-smoke_testsh).

### Vérifier le service et le registre des modèles (CLI)

```bash
sudo evaruntime status
```

Sortie attendue (exemple, valeurs de votre hôte) :

```
Service
  État            : active
  URL             : http://127.0.0.1:8000
  /health         : OK
  /ready          : prête
  Runtime         : /opt/llama.cpp/releases/b13468-cuda-13.5

Configuration VRAM
  Total GPU       : 48.0 GB
  Overhead        : 2.0 GB
  Marge sécurité  : 5%
  Budget net      : 43.6 GB
  Max modèles     : 5
  Pool de ports   : 8081–8085
  Idle timeout    : 300s

┌──────────────────────────┬──────────┬────────┬──────────────────────────────────┬──────────────────────────────────────────────────────────┐
│ ID                       │ VRAM     │ Activé │ Capacités                        │ Chemin                                                   │
├──────────────────────────┼──────────┼────────┼──────────────────────────────────┼──────────────────────────────────────────────────────────┤
│ llama-3.3-70b-instruct   │ 42.0 GB  │ oui    │ text_generation, tool_calls, ... │ /models/Llama-3.3-70B-Instruct-Q4_K_M.gguf               │
│ llama-3.1-8b-instruct    │  5.5 GB  │ non    │ text_generation, streaming       │ /models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf           │
└──────────────────────────┴──────────┴────────┴──────────────────────────────────┴──────────────────────────────────────────────────────────┘
```

### Vérifier le health check

```bash
curl http://127.0.0.1:8000/health
```

Réponse attendue pour un appel anonyme :

```json
{"status": "ok"}
```

Le détail (modèles chargés, VRAM) exige `ADMIN_SECRET` — comme `/ready` — pour
ne pas publier l'inventaire des modèles sur une route publique :

```bash
curl -H "Authorization: Bearer $ADMIN_SECRET" \
  http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "models_loaded": [],
  "vram_used_gb": 0.0,
  "vram_available_gb": 43.6
}
```

### Première requête (déclenche le chargement du modèle)

```bash
# Créer d'abord un utilisateur et une clé
sudo evaruntime add-user test --email test@example.com
sudo evaruntime create-key test --name "test"
# → Copier la clé affichée : llmgw-XXXX...

# Tester (le modèle 70B va charger, attendre ~60-90s à la première requête)
curl -s https://gateway.example.com/v1/chat/completions \
  -H "Authorization: Bearer llmgw-VOTRE_CLE" \
  -H "Content-Type: application/json" \
  -d '{"model":"llama-3.3-70b-instruct","messages":[{"role":"user","content":"Dis bonjour"}]}' \
  | python3 -m json.tool
```

### Vérifier le statut multi-modèles (API)

```bash
export ADMIN_SECRET=$(sudo grep ADMIN_SECRET /etc/llm-gateway/env | cut -d= -f2)
curl -s http://127.0.0.1:8000/admin/status \
  -H "Authorization: Bearer $ADMIN_SECRET" | python3 -m json.tool
```

Réponse après chargement du 70B :

```json
{
  "status": "ok",
  "vram_budget": {
    "total_gb": 48.0,
    "overhead_gb": 2.0,
    "used_gb": 42.0,
    "available_gb": 1.6
  },
  "models": [
    {
      "id": "llama-3.3-70b-instruct",
      "state": "ready",
      "vram_gb": 42.0,
      "pid": 18432,
      "uptime_seconds": 125.3,
      "idle_seconds": 12.1,
      "last_load_seconds": 87.4,
      "path": "/models/Llama-3.3-70B-Instruct-Q4_K_M.gguf"
    }
  ]
}
```

### Vérifier la libération GPU après idle

```bash
# Surveiller la VRAM en temps réel
watch -n 5 'nvidia-smi --query-gpu=name,memory.used,memory.free,power.draw \
  --format=csv,noheader'

# Après IDLE_TIMEOUT_SECONDS sans requête, observer :
# NVIDIA GPU, faible mémoire utilisée, mémoire libre élevée   ← GPU libéré ✓
```

### Consulter les logs

```bash
# Logs de la gateway (temps réel)
sudo journalctl -u llm-gateway -f

# Logs de llama-server (chaque modèle est préfixé dans les logs)
tail -f /var/log/llm-gateway/llama-server.log

# Filtrer les erreurs uniquement
sudo journalctl -u llm-gateway -p err --since "1 hour ago"

# Journal d'accès nginx — fichier DÉDIÉ, format rédigé (§16)
tail -f /var/log/nginx/llm-gateway-access.log
```

---

## 10. Dashboard de monitoring

Le gateway embarque un dashboard d'administration accessible depuis le navigateur.
Il affiche en temps réel les KPIs d'usage, les graphiques de consommation de tokens,
la distribution des erreurs, les statistiques par utilisateur et les métriques GPU
de chaque llama-server chargé.

### Accès

Le dashboard est servi à l'URL :

```
https://gateway.example.com/admin/dashboard
```

> **Prérequis réseau :** la route `/admin/` est restreinte au réseau privé par nginx
> (plages `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`). Le dashboard n'est donc
> pas accessible depuis Internet.

### Première connexion

1. Ouvrir `https://gateway.example.com/admin/dashboard` dans un navigateur
2. Un écran de connexion s'affiche — entrer l'`ADMIN_SECRET`
3. Le token est stocké dans `sessionStorage` (durée de vie : onglet du navigateur)
4. À la fermeture du navigateur ou de l'onglet, la session est automatiquement détruite

Pour retrouver l'`ADMIN_SECRET` sur le serveur :

```bash
sudo grep ADMIN_SECRET /etc/llm-gateway/env
```

### Ce que le dashboard affiche

La console organise le suivi et l'administration en **9 vues** réparties en **4 sections** (détail dans [docs/admin.md](admin.md#console-dadministration-web-recommandée)) :

| Section | Vue | Contenu |
|---------|-----|---------|
| **Pilotage** | **Vue d'ensemble** | Indicateurs 24 h comparés aux 24 h précédentes, points d'attention, état temps réel des modèles et événements récents |
| **Pilotage** | **Direct** | Débit réel (`tok/s`), occupation des slots un par un, file de capacité, GPU, hôte et historique de 15 min à 30 j |
| **Analyse** | **Performance** | Premier token (TTFT) et durées (p50/p95/p99), vitesse de génération, décomposition des phases et taux de cache de prompt |
| **Analyse** | **Capacité** | Simultanéité reconstruite, attente, vitesse selon la charge, heures chargées et taille des requêtes face au contexte |
| **Analyse** | **Fiabilité** | Issues des requêtes, codes HTTP, refus par raison, abandons (`499`), présence en mémoire et journal des incidents |
| **Analyse** | **Trafic & requêtes** | Volumes, consommateurs, routes, tailles, exports CSV et journal détaillé des requêtes chronométrées |
| **Gestion** | **Modèles** | Registre, état live (`READY`/`LOADING`/`UNLOADED`), diagnostic, tuning, benchmarks/labo et téléchargement Hugging Face |
| **Gestion** | **Utilisateurs & clés** | Comptes, quotas 30 jours, clés API, anonymisation RGPD et fiche détaillée par utilisateur (`#/users/<nom>`) |
| **Infrastructure** | **Système** | Inventaire matériel, readiness `/ready`, runtime `llama.cpp`, nœuds cluster (statut/drain), file de capacité et base |

La console se rafraîchit automatiquement toutes les **15 secondes** lorsque l'onglet est visible, et la vue **Direct** toutes les **5 secondes** (avec mise en pause).

### Endpoints metrics (pour l'automatisation)

```bash
# Vue d'ensemble KPI + état multi-modèles
curl -s "$GW/admin/metrics/overview" \
  -H "Authorization: Bearer $ADMIN_SECRET" | python3 -m json.tool

# Métriques llama-server en direct (indexées par model_id)
curl -s "$GW/admin/metrics/llama" \
  -H "Authorization: Bearer $ADMIN_SECRET" | python3 -m json.tool
# Exemple de réponse avec deux modèles chargés :
# {
#   "llama-3.3-70b-instruct": { "tokens_per_second": 18.4, "busy_slots_per_decode": 1.7, "requests_deferred": 0.0, ... },
#   "llama-3.1-8b-instruct":  { "tokens_per_second": 62.1, "busy_slots_per_decode": 0.4, "requests_deferred": 0.0, ... }
# }
# kv_cache_usage_ratio vaut null : le llama-server épinglé ne publie plus cette série
# (détail des clés : docs/admin.md, « Métriques Prometheus »)
```

---

## 11. Mise à jour

### Mettre à jour le code de la gateway

`sudo evaruntime update [options]` lance `gateway/deploy/update.sh` depuis le
checkout inscrit dans la commande (`/usr/local/src/evaruntime` pour une
installation en une commande) ; `sudo evaruntime update --help` affiche ses
options. Les deux formes sont équivalentes :

```bash
# Charger d'abord le script de mise à jour de la release visée. Un script bash
# déjà en cours conserve son ancienne version même si son propre git pull réussit.
sudo git -C /usr/local/src/evaruntime pull --ff-only

# Conserve automatiquement le mode installé
sudo evaruntime update --dry-run
sudo evaruntime update

# Équivalents explicites, depuis le checkout
sudo bash /usr/local/src/evaruntime/gateway/deploy/update.sh --mode local
sudo bash /usr/local/src/evaruntime/gateway/deploy/update.sh --mode cluster
```

Checkout figé sur un tag (installation `--ref <tag>`) : il n'y a pas de branche
à suivre, le script déploie exactement la version extraite, sans `git pull`, et
affiche la commande pour en changer :
`git -C <checkout> fetch --depth 1 origin tag <tag> && git -C <checkout> checkout <tag>`.

En cluster, cette commande met à jour **l'orchestrateur uniquement**. Mettre
d'abord à jour chaque nœud GPU avec `node_agent/deploy/update-agent.sh`, puis
l'orchestrateur ([ordre](#mise-à-jour-orchestrateur-et-agents)) ; aucun code
n'est poussé à distance par l'orchestrateur.

Le `git pull` explicite avant l'invocation est important quand la release modifie
`update.sh` lui-même : le processus déjà lancé ne peut pas remplacer son propre
code en mémoire. Le script conserve tout de même son `git pull --ff-only` interne
comme garde-fou contre une révision arrivée entre la vérification et l'exécution.

Ce que fait le script :

1. Refuse un checkout sale puis exécute `git pull --ff-only` (rien sur un
   checkout figé)
2. Synchronise les modules racine, `cluster/`, `bootstrap/` avec son catalogue,
   `advisor/`, les contraintes `requirements.txt` et le `requirements.lock`
   vérifié vers `/opt/llm-gateway/`
3. Synchronise le répertoire `static/` (dashboard HTML…)
4. Construit un **nouveau venv**, installe uniquement les versions et empreintes
   de `requirements.lock`, puis exige `pip check`; l'ancien venv reste intact
   jusqu'au redémarrage
5. **Sauvegarde la base SQLite** avant redémarrage (voir ci-dessous)
6. Installe la recette du premier token dans `/opt/llm-gateway/deploy/`
7. Exécute **`evaruntime doctor` avant la bascule**, avec le venv neuf et le code
   déjà synchronisé — le service tourne encore l'ancienne version, donc un hôte
   inapte est détecté sans aucune coupure
8. Choisit l'unité systemd GPU (`local`) ou sans GPU (`cluster`)
9. Redémarre le service en laissant finir les réponses en cours
   ([détail](#réponses-en-cours-pendant-un-arrêt)) et exige la readiness
   `/ready`, pas seulement `/health`
10. Exige la **recette du premier token** : une génération réelle de bout en bout
    (voir ci-dessous). C'est le gate qui distingue « le service répond » de
    « le service **sert** »
11. Repasse `doctor` sur l'hôte basculé, en constat non bloquant
12. **Rollback automatique** du code déployé, du venv, du mode et de l'unité si la
    readiness ou la recette échoue
13. **Purge les venvs de release excédentaires** une fois la version validée, en
    conservant l'actif et le précédent (voir ci-dessous)
14. Rafraîchit la commande `evaruntime` et son alias `eva`
15. En mode **local**, après `doctor` et la bascule du venv, installe et active
    `evaruntime-runtime-update.path` + `evaruntime-runtime-update.service` (en
    respectant le choix opérateur si le `.path` est désactivé ou masqué : voir
    [§15](#unité-evaruntime-runtime-update-séparation-de-privilèges-et-récupération)).
    En mode **cluster**, ces unités ne sont pas activées (et sont désactivées
    et arrêtées lors d'une migration `local` → `cluster`).

> **Conservation :** les secrets, `nodes.yaml`, le contenu du registre, la DB et
> les GGUF ne sont jamais remplacés. Le script ne modifie dans `env` que les clés
> nécessaires au mode explicitement confirmé. Il peut copier l'ancien registre
> `/etc/llm-gateway/models.yaml` vers `/var/lib/llm-gateway/models.yaml` pour
> corriger les permissions d'écriture atomique; l'original reste en place.

#### Réponses en cours pendant un arrêt

Vaut pour toute opération qui arrête la gateway : `evaruntime update`,
`runtime update`, `restart`, `stop`, ou `systemctl stop`.

1. La gateway ferme son port et laisse **au plus 300 s** aux requêtes en cours
   (`--timeout-graceful-shutdown`). Les modèles restent chargés pendant ce temps.
2. Passé ce délai, les requêtes restantes sont annulées.
3. Les modèles sont déchargés et les lignes d'usage écrites.

Sans requête en cours, l'arrêt prend quelques secondes.

> **Les nouvelles requêtes sont refusées pendant toute l'attente** (502 derrière
> nginx) : une seule réponse longue peut prolonger l'indisponibilité jusqu'à
> 5 minutes. Préférez une heure creuse, et listez vos modèles principaux dans
> `PRELOAD_MODELS` pour qu'ils soient rechargés dès le redémarrage.

| | Linux (local) | Linux (cluster) | macOS |
|---|---|---|---|
| Temps laissé aux requêtes | 300 s | 300 s | 300 s |
| Plafond avant arrêt forcé | `TimeoutStopSec=480s` | `TimeoutStopSec=360s` | `ExitTimeOut` 480 s |

L'unité locale porte `KillMode=mixed` : avec le défaut de systemd, SIGTERM
atteindrait aussi les `llama-server` et couperait chaque stream immédiatement. Ne
le retirez pas dans un drop-in.

- **Changer le délai (Linux)** : `sudo systemctl edit llm-gateway`, en reprenant
  `ExecStart` avec une autre valeur (précédé d'un `ExecStart=` vide) et un
  `TimeoutStopSec` supérieur d'au moins 155 s. Le drop-in survit aux mises à jour.
- **Ne pas attendre (Linux)** : `sudo systemctl kill -s SIGKILL llm-gateway`
  pendant l'arrêt ; les réponses en cours sont perdues.
- Un arrêt de la machine attend lui aussi ces réponses.
- Un **rollback** ne laisse que 60 s à la version rejetée avant de la tuer.
- Les node-agents ont leur propre attente, `--drain-timeout`
  ([ordre de mise à jour](#mise-à-jour-orchestrateur-et-agents)).

#### Rétention des venvs de release

`update.sh` ne remplace jamais un venv : il en construit un neuf à son
emplacement définitif (`/opt/llm-gateway/venv-release-<commit>-<horodatage>`)
puis fait basculer le symlink `/opt/llm-gateway/venv`, le chemin figé dans
l'unité systemd. C'est ce qui rend le rollback instantané — mais aussi ce qui
ferait grossir `/opt` indéfiniment, une arborescence complète par mise à jour.

La rétention est donc **bornée et explicite** : une fois la version validée par
la recette du premier token, le script conserve **la release active et la
précédente**, et purge les plus anciennes. La cible courante du symlink n'est
jamais supprimée, quel que soit son âge — y compris après un retour arrière
manuel vers une vieille release. Le `venv-pre-update-*` laissé par la migration
depuis l'ancien schéma est traité comme une release ordinaire.

- Le nombre de releases conservées se règle par `EVA_GATEWAY_VENV_KEEP`
  (défaut : `2`, minimum : `1`).
- `--dry-run` annonce ce que la purge emporterait, sans rien supprimer.
- Un échec de purge n'échoue **jamais** la mise à jour : la gateway sert, seul
  l'espace disque manque. Le script le signale en avertissement.
- La purge n'a lieu **qu'après** la validation. Avant, la release précédente est
  encore ce vers quoi le rollback rebascule.

Retour arrière manuel, tant que la release est conservée :

```bash
ls -dt /opt/llm-gateway/venv-release-*
sudo ln -sfn /opt/llm-gateway/venv-release-<…> /opt/llm-gateway/venv
sudo systemctl restart llm-gateway
```

Le node-agent applique la même politique sur ses propres releases — voir
« Stratégie de venv du node-agent ».

#### Sauvegarde automatique avant mise à jour

Juste avant le redémarrage, `update.sh` crée une copie horodatée de la base :

```
/var/lib/llm-gateway/backups/gateway-pre-update-AAAAMMJJ-HHMMSS.db
```

La copie utilise `sqlite3 "$DB" ".backup '$DEST'"` — sûr sur une base **WAL
active** (un simple `cp` pourrait capturer un WAL incohérent). Si `sqlite3` est
absent, l'étape est ignorée avec un avertissement (la mise à jour continue).

#### Recette du premier token (`smoke_test.sh`)

`/ready` prouve que l'installation est **structurellement** saine : registre
lisible, binaire `llama-server` exécutable, GGUF des modèles activés présents,
base inscriptible, budget VRAM cohérent. Elle ne prouve **pas** qu'un token
sort. Une version applicative cassée dans le proxy d'inférence répondait donc
200 sur `/ready` et était acceptée puis déployée.

`gateway/deploy/smoke_test.sh` ferme ce trou en exerçant le **vrai chemin
public** :

```text
client → nginx si configuré → authentification → quota/rate limit
       → résolution du modèle → llama-server → chunk SSE généré
       (content, reasoning_content ou tool_calls) → log d'usage
```

Séquence exécutée :

1. liveness `GET /health` sur le chemin public ;
2. readiness structurelle `GET /ready` sur le plan de contrôle ;
3. compte technique permanent `evaruntime-smoke` (créé à la première
   exécution, réutilisé ensuite) et création d'une **clé éphémère** ;
4. chargement **explicite** du modèle (`POST /admin/models/{id}/load`), sauf
   s'il est déjà chargé — dans ce cas la recette ne le **décharge** jamais en
   fin de parcours (sujet #28) ;
5. `POST /v1/chat/completions` avec `stream: true` ;
6. mesure du temps jusqu'aux en-têtes ;
7. mesure du **TTFT** = temps jusqu'au premier delta portant réellement du
   contenu — pas le premier octet SSE, qui n'est qu'un chunk de rôle ;
8. attente de `[DONE]` ;
9. contrôle de l'enveloppe (`chat.completion.chunk`), du modèle annoncé et de
   l'`usage` ;
10. vérification de l'écriture du log d'usage (`GET /admin/usage`) : seule une
    entrée postérieure à un repère pris avant la génération compte ;
11. révocation de la clé éphémère (le compte technique est conservé) ;
12. déchargement du modèle si (et seulement si) la recette l'a chargé
    elle-même ;
13. rapport, sans aucune clé ni contenu généré.

> **Modèles de raisonnement (thinking).** Un delta est considéré comme généré
> selon la même définition que la gateway elle-même
> (`proxy._record_ttft`) : `delta.content`, `delta.reasoning_content` **ou**
> `delta.tool_calls` non vides. Les modèles thinking (DeepSeek-R1, Qwen,
> MiniMax…) épuisent un `--max-tokens` court en tokens de réflexion que
> `llama-server` route dans `reasoning_content` : le smoke test les accepte
> comme preuve de génération et les comptabilise séparément dans le rapport
> (`Chunks de raisonnement`). Un delta dont tous ces champs sont **vides** ne
> prouve toujours rien (`no_content`).

##### Usage manuel

```bash
# Défauts : gateway en direct, modèle dérivé de la configuration
sudo evaruntime smoke

# Exercer le vrai chemin client, TLS et non-buffering nginx compris
sudo evaruntime smoke \
     --base-url https://gateway.example.com \
     --model llama-3.1-8b-instruct \
     --ttft-threshold-ms 5000

# Rapport machine
sudo evaruntime smoke --json
```

> `evaruntime smoke` lance `/opt/llm-gateway/deploy/smoke_test.sh` (copié par
> `install.sh` et `update.sh`) avec le fichier de configuration du service ;
> `sudo evaruntime smoke --help` liste toutes ses options. Sur une machine issue
> d'une ancienne version, sans commande `evaruntime`, le lancer depuis le
> checkout : `sudo bash gateway/deploy/smoke_test.sh`. Sur macOS, `eva smoke`
> lance le même script (source unique), installé dans
> `~/Library/Application Support/evaruntime/gateway/deploy/`, sous votre compte.

##### Recette opt-in avec un vrai petit GGUF

La suite ordinaire reste hors ligne et n'embarque pas de poids de modèle. Une
recette dédiée permet néanmoins d'attester séparément un vrai binaire
`llama-server` et un petit GGUF déjà téléchargé, avec empreinte obligatoire :

```bash
cd /chemin/vers/EVARuntime/gateway
EVARUNTIME_REAL_LLAMA_BIN=/opt/llama.cpp/current/llama-server \
EVARUNTIME_REAL_GGUF=/models/approved-small-model.gguf \
EVARUNTIME_REAL_GGUF_SHA256=<64-caracteres-hexadecimaux> \
.venv/bin/python -m pytest tests/test_real_small_gguf.py -v
```

Le test vérifie le SHA-256 avant exécution, démarre le runtime sur loopback avec
offload CPU par défaut, attend `/health`, exige un delta SSE avec contenu puis
`[DONE]`, et termine toujours le processus. Pour exercer le GPU, ajouter
`EVARUNTIME_REAL_N_GPU_LAYERS=99`. Cette recette runtime/GGUF complète mais ne
remplace pas `smoke_test.sh`, qui traverse la gateway, nginx, l'authentification
et la comptabilisation.

##### Options

| Option | Effet |
|---|---|
| `--base-url URL` | Chemin **public** exercé par la génération. Défaut : `http://GATEWAY_HOST:GATEWAY_PORT`. |
| `--admin-url URL` | Plan de contrôle et `/ready`. Défaut : la gateway **en direct**. |
| `--env-file PATH` | EnvironmentFile lu pour `ADMIN_SECRET`, le port et le modèle. Défaut : `/etc/llm-gateway/env`. |
| `--admin-secret-file PATH` | Lit `ADMIN_SECRET` dans un fichier root-only. |
| `--model ID` | Modèle exercé. Défaut : `DEFAULT_MODEL_ID`, sinon le plus petit modèle activé. |
| `--prompt TEXT` | Prompt du smoke test. |
| `--max-tokens N` | Plafond de génération (défaut 16). |
| `--ttft-threshold-ms N` | Seuil d'alerte sur le TTFT. `0` = désactivé (défaut). |
| `--fail-on-ttft` | Transforme le dépassement de seuil en **échec** (exit 4). |
| `--load-timeout SEC` | Attente du chargement explicite (défaut 330). |
| `--stream-timeout SEC` | Durée totale maximale du stream (défaut 120). |
| `--ready-timeout`, `--connect-timeout`, `--usage-timeout`, `--admin-timeout` | Autres bornes, toutes explicites. |
| `--ca-cert PATH`, `--insecure-tls` | Contrôle de la validation TLS. |
| `--json` | Rapport JSON sur `stdout` (les traces restent sur `stderr`). |

##### Exit codes

| Code | Sens | Effet dans `update.sh` |
|---:|---|---|
| 0 | Un delta SSE avec du contenu a traversé tout le chemin public | Version conservée |
| 1 | **Échec fonctionnel** : aucun contenu, erreur upstream, stream sans `[DONE]`, enveloppe/modèle/usage invalides, chargement impossible, log d'usage absent | **Rollback** |
| 2 | Erreur d'usage (option inconnue, dépendance manquante, configuration inexploitable) | **Rollback** |
| 3 | Préflight : liveness ou readiness structurelle en échec | **Rollback** |
| 4 | TTFT au-dessus du seuil **avec** `--fail-on-ttft` | **Rollback** (demandé explicitement) |
| 5 | Compte technique ou clé éphémère non créés, ou clé non révoquée | Version **conservée**, `update.sh` sort en erreur |
| 6 | Modèle chargé par la recette mais **non déchargé** (échec de `unload`) | Version **conservée**, `update.sh` sort en erreur |

##### Ce que chaque URL de base couvre — et ne couvre pas

- `--base-url` sur **nginx** (`https://…`) couvre en plus TLS, `limit_req`,
  `limit_conn`, l'anti-slowloris et surtout `proxy_buffering off` /
  `X-Accel-Buffering` : c'est la seule configuration qui prouve que le SSE n'est
  pas bufferisé par le reverse-proxy.
- `--base-url` sur la **gateway en direct** (défaut) ne couvre **rien** de tout
  cela : un premier token vert en direct peut rester invisible côté client
  derrière un nginx mal configuré.
- `--admin-url` vise la gateway **en direct** par défaut, volontairement : les
  routes `/admin/*` sont restreintes au réseau privé par nginx, et la recette
  doit rester exécutable depuis l'hôte lui-même. Depuis COR-009, viser nginx
  fonctionne aussi : `/ready` y est proxifiée et `location /admin/` laisse 900 s,
  soit au-delà des ~310 s qu'un `POST /admin/models/{id}/load` peut légitimement
  attendre (`load_timeout_seconds + 10`, pire modèle activé). Avant COR-009 ce
  même appel renvoyait 504 à travers nginx (`proxy_read_timeout 30s`) alors qu'il
  **réussissait** côté serveur, et la recette concluait à tort à une régression.

##### Sécurité de la recette

- Aucun secret n'est passé en argument : `ADMIN_SECRET` et la clé éphémère
  transitent par des fichiers de configuration `curl` en mode 600, dans un
  répertoire temporaire 700. Ils n'apparaissent ni dans `ps`, ni dans
  `/proc/*/cmdline`, ni dans le rapport.
- La clé éphémère est révoquée par un `trap` sur `EXIT`/`INT`/`TERM`/`HUP` :
  échec, erreur ou `Ctrl-C`. Le nettoyage est idempotent (un 404 est toléré), et
  la clé expire de toute façon après 24 h si le `trap` n'a pas pu s'exécuter.
- Le compte `evaruntime-smoke` est réservé aux recettes et n'a aucune clé active
  entre deux exécutions. Chaque recette le réactive et remet ses limites
  (60 req/min, sans quota de tokens) : ne l'utilisez pas pour un usage réel.
- Le rapport ne contient ni clé, ni préfixe de clé, ni contenu généré :
  seulement des compteurs et des durées.

#### Succès fonctionnel : hard gate — TTFT : alerte

Ces deux notions sont **délibérément séparées** :

- **Succès fonctionnel** (un token sort, l'usage est comptabilisé) : hard gate.
  Un échec restaure la version précédente, sans exception.
- **Régression de TTFT** : par défaut une simple **alerte**. La version reste
  déployée et `update.sh` sort en succès. Un rollback automatique sur une
  latence dégradée provoquerait des boucles de restauration sur une machine
  momentanément chargée, sans qu'aucun défaut applicatif soit en cause.

Pour en faire un gate, il faut le demander explicitement :

```bash
# Alerte seulement (défaut) : le TTFT est mesuré et signalé, jamais bloquant
sudo bash gateway/deploy/update.sh --ttft-threshold-ms 5000

# Gate : un TTFT > 5 s restaure la version précédente
sudo bash gateway/deploy/update.sh --ttft-threshold-ms 5000 --ttft-gate

# Équivalents par variables d'environnement (automatisation)
EVA_SMOKE_TTFT_THRESHOLD_MS=5000 EVA_SMOKE_TTFT_GATE=1 \
  sudo -E bash gateway/deploy/update.sh
```

Sans `--ttft-threshold-ms`, aucun seuil n'est appliqué : le TTFT est mesuré et
rapporté, rien de plus. Les seuils par modèle ne sont pas encore stabilisés —
les fixer trop tôt ferait plus de mal que de bien.

#### Options de mise à jour liées à la recette

| Option `update.sh` | Variable | Effet |
|---|---|---|
| `--smoke-base-url URL` | `EVA_SMOKE_BASE_URL` | Chemin public exercé (viser nginx pour couvrir TLS et le non-buffering). |
| `--smoke-model ID` | `EVA_SMOKE_MODEL` | Modèle exercé. |
| `--ttft-threshold-ms N` | `EVA_SMOKE_TTFT_THRESHOLD_MS` | Seuil d'alerte TTFT (0 = désactivé). |
| `--ttft-gate` | `EVA_SMOKE_TTFT_GATE=1` | Le dépassement de seuil devient une cause de rollback. |
| `--skip-smoke-test` | — | **Dangereux** : revient au comportement d'avant COR-006 (validation sur `/ready` seul). Dépannage uniquement. |
| `--skip-doctor` | — | Désactive les deux préflights `doctor`. |

`bash gateway/deploy/update.sh --dry-run` affiche la politique retenue (chemin
exercé, seuil, alerte ou gate) avant toute modification.

#### Quand la recette échoue

`update.sh` a déjà restauré la version précédente : le service en cours est
**l'ancien**, sain. Le checkout Git n'a pas été touché.

1. Lire le rapport de la recette dans la trace de `update.sh` : la ligne
   `Cause` donne le code exact (`generation:no_content`,
   `generation:upstream_error`, `usage_log_missing`, `model_load_failed:503`…).
2. Rejouer la recette à la main contre la version restaurée pour distinguer une
   régression applicative d'un incident d'hôte :

   ```bash
   sudo evaruntime smoke --json
   ```

3. Exécuter le préflight complet, qui ne demande aucun service en marche :

   ```bash
   sudo evaruntime doctor \
       --nginx-conf /etc/nginx/sites-available/llm-gateway \
       --systemd-unit /etc/systemd/system/llm-gateway.service
   ```

   Exit codes : `0` conforme, `1` échec bloquant, `2` erreur d'usage CLI,
   `3` avertissements seulement, `4` erreur interne. `update.sh` traite `0` et
   `3` comme un succès. Ne jamais ajouter `--verify-hashes` dans un contexte de
   déploiement : il relit intégralement les GGUF, soit plusieurs centaines de Go.

4. Consulter les journaux de la tentative :
   `sudo journalctl -u llm-gateway --since "30 min ago"`.
5. Corriger, puis relancer `sudo evaruntime update`.

Cas particuliers :

| Cause rapportée | Interprétation |
|---|---|
| `readiness_failed:model_file_missing` | Un GGUF d'un modèle `enabled: true` manque. Le télécharger, corriger son `path`, ou passer le modèle à `enabled: false`. |
| `model_load_failed:504` | Un reverse-proxy a coupé avant la fin du chargement. La conf livrée laisse 900 s sur `/admin/` depuis COR-009 : vérifier que l'hôte n'a pas gardé une conf antérieure (`doctor` le signale, contrôle `nginx_timeouts`), ou viser `--admin-url` en direct. |
| `generation:no_content` | Le stream s'ouvre en 200 mais n'émet aucun token : régression du proxy d'inférence ou backend muet. |
| `generation:no_done` | Le stream est tronqué : coupure réseau, timeout nginx trop court, ou `llama-server` tué (`MemoryMax`). |
| `usage_log_missing` | La génération réussit mais n'est pas comptabilisée : la facturation serait fausse. |
| exit 5 | La version est déployée et fonctionnelle, mais un compte de smoke test subsiste. Le retirer immédiatement avec la commande affichée dans le rapport. |

#### Rollback automatique

Avant toute synchronisation, le script copie le code réellement déployé dans
`/var/lib/llm-gateway/backups/code-pre-update-*`. Si `/ready` ne devient pas
200, **ou si la recette du premier token échoue**, il restaure ce snapshot et
l'ancien venv. L'ancienne version est donc conservée jusqu'à la fin de la
recette, pas seulement jusqu'au redémarrage. Une migration restaure aussi
`CLUSTER_MODE` et l'unité systemd précédents. Le checkout Git n'est jamais
modifié par le rollback et ne finit donc pas en `detached HEAD`. Un rollback
réussi fait quand même sortir `update.sh` en erreur afin que l'automatisation
ne confonde pas restauration et déploiement réussi.

Un échec bloquant de `doctor` **avant** la bascule restaure lui aussi le code
synchronisé, mais **sans jamais arrêter le service** : la version en production
continue de servir pendant toute la détection.

#### Redémarrages et start-limit systemd (COR-017)

Une unité qui a échoué plusieurs fois de suite atteint son **start-limit** :
systemd refuse alors tout démarrage (`Start request repeated too quickly`), y
compris celui du rollback. Tous les démarrages d'`install.sh` et `update.sh`
sont donc précédés d'un `systemctl reset-failed` — un no-op sur une unité saine.

Sur un chemin de rollback, un démarrage refusé n'est plus un avertissement mais
une **indisponibilité** : `update.sh` sort en erreur avec un bloc
`[INDISPONIBILITÉ]` qui rappelle que la gateway est à terre et donne la
commande de rétablissement. La restauration (mode, code, venv, unité) est
toujours menée à son terme **avant** que l'échec soit signalé.

```
[INDISPONIBILITÉ] Rollback vers /var/lib/llm-gateway/backups/code-pre-update-… : démarrage refusé par systemd.
[INDISPONIBILITÉ] llm-gateway n'a PAS redémarré : la gateway est À TERRE.
  Rétablissement manuel immédiat :
    sudo systemctl reset-failed llm-gateway
    sudo systemctl start llm-gateway
```

Sur le chemin **nominal**, un démarrage en échec reste délibérément non fatal :
la sonde `/ready` qui suit enchaîne sur le rollback, qu'un arrêt immédiat
court-circuiterait.

Le rollback **ne restaure pas** la base de données automatiquement : le schéma
peut avoir évolué et écraser la base sans arbitrage humain serait plus risqué
qu'utile. La sauvegarde `gateway-pre-update-*.db` reste disponible pour une
restauration manuelle (voir [Sauvegardes SQLite](#14-sauvegardes-sqlite-et-restauration)).

Conséquence à connaître **avant** une mise à jour qui apporte une migration de
schéma : la nouvelle version migre la base à son premier démarrage, et
l'ancienne version refuse de démarrer sur une base plus récente qu'elle
(« rollback applicatif détecté »). Si la recette échoue ensuite, le rollback
automatique restaure donc un code qui ne démarre pas, et la gateway reste à
l'arrêt jusqu'à la restauration manuelle de `gateway-pre-update-*.db` (ou de la
sauvegarde `*.pre-migration.*.bak`). C'est le cas de la migration 3, qui ne
fait pourtant que remplacer un index.
Prévoyez la mise à jour sur une fenêtre où cette restauration est possible.

### Mettre à jour la configuration nginx

Par défaut, `update.sh` ne touche pas au site nginx. Avec `--nginx`
(`sudo evaruntime update --nginx`), il compare le vhost en place à la copie de
référence de ce qu'il a lui-même écrit
(`/etc/llm-gateway/nginx-site.installed`) :

- vhost intact (ou absent) → remplacé par la version livrée, puis `nginx -t` et
  rechargement ;
- vhost **modifié localement** (`server_name`, certificats, ajouts…) → conservé
  tel quel ; la version livrée est écrite à côté, dans
  `/etc/nginx/sites-available/llm-gateway.new`, à reporter à la main ;
- `nginx -t` en échec → les changements sont défaits (version précédente remise,
  lien retiré s'il venait d'être créé) : aucun site invalide n'est laissé actif.

```bash
diff -u /etc/nginx/sites-available/llm-gateway /etc/nginx/sites-available/llm-gateway.new
sudoedit /etc/nginx/sites-available/llm-gateway
sudo nginx -t && sudo systemctl reload nginx
```

`install.sh --nginx` applique la même règle.

### Comportements à vérifier avant une mise à jour

Ces changements peuvent concerner vos clients, vos scripts ou votre
configuration. Les migrations du schéma de la base sont en tête du tableau :
chacune rend la base illisible par l'ancienne version.

| Changement | À vérifier sur votre installation |
|---|---|
| Migration 3 du schéma SQLite : l'index du quota devient couvrant | Appliquée au premier démarrage, avec une sauvegarde `*.pre-migration.v2.*.bak`. La construction de l'index allonge ce démarrage sur une grosse table `usage_log`. Un retour à l'ancienne version exige de restaurer la base (voir [Rollback automatique](#rollback-automatique)). |
| Migrations 4 à 6 du schéma SQLite : tables `perf_runs`, `load_reports` et `model_events`, puis quatre colonnes numériques dans `usage_log` (tokens servis par le cache de prompt, durées du prompt et de la génération, délai du premier token) | Appliquées au premier démarrage, avec une sauvegarde `*.pre-migration.*.bak`. L'ajout de colonnes ne réécrit pas la table. Un retour à l'ancienne version exige de restaurer la base (voir [Rollback automatique](#rollback-automatique)). |
| Le registre est validé strictement : capability inconnue refusée, `vision` exige `mmproj_path` et `mmproj_sha256` | Une seule entrée invalide de `models.yaml`, même désactivée, bloque `doctor` avant la bascule (le service en place n'est pas arrêté). Corriger une capability mal orthographiée (`embedding` au lieu de `embeddings`), retirer `vision` d'un modèle sans projecteur, ou déclarer le projecteur et le résultat de `sha256sum` sur son fichier. Le nouveau `doctor` se relance sans refaire la mise à jour : `<venv-release-…>/bin/python <checkout>/gateway/cli.py doctor --env-file /etc/llm-gateway/env`. |
| L'admission est plafonnée par la VRAM libre mesurée par `nvidia-smi` | Un processus tiers sur le GPU, ou un `vram_gb` sous-estimé, provoque désormais des évictions ou une attente en queue. Le journal l'indique (« Capacité insuffisante … VRAM insuffisante »). `VRAM_RECONCILE_INTERVAL_SECONDS=0` revient au seul budget configuré. |
| Les connexions SQLite du trafic passent en `synchronous=NORMAL` | Une coupure de courant peut perdre les dernières lignes d'usage validées, sans corruption de la base. |
| Un événement SSE est relayé en un seul bloc terminé par une ligne vide | Un client qui comptait les lignes vides, ou qui attendait trois sauts de ligne entre deux événements, doit s'appuyer sur le format SSE standard. |
| Une requête non streamée dont le client se déconnecte est annulée | La génération s'arrête, le journal d'accès et `usage_log` portent le statut `499`. Un script qui coupait la connexion en comptant sur la fin de la génération n'obtient plus de ligne d'usage facturée. |
| `last_used` d'une clé est écrit au plus une fois par minute | Un rapport qui s'appuyait sur une précision à la seconde doit lire `usage_log`. |
| `bootstrap-apply --registry` exige `ALLOWED_MODEL_DIRS`, en chemins absolus | Vide ou relatif, la commande sort en code 2, y compris en simulation. `--models-dir` doit être sous cette liste. Passez `--env-file` pour lire la configuration du service. |
| `doctor` rend les mêmes verdicts GPU que la sonde d'exécution | `CUDA_VISIBLE_DEVICES=0,,1` échoue désormais ; une valeur MIG donne un avertissement non bloquant, sauf si le budget VRAM dépasse la mémoire physique de tout l'hôte, auquel cas `doctor` échoue. |
| Cluster : `CLUSTER_UNLOAD_TIMEOUT` (30 s par défaut, au moins `CLUSTER_REQUEST_TIMEOUT`) | Une valeur explicite inférieure à `CLUSTER_REQUEST_TIMEOUT` empêche le démarrage. Gateway et node-agents doivent être mis à jour ensemble. |
| Cluster : `POST /admin/models/{id}/unload` décharge toutes les copies suivies | Il répond `409` si l'une d'elles traite une requête. |
| macOS : `smoke_test.sh` et `llm-gateway-backup.sh` ne sont plus dans `deploy-macos/` | Les lancer depuis `deploy/`, sans `sudo` ; les chemins installés ne changent pas. |
| `/health` anonyme ne renvoie plus que `{"status": "ok"}` | Un monitoring ou un client qui lit `models_loaded` ou la VRAM doit passer à l'[exposition Prometheus](observability.md#2-exposition-prometheus) ou présenter `ADMIN_SECRET`. |
| `max_tokens`, `max_completion_tokens` et `n_predict` négatifs, booléens ou non entiers sont refusés en `400` | Un client qui envoie `max_tokens: -1` doit omettre le champ. |
| `DELETE /admin/keys/{prefix}` compare le préfixe à l'identique | Un script qui passe un préfixe partiel, ou qui révoque deux fois la même clé, reçoit `404`. |
| `llama-server` ne reçoit plus que `PATH`, `HOME`, `TMPDIR`, `LANG`, `LC_ALL`, `TZ`, `LD_LIBRARY_PATH`, `CUDA_VISIBLE_DEVICES` et `LLAMA_API_KEY` | Toute autre variable de l'environnement du service ne lui parvient plus. Sans `CUDA_DEVICE_ORDER`, les index de GPU peuvent changer : désignez les cartes par UUID dans `CUDA_VISIBLE_DEVICES`. |
| La gateway et le node-agent ignorent `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` et `SSL_CERT_FILE` pour leurs appels internes | Avec une AC interne et `tls_verify: true`, déclarez le chemin du bundle dans `nodes.yaml` ([section 13](#13-déploiement-multi-nœuds-optionnel--avancé)). |
| `ALLOWED_MODEL_DIRS` est obligatoire sur le node-agent | Sans cette clé, `update-agent.sh` refuse la mise à jour avant toute écriture. Ajoutez-la à la main, ou relancez `install-agent.sh`, qui écrit `/models` : adaptez la valeur si vos GGUF sont ailleurs. |
| Le health-check de `update-agent.sh` vérifie désormais le certificat de l'agent | Auto-signé, feuille d'AC et fullchain sont acceptés. Lancez `preflight.py --check-health` depuis le nouveau checkout pour le confirmer avant la mise à jour. |
| `server_tokens off` est livré dans le template nginx | Il n'est appliqué qu'avec `--nginx` ou par un ajout manuel dans chaque bloc `server`. |
| `secure_delete` s'applique aux écritures futures | Si des comptes ont déjà été anonymisés, voir [l'effacement sur disque](admin.md#2-gestion-des-utilisateurs). |

### Mettre à jour llama.cpp

Trois chemins coexistent selon que vous suivez la dernière release officielle,
le tag épinglé par EVARuntime, ou votre propre compilation :

```bash
# 1. Suivre la dernière release officielle ggml-org/llama.cpp (bNNNNN)
sudo evaruntime runtime update --check   # compare sans rien modifier
sudo evaruntime runtime update           # télécharge, vérifie, bascule et redémarre
sudo evaruntime runtime rollback         # revient à la release previous

# 2. Rester sur le build épinglé par la version d'EVARuntime
sudo evaruntime runtime install          # binaire officiel épinglé
sudo evaruntime runtime build            # compilation locale du tag épinglé
```

Ce que fait `sudo evaruntime runtime update` (et, sous Linux en mode local, le
bouton équivalent de la console via `evaruntime-runtime-update.service`) :

1. Prend le verrou partagé `.update.lock` (`flock`) sous le répertoire du
   runtime : une seule mise à jour ou un seul retour arrière (CLI ou console)
   tourne à la fois.
2. Interroge l'API GitHub anonyme (sans jeton) de `ggml-org/llama.cpp` et
   retient la dernière release `bNNNNN` au moins égale à `LLAMA_SERVER_MIN_BUILD`
   et au build épinglé.
3. Télécharge l'archive correspondant au backend actif, vérifie sa taille et
   son SHA-256 à partir du champ `digest` publié par GitHub, puis l'extrait
   **côte à côte** sous `/opt/llama.cpp/releases/`.
4. Sonde le nouveau binaire avant toute bascule : `--version`,
   `--list-devices` (hors CPU) et `--help` comparé aux commandes générées pour
   **tous** les modèles enregistrés dans `models.yaml`.
5. Bascule `current` en conservant `previous`, met à jour `LLAMA_SERVER_BIN` et
   conserve `max(LLAMA_SERVER_MIN_BUILD, RELEASE_BUILD)` dans
   `/etc/llm-gateway/env`, redémarre la gateway (les
   [réponses en cours](#réponses-en-cours-pendant-un-arrêt) se terminent
   d'abord) et attend `/health`.
6. En cas d'échec du redémarrage ou de `/health`, rétablit automatiquement
   `current`, `previous` et l'env, puis redémarre l'ancienne release.
7. Purge ensuite les anciennes releases officielles inutilisées.

`sudo evaruntime runtime rollback` applique les mêmes contrôles sur `previous`
(`LLAMA_SERVER_MIN_BUILD` et flags de tous les modèles enregistrés), bascule,
redémarre et vérifie `/health`. Sous Linux, `install.sh` et `update.sh`
installent les unités `evaruntime-runtime-update.{path,service}` en mode local
(détails de durcissement et récupération :
[§15](#unité-evaruntime-runtime-update-séparation-de-privilèges-et-récupération)).
Sous macOS, seules les commandes CLI existent (pas d'unité de mise à jour
console). Prouvez ensuite le premier token : `sudo evaruntime smoke`.

> Note : `evaruntime update` met à jour la gateway, pas le runtime
> `llama.cpp`. `sudo evaruntime version` affiche le build en service.

Build manuel :

```bash
cd /opt/llama.cpp-src
sudo git pull --ff-only

sudo cmake --build build --config Release -j$(nproc)
sudo install -d -m 0755 /opt/llama.cpp/releases/<nouveau-bNNNNN>
sudo install -m 0755 build/bin/llama-server \
  /opt/llama.cpp/releases/<nouveau-bNNNNN>/llama-server
sudo ln -sfn releases/<nouveau-bNNNNN> /opt/llama.cpp/.current-new
sudo mv -Tf /opt/llama.cpp/.current-new /opt/llama.cpp/current

# Mettre LLAMA_SERVER_MIN_BUILD au premier build corrigé connu, puis valider.
sudoedit /etc/llm-gateway/env
sudo evaruntime restart
sudo evaruntime doctor --strict
```

#### Politique de version (mitigation supply-chain)

`llama-server` a fait l'objet de CVEs 2025-2026 (écriture hors-bornes non
authentifiée via `n_discard`/context-shift — GHSA-8947-pfff-2f3c —, overflows de
parsing GGUF menant au RCE). Suivez les advisories llama.cpp et, après avoir
installé un build patché, épinglez-le :

```bash
# Vérifier le build installé
# Selon le build : version: <build> (<hash>)
#            ou : version: 0.8.0 (build <build>, commit <hash>)
/opt/llama.cpp/current/llama-server --version

# Fixer le minimum accepté dans /etc/llm-gateway/env (et sur chaque node-agent)
LLAMA_SERVER_MIN_BUILD=<build_patché>
```

Au démarrage, la gateway (et chaque node-agent) sonde `llama-server --version` :

- build lu `<` `LLAMA_SERVER_MIN_BUILD` (si > 0) → **démarrage refusé** (log critical) ;
- version illisible / binaire absent **et** `LLAMA_SERVER_MIN_BUILD > 0` →
  **démarrage refusé** (log critical). Politique fail-closed (SEC-009) : un
  binaire qui ne sait pas dire ce qu'il est ne peut pas être attesté patché, et
  `doctor` refusait déjà dans ce cas. Les deux chemins rendent le même verdict ;
- version illisible / binaire absent **et** `LLAMA_SERVER_MIN_BUILD=0` → simple
  avertissement, démarrage poursuivi ;
- `LLAMA_SERVER_MIN_BUILD=0` (défaut) → aucun enforcement.

> Le durcissement inclut aussi l'absence délibérée du flag `--context-shift`
> (vecteur de la CVE `n_discard`) dans la commande de lancement.

Cette valeur est le **plancher de sécurité** — le premier build corrigé connu —
et non le build effectivement installé : exiger le build épinglé reviendrait à
refuser de démarrer après toute mise à jour manuelle vers un build plus récent.
C'est la même grandeur que l'option `--min-build` de
[`bootstrap-plan`](admin.md#9-planificateur-damorçage--bootstrap-plan), qui la
dérive de la politique de release et refuse une politique épinglant un build
inférieur à son propre plancher.

### Ajouter ou modifier des modèles

Les modèles se gèrent via `models.yaml` — aucun redémarrage requis si vous utilisez l'API REST.

**Via models.yaml (redémarrage requis) :**

```bash
# 1. Télécharger le fichier .gguf
huggingface-cli download bartowski/Qwen2.5-32B-Instruct-GGUF \
  --include "*Q4_K_M*" --local-dir /models/

# 2. Ajouter l'entrée dans le registre
sudoedit /var/lib/llm-gateway/models.yaml

# 3. Redémarrer
sudo systemctl restart llm-gateway
```

**Via API REST (sans redémarrage) :**

```bash
export ADMIN_SECRET=$(sudo grep ADMIN_SECRET /etc/llm-gateway/env | cut -d= -f2)

# Enregistrer un nouveau modèle
curl -s -X POST "https://gateway.example.com/admin/models" \
  -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{
    "id": "qwen2.5-32b-instruct",
    "path": "/models/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
    "description": "Qwen 2.5 32B Instruct Q4_K_M",
    "vram_gb": 20.0,
    "enabled": true,
    "capabilities": ["text_generation", "streaming"],
    "llama_params": {
      "n_gpu_layers": 999,
      "ctx_size": 32768,
      "parallel": 6,
      "batch_size": 2048,
      "ubatch_size": 512,
      "cache_type_k": "q8_0",
      "cache_type_v": "q8_0",
      "flash_attn": true,
      "threads": 6,
      "threads_http": 3
    }
  }'

# Activer / désactiver un modèle existant
curl -s -X PATCH "https://gateway.example.com/admin/models/llama-3.1-8b-instruct" \
  -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"enabled": true}'
```

---

## 12. Dépannage

### Le service ne démarre pas

```bash
sudo evaruntime logs -n 50       # équivaut à : sudo journalctl -u llm-gateway -n 50 --no-pager
sudo evaruntime doctor           # préflight complet, sans service en marche
```

Causes fréquentes :

| Symptôme dans les logs | Cause | Solution |
|------------------------|-------|----------|
| `ModuleNotFoundError` | venv corrompu | `sudo bash <checkout>/gateway/deploy/install.sh --mode local` |
| `FileNotFoundError: models.yaml` | Registre absent | Vérifier `MODELS_CONFIG_PATH` dans `/etc/llm-gateway/env` |
| `Permission denied` sur `/models/` | Droits incorrects | `sudo chown -R root:llmservice /models && chmod -R 750 /models` |
| `Address already in use` | Port 8000 occupé | `sudo ss -tlnp \| grep 8000` |
| `ValidationError` | Config invalide dans `.env` | Vérifier `/etc/llm-gateway/env` |
| `ValueError: model_id invalide` | ID dans models.yaml non conforme | L'ID doit correspondre à `^[a-z0-9][a-z0-9._-]{0,62}$` |

### llama-server ne démarre pas (timeout de chargement)

```bash
tail -100 /var/log/llm-gateway/llama-server.log
```

Les logs sont préfixés par le model_id (ex: `[llama-3.3-70b-instruct]`) pour
distinguer les instances quand plusieurs modèles sont chargés.

Causes fréquentes :

| Symptôme | Cause | Solution |
|----------|-------|----------|
| `CUDA error: out of memory` | Modèle trop grand pour le budget VRAM | Réduire `ctx_size` ou `parallel` dans `models.yaml` |
| `failed to load model` | Chemin incorrect | Vérifier `path` dans `models.yaml` |
| `llama-server: command not found` | llama.cpp non installé | `sudo evaruntime runtime install`, ou [§2](#2-installation-de-llamacpp) |
| Timeout après 180s | Modèle trop lent à charger | Augmenter `MODEL_LOAD_TIMEOUT_SECONDS=300` dans `env` |
| `Port already in use` | Deux modèles sur le même port | Vérifier `BASE_LLAMA_PORT` et `MAX_LOADED_MODELS` |
| `smoke_test.sh` ou `curl` échoue sur `127.0.0.1` alors que le service répond | `curl` passe par le proxy défini dans `http_proxy` | `export NO_PROXY=127.0.0.1,localhost` avant de relancer. La gateway elle-même ignore ces variables. |
| Démarrage refusé pour un modèle vision | `mmproj_path` ou `mmproj_sha256` absent/invalide | Configurer le projecteur CLIP (`.gguf`) et son empreinte SHA-256 |
| Génération très lente, TTFT de plusieurs dizaines de secondes, **aucune erreur** ; `pgmajfault` grimpe dans `/sys/fs/cgroup/system.slice/llm-gateway.service/memory.stat` ; disque à 100 % | Le working set RAM hôte d'un modèle `cpu_moe: true` dépasse `MemoryHigh`/`MemoryMax` (ou la RAM installée) : le noyau recycle en boucle les pages `mmap` propres des experts FFN → refault NVMe à chaque token | Désactiver le modèle ou l'exécuter sur un hôte plus grand. Vérifier la table de dimensionnement [§15.1](#151-couple-modelsyaml--limites-mémoire-systemd). Ne pas se contenter de relever `MemoryMax` au-delà de la RAM physique |
| `Failed to set up mount namespacing`, l'unité ne démarre pas | Un chemin de `ReadWritePaths` n'existe pas (ex. `/data/models` non provisionné) | Créer le répertoire, ou le préfixer par `-` dans l'unité (déjà fait pour les répertoires de modèles) |

### Vérifier le budget VRAM

```bash
# Snapshot rapide
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits

# Après idle timeout, la mémoire GPU doit être quasi-nulle
# Résultat attendu : < 500 MiB utilisés

# Statut détaillé via l'API (VRAM comptabilisée par le gateway)
curl -s http://127.0.0.1:8000/admin/status \
  -H "Authorization: Bearer $ADMIN_SECRET" | python3 -m json.tool

# Si la mémoire n'est pas libérée : vérifier les processus orphelins
sudo fuser /dev/nvidia0
```

### Streaming SSE bloqué (pas de réponse en temps réel)

Vérifier la configuration nginx :

```bash
# S'assurer que proxy_buffering est bien off
grep -n "proxy_buffering" /etc/nginx/sites-available/llm-gateway
# → proxy_buffering        off;

# Recharger nginx
sudo nginx -s reload
```

### Réinitialiser la base de données (⚠ efface tout)

```bash
sudo systemctl stop llm-gateway
sudo rm /var/lib/llm-gateway/gateway.db
sudo systemctl start llm-gateway
# La DB est recréée automatiquement au démarrage
```

---

## 13. Déploiement multi-nœuds (Optionnel — avancé)

> Le multi-nœud est une fonctionnalité **opt-in**. Le mode local reste le
> défaut. Cette section s'adresse aux opérateurs souhaitant piloter plusieurs
> hôtes GPU.

### Architecture

```
Client OpenAI-compatible
        │ HTTPS public (nginx)
        ▼
┌────────────────────────────────┐
│   Orchestrateur (cette gateway) │
│   ClusterManager               │
└─────────────┬──────────────────┘
              │ HTTPS :9443 (Bearer agent_secret)
    ┌─────────┴─────────┐
    ▼                   ▼
┌──────────┐     ┌──────────┐
│ Agent A  │     │ Agent B  │
│ Nœud GPU │     │ Nœud GPU │
└────┬─────┘     └────┬─────┘
     ▼                ▼
 llama-server    llama-server
```

Deux flux séparés :
- **Plan de contrôle** : orchestrateur ↔ agent (load/unload/health) — HTTPS
- **Plan de données** : orchestrateur ↔ llama-server (inférence SSE) — HTTP interne LAN

### Pré-requis réseau

- Ports ouverts sur chaque nœud :
  - `9443` (TCP) — agent, accessible uniquement depuis l'orchestrateur
  - `8081-8085` (TCP) — llama-server, accessible uniquement depuis l'orchestrateur
- L'orchestrateur expose seulement `443` publiquement via nginx; son port
  FastAPI `8000` reste sur `127.0.0.1`.
- Autoriser **les deux flux** depuis l'IP orchestrateur et rien d'autre :

```bash
sudo ufw allow from <IP_orchestrateur> to any port 9443 proto tcp
sudo ufw allow from <IP_orchestrateur> to any port 8081:8085 proto tcp
```

### Installation — orchestrateur

```bash
# Sur la machine orchestrateur :
bash gateway/deploy/install.sh --mode cluster --dry-run
sudo bash gateway/deploy/install.sh --mode cluster
# → unité systemd orchestrateur sans GPU ni /models local
# → crée AGENT_SECRET une seule fois s'il est absent
# → crée nodes.yaml uniquement s'il est absent

# Éditer la topologie des nœuds
sudo nano /etc/llm-gateway/nodes.yaml
```

Le démarrage de la gateway refuse un `nodes.yaml` ambigu : clé inconnue dans
une entrée de nœud (autorisées : `id`, `base_url`, `description`, `draining`),
`base_url` avec identifiants, query ou fragment, port invalide ou `0`, et deux
nœuds qui désignent le même schéma, hôte et port (casse ignorée, ports par
défaut résolus). Un nœud n'est `online` qu'après son premier health réussi.

`draining: true` (booléen YAML réel, `false` par défaut) démarre la gateway avec
ce nœud en drain : aucun placement, copies déchargées dès leur dernière
requête. C'est la forme durable du drain ; la bascule à chaud
`POST|DELETE /admin/cluster/nodes/<id>/drain` n'est pas persistée et se perd au
redémarrage (voir [admin.md](admin.md#cluster--nœuds-drain-et-maintenance)).

### Installation — chaque nœud GPU

Voir [la procédure de compilation CUDA](#2-installation-de-llamacpp) pour
compiler `llama-server` sur chaque nœud.

```bash
# Depuis l'orchestrateur, transférer le secret via stdin (jamais en argv/log) :
sudo awk -F= '$1 == "AGENT_SECRET" {sub(/^[^=]*=/, ""); print; exit}' \
  /etc/llm-gateway/env | \
  ssh root@gpu-node-a 'umask 077; cat > /root/evaruntime-agent-secret'

# Sur chaque nœud GPU (répéter pour gpu-node-a et gpu-node-b) :
git clone https://github.com/Tutanka01/EVARuntime.git /opt/llm-gateway-src
cd /opt/llm-gateway-src

sudo bash node_agent/deploy/install-agent.sh \
  --node-id gpu-node-a \
  --llama-min-build <premier_build_corrige> \
  --agent-secret-file /root/evaruntime-agent-secret \
  --orchestrator-cidr <IP_orchestrateur>/32
# → crée /etc/llm-gateway-agent/env, génère le certificat TLS, installe le service

sudo rm /root/evaruntime-agent-secret  # après validation de l'installation

sudo systemctl start llm-gateway-agent
sudo journalctl -fu llm-gateway-agent
```

Le plan de données doit être joignable depuis l'orchestrateur : chaque agent
doit lancer `llama-server` sur son adresse réseau interne (pas `127.0.0.1`) et
le firewall doit limiter `8081-8085` à l'IP orchestrateur.
L'installateur exige un build minimal positif et sonde le binaire canonique
`/opt/llama.cpp/current/llama-server` avant d'activer l'unité. Un autre chemin
doit être déclaré explicitement avec `--llama-server-bin` ; un build illisible
ou inférieur au plancher fait échouer le préflight.

`ALLOWED_MODEL_DIRS` doit lister au moins un répertoire absolu : sans lui, le
node-agent chargeait n'importe quel chemin GGUF lisible par le service. Le
déploiement livré écrit `/models` (installation neuve) et l'installateur ajoute
la clé aux configurations existantes ; si vous maintenez l'EnvironmentFile à la
main, ajoutez `ALLOWED_MODEL_DIRS=/models` avant `update-agent.sh`, sinon le
préflight refuse la mise à jour.

Le node-agent mesure aussi la VRAM par UUID en respectant
`CUDA_VISIBLE_DEVICES`. Cette sonde est best-effort et ne complique pas une
installation CPU-only : `GPU_PROBE_TIMEOUT_SECONDS` (défaut `5`) borne chaque
appel et `GPU_PROBE_INTERVAL_SECONDS` (défaut `60`, `0` pour désactiver) règle
le rafraîchissement en arrière-plan. `/agent/health` ne lance jamais
`nvidia-smi` ; l'inventaire détaillé est disponible dans son champ optionnel
`gpu_measurement` et via la route protégée `GET /agent/gpus`. Un statut
`unavailable` est un diagnostic explicite, jamais une mesure à zéro. Quand la
mesure est valide, la VRAM physique libre borne l'admission du prochain modèle ;
si elle est indisponible, l'agent conserve le budget configuré. Les machines en
mode MIG sont signalées `mig_unsupported` plutôt que de compter la VRAM du GPU
parent comme celle d'une instance.

### Registre et fichiers de modèles partagés

Le registre `/var/lib/llm-gateway/models.yaml` vit sur l'orchestrateur, mais les
GGUF ne sont pas transférés par EVARuntime. Pour tout modèle susceptible d'être
placé sur plusieurs nœuds, copier le GGUF, son `mmproj` éventuel et les mêmes
permissions **au même chemin absolu sur chacun de ces nœuds**. Un stockage
partagé monté au même chemin convient aussi, après validation de son débit et de
son comportement en panne. Valider le SHA-256 avant d'activer le modèle.

> **Fail-closed :** un `AGENT_SECRET` vide ou laissé à sa valeur d'exemple
> (`CHANGE_ME_*`) fait refuser toutes les requêtes par l'agent (503), et la
> gateway refuse de démarrer en `CLUSTER_MODE=cluster` tant que ce secret
> n'est pas défini.

#### Rotation d'`AGENT_SECRET` sans coupure

`AGENT_SECRET` est partagé par la gateway et tous les agents (un secret par
nœud n'est pas encore géré). Pour le changer sans couper tout le plan de
contrôle à la fois, chaque agent accepte, en plus d'`AGENT_SECRET`, un
`AGENT_SECRET_NEXT` facultatif (SEC-023). Les deux sont comparés en temps
constant à chaque requête, sans court-circuit. `AGENT_SECRET_NEXT` obéit aux
mêmes règles que le secret courant (32 caractères minimum, pas de
`CHANGE_ME_*`) et doit en différer : le préflight (`ExecStartPre`) refuse
sinon de démarrer l'agent. La valeur n'est jamais journalisée ni affichée.

Redémarrer un agent arrête ses `llama-server` : les générations en cours sur ce
nœud sont interrompues et ses modèles se rechargent à la demande. Procédez nœud
par nœud : drainez-le d'abord (`POST /admin/cluster/nodes/<id>/drain`, attendre
`active_requests == 0`, [procédure](admin.md#cluster--nœuds-drain-et-maintenance)),
redémarrez, attendez son retour `online` dans `/admin/cluster`, sortez-le du
drain (`DELETE …/drain`) puis passez au suivant.

Prérequis : chaque agent doit être à une version qui connaît
`AGENT_SECRET_NEXT`. Un agent plus ancien **ignore la variable sans erreur** ;
la preuve de l'étape 2 est là pour l'attraper avant que la gateway ne bascule.

1. **Nouveau secret.** Sur l'orchestrateur, générez-le dans un fichier
   root-only, puis transférez-le sur chaque nœud par stdin (jamais en argument) :

   ```bash
   sudo sh -c 'umask 077; python3 -c "import secrets; print(secrets.token_urlsafe(48))" \
     > /root/evaruntime-agent-secret.next'
   sudo cat /root/evaruntime-agent-secret.next | \
     ssh root@gpu-node-a 'umask 077; cat > /root/evaruntime-agent-secret.next'
   ```

2. **Agents : accepter le nouveau secret, et le prouver.** Sur chaque nœud, un
   par un, ajoutez `AGENT_SECRET_NEXT` puis redémarrez. L'agent accepte
   désormais l'ancien et le nouveau secret ; la gateway continue d'utiliser
   l'ancien. L'ajout n'utilise que des commandes internes du shell (`read`,
   `printf`) : le secret n'apparaît dans la ligne de commande d'aucun processus.
   Il commence par un saut de ligne, pour ne jamais se coller à une dernière
   ligne qui n'en aurait pas (une ligne vide est sans effet).

   ```bash
   sudo sh -c 'IFS= read -r s < /root/evaruntime-agent-secret.next && printf "\nAGENT_SECRET_NEXT=%s\n" "$s" >> /etc/llm-gateway-agent/env'
   sudo /opt/llm-gateway/venv-agent/bin/python /opt/llm-gateway/node_agent/preflight.py \
     --env /etc/llm-gateway-agent/env
   sudo systemctl restart llm-gateway-agent
   # Preuve OBLIGATOIRE : l'agent en service accepte le NOUVEAU secret.
   sudo /opt/llm-gateway/venv-agent/bin/python /opt/llm-gateway/node_agent/preflight.py \
     --env /etc/llm-gateway-agent/env --check-health --use-next-secret
   ```

   `--use-next-secret` s'authentifie avec `AGENT_SECRET_NEXT` au lieu
   d'`AGENT_SECRET`. Il échoue si la variable manque, si l'agent n'a pas été
   redémarré depuis l'ajout, ou si l'agent est antérieur à cette fonctionnalité
   (il ignore alors la variable ; un `preflight.py` aussi ancien rejette
   l'option elle-même). Dans tous ces cas, mettez l'agent à jour et
   recommencez : **ne passez pas à l'étape 3**.

3. **Gateway : basculer.** Une fois que **tous** les agents ont réussi la preuve
   de l'étape 2, remplacez
   `AGENT_SECRET` par le nouveau secret dans `/etc/llm-gateway/env`
   (`sudoedit`, en collant le contenu de `/root/evaruntime-agent-secret.next`),
   puis `sudo systemctl restart llm-gateway` et vérifiez que tous les nœuds sont
   `online` dans `/admin/cluster`. Retour arrière possible à ce stade : remettre
   l'ancien secret, que les agents acceptent toujours.

4. **Agents : retirer l'ancien secret.** Sur chaque nœud, un par un, remplacez
   `AGENT_SECRET` par le nouveau secret, **supprimez** la ligne
   `AGENT_SECRET_NEXT` (`sudoedit /etc/llm-gateway-agent/env`), redémarrez
   l'agent et relancez `preflight.py --check-health` (sans `--use-next-secret`,
   la variable n'existe plus). Effacez
   enfin `/root/evaruntime-agent-secret.next` sur l'orchestrateur et les nœuds.

Laisser `AGENT_SECRET_NEXT` en place après la rotation garderait deux secrets
valides : l'étape 4 n'est pas facultative.

### Configuration TLS (certificats auto-signés)

Si vous utilisez des certificats auto-signés générés par `install-agent.sh` :

```bash
# Sur l'orchestrateur — récupérer les certificats des deux nœuds
scp gpu-node-a:/etc/llm-gateway-agent/tls/agent.crt /etc/ssl/certs/gpu-node-a.crt
scp gpu-node-b:/etc/llm-gateway-agent/tls/agent.crt /etc/ssl/certs/gpu-node-b.crt

# Créer le bundle CA
cat /etc/ssl/certs/gpu-node-a.crt \
    /etc/ssl/certs/gpu-node-b.crt \
  > /etc/ssl/certs/llm-gateway-nodes-ca.pem

# Pointer nodes.yaml vers ce bundle :
#   cluster:
#     tls_verify: /etc/ssl/certs/llm-gateway-nodes-ca.pem
sudo nano /etc/llm-gateway/nodes.yaml
```

**Valeurs de `tls_verify` dans `nodes.yaml` :**

| Valeur | Effet |
|---|---|
| Chemin d'un bundle | Vérifie contre ce fichier. À utiliser pour des certificats auto-signés ou une AC interne. |
| `true` | Vérifie contre les AC publiques du paquet `certifi`. Ni le magasin système ni `SSL_CERT_FILE` ne sont lus : une AC interne y exige un bundle. |
| `false` | Aucune vérification. Avertissement au démarrage, ou refus avec `CLUSTER_STRICT_TLS_VERIFY=true`. À éviter en production. |

Sur le nœud, `AGENT_TLS_CERT` peut être auto-signé, une feuille d'AC seule ou une
fullchain : le health-check local l'épingle tel quel. Le bundle de l'orchestrateur
doit, lui, contenir de quoi valider le nom du nœud : racine de l'AC, ou certificat
auto-signé portant ce nom en SAN.

Le préflight de l'agent (`ExecStartPre`) affiche `[AVERTISSEMENT]` lorsque
`AGENT_TLS_CERT` est expiré ou expire dans moins de 30 jours ; il ne bloque
pas le démarrage (code de sortie inchangé). L'agent authentifie chaque requête
avant d'en lire le corps (1 MiB au plus, sinon 413).

### Démarrage et vérification

```bash
# Démarrer l'orchestrateur
sudo systemctl start llm-gateway

# Vérifier les nœuds (les deux doivent être online)
curl -s -H "Authorization: Bearer $ADMIN_SECRET" \
  http://localhost:8000/admin/cluster | python3 -m json.tool

# Charger un modèle (le scheduler choisit le meilleur nœud automatiquement)
curl -s -X POST -H "Authorization: Bearer $ADMIN_SECRET" \
  http://localhost:8000/admin/models/llama-3.3-70b-instruct/load

# Vérifier le placement
curl -s -H "Authorization: Bearer $ADMIN_SECRET" \
  http://localhost:8000/admin/cluster | python3 -m json.tool
```

### Comportement en cas de panne

- **Nœud injoignable** : après 3 heartbeats échoués (~30 s), le nœud passe
  `offline`. Les modèles qui y étaient deviennent `unavailable`.
- **Requêtes en cours** : reçoivent une erreur 502 si le nœud s'arrête pendant
  le stream. Les requêtes futures sont routées vers les nœuds disponibles.
- **Retour du nœud** : dès que le heartbeat répond, le nœud repasse `online`.
  L'orchestrateur **ne recharge pas automatiquement** les modèles — rechargement
  manuel via `POST /admin/models/{id}/load` ou à la prochaine requête utilisateur.
- **Tous les nœuds offline** : les requêtes d'inférence reçoivent une 503 explicite.

### Mise à jour orchestrateur et agents

Avant la première mise à jour d'un agent installé avec l'ancien défaut
`LLAMA_SERVER_MIN_BUILD=0`, attestez le runtime puis relevez explicitement son
plancher dans `/etc/llm-gateway-agent/env`. Vérifiez aussi que
`ALLOWED_MODEL_DIRS` contient au moins un répertoire absolu (le déploiement
livré écrit `/models`). Le préflight de la nouvelle release refuse une valeur
nulle, un binaire illisible, un build trop ancien ou une allowlist vide
**avant** de toucher au service :

```bash
/opt/llama.cpp/current/llama-server --version
sudoedit /etc/llm-gateway-agent/env
# LLAMA_SERVER_BIN=/opt/llama.cpp/current/llama-server
# LLAMA_SERVER_MIN_BUILD=<premier_build_corrige>
```

```bash
# 1. Sur CHAQUE nœud, séparément : les agents d'abord
sudo bash node_agent/deploy/update-agent.sh

# 2. Orchestrateur ensuite
sudo bash gateway/deploy/update.sh --mode cluster

# 3. Gate production : chaque nœud online ET compatible
curl -fsS -H "Authorization: Bearer $ADMIN_SECRET" \
  http://127.0.0.1:8000/admin/cluster \
  | jq '.nodes[] | {node_id, online, compatible, protocol_version, agent_version}'
curl -fsS http://127.0.0.1:8000/ready
sudo bash /opt/llm-gateway/deploy/smoke_test.sh
```

**Ordre : agents d'abord, puis gateway.** La gateway exige que chaque agent
annonce exactement son protocole (`NODE_PROTOCOL_VERSION`, actuellement `2`,
champ `protocol_version` de `/agent/health`). Un agent qui annonce autre chose —
un agent antérieur à l'annonce est lu comme `0` — est **incompatible** : il
reste joignable mais ne reçoit plus ni placement ni requête, ses modèles chargés
restent en place sans être servis, et `/ready` répond 503 dès qu'aucun nœud
online et compatible ne reste. Une gateway mise à jour avant ses agents sort
donc tout le cluster du service. L'inverse est sûr pour le passage du protocole
1 au 2 : une gateway antérieure ignore le champ et n'envoie jamais
`cancel_loading`. L'incompatibilité n'est pas comptée comme une panne
(`consecutive_failures` reste à 0) ; elle est journalisée une fois en erreur
(`Nœud '<id>' INCOMPATIBLE : l'agent '<version>' annonce le protocole <n>, la
gateway attend <m>`) et le nœud revient en service au premier heartbeat
compatible, sans redémarrer la gateway.

La recette du premier token fonctionne à l'identique en mode cluster : le
chargement explicite du modèle est délégué au node-agent qui l'héberge, et le
verdict porte sur le même chemin public. `/ready` y délègue binaire et GGUF aux
nœuds — raison de plus pour ne pas s'en contenter.

Mettre les agents à jour un par un et attendre leur retour `online` avant de
continuer maintient la capacité si le cluster possède au moins un autre nœud
capable d'héberger les modèles. Drainer le nœud d'abord évite de couper des
streams : `POST /admin/cluster/nodes/<id>/drain`, attendre
`active_requests == 0` et `loaded_models` vide dans `GET /admin/cluster`, lancer
`update-agent.sh`, puis `DELETE …/drain` une fois le nœud `online`
([procédure](admin.md#cluster--nœuds-drain-et-maintenance)). L'orchestrateur ne
fait aucune mise à jour SSH ou distante implicite.

> **Cohérence orchestrateur ↔ agents obligatoire.** Depuis l'introduction du
> protocole de chargement identifié, `POST /agent/models/load` transporte des
> champs requis (`deployment_digest`, `generation_id`, `operation_id`,
> `deadline_seconds`). Une version d'orchestrateur ou d'agent qui ignore ces
> champs rejette la requête : un couple de versions mixtes refuse donc tout
> chargement (et non plus seulement dégrade des garanties d'idempotence).
> Enchaînez `update-agent.sh` sur **tous** les nœuds puis
> `update.sh --mode cluster` dans la même fenêtre de maintenance, et validez par
> un chargement réel (`smoke_test.sh`) avant de considérer le cluster cohérent.

#### Stratégie de venv du node-agent

`update-agent.sh` applique la même stratégie que `update.sh` : le venv neuf est
construit **à son emplacement définitif**
(`/opt/llm-gateway/venv-agent-release-<horodatage>-<pid>`), puis le symlink
`/opt/llm-gateway/venv-agent` — le chemin figé dans l'unité systemd — est
basculé d'une release à l'autre. Aucun venv n'est jamais déplacé.

Un venv **n'est pas relogeable** : les scripts console de `bin/` portent un
shebang absolu vers `<venv>/bin/python`. La version précédente construisait le
venv dans un staging `mktemp` puis le déplaçait, ce qui laissait `bin/uvicorn`
pointer vers un staging root-only puis supprimé : `203/EXEC Permission denied`,
cinq health-checks en échec et rollback systématique — aucune mise à jour de
node-agent ne pouvait aboutir. `ExecStartPre` passait, lui, car `bin/python` est
un lien vers l'interpréteur système : le symptôme désignait le mauvais coupable.

Conséquences pratiques :

- **Agent installé avant ce correctif** : la première mise à jour migre le venv
  en place. Le venv réel est écarté une seule fois vers
  `venv-agent-pre-update-<horodatage>` et le symlink est créé. Aucune action
  opérateur, et les mises à jour suivantes ne repassent plus par ce cas.
- **Rollback** : le symlink est rebasculé vers la release précédente, restée
  intacte à son emplacement. Un rollback ne déplace donc aucun venv non plus.
- **Retour arrière manuel** possible tant que la release est conservée :

```bash
ls -dt /opt/llm-gateway/venv-agent-release-*
sudo ln -sfn /opt/llm-gateway/venv-agent-release-<…> /opt/llm-gateway/venv-agent
sudo systemctl restart llm-gateway-agent
```

- L'unité conserve `ExecStart=…/venv-agent/bin/python -m uvicorn` : défense en
  profondeur validée en production, insensible par construction au shebang.

**Rétention des releases.** Puisque aucun venv n'est plus écrasé, chaque mise à
jour laisse une arborescence complète (~200 Mo) sur le disque du nœud, plus un
éventuel `venv-agent-pre-update-*` issu de la migration. `update-agent.sh` purge
donc les releases excédentaires **après une mise à jour réussie**, en conservant
**l'active et la précédente** — soit exactement ce que réclame le retour arrière
manuel ci-dessus. La politique est la même que celle de la gateway :

- La cible courante du symlink n'est **jamais** supprimée, quel que soit son
  âge : c'est le venv sur lequel l'agent tourne. Après un retour arrière manuel
  vers une vieille release, celle-ci est donc protégée bien qu'elle soit la plus
  ancienne du répertoire.
- L'ordre de purge est celui des **dates de modification**, pas des noms.
- Le nombre de releases conservées se règle par `EVA_AGENT_VENV_KEEP`
  (défaut : `2`, minimum : `1`).
- `--dry-run` annonce ce que la purge emporterait, sans rien supprimer.
- La purge n'a lieu **qu'après** la validation (health-check passé, rollback
  désarmé). Avant, la release précédente est encore ce vers quoi le rollback
  rebascule — un rollback ne doit jamais trouver une release supprimée.
- Un échec de purge n'échoue **jamais** la mise à jour : l'agent est en service,
  seul l'espace disque manque. Le script le signale en avertissement.

Vérifier ce qui reste sur un nœud :

```bash
du -sh /opt/llm-gateway/venv-agent-release-* /opt/llm-gateway/venv-agent-pre-update-* 2>/dev/null
readlink -f /opt/llm-gateway/venv-agent
sudo bash node_agent/deploy/update-agent.sh --dry-run --no-pull   # annonce la purge
```

#### Ne pas couper les générations en cours (`--drain-timeout`, `--force`)

Arrêter l'agent arrête tous ses `llama-server`, donc tous les streams en cours
sur le nœud. **Drainez d'abord le nœud depuis la gateway** :
`POST /admin/cluster/nodes/<id>/drain`, puis attendre `active_requests == 0` et
`loaded_models` vide dans `GET /admin/cluster`
([procédure](admin.md#cluster--nœuds-drain-et-maintenance)). Le garde ci-dessous
ne remplace pas ce drain : il attend que le trafic du nœud s'arrête, il ne
l'arrête pas.

Avant l'arrêt, et seulement si le service tournait, `update-agent.sh` demande à
l'agent local si un `llama-server` traite encore une requête
(`requests_processing` ou `requests_deferred` non nuls, lus via
`/agent/metrics`, ou un modèle chargé dont l'activité est inconnue — chargement
en cours, `llama-server` muet). Il réessaie toutes les 5 s pendant au plus
`--drain-timeout` secondes (défaut `300`), puis :

- nœud inactif → la mise à jour continue ;
- toujours occupé → **abandon, code `3`**, avant toute sauvegarde ou tout arrêt :
  le nœud est laissé tel quel ;
- connexion refusée (rien n'écoute : agent arrêté ou pas encore démarré) → rien
  à interrompre, la mise à jour continue (avertissement) ;
- **toute autre erreur** → **abandon, code `4`**, rien n'est modifié : secret
  refusé (`401`/`403`, typiquement un `AGENT_SECRET` modifié dans le fichier
  sans redémarrer l'agent), certificat présenté différent d'`AGENT_TLS_CERT`
  (certificat renouvelé sans redémarrage), réponse illisible ou délai dépassé.
  L'agent sert peut-être : on ne l'arrête pas à l'aveugle ;
- `--force` → aucune attente ni requête : les générations en cours sont
  interrompues.

La vérification est faite par `preflight.py --wait-idle` (root) : il lit
`AGENT_SECRET` dans l'EnvironmentFile et ne le passe jamais en argument, et
épingle le certificat de l'agent comme la sonde de santé. Elle n'interroge que
des routes que servent déjà les agents en place.

> **Première mise à jour vers cette version.** Le garde vit dans le script de
> mise à jour lui-même. Lancé sans `--no-pull`, `update-agent.sh` fait son
> `git pull` mais c'est l'**ancien** script, déjà chargé, qui continue de
> s'exécuter : cette première fois, aucun garde. Tirez d'abord le dépôt, puis
> lancez le nouveau script :
>
> ```bash
> git -C /chemin/du/checkout pull --ff-only
> sudo bash /chemin/du/checkout/node_agent/deploy/update-agent.sh --no-pull
> ```
>
> Les mises à jour suivantes sont protégées quelle que soit la forme utilisée.

```bash
sudo bash node_agent/deploy/update-agent.sh --drain-timeout 900   # attendre jusqu'à 15 min
sudo bash node_agent/deploy/update-agent.sh --force               # couper sans attendre
```

#### Start-limit systemd et codes de sortie de `update-agent.sh`

Après plusieurs redémarrages rapprochés, systemd refuse de démarrer une unité
(« Start request repeated too quickly ») et la laisse en `failed`. Un rollback
qui se contente de `systemctl start` laisse alors le **nœud à terre**. Chaque
`systemctl start` des scripts de déploiement node-agent est donc précédé d'un
`systemctl reset-failed` — no-op sur une unité saine, donc sans risque —, y
compris dans le chemin de rollback et après une réinstallation.

Le start-limit de l'unité node-agent est **explicite**, dans `[Unit]` :
`StartLimitIntervalSec=300` et `StartLimitBurst=10`, avec `RestartSec=5s`. Il ne
dépend donc plus des `DefaultStartLimit*` de l'hôte. Le compromis :

- une panne **transitoire** au démarrage (montage des modèles ou réseau tardif,
  GPU pas encore prêt) dispose d'environ 50 s de tentatives et se rétablit
  seule ;
- une erreur **persistante** (configuration, certificat, binaire) épuise les 10
  essais et laisse l'unité `failed`, visible dans `systemctl status`, au lieu de
  la relancer indéfiniment. Un 3 essais en 60 s aurait abandonné au bout de
  ~15 s, même sur une panne passagère.

Une fois la cause corrigée, l'unité ne redémarre pas seule : il faut
`sudo systemctl reset-failed llm-gateway-agent` puis
`sudo systemctl start llm-gateway-agent`.

Codes de sortie de `update-agent.sh` :

| Code | Signification | Action |
|------|---------------|--------|
| `0` | Mise à jour déployée et health-check passé | aucune |
| `1` | Échec : version précédente restaurée, agent **en service** | investiguer avant de réessayer |
| `3` | **Nœud occupé** : générations toujours en cours après `--drain-timeout` ; **rien n'a été modifié** | drainer le nœud puis relancer, ou `--force` |
| `4` | **Activité inconnue** : l'agent répond mais sa réponse ne prouve pas qu'il est inactif (secret refusé, certificat différent, réponse illisible, délai) ; **rien n'a été modifié** | lire le message, corriger (redémarrer l'agent après un changement de secret ou de certificat), ou `--force` |
| `9` | **INDISPONIBILITÉ** : rollback effectué mais l'agent ne redémarre pas | intervention immédiate |

Un `9` n'est jamais un simple avertissement : le nœud ne sert plus aucune
requête et l'orchestrateur le passera `offline` après ~30 s.

```bash
sudo systemctl reset-failed llm-gateway-agent
sudo systemctl start llm-gateway-agent
sudo journalctl -u llm-gateway-agent -n 100 --no-pager
```

### Migration explicite local ↔ cluster

Une migration n'est jamais déduite d'un simple rerun. Elle exige `--mode` et
`--allow-mode-change`.

**Local vers cluster :**

1. Installer les node-agents, synchroniser GGUF/mmproj et partager
   `AGENT_SECRET`.
2. Préparer `nodes.yaml`, le bundle CA et les règles `9443`/`8081-8085`.
3. Décharger/drainer les requêtes locales pendant une fenêtre de maintenance.
4. Exécuter :

```bash
bash gateway/deploy/update.sh --mode cluster --dry-run
sudo bash gateway/deploy/update.sh --mode cluster --allow-mode-change
curl -fsS http://127.0.0.1:8000/ready
```

Si `nodes.yaml` ou son bundle CA est invalide, le script restaure le mode local
avant le redémarrage. Si la readiness échoue après bascule, il restaure code,
venv, `CLUSTER_MODE` et unité systemd locaux.

**Cluster vers local :** préinstaller d'abord un `llama-server` CUDA fonctionnel
sur l'orchestrateur, placer les GGUF sous les chemins du registre, dimensionner
la VRAM locale et valider `nvidia-smi`. Puis :

```bash
bash gateway/deploy/update.sh --mode local --dry-run
sudo bash gateway/deploy/update.sh --mode local --allow-mode-change
curl -fsS http://127.0.0.1:8000/ready
```

La bascule ne supprime jamais `nodes.yaml`, `AGENT_SECRET` ni les services agents;
ils restent disponibles pour un retour contrôlé. Après validation locale,
arrêter les agents devenus inutiles selon la politique d'exploitation.

### Vérification de la rétrocompatibilité (déploiement local existant)

```bash
# Sur une installation mono-nœud existante :
bash gateway/deploy/update.sh --dry-run
sudo bash gateway/deploy/update.sh
# Le mode local est auto-détecté et conservé; aucun flag de migration requis.
```

---

## 14. Sauvegardes SQLite et restauration

La base `gateway.db` contient les utilisateurs, clés API (hashées), quotas et
logs d'usage. Deux mécanismes de sauvegarde coexistent :

1. **Ponctuelle** : `update.sh` crée `gateway-pre-update-*.db` avant chaque
   mise à jour (voir [section 11](#11-mise-à-jour)).
2. **Périodique** : une unité systemd `timer` déclenche une sauvegarde
   quotidienne avec rotation.

Toutes les sauvegardes utilisent `sqlite3 .backup` (cohérent sur une base **WAL
active**) et vivent dans `/var/lib/llm-gateway/backups/` (permissions `600`,
propriétaire `llmservice`).

### Installation du timer de sauvegarde quotidienne

**Automatique.** `install.sh` déploie le script + les unités et **arme** le timer
avec `enable --now` (si `sqlite3` est présent). `update.sh` rafraîchit ensuite
ces fichiers à chaque mise à jour, et arme le timer la première fois. Un timer
que vous auriez volontairement désactivé (`systemctl disable`) n'est jamais
réactivé automatiquement. Il n'y a donc normalement **rien à faire
manuellement**.

> **OPS-008 — `--now` est indispensable.** Un `systemctl enable` seul crée le
> lien dans `timers.target` mais laisse l'unité `inactive` : elle n'apparaît pas
> dans `list-timers` et ne déclenche **aucune** sauvegarde jusqu'au prochain
> reboot. Sur un serveur qui ne redémarre pas, cela signifiait zéro sauvegarde
> périodique, sans le moindre message. `update.sh` répare aussi cet état sur les
> hôtes déjà installés : un timer `enabled` mais `inactive` est armé.
>
> Dans `install.sh`, l'armement suit délibérément l'**initialisation de la
> base** (étape 9). Sur une installation neuve, ce premier `start` ne déclenche
> aucune sauvegarde (sans stamp préexistant, systemd pose le stamp sans exécuter
> le job) ; sur une réinstallation avec un stamp périmé, `Persistent=true` peut
> en revanche rattraper l'occurrence manquée immédiatement — elle trouve alors
> une base déjà initialisée.

Vérifier / tester :

```bash
systemctl is-active llm-gateway-backup.timer      # doit répondre « active »
systemctl list-timers llm-gateway-backup.timer    # doit lister la prochaine échéance
sudo systemctl start llm-gateway-backup.service   # test manuel immédiat
journalctl -u llm-gateway-backup.service --no-pager -n 20
```

Installation ou réactivation manuelle (si besoin) :

```bash
sudo cp gateway/deploy/llm-gateway-backup.sh /opt/llm-gateway/deploy/
sudo chmod 750 /opt/llm-gateway/deploy/llm-gateway-backup.sh
sudo cp gateway/deploy/llm-gateway-backup.service /etc/systemd/system/
sudo cp gateway/deploy/llm-gateway-backup.timer   /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now llm-gateway-backup.timer
```

### Paramètres

Le script lit les variables d'environnement (surchargées par
`/etc/llm-gateway/env` si présentes) :

| Variable | Défaut | Rôle |
|----------|--------|------|
| `DB_PATH` | `/var/lib/llm-gateway/gateway.db` | Base source |
| `BACKUP_DIR` | `/var/lib/llm-gateway/backups` | Destination. Chemin absolu sans quote simple ni saut de ligne, sinon le script refuse. |
| `BACKUP_RETENTION_DAYS` | `14` | Rotation : suppression au-delà de N jours |

Après chaque sauvegarde, un `PRAGMA integrity_check` est exécuté ; une copie
corrompue est supprimée et le job échoue (visible dans `journalctl`).

### Restauration depuis une sauvegarde `.backup`

Un fichier `.backup` est une base SQLite complète et autonome — la restauration
est une simple copie, service arrêté :

```bash
# 1. Arrêter la gateway (libère les verrous WAL)
sudo systemctl stop llm-gateway

# 2. (Prudence) archiver la base actuelle avant de l'écraser
sudo mv /var/lib/llm-gateway/gateway.db \
        /var/lib/llm-gateway/gateway.db.corrompue-$(date +%Y%m%d-%H%M%S)

# 3. Restaurer la sauvegarde choisie
sudo cp /var/lib/llm-gateway/backups/gateway-20260706-031500.db \
        /var/lib/llm-gateway/gateway.db

# 4. Rétablir propriétaire/permissions
sudo chown llmservice:llmservice /var/lib/llm-gateway/gateway.db
sudo chmod 640 /var/lib/llm-gateway/gateway.db

# 5. Redémarrer
sudo systemctl start llm-gateway
curl http://127.0.0.1:8000/health
```

> **Note WAL :** un `.backup` est déjà consolidé (pas de `-wal`/`-shm` à copier).
> Supprimer d'éventuels fichiers `gateway.db-wal`/`gateway.db-shm` résiduels
> **avant** l'étape 3 si la base courante était corrompue.

---

## 15. Durcissement systemd et profils mémoire

`gateway/deploy/llm-gateway.service` applique le durcissement systemd maximal,
**à l'exception des directives incompatibles avec l'accès GPU**.
Directives ajoutées : `ProtectKernelTunables`, `ProtectKernelModules`,
`ProtectControlGroups`, `ProtectClock`, `ProtectHostname`, `RestrictNamespaces`,
`RestrictRealtime`, `RestrictSUIDSGID`, `LockPersonality`,
`SystemCallArchitectures=native`, `SystemCallFilter=@system-service` (moins
`@privileged @resources @mount @reboot @swap @debug`, avec une seule exception
réautorisée : `mbind`), et des limites
`MemoryHigh`/`MemoryMax`/`MemorySwapMax`/`OOMPolicy`/`TasksMax` — ces dernières
étant **dérivées du profil de modèles activés** ([§15.1](#151-couple-modelsyaml--limites-mémoire-systemd)).

### Directives volontairement OMISES (casseraient le GPU)

| Directive | Pourquoi omise |
|-----------|----------------|
| `PrivateDevices=true` | Masquerait `/dev/nvidia*` et `/dev/dri/*` → CUDA indisponible pour les sous-processus `llama-server`. (À réserver aux unités qui ne touchent jamais au GPU, comme l'orchestrateur cluster.) |
| `MemoryDenyWriteExecute=true` | Casse le JIT (CUDA PTX/JIT, certains chemins Python/allocateurs). |
| `CapabilityBoundingSet=` (vide) | Non nécessaire au GPU (l'accès passe par les nœuds devices + groupes `render,video`), laissé au défaut pour rester conservateur. |

### Directives à VALIDER en staging avant prod

- **`DevicePolicy=closed` + `DeviceAllow=...`** : restreint explicitement l'accès
  aux nœuds devices NVIDIA/DRI usuels. Si votre pilote expose des nœuds
  supplémentaires (`nvidia-caps`, MIG…), les ajouter ; en cas de doute,
  **commenter tout le bloc** pour revenir au comportement par défaut (accès régi
  par l'appartenance aux groupes `render,video`, cf. `install.sh`).
- Les **limites mémoire** ne sont plus des valeurs de départ arbitraires : elles
  sont dérivées du profil de modèles activés et documentées en
  [§15.1](#151-couple-modelsyaml--limites-mémoire-systemd).

> Après modification, valider avec `systemd-analyze verify
> /etc/systemd/system/llm-gateway.service` puis un cycle
> `stop`/`start`/inférence de bout en bout **en staging** avant la prod.

### Conflits durcissement ↔ besoins des modèles (conservés, documentés)

Ces points sont laissés **durcis** volontairement. Ils sont listés pour que
personne ne les découvre en production.

| Directive | Conflit potentiel | Décision |
|-----------|-------------------|----------|
| `SystemCallFilter=~@resources` | Bloque `set_mempolicy`, `mbind`, `migrate_pages`, `move_pages`, `sched_setaffinity`… Un appel refusé **tue** le processus (`SIGSYS`), il ne renvoie pas d'erreur. Sur GB10 (aarch64, build CUDA), `llama-server` appelle `mbind` en service normal, dès qu'un slot passe à un autre prompt : chaque second benchmark le tuait (`code -31`, `syscall=235`). | Filtre **conservé**, avec une exception unique : `SystemCallFilter=mbind`, placée **après** la ligne `~` (avant, elle serait aussitôt retirée). `mbind` ne fixe que la politique NUMA de la mémoire de l'appelant ; déplacer celle d'un autre processus exige `CAP_SYS_NICE`, que le service n'a pas. `--numa` (utile aux modèles `cpu_moe` sur un hôte bi-socket) exigerait d'autres exceptions : décision de sécurité explicite, à valider en staging. `test_deploy_syscall_filter.py` garde cette liste. |
| `LimitMEMLOCK` (défaut, 8 Mo) | `--mlock` verrouillerait les poids en RAM. | `--mlock` **n'est pas utilisé** : le GGUF est lu via `mmap`, ses pages restent réclamables, ce qui est exactement ce qui évite l'OOM-kill. Ne pas relever `LimitMEMLOCK` « au cas où » : avec `--mlock`, `MemoryMax` redevient un plafond dur et le modèle entier doit tenir en RAM. Un test (`test_local_unit_does_not_grant_memlock`) garde cette décision. |
| `ProtectSystem=strict` + `ReadWritePaths` | Un répertoire listé mais **absent** empêche l'unité de démarrer. | Les répertoires de modèles sont préfixés `-` (`-/models -/data/models`) : ignorés s'ils n'existent pas. `install.sh` ne crée que `/models`. Tout nouveau répertoire déclaré dans `models.yaml` doit être ajouté ici. |
| `PrivateDevices` / `MemoryDenyWriteExecute` | Casseraient CUDA et le JIT. | Omises (cf. table précédente), inchangé. |

#### `llama-server` tué par `SIGSYS`

Le journal de la gateway affiche alors `code -31, signal SIGSYS` suivi d'une
cause probable. Le numéro de l'appel refusé n'apparaît que dans le journal du
noyau :

```bash
journalctl -k | grep type=1326
# … comm="llama-server" … sig=31 arch=c00000b7 syscall=235 … code=0x80000000
```

Le numéro dépend de l'architecture : `arch=c00000b7` désigne aarch64, où 235
est `mbind` (237 sur x86_64). `ausyscall <arch> <numéro>` le traduit si auditd
est installé. Pour débloquer un hôte sans attendre une mise à jour, réautoriser
**seulement** cet appel dans un drop-in, qui survit à `update.sh` (lequel
réécrit l'unité principale) :

```bash
mkdir -p /etc/systemd/system/llm-gateway.service.d
printf '[Service]\nSystemCallFilter=<appel>\n' \
  > /etc/systemd/system/llm-gateway.service.d/10-syscall.conf
systemctl daemon-reload
systemctl show llm-gateway -p SystemCallFilter | tr ' ' '\n' | grep -x '<appel>'
systemctl restart llm-gateway
```

Puis reporter l'exception dans `gateway/deploy/llm-gateway.service`, dans le
tableau ci-dessus et dans `test_deploy_syscall_filter.py`.

### Unité `evaruntime-runtime-update` (séparation de privilèges et récupération)

En mode local sous Linux, la gateway (`llmservice`, `ProtectSystem=strict`) ne
peut pas modifier `/opt/llama.cpp` ni `/etc/llm-gateway/env`. Les actions
lancées depuis la console passent donc par deux unités installées par
`install.sh` (après le lanceur `evaruntime`) et `update.sh` (après `doctor` et
la bascule du venv) :

- `evaruntime-runtime-update.path` surveille
  `<dirname(DB_PATH)>/runtime-update/request.json` (par défaut
  `/var/lib/llm-gateway/runtime-update/request.json`).
- `evaruntime-runtime-update.service` (`Type=oneshot`, exécuté en `root`) lance
  `evaruntime runtime update --from-console <canal>`, publie son avancement dans
  `status.json` et redémarre `llm-gateway`.

**Permissions du canal et désactivation :**

| État de `evaruntime-runtime-update.path` | Propriétaire / mode du canal | Effet dans la console |
|---|---|---|
| Activé et démarré | `0750 llmservice:llmservice` | `console_updates: true` — boutons *Mettre à jour* / *Revenir à la précédente* actifs |
| Désactivé ou masqué (choix opérateur) | `0750 root:llmservice` | `console_updates: false` — historique `status.json` toujours lisible, commande CLI affichée |

En mode **cluster**, les deux unités ne sont pas activées (et sont désactivées
et arrêtées lors d'une migration `local` → `cluster`).

**Profil de durcissement de `evaruntime-runtime-update.service` :**

- **Directives actives** : `NoNewPrivileges=true`, `PrivateTmp=true`,
  `ProtectHome=true`, `ProtectKernelTunables=true`,
  `ProtectKernelModules=true`, `ProtectControlGroups=true`,
  `ProtectClock=true`, `ProtectHostname=true`, `RestrictRealtime=true`,
  `RestrictSUIDSGID=true`, `RestrictNamespaces=true`, `LockPersonality=true`,
  `TimeoutStartSec=45min`, `SyslogIdentifier=evaruntime-runtime-update`.
- **Directives volontairement omises** : `PrivateDevices=true` (sonde GPU
  `--list-devices` avant bascule) et `ProtectSystem=strict` (écriture requise
  dans `/opt/llama.cpp`, `/etc/llm-gateway/env` et le répertoire du canal).
- **Point d'attention `ProtectHome=true`** : si `models.yaml`, les répertoires
  de modèles ou la configuration résident sous `/home` ou `/root`, la
  vérification des flags ou le chargement de configuration échoue dans l'unité
  (placer ces chemins hors de `/home`/`/root` ou utiliser la CLI).

**Journaux, récupération et désinstallation :**

```bash
# Journaux de la dernière opération console
sudo journalctl -u evaruntime-runtime-update -n 200

# Débloquer une demande obsolète restée en attente (ex. unité interrompue)
sudo rm -f /var/lib/llm-gateway/runtime-update/request.json
sudo systemctl start evaruntime-runtime-update.path
```

Si une exécution est tuée brutalement alors que `status.json` vaut `running`,
le verrou et la récupération d'état obsolète libèrent automatiquement le canal
après 50 minutes (`TimeoutStartSec=45min` + marge). `uninstall.sh` arrête,
désactive et supprime les deux unités ; `--purge` supprime aussi le répertoire
`runtime-update` avec `$DATA_DIR`.

### 15.1 Couple `models.yaml` × limites mémoire systemd

C'est le point de dimensionnement le plus souvent manqué, parce qu'il ne produit
**aucune erreur** quand il est faux : seulement un effondrement du TTFT.

**Pourquoi les limites du service concernent les modèles.** `llama-server` n'est
pas un service séparé : c'est un **sous-processus enfant** de la gateway (mode
local) ou du node-agent (mode cluster). Il vit donc dans le **même cgroup**, et
toute sa mémoire — y compris le page cache de son `mmap` GGUF — est comptée dans
le `MemoryHigh`/`MemoryMax` de l'unité.

**Où réside quoi.**

| Ce qui est chargé | Emplacement | Piloté par |
|-------------------|-------------|-----------|
| Poids des couches offloadées | **VRAM** | `n_gpu_layers` |
| KV cache | **VRAM** (le KV suit les couches, qui sont sur GPU) | `ctx_size`, `parallel`, `cache_type_k/v` |
| Poids des experts FFN d'un MoE `cpu_moe: true` | **RAM hôte, résidents** — relus depuis le `mmap` à chaque token | `cpu_moe` |
| Page cache du GGUF pendant le chargement | **RAM hôte, transitoire** (pages propres, jetables ensuite) | taille du fichier |
| Processus (gateway + RSS de chaque `llama-server`) | RAM hôte | `batch_size`, `ubatch_size`, `threads_http` |

**La nuance qui compte.** Une limite cgroup inférieure au working set d'un modèle
`cpu_moe` ne provoque pas forcément d'OOM-kill : les pages `mmap` **propres** sont
réclamables, le noyau les recycle au lieu de tuer le processus. Ce qui est
certain, c'est le **thrashing NVMe** — chaque token refaute des pages d'experts —
donc un TTFT et un débit effondrés, silencieusement, y compris pour les autres
modèles chargés. Autrement dit : `MemoryMax` ne protège pas contre ce cas, il le
provoque. La limite doit être **dérivée du profil de modèles activés**.

**Politique retenue** (`llm-gateway.service` et `node_agent/deploy/llm-gateway-agent.service`) :

```ini
MemoryHigh=80%      # pression douce (reclaim/throttle) — adapté à des pages mmap réclamables
MemoryMax=90%       # garde-fou dur contre une fuite de mémoire ANONYME uniquement
MemorySwapMax=0     # ne jamais swapper : refault d'une page propre ≪ swap-in d'une page anonyme
OOMPolicy=stop      # gateway : un llama-server tué ⇒ arrêt de l'unité, Restart=on-failure repart propre
TasksMax=4096       # ~64 tâches par llama-server × MAX_LOADED_MODELS=5
```

**Exception node-agent : `OOMPolicy=continue`** (OPS-032). Sur un nœud, `stop`
faisait tomber l'agent entier — donc tous les autres modèles du nœud et leurs
générations en cours — dès que le noyau tuait **un** `llama-server`. Ce que
`stop` protégeait est déjà couvert : le pilote NVIDIA rend la VRAM à la sortie
du processus tué ; l'agent ignore aussitôt un `llama-server` sorti (exclu du
budget VRAM et de `/agent/health`), puis rend son port au heartbeat suivant
(`reap_crashed`) ou au watchdog (10 s) ; le modèle se recharge à la requête
suivante. Si c'est l'agent lui-même que le noyau tue, `KillMode=control-group`
arrête ses `llama-server` et `Restart=on-failure` le relance. Entre le crash et
ce constat, le port du processus mort n'est pas encore rendu au pool : un
chargement d'un **autre** modèle peut alors être refusé faute de port, puis
réussir au heartbeat suivant.

> **Prérequis :** les valeurs en pourcentage et `MemorySwapMax=` exigent
> **cgroup v2** (hiérarchie unifiée) et systemd ≥ 231 — c'est le défaut sur Ubuntu
> 22.04 et 24.04. Vérifier avec `stat -fc %T /sys/fs/cgroup` → `cgroup2fs`. Sur un
> hôte encore en cgroup v1, remplacer les pourcentages par les valeurs absolues
> déduites de la table ci-dessous et documenter l'écart.

Les pourcentages sont relatifs à la RAM physique de l'hôte. Ils sont préférés aux
valeurs absolues parce que l'unité systemd est un **artefact versionné** alors que
le dimensionnement mémoire est une **propriété de l'hôte** : `MemoryMax=64G`
codait en dur l'hypothèse d'un hôte donné, et cette hypothèse a dérivé dès qu'un
modèle de 248 Go est entré dans le registre.

**Règle d'arbitrage :** un profil de modèles qui ne tient pas dans 80 % de la RAM
installée se refuse **dans `models.yaml`** (`enabled: false`). Il ne s'absorbe pas
en relevant la limite systemd au-delà de la RAM réellement présente.

#### Table de dimensionnement — modèle → RAM hôte → VRAM

Hôte de référence : **GPU 48 Go / 128 Go de RAM** (mono-socket, GGUF sur NVMe).

| Modèle | `cpu_moe` | GGUF | VRAM requise | RAM hôte **résidente** | RAM hôte **transitoire** (chargement) | RAM physique minimale (`MemoryHigh=80 %`) | Activé par défaut | Verdict |
|--------|-----------|------|--------------|------------------------|----------------------------------------|-------------------------------------------|-------------------|---------|
| `llama-3.3-70b-instruct` | non | ~42.5 Go | 42.0 Go | ~1.5 Go | ~42.5 Go (propre, jetable) | 8 Go (64 Go recommandés pour un chargement rapide) | oui | ✅ compatible |
| `gemma-4-26b-a4b` | non | ~16 Go | 26.9 Go | ~1.5 Go | ~16 Go | 8 Go | oui | ✅ compatible |
| `qwen3.5-9b-q5_k_m` | **oui** | ~19 Go | 7.0 Go | **~16 Go** | ~19 Go | 24 Go | oui | ✅ compatible |
| `llama-3.1-8b-instruct` | non | ~4.9 Go | 5.5 Go | ~0.7 Go | ~4.9 Go | 4 Go | non (GGUF absent) | ✅ compatible si activé |
| `minimax-m2.7` | **oui** | **~248 Go** (4 shards) | 32.0 Go | **~236 Go** | ~248 Go | **~320 Go** | **non** | ❌ **incompatible** avec l'hôte de référence |
| **Profil activé complet** | — | — | ≤ 43.6 Go (borné par l'éviction LRU) | ~19 Go | — | 32 Go (64 Go recommandés, 128 Go = référence) | — | ✅ |

> **Niveau de preuve.** Ces valeurs sont des **estimations d'architecture**, pas
> des mesures : tailles de GGUF déclarées (amont / registre), part des experts
> déduite de la quantisation et du ratio paramètres actifs/totaux, surcoût de
> processus estimé. Elles sont volontairement conservatrices. À remplacer par des
> mesures `nvidia-smi` + `memory.peak` du cgroup dès que la calibration
> (backlog AUT-008 / PERF-006) existe. La colonne « RAM hôte résidente » est
> celle qui décide de la compatibilité ; la colonne « transitoire » n'influence
> que le temps de chargement.

#### Cas MiniMax M2.7 — traité explicitement

`minimax-m2.7` est **désactivé par défaut** dans `gateway/models.yaml`. Ce n'est
pas une contrainte de VRAM (32 Go déclarés, cela tient dans le budget GPU de
référence) mais de RAM
hôte : avec `cpu_moe: true`, les ~248 Go d'experts FFN doivent rester résidents.
Sur l'hôte de référence à 128 Go, aucune valeur de `MemoryMax` ne rend ce modèle
utilisable — l'ancienne valeur `MemoryMax=64G` garantissait le thrashing, et la
retirer ne ferait que déplacer le problème sur la RAM physique.

Pour l'activer :

1. hôte avec **≥ 320 Go de RAM** (working set ~236 Go sous `MemoryHigh=80 %`) et
   ~250 Go d'espace NVMe rapide ;
2. `enabled: true` dans `models.yaml` (ou `PATCH /admin/models/{id}` avec `{"enabled": true}`) ;
3. mettre à jour la table ci-dessus **et** le profil correspondant dans
   `gateway/tests/test_deploy_memory_profiles.py` (le test échoue sinon) ;
4. vérifier après chargement : `systemctl show llm-gateway -p MemoryCurrent` et
   `cat /sys/fs/cgroup/system.slice/llm-gateway.service/memory.stat` (regarder
   `file`, `pgmajfault` : une croissance continue de `pgmajfault` en génération
   signe le thrashing) ;
5. mesurer le TTFT réel avant d'ouvrir le modèle aux utilisateurs.

#### Procédure — activer un nouveau modèle

À suivre **avant** de passer `enabled: true`, en local comme en cluster :

1. **Mesurer le fichier** : `ls -lh` sur le GGUF (tous les shards).
2. **Classer le modèle** : `cpu_moe: true` → la quasi-totalité du fichier sera
   résidente en RAM hôte ; sinon → seule la VRAM est dimensionnante.
3. **Comparer à la RAM installée** : `free -g`. Le working set + ~2 Go de
   baseline doit tenir dans **80 %** de la RAM (valeur de `MemoryHigh`).
4. **Vérifier le répertoire** : si le GGUF n'est pas sous un chemin déjà listé
   dans `ReadWritePaths` de l'unité, l'ajouter (préfixé `-`) et vérifier
   `ALLOWED_MODEL_DIRS`.
5. **Mettre à jour** la table de cette section et `MEMORY_PROFILES` dans
   `gateway/tests/test_deploy_memory_profiles.py`, puis
   `cd gateway && python -m pytest tests/test_deploy_memory_profiles.py -v`.
6. **Charger et observer** en staging : `MemoryCurrent`, `memory.stat`
   (`pgmajfault`), TTFT. Si `pgmajfault` grimpe pendant la génération, le modèle
   ne tient pas — le désactiver.

#### Topologie cluster — où s'applique la contrainte

| Unité | `llama-server` dans son cgroup ? | Limites mémoire | Dépend de `models.yaml` ? |
|-------|----------------------------------|-----------------|---------------------------|
| `gateway/deploy/llm-gateway.service` (mode local) | **oui** | `MemoryHigh=80%` / `MemoryMax=90%` / `MemorySwapMax=0` | **oui** — table ci-dessus |
| `node_agent/deploy/llm-gateway-agent.service` (nœud GPU, mode cluster) | **oui** | idem | **oui** — la même table s'applique à la RAM du **nœud** |
| `gateway/deploy/llm-gateway-cluster.service` (orchestrateur) | non (pas de GPU, `PrivateDevices=true`, pas de `/models`) | `MemoryHigh=4G` / `MemoryMax=8G`, absolues | non |
| `gateway/deploy/llm-gateway-backup.service` | non (`sqlite3 .backup`) | aucune limite mémoire | non |

En mode cluster, **augmenter la RAM ou la limite de l'orchestrateur ne sert à
rien** : le modèle est chargé par le node-agent, sur le nœud. Un nœud doit avoir
la RAM du plus gros modèle qu'il peut se voir attribuer ; sinon retirer ce modèle
du registre de l'orchestrateur.

#### Test de non-régression

`gateway/tests/test_deploy_memory_profiles.py` lit les unités systemd livrées et
`gateway/models.yaml`, et échoue si :

- un modèle du registre n'a pas de profil mémoire déclaré (force la revue de
  déploiement à chaque ajout de modèle) ;
- un `vram_gb` diverge entre `models.yaml` et la table ;
- un modèle **activé** exige plus de RAM hôte que la limite de l'unité locale ou
  de l'unité node-agent ne l'autorise sur l'hôte de référence ;
- le profil activé complet dépasse cette limite ;
- une unité qui héberge des `llama-server` ne déclare pas explicitement sa
  politique mémoire (`MemoryHigh`, `MemoryMax`, `MemorySwapMax=0`, `OOMPolicy`,
  `TasksMax`) ;
- l'orchestrateur cluster gagne un accès GPU ou aux répertoires de modèles (son
  dimensionnement bas ne serait plus valide) ;
- un modèle activé pointe vers un répertoire absent de `ReadWritePaths`.

C'est une validation **par inspection outillée** : elle ne remplace pas un essai
en staging, elle empêche la dérive entre le registre et les unités.

---

## 16. Durcissement nginx (anti-slowloris et concurrence)

`gateway/deploy/nginx.conf` ajoute une défense en profondeur sans toucher aux
réglages SSE existants.

### Anti-slowloris

Timeouts courts sur la **réception** de la requête client (n'affectent PAS le
streaming de la réponse) :

```nginx
client_header_timeout   15s;
client_body_timeout     15s;
client_body_buffer_size 128k;
large_client_header_buffers 4 16k;
```

`client_max_body_size 10m` reste **inchangé** (prompts longs).
`client_body_buffer_size` reste à 128k exprès : nginx lit le corps AVANT que la
gateway n'authentifie la requête. Un tampon plus grand multiplierait la
mémoire qu'un client anonyme peut immobiliser en envoyant lentement son corps,
y compris sur `/admin/`, qui n'a pas de `limit_conn`. Au-delà, le corps passe
par un fichier temporaire, en pratique servi depuis le cache de pages.

Côté gateway, uvicorn est lancé avec `--timeout-keep-alive 75`, au-dessus du
`keepalive_timeout 60s` de l'upstream nginx : sinon uvicorn (5 s par défaut)
fermait des connexions que nginx croyait encore réutilisables (reconnexions,
502 occasionnels).

### Granularité du rate-limiting

La `location /v1/` est scindée :

- **`= /v1/models`** — route légère non-streamante : rate-limit souple, **pas de
  `limit_conn`** (un GET rapide ne doit pas consommer un slot de concurrence GPU) ;
- **`~ ^(/v1/(chat/completions|completions|completion|embeddings)|/completion)$`**
  — routes d'inférence : `limit_req` + **`limit_conn api_conn 4`** qui borne les
  streams SSE concurrents par IP (protection contre le DoS GPU). `/completion`
  sans préfixe `/v1/` y figure explicitement : c'est l'endpoint natif llama.cpp
  documenté en `docs/api.md` §7, qui tombait sinon dans le repli `location /`
  (404) ;
- **`/v1/`** (fallback) — conserve par prudence le comportement streaming
  d'origine, borné en concurrence ;
- **`= /ready`** — sonde de readiness non authentifiée, également documentée
  côté utilisateur ; rate-limitée, sans `limit_conn`, `access_log off`.

> **Réglages SSE préservés à l'identique** sur les routes streamantes :
> `proxy_buffering off`, `proxy_cache off`, `chunked_transfer_encoding on`,
> `proxy_read_timeout 900s`, `proxy_send_timeout 900s`. `X-Accel-Buffering: no`
> est émis par `gateway/proxy.py` sur les réponses streaming, pas par un
> `add_header` nginx de location (qui annulerait l'héritage des en-têtes de
> sécurité du bloc `server`). Ne pas réduire ces timeouts : cela casserait les
> générations longues et les premiers appels à froid (COR-009 — la valeur est
> dérivée du `load_timeout_seconds` maximal du registre, voir l'en-tête de
> `gateway/deploy/nginx.conf`).

### Journal d'accès rédigé — aucun nom d'utilisateur en clair (SEC-016)

**Le problème.** La règle du projet est catégorique : ne jamais journaliser un
`username`, un email ou le champ libre `notes`. L'anonymisation RGPD
(`DELETE /admin/users/{username}`, §DEC-001) est vide de sens si un journal en
garde copie. Le filtre posé sur `uvicorn.access` couvre la gateway, mais **nginx
est devant et tient son propre journal** : son format `combined` par défaut écrit
`$request`, c'est-à-dire la ligne de requête brute — méthode, URI complète *et*
query string. Deux appels d'administration parfaitement normaux écrivaient donc
le nom en clair dans `/var/log/nginx/access.log` :

```
10.1.2.3 - - [03/Aug/2026:11:22:33 +0200] "GET /admin/users/Jean-Dupont HTTP/1.1" 200 412 "-" "curl/8.4.0"
10.1.2.3 - - [03/Aug/2026:11:22:34 +0200] "GET /admin/usage?username=Jean-Dupont HTTP/1.1" 200 8104 "-" "curl/8.4.0"
```

**La réponse.** *Pas* `access_log off` : couper le journal fermerait la fuite et
rendrait tout diagnostic d'incident impossible. `nginx.conf` remplace `$request`
par une reconstruction rédigée, via deux `map` et un `log_format eva_redacted` :

```
10.1.2.3 [03/Aug/2026:11:22:33 +0200] "GET /admin/users/<redacted> HTTP/1.1" 200 412 0.042 "curl/8.4.0"
10.1.2.3 [03/Aug/2026:11:22:34 +0200] "GET /admin/usage?<redacted> HTTP/1.1" 200 8104 0.310 "curl/8.4.0"
```

Ce qui **reste** : adresse cliente, horodatage, méthode, forme de la route,
protocole, statut, volume, durée (`$request_time`, absent de `combined` et
précieux sur une passerelle d'inférence), user-agent. Ce qui **disparaît** :
le seul segment de chemin et les seules valeurs de paramètres susceptibles de
porter un nom.

| Élément | Règle |
|---------|-------|
| Chemin | `map $uri $eva_log_path` — `/admin/users/<nom>` et `/admin/users/<nom>/keys` deviennent `/admin/users/<redacted>[/keys]`. Dérivé de `$uri` (pourcent-décodé), donc `/admin/users/%4Aean` est rédigé lui aussi. |
| Query string | `map $args $eva_log_args` — **liste d'autorisation** : `from_date`, `to_date`, `limit`, `force`, `period` restent lisibles, **tout le reste est rédigé**, y compris un paramètre ajouté demain. |
| Corps | Jamais journalisé. `$request_body` ne doit pas être ajouté : `email` et `notes` y transitent. |
| `$http_referer`, `$remote_user` | Retirés de `combined` : le premier peut recopier l'URI d'une page admin, le second serait un identifiant si un `auth_basic` était ajouté. |

La liste d'autorisation est **la même** que celle du filtre uvicorn
(`_LOGGABLE_QUERY_PARAMS` dans `gateway/main.py`, SEC-010) — une seule politique,
pas deux. Une seule divergence, assumée et toujours dans le sens conservateur :
nginx ne sait pas itérer sur les paramètres dans un `map`, il décide donc sur la
query string **entière**. Sur `?username=X&limit=50`, uvicorn journalise
`username=<redacted>&limit=50`, nginx journalise `<redacted>` — nginx en dit
moins, jamais plus. Si vous modifiez la liste d'un côté, modifiez l'autre :
`gateway/tests/test_nginx_access_log_redaction.py` compare les deux et rougit
sinon.

**Fichier dédié.** Le journal part dans `/var/log/nginx/llm-gateway-access.log`
et non dans `access.log`, pour ne pas mélanger deux formats dans un même fichier.
Aucune configuration de rotation à ajouter : le logrotate nginx de Debian/Ubuntu
porte sur `/var/log/nginx/*.log`. Les `access_log off` de `/health` et `/ready`
sont **conservés** (sondes appelées en boucle).

**Journal d'erreur.** nginx n'a pas d'équivalent de `log_format` pour son journal
d'erreur : le format est figé dans le code et chaque ligne de niveau `error`
traîne un contexte `request: "GET /admin/users/<nom> HTTP/1.1"` — l'URI brute,
hors de portée des `map`. La seule parade native est le seuil : `location /admin/`
porte `error_log /var/log/nginx/error.log crit;`. Conséquence à connaître —
sur `/admin/` uniquement, trois messages disparaissent du journal d'erreur :
`access forbidden by rule` (le filtrage IP sur `/admin/`), `upstream timed out` et
`connect() failed`. Les événements correspondants restent visibles dans le
journal d'accès rédigé sous leur statut (403, 502, 504), avec l'adresse cliente
et la durée ; seul le commentaire de nginx est perdu. Les routes `/v1/*` gardent
un journal d'erreur complet : leurs URI sont fixes et ne portent aucune donnée
personnelle, et c'est là que se diagnostiquent les incidents d'inférence.

Recharger après modification :

```bash
sudo nginx -t && sudo nginx -s reload
```

Vérification manuelle de la rédaction, après reload :

```bash
curl -sk -H "X-Admin-Secret: $ADMIN_SECRET" \
     "https://gateway.example.com/admin/usage?username=CANARI-Prenom-Nom" >/dev/null
sudo grep -c 'CANARI' /var/log/nginx/llm-gateway-access.log   # doit afficher 0
sudo tail -1 /var/log/nginx/llm-gateway-access.log            # doit montrer « ?<redacted> »
```

**Copie macOS.** Le reverse-proxy optionnel de l'arbre macOS
(`deploy-macos/nginx.conf.macOS`) réplique ces invariants — mêmes `map` de
rédaction, même `log_format eva_redacted`, même liste d'autorisation des
paramètres, `error_log crit` sur `/admin/` — aux chemins Homebrew près
(`/opt/homebrew/var/log/nginx/llm-gateway-*.log`). La garde de parité
(`tests/test_deploy_trees_parity.py`, paires sémantiques) compare les deux
confs : toute divergence de rédaction entre les arbres échoue en CI. Le
détail des divergences macOS volontaires : voir « Reverse-proxy optionnel »
au chapitre Déploiement macOS.

---

## 17. Rotation des logs journald

`llm-gateway` et ses `llama-server` peuvent être verbeux (`--access-log`
uvicorn, logs d'inférence). journald n'a **pas** de quota par service ; le
drop-in fixe donc des limites **globales** au journal système.

**Automatique.** `install.sh` et `update.sh` déposent ce drop-in s'il est absent
et redémarrent `systemd-journald`. Comme les réglages sont globaux et dépendent
de l'espace disque local, le fichier existant n'est **jamais écrasé** : un
ajustement manuel de `SystemMaxUse` est donc préservé lors des mises à jour.

Installation ou réinitialisation manuelle (si besoin) :

```bash
sudo mkdir -p /etc/systemd/journald.conf.d
sudo cp gateway/deploy/journald-llm-gateway.conf \
        /etc/systemd/journald.conf.d/llm-gateway.conf
sudo systemctl restart systemd-journald
```

Réglages appliqués (à ajuster selon l'espace disque de `/var/log/journal`) :

| Clé | Valeur | Effet |
|-----|--------|-------|
| `SystemMaxUse` | `500M` | Taille max du journal persistant |
| `SystemKeepFree` | `1G` | Espace libre garanti sur le FS |
| `SystemMaxFileSize` | `100M` | Taille max d'un fichier journal |
| `MaxRetentionSec` | `30day` | Purge des entrées de plus de 30 jours |

Vérifier :

```bash
journalctl --disk-usage
sudo journalctl --vacuum-time=30d   # purge manuelle immédiate si besoin
```

---

## 18. Référence de configuration (variables d'environnement)

Toutes les variables ci-dessous vivent dans `/etc/llm-gateway/env` (gateway
principale/orchestrateur) et, pour le cluster, sur chaque node-agent dans
`/etc/llm-gateway-agent/env`. Les noms sont insensibles à la casse. Cette section
consolide les réglages **récemment ajoutés** ; les paramètres historiques
(`TOTAL_VRAM_GB`, `BASE_LLAMA_PORT`, `MAX_LOADED_MODELS`, `IDLE_TIMEOUT_SECONDS`,
`CAPACITY_QUEUE_*`, secrets…) sont couverts en [section 5](#5-configuration).

La gateway et le node-agent valident ces valeurs avant d'ouvrir le service.
Ils refusent notamment les budgets VRAM non finis ou non positifs, un budget net
négatif, une plage de ports hors de `1..65535` ou en collision, les quotas hors
des bornes de l'API/SQLite, les timeouts non positifs et les combinaisons de pool
HTTP ou de polling incompatibles. Une erreur de configuration échoue donc au
démarrage avec le nom de l'invariant concerné.

### Intégrité et version llama-server (supply-chain)

| Variable | Défaut | Rôle |
|----------|--------|------|
| `LLAMA_SERVER_MIN_BUILD` | `0` | Build minimal accepté du binaire `llama-server`. `0` = aucun enforcement. Si `> 0` et build lu strictement inférieur → **démarrage refusé** ; si `> 0` et version illisible → **démarrage refusé** aussi (fail-closed, SEC-009). Version illisible avec `0` → simple avertissement. À fixer sur le premier build patché (cf. [section 11](#11-mise-à-jour)). |

Le défaut de la classe de configuration reste `0` pour le développement et les
tests. Les chemins de production sont plus stricts : `install-agent.sh` exige
`--llama-min-build > 0`, son préflight et `ExecStartPre` refusent `0`, et
`bootstrap-apply --apply` exige également un plancher positif avant de publier
le runtime de la gateway locale.

> Le champ `sha256` par modèle (intégrité GGUF) se configure dans `models.yaml`,
> pas ici — voir [section 6](#6-registre-des-modèles-modelsyaml).

### Pool de connexions HTTP vers llama-server (chemin chaud)

| Variable | Défaut | Rôle |
|----------|--------|------|
| `HTTPX_MAX_CONNECTIONS` | `200` | Connexions totales max du client partagé (`0` = illimité, déconseillé). |
| `HTTPX_MAX_KEEPALIVE` | `100` | Connexions keep-alive conservées au repos (`0` = illimité). |
| `HTTPX_KEEPALIVE_EXPIRY` | `30.0` | Durée de vie (s) d'une connexion keep-alive inactive. |

### Réseau, limites par défaut et inactivité

| Variable | Défaut | Rôle |
|----------|--------|------|
| `LLAMA_SERVER_HOST` | `127.0.0.1` | Adresse d'écoute des `llama-server` en mode local. |
| `IDLE_CHECK_INTERVAL_SECONDS` | `30` | Période du contrôle d'inactivité des modèles chargés ; c'est aussi la précision des délais d'inactivité, y compris `idle_timeout_seconds` par modèle (surcharge de `IDLE_TIMEOUT_SECONDS`, `0` = jamais ; voir `docs/architecture.md`). |
| `PRELOAD_MODELS` | vide | Modèles chargés en tâche de fond au démarrage (CSV ou tableau JSON, mode local) : le premier appel après un redémarrage ou une mise à jour ne paie plus le chargement à froid. Sans éviction : un modèle qui ne tient pas dans le budget est sauté. Combiner avec `idle_timeout_seconds: 0` pour le garder chaud. |
| `DEFAULT_RPM_LIMIT` | `20` | Requêtes par minute d'un nouvel utilisateur (de `1` à `1000`). |
| `DEFAULT_MONTHLY_TOKEN_LIMIT` | `0` | Quota de tokens d'un nouvel utilisateur sur 30 jours glissants (`0` = illimité). |

### Bornes de génération

| Variable | Défaut | Rôle |
|----------|--------|------|
| `MAX_NEW_TOKENS_PER_REQUEST` | `0` | Nombre maximal de tokens demandables via `max_tokens`, `max_completion_tokens` ou `n_predict`. `0` = aucune borne (comportement historique). Un dépassement, une valeur négative, un booléen ou un type non entier est refusé en `400`. Une requête de génération sans borne reçoit cette limite (`finish_reason: length`). |

### Auto-tune planifié (labo de performance, mode local)

Désactivé par défaut. Activé, la gateway lance elle-même l'auto-tune du labo
quand elle est inactive et que l'heure (UTC) est parmi les 6 plus calmes des 7
derniers jours de `usage_log` (avec trop peu d'historique, l'inactivité seule
décide). Rien n'est appliqué : la recommandation attend l'opérateur dans la
console. **Un client qui arrive pendant une mesure planifiée l'annule : ce
client reçoit une fois 503 + `Retry-After`, la requête suivante recharge la
configuration du registre.** Sans effet en mode cluster (la tâche ne démarre
pas, le journal l'indique). État : `GET /admin/autotune/schedule`.

| Variable | Défaut | Rôle |
|----------|--------|------|
| `AUTOTUNE_SCHEDULE_ENABLED` | `false` | Active l'ordonnanceur. |
| `AUTOTUNE_SCHEDULE_MODELS` | vide | Modèles visés (CSV ou tableau JSON) ; vide = tous les modèles activés. |
| `AUTOTUNE_SCHEDULE_MIN_INTERVAL_DAYS` | `7` | Jours minimum entre deux auto-tunes réussis d'un même modèle (de `1` à `365`), sauf `llama_params`/`speculative` modifiés depuis. |
| `AUTOTUNE_SCHEDULE_QUIET_MINUTES` | `30` | Minutes sans requête avant une mesure (de `5` à `1440`) ; aussi l'attente après une mesure annulée ou en échec. |

### Robustesse du cycle de vie (shutdown, VRAM, orphelins)

| Variable | Défaut | Rôle |
|----------|--------|------|
| `SHUTDOWN_DRAIN_TIMEOUT_SECONDS` | `25.0` | Dernière attente des modèles encore pinnés avant déchargement forcé (`0` = pas d'attente), **après** les 300 s laissées aux requêtes par uvicorn ([détail](#réponses-en-cours-pendant-un-arrêt)). |
| `SHUTDOWN_DRAIN_POLL_SECONDS` | `0.2` | Intervalle de poll pendant le drain. |
| `SHUTDOWN_BACKGROUND_FLUSH_SECONDS` | `5.0` | Deadline (s) du flush des usages fire-and-forget au SIGTERM, après le déchargement des modèles et avant la fermeture du client HTTP (`0` = pas d'attente). |
| `VRAM_RECONCILE_INTERVAL_SECONDS` | `60.0` | Intervalle entre deux sondes `nvidia-smi` de réconciliation VRAM (`0` = désactivé : l'admission ne s'appuie alors que sur le budget configuré). |
| `VRAM_RECONCILE_PROBE_TIMEOUT_SECONDS` | `5.0` | Timeout de la sonde `nvidia-smi`. |
| `VRAM_RECONCILE_DRIFT_THRESHOLD` | `0.15` | Seuil de dérive relative déclenchant un warning (0.15 = +15 %). |
| `KILL_ORPHAN_LLAMA_ON_STARTUP` | `false` | Tenter de tuer les `llama-server` orphelins occupant un port du pool au démarrage (best-effort, nécessite `psutil`). Par défaut : LOG seulement. |

La réconciliation VRAM et la détection d'orphelins sont **non fatales** et
inertes sans GPU / `nvidia-smi` / port occupé. Détails :
[architecture.md](architecture.md#robustesse-du-cycle-de-vie-shutdown-vram-orphelins).

### Cluster multi-nœuds (mode `cluster` uniquement)

| Variable | Défaut | Rôle |
|----------|--------|------|
| `CLUSTER_STRICT_TLS_VERIFY` | `false` | Si `true`, refuse au démarrage une config `tls_verify: false` combinée à un nœud `https://` (fail-fast). Par défaut : simple avertissement (compatibilité dev/certs auto-signés). |
| `CLUSTER_LOAD_TIMEOUT` | `300.0` | Timeout (s) dédié au chargement d'un modèle sur un agent — un gros GGUF prend plusieurs minutes, bien au-delà de `CLUSTER_REQUEST_TIMEOUT` (défaut `10.0`, plan de contrôle). |
| `CLUSTER_UNLOAD_TIMEOUT` | `30.0` | Timeout (s) de `POST /agent/models/{id}/unload` et `/agent/unload-all`. L'agent attend l'arrêt du `llama-server` (SIGTERM, 10 s de grâce, puis SIGKILL et reap jusqu'à 15 s) ; unload-all arrête les modèles en parallèle sous ce même budget. Non défini : `max(30, CLUSTER_REQUEST_TIMEOUT)` — une installation existante qui ne le définit pas démarre donc sans changement. Défini explicitement sous `CLUSTER_REQUEST_TIMEOUT`, la gateway refuse de démarrer. Trop court, un unload simplement lent est déclaré « non confirmé » (`unload_uncertain`). |
| `CLUSTER_DATA_PLANE_PROBE_TIMEOUT` | `5.0` | Délai (s) de la sonde `GET /health` envoyée à chaque heartbeat directement à chaque `llama-server` routé. Seules une erreur de transport ou l'absence de réponse dans ce délai comptent comme un échec ; tout statut HTTP prouve que le processus répond. |
| `CLUSTER_DATA_PLANE_FAILURES` | `3` | Échecs consécutifs de cette sonde avant d'invalider la route de la copie (même effet qu'un échec vu par le proxy). `0` désactive la sonde. |

`tls_verify` lui-même (bundle CA, `true`/`false`) se déclare dans `nodes.yaml`
(section `cluster:`), pas via une variable d'environnement — voir
[section 13](#13-déploiement-multi-nœuds-optionnel--avancé). `CLUSTER_HEALTH_INTERVAL`
(défaut `10`) et `CLUSTER_HEALTH_FAILURES_TO_OFFLINE` (défaut `3`) pilotent le
heartbeat.

Ces variables s'appliquent à l'**orchestrateur**. En cluster, il applique aussi
`IDLE_TIMEOUT_SECONDS`, `IDLE_CHECK_INTERVAL_SECONDS` (et `idle_timeout_seconds`
par modèle) et `CAPACITY_QUEUE_*`, avec la même sémantique qu'en local : voir
[architecture.md](architecture.md#sonde-data-plane-inactivité-et-queue-dadmission-audit-cluster-2026-12).

### Node-agent (`/etc/llm-gateway-agent/env`)

| Variable | Défaut | Rôle |
|----------|--------|------|
| `NODE_ID` | — | Identifiant du nœud, identique à celui de `nodes.yaml`. |
| `AGENT_HOST`, `AGENT_PORT` | `0.0.0.0`, `9443` | Écoute HTTPS du plan de contrôle. |
| `AGENT_TLS_CERT`, `AGENT_TLS_KEY` | `/etc/llm-gateway-agent/tls/agent.crt`, `agent.key` | Certificat et clé de l'agent. Obligatoires. |
| `AGENT_SECRET` | — | Secret partagé avec l'orchestrateur. Obligatoire, 32 caractères minimum. |
| `AGENT_SECRET_NEXT` | vide | Secret suivant, accepté en plus d'`AGENT_SECRET` pendant une rotation ([procédure](#rotation-dagent_secret-sans-coupure)). Mêmes exigences, différent du courant ; à retirer une fois la rotation terminée. |
| `INTERNAL_API_KEY` | — | Clé du plan de données, propre au nœud. Obligatoire, 32 caractères minimum. |
| `ALLOWED_MODEL_DIRS` | — | Répertoires de GGUF autorisés (absolus, CSV ou JSON). **Obligatoire.** |
| `LLAMA_SERVER_BIN` | `/opt/llama.cpp/current/llama-server` | Binaire lancé par l'agent. |
| `LLAMA_SERVER_MIN_BUILD` | `0` | Plancher de build. `install-agent.sh` exige une valeur positive. |
| `LLAMA_SERVER_HOST`, `LLAMA_SERVER_HEALTH_HOST` | `0.0.0.0`, `127.0.0.1` | Écoute du plan de données et adresse des sondes locales. |
| `BASE_LLAMA_PORT`, `MAX_LOADED_MODELS` | `8081`, `5` | Premier port et taille du pool. |
| `TOTAL_VRAM_GB`, `VRAM_OVERHEAD_GB`, `VRAM_SAFETY_MARGIN` | `120.0`, `4.0`, `0.03` | Budget VRAM du nœud. |
| `MODEL_LOAD_TIMEOUT_SECONDS` | `180` | Attente maximale d'un chargement. |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU visibles par `llama-server` (index ou UUID). |
| `GPU_PROBE_TIMEOUT_SECONDS`, `GPU_PROBE_INTERVAL_SECONDS` | `5.0`, `60.0` | Sonde `nvidia-smi` (`0` désactive le rafraîchissement). |
| `LOG_DIR` | `/var/log/llm-gateway-agent` | Répertoire des journaux. |

`IDLE_TIMEOUT_SECONDS` et `IDLE_CHECK_INTERVAL_SECONDS` ne sont **pas** des
réglages de l'agent (CLU-008) : un nœud ne décharge jamais pour inactivité, et un
crash de `llama-server` est constaté au heartbeat suivant (watchdog interne fixé
à 10 s). Un EnvironmentFile qui les définit encore démarre normalement ; le
préflight et le journal de démarrage le signalent en une ligne, retirez-les.
