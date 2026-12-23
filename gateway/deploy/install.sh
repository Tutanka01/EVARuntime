#!/usr/bin/env bash
# install.sh — Installation d'EVARuntime
# Testé sur : Ubuntu 22.04 / 24.04
#
# Usage :
#   sudo bash install.sh --mode local            # mono-nœud (défaut)
#   sudo bash install.sh --mode local --nginx    # + reverse-proxy HTTPS (opt-in)
#   sudo bash install.sh --mode cluster          # orchestrateur multi-nœuds (opt-in)
#   bash install.sh --mode local --dry-run       # préflight seul, sans root
#
# Ce script est idempotent : le relancer ne casse pas une installation existante.
# En mode local, il se termine service DÉMARRÉ et commande `evaruntime` posée :
# `sudo evaruntime setup` enchaîne ensuite runtime, modèle, clé et premier token.

set -euo pipefail
IFS=$'\n\t'

# ── Arguments ─────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Checkout d'où l'installation est lancée : inscrit dans le shim (EVARUNTIME_SRC)
# pour que `evaruntime update` y relance update.sh. Jamais supprimé par uninstall.
SRC_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=deploy-mode-lib.sh
source "$SCRIPT_DIR/deploy/deploy-mode-lib.sh"
# shellcheck source=nginx-lib.sh
source "$SCRIPT_DIR/deploy/nginx-lib.sh"
# shellcheck source=gpu-preflight-lib.sh
source "$SCRIPT_DIR/deploy/gpu-preflight-lib.sh"
# shellcheck source=env-template-lib.sh
source "$SCRIPT_DIR/deploy/env-template-lib.sh"
# shellcheck source=code-layout-lib.sh
source "$SCRIPT_DIR/deploy/code-layout-lib.sh"
# shellcheck source=cli-shim-lib.sh
source "$SCRIPT_DIR/deploy/cli-shim-lib.sh"

usage() {
    cat <<EOF
Usage: $0 [--mode local|cluster] [--cluster] [--allow-mode-change] [--allow-no-gpu]
          [--nginx] [--dry-run]

  --mode local       Gateway mono-nœud (défaut sur une installation neuve).
  --mode cluster     Orchestrateur multi-nœuds; les agents s'installent à part.
  --cluster          Alias historique de --mode cluster.
  --allow-mode-change
                     Confirme une migration d'une installation existante.
  --allow-no-gpu     Mode local sur un hôte SANS GPU NVIDIA. Assume l'absence au
                     lieu de la subir : le choix est inscrit dans
                     $GPU_WAIVER_ENV_KEY du fichier d'environnement généré et
                     remonté par « evaruntime doctor ».
  --nginx            Pose aussi le reverse-proxy nginx (opt-in). Un vhost modifié
                     localement n'est jamais écrasé (version livrée en .new), et
                     un site qui échoue à « nginx -t » n'est jamais laissé actif.
  --dry-run          Préflight en lecture seule (commandes, Python, GPU), sans
                     root et sans rien modifier. Code 1 si un point bloque.

Sans option, install.sh choisit local. Sur une installation existante, indiquez
toujours le mode existant; aucun changement de mode n'est implicite.
Interpréteur : PYTHON=/usr/bin/python3.12 (défaut : python3, 3.11+ requis).
EOF
}

REQUESTED_MODE="local"
MODE_WAS_EXPLICIT=false
ALLOW_MODE_CHANGE=false
ALLOW_NO_GPU=false
INSTALL_NGINX=false
DRY_RUN=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            [[ $# -ge 2 ]] || { echo "--mode requiert local ou cluster" >&2; usage; exit 2; }
            deploy_validate_mode "$2" || { echo "Mode invalide : $2" >&2; usage; exit 2; }
            [[ "$MODE_WAS_EXPLICIT" != true || "$REQUESTED_MODE" == "$2" ]] || { echo "Options de mode contradictoires" >&2; exit 2; }
            REQUESTED_MODE="$2"; MODE_WAS_EXPLICIT=true; shift 2 ;;
        --mode=*)
            value="${1#*=}"
            deploy_validate_mode "$value" || { echo "Mode invalide : $value" >&2; usage; exit 2; }
            [[ "$MODE_WAS_EXPLICIT" != true || "$REQUESTED_MODE" == "$value" ]] || { echo "Options de mode contradictoires" >&2; exit 2; }
            REQUESTED_MODE="$value"
            MODE_WAS_EXPLICIT=true; shift ;;
        --cluster)
            [[ "$MODE_WAS_EXPLICIT" != true || "$REQUESTED_MODE" == "cluster" ]] || { echo "--cluster contredit --mode $REQUESTED_MODE" >&2; exit 2; }
            REQUESTED_MODE="cluster"; MODE_WAS_EXPLICIT=true; shift ;;
        --allow-mode-change) ALLOW_MODE_CHANGE=true; shift ;;
        --allow-no-gpu) ALLOW_NO_GPU=true; shift ;;
        --nginx) INSTALL_NGINX=true; shift ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Option inconnue : $1" >&2; usage; exit 2 ;;
    esac
done

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()    { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# Le préflight ne s'arrête pas au premier défaut : il les liste TOUS, pour que
# l'opérateur corrige en une passe (et que --dry-run serve de check-list).
PREFLIGHT_BLOCKERS=0
blocker() {
    echo -e "${RED}[BLOQUANT]${NC} $*" >&2
    PREFLIGHT_BLOCKERS=$((PREFLIGHT_BLOCKERS + 1))
}

# ── Démarrages systemd (COR-017) ──────────────────────────────────────────────
# Une unité qui a échoué plusieurs fois de suite atteint son start-limit :
# systemd refuse alors TOUT démarrage (« Start request repeated too quickly »)
# tant que le compteur n'est pas remis à zéro. `reset-failed` remet ce compteur
# à zéro; sur une unité saine c'est un no-op, donc sans risque avant chaque
# démarrage. Toute (re)mise en marche d'une unité passe par ces fonctions.
systemctl_restart() {
    local unit="$1"
    systemctl reset-failed "$unit" 2>/dev/null || true
    systemctl restart "$unit"
}

# `enable --now` = enable + start : il arme réellement le timer (OPS-008).
systemctl_enable_now() {
    local unit="$1"
    systemctl reset-failed "$unit" 2>/dev/null || true
    systemctl enable --now "$unit"
}

# ── Commandes exigées par le préflight (OPS-011) ──────────────────────────────
# Source de vérité UNIQUE et déclarative des dépendances de commandes de ce
# script. `docs/deployment.md` §1 doit les lister toutes, et
# `gateway/tests/test_deploy_required_commands.py` DÉRIVE la liste attendue de
# ces tableaux au lieu de la recopier : ajouter une commande ici suffit pour que
# le test exige sa documentation. Corollaire, vérifié par le même test : aucun
# `command -v <nom littéral>` ne doit exister ailleurs dans ce script, sinon la
# dépendance échappe à la documentation — c'est exactement ainsi que `rsync`
# avait disparu des prérequis du node-agent.
INSTALL_REQUIRED_COMMANDS=(awk chmod chown cp find id mkdir mktemp mv python3 systemctl useradd)
# Mode local uniquement : l'orchestrateur cluster ne touche pas aux groupes GPU.
INSTALL_REQUIRED_COMMANDS_LOCAL=(usermod)
# Mode local SANS --allow-no-gpu. Séparée des précédentes parce que c'est la
# seule dépendance à laquelle l'opérateur peut renoncer explicitement (OPS-012) ;
# la sonde et le message de refus vivent dans deploy/gpu-preflight-lib.sh.
INSTALL_REQUIRED_COMMANDS_GPU=(nvidia-smi)
# Absentes, ces commandes ne bloquent pas l'installation mais désactivent une
# fonction : `nginx` (reverse-proxy, exigé seulement avec --nginx) et `sqlite3`
# (armement du timer de backup).
INSTALL_OPTIONAL_COMMANDS=(nginx sqlite3)

# ── Configuration ─────────────────────────────────────────────────────────────

INSTALL_DIR="${LLM_GATEWAY_INSTALL_DIR:-/opt/llm-gateway}"
DATA_DIR="${LLM_GATEWAY_DATA_DIR:-/var/lib/llm-gateway}"
LOG_DIR="${LLM_GATEWAY_LOG_DIR:-/var/log/llm-gateway}"
MODELS_DIR="${LLM_GATEWAY_MODELS_DIR:-/models}"
CONFIG_DIR="${LLM_GATEWAY_CONFIG_DIR:-/etc/llm-gateway}"
# Emplacement de la commande `evaruntime` (et de l'alias `eva`).
BIN_DIR="${LLM_GATEWAY_BIN_DIR:-/usr/local/bin}"
SERVICE_USER="llmservice"
PYTHON="${PYTHON:-python3}"
CONFIG_FILE="$CONFIG_DIR/env"
NGINX_SITE="/etc/nginx/sites-available/llm-gateway"
NGINX_LINK="/etc/nginx/sites-enabled/llm-gateway"
# Copie de ce que NOUS avons écrit dans NGINX_SITE : prouve qu'il est intact.
NGINX_REFERENCE="$CONFIG_DIR/nginx-site.installed"

# Sans root, un env existant (640 root:llmservice) est illisible : --dry-run le
# dit au lieu de mourir sur l'erreur de lecture. En root, rien ne change.
CONFIG_UNREADABLE=false
if [[ -f "$CONFIG_FILE" && ! -r "$CONFIG_FILE" ]]; then
    CONFIG_UNREADABLE=true
    CURRENT_MODE=""
else
    CURRENT_MODE="$(deploy_env_value "$CONFIG_FILE" CLUSTER_MODE)"
fi
EFFECTIVE_MODE="$REQUESTED_MODE"

if [[ -n "$CURRENT_MODE" ]] && ! deploy_validate_mode "$CURRENT_MODE"; then
    error "Valeur CLUSTER_MODE invalide dans $CONFIG_FILE : '$CURRENT_MODE'"
fi
if [[ -n "$CURRENT_MODE" && "$CURRENT_MODE" != "$EFFECTIVE_MODE" ]]; then
    if [[ "$MODE_WAS_EXPLICIT" != true ]]; then
        error "Installation existante en mode $CURRENT_MODE. Relancez avec --mode $CURRENT_MODE (aucune migration implicite)."
    fi
    if [[ "$ALLOW_MODE_CHANGE" != true && "$DRY_RUN" != true ]]; then
        error "Migration $CURRENT_MODE → $EFFECTIVE_MODE non confirmée. Vérifiez le plan avec --dry-run puis ajoutez --allow-mode-change."
    fi
fi

echo ""
echo "EVARuntime — préflight installation"
echo "  Mode demandé : $EFFECTIVE_MODE"
if [[ "$CONFIG_UNREADABLE" == true ]]; then
    echo "  Mode existant  : <illisible sans root — non vérifié>"
else
    echo "  Mode existant  : ${CURRENT_MODE:-<aucun>}"
fi
echo "  Configuration  : $CONFIG_FILE"
echo "  Conservation   : env, models.yaml, nodes.yaml et secrets existants"
if [[ "$INSTALL_NGINX" == true ]]; then
    echo "  nginx          : vhost $NGINX_SITE (--nginx; jamais écrasé s'il a été modifié)"
else
    echo "  nginx          : non configuré (opt-in : --nginx)"
fi

if [[ "$DRY_RUN" == true ]]; then
    echo "  Action         : aucune (--dry-run : préflight en lecture seule)"
    if [[ -n "$CURRENT_MODE" && "$CURRENT_MODE" != "$EFFECTIVE_MODE" ]]; then
        echo "  Migration      : $CURRENT_MODE → $EFFECTIVE_MODE; l'exécution exigera --allow-mode-change"
    fi
    if [[ "$EFFECTIVE_MODE" == "cluster" ]]; then
        echo "  Parcours       : orchestrateur sans GPU local; agents, TLS et ports inter-nœuds à configurer séparément"
    else
        echo "  Parcours       : llama-server et modèles sur cet hôte"
        if [[ "$ALLOW_NO_GPU" == true ]]; then
            echo "  GPU            : absence ASSUMÉE (--allow-no-gpu) → $GPU_WAIVER_ENV_KEY=true dans $CONFIG_FILE"
        else
            echo "  GPU            : exigé; sans nvidia-smi le préflight refusera (échappatoire : --allow-no-gpu)"
        fi
    fi
    echo ""
else
    [[ $EUID -eq 0 ]] || error "Ce script doit être exécuté en root (sudo bash install.sh) — ou avec --dry-run pour le seul préflight."
fi

# ── Préflight (lecture seule : rien n'est modifié avant son verdict) ──────────

required=()
required+=("${INSTALL_REQUIRED_COMMANDS[@]}")
if [[ "$EFFECTIVE_MODE" != "cluster" ]]; then
    required+=("${INSTALL_REQUIRED_COMMANDS_LOCAL[@]}")
fi
for command_name in "${required[@]}"; do
    # `python3` est le nom DOCUMENTÉ ; PYTHON= substitue l'interpréteur contrôlé
    # sans changer la dépendance annoncée.
    [[ "$command_name" == python3 ]] && command_name="$PYTHON"
    command -v "$command_name" &>/dev/null || \
        blocker "Commande requise introuvable : $command_name (cf. docs/deployment.md §1)"
done
[[ -f "$SCRIPT_DIR/requirements.txt" && -f "$SCRIPT_DIR/requirements.lock" ]] || \
    blocker "requirements.txt/requirements.lock introuvable dans $SCRIPT_DIR"
[[ -f "$SCRIPT_DIR/deploy/llm-gateway.service" ]] || blocker "Unité systemd locale introuvable"
if [[ "$EFFECTIVE_MODE" == "cluster" ]]; then
    [[ -f "$SCRIPT_DIR/deploy/llm-gateway-cluster.service" ]] || blocker "Unité systemd orchestrateur introuvable"
    [[ -f "$SCRIPT_DIR/deploy/nodes.yaml.example" ]] || blocker "Template nodes.yaml introuvable"
fi

# Python 3.11+, et de quoi créer un venv : sur Debian/Ubuntu, ensurepip vit
# dans le paquet pythonX.Y-venv, absent d'une installation minimale — sans lui
# `python -m venv` échouerait APRÈS la création de l'utilisateur et des dossiers.
if command -v "$PYTHON" &>/dev/null; then
    PYTHON_VERSION="$("$PYTHON" --version 2>&1 | cut -d' ' -f2 || true)"
    PYTHON_MAJOR="$(echo "$PYTHON_VERSION" | cut -d'.' -f1)"
    PYTHON_MINOR="$(echo "$PYTHON_VERSION" | cut -d'.' -f2)"
    if ! [[ "$PYTHON_MAJOR" =~ ^[0-9]+$ && "$PYTHON_MINOR" =~ ^[0-9]+$ ]]; then
        blocker "Version de Python illisible ($PYTHON --version : '${PYTHON_VERSION}')."
    elif (( PYTHON_MAJOR < 3 || (PYTHON_MAJOR == 3 && PYTHON_MINOR < 11) )); then
        blocker "Python 3.11+ requis, $PYTHON est en $PYTHON_VERSION. Désignez un interpréteur plus récent, par exemple : sudo PYTHON=/usr/bin/python3.12 bash $0 --mode $EFFECTIVE_MODE"
    elif ! "$PYTHON" -c 'import ensurepip, venv' &>/dev/null; then
        blocker "Python $PYTHON_VERSION sans module venv/ensurepip : sudo apt install python${PYTHON_MAJOR}.${PYTHON_MINOR}-venv"
    else
        info "Python $PYTHON_VERSION OK ($PYTHON)."
    fi
fi

if [[ "$EFFECTIVE_MODE" != "cluster" ]]; then
    if [[ "$CONFIG_UNREADABLE" == true ]]; then
        LLAMA_BIN=""
    else
        LLAMA_BIN="$(deploy_env_value "$CONFIG_FILE" LLAMA_SERVER_BIN)"
    fi
    LLAMA_BIN="${LLAMA_BIN:-/opt/llama.cpp/current/llama-server}"
    if [[ ! -x "$LLAMA_BIN" ]]; then
        # Attendu sur une machine neuve : ce script pose le socle, pas le runtime.
        info "Runtime llama-server pas encore installé ($LLAMA_BIN) : c'est l'étape suivante."
        info "→ « evaruntime setup » l'installe : binaire officiel vérifié pour ce matériel, sinon compilation locale proposée."
        info "→ D'ici là /ready reste rouge (jusqu'à « evaruntime setup » ou bootstrap-apply) ; /health et l'administration répondent."
    fi
fi

# Verdict GPU (OPS-012). Sans --allow-no-gpu, le refus historique est conservé;
# la bibliothèque écrit alors la conduite à tenir sur stderr avant de rendre 1.
GPU_VERDICT=""
if GPU_VERDICT="$(deploy_gpu_verdict "$EFFECTIVE_MODE" "$ALLOW_NO_GPU" "${INSTALL_REQUIRED_COMMANDS_GPU[0]}")"; then
    if [[ "$GPU_VERDICT" == "waived" ]]; then
        warn "Hôte SANS GPU, absence assumée par --allow-no-gpu."
        warn "→ Inscrit dans $CONFIG_FILE ($GPU_WAIVER_ENV_KEY=true) et remonté par « evaruntime doctor »."
        warn "→ Aucun modèle ne sera offloadé sur GPU; adaptez TOTAL_VRAM_GB et les attentes de latence."
    elif [[ "$ALLOW_NO_GPU" == true && "$GPU_VERDICT" == "detected" ]]; then
        warn "--allow-no-gpu ignoré : un GPU est bien détecté sur cet hôte."
    elif [[ "$ALLOW_NO_GPU" == true && "$GPU_VERDICT" == "delegated" ]]; then
        warn "--allow-no-gpu sans objet en mode cluster : l'orchestrateur n'a jamais de GPU local."
    fi
else
    blocker "Hôte sans GPU NVIDIA, aucune échappatoire demandée (conduite à tenir ci-dessus)."
fi

# Commande `evaruntime` : un fichier étranger à cet emplacement n'est jamais
# remplacé — et le laisser en place ferait lancer un binaire inconnu par
# l'opérateur qui suit nos instructions. Refus AVANT toute modification.
if deploy_cli_shim_is_foreign "$BIN_DIR"; then
    blocker "$BIN_DIR/$DEPLOY_CLI_NAME existe et n'a pas été écrit par EVARuntime : retirez-le ou renommez-le, il ne sera jamais écrasé."
fi

if [[ "$INSTALL_NGINX" == true ]]; then
    if ! command -v nginx &>/dev/null; then
        blocker "--nginx demandé mais nginx est introuvable : sudo apt install nginx (ou relancez sans --nginx)."
    elif [[ ! -d "$(dirname "$NGINX_SITE")" || ! -d "$(dirname "$NGINX_LINK")" ]]; then
        blocker "--nginx : $(dirname "$NGINX_SITE") ou $(dirname "$NGINX_LINK") absent (nginx hors paquet Debian ?). Posez deploy/nginx.conf à la main."
    fi
fi

if [[ "$DRY_RUN" == true ]]; then
    echo ""
    if (( PREFLIGHT_BLOCKERS > 0 )); then
        echo "Préflight : $PREFLIGHT_BLOCKERS point(s) bloquant(s) ci-dessus — l'installation serait refusée. Rien n'a été modifié."
        exit 1
    fi
    echo "Préflight validé — rien n'a été modifié (--dry-run)."
    exit 0
fi
(( PREFLIGHT_BLOCKERS == 0 )) || \
    error "Préflight : $PREFLIGHT_BLOCKERS point(s) bloquant(s) ci-dessus. Rien n'a été modifié."
info "Préflight validé; installation en mode $EFFECTIVE_MODE."

# ── 1. Création de l'utilisateur système ─────────────────────────────────────

info "Création de l'utilisateur système '$SERVICE_USER'…"
if ! id "$SERVICE_USER" &>/dev/null; then
    useradd \
        --system \
        --shell /sbin/nologin \
        --no-create-home \
        --comment "LLM Gateway Service" \
        "$SERVICE_USER"
    info "Utilisateur '$SERVICE_USER' créé."
else
    info "Utilisateur '$SERVICE_USER' existe déjà."
fi

# L'orchestrateur cluster n'accède jamais au GPU local.
if [[ "$EFFECTIVE_MODE" == "local" ]]; then
    usermod -aG render,video "$SERVICE_USER" 2>/dev/null || true
fi

# ── 2. Création des répertoires ───────────────────────────────────────────────

info "Création des répertoires…"
for dir in "$INSTALL_DIR" "$DATA_DIR" "$LOG_DIR" "$CONFIG_DIR"; do
    mkdir -p "$dir"
done
if [[ "$EFFECTIVE_MODE" == "local" ]]; then
    mkdir -p "$MODELS_DIR"
fi

chown -R "$SERVICE_USER:$SERVICE_USER" "$DATA_DIR" "$LOG_DIR"
chown -R root:root "$INSTALL_DIR" "$CONFIG_DIR"
chmod 755 "$INSTALL_DIR" "$CONFIG_DIR"
chmod 750 "$DATA_DIR" "$LOG_DIR"

# Modèles locaux : lisibles par le service, pas par les autres.
if [[ "$EFFECTIVE_MODE" == "local" ]]; then
    chown -R root:"$SERVICE_USER" "$MODELS_DIR"
    chmod -R 750 "$MODELS_DIR"
    # Seule exception : hub/, où la console télécharge depuis Hugging Face.
    deploy_ensure_hub_models_dir "$MODELS_DIR" "$SERVICE_USER" \
        || error "Impossible de préparer $MODELS_DIR/hub pour le service."
fi

info "Répertoires créés."

# ── 3. Python : vérifié au préflight (version, venv/ensurepip) ───────────────

# ── 4. Copie du code source ───────────────────────────────────────────────────

info "Copie du code source vers $INSTALL_DIR…"
deploy_sync_gateway_code "$SCRIPT_DIR" "$INSTALL_DIR"

# Fichiers statiques (dashboard admin servi par /admin/dashboard)
deploy_sync_static_files "$SCRIPT_DIR" "$INSTALL_DIR"

chown -R root:"$SERVICE_USER" "$INSTALL_DIR"
chmod -R 640 "$INSTALL_DIR"/*.py
chmod 640 "$INSTALL_DIR/cluster"/*.py
chmod 640 "$INSTALL_DIR/bootstrap"/*.py "$INSTALL_DIR/bootstrap/catalog.yaml"
chmod 640 "$INSTALL_DIR/advisor"/*.py
chmod 750 "$INSTALL_DIR/cluster" "$INSTALL_DIR/bootstrap" "$INSTALL_DIR/advisor"
if [[ -d "$INSTALL_DIR/static" ]]; then
    find "$INSTALL_DIR/static" -type d -exec chmod 755 {} \;
    find "$INSTALL_DIR/static" -type f -exec chmod 644 {} \;
fi
chmod 644 "$INSTALL_DIR/requirements.txt" "$INSTALL_DIR/requirements.lock"

# ── 5. Environnement virtuel Python ──────────────────────────────────────────

info "Création/mise à jour de l'environnement virtuel…"
if [[ ! -d "$INSTALL_DIR/venv" ]]; then
    "$PYTHON" -m venv "$INSTALL_DIR/venv"
fi

"$INSTALL_DIR/venv/bin/pip" install --require-hashes \
    -r "$INSTALL_DIR/requirements.lock" --quiet
info "Dépendances installées."

# ── 6. Fichier de configuration ───────────────────────────────────────────────

CONFIG_FILE="$CONFIG_DIR/env"

if [[ ! -f "$CONFIG_FILE" ]]; then
    info "Génération de la configuration initiale…"

    INTERNAL_KEY=$("$PYTHON" -c "import secrets; print('llmgw-internal-' + secrets.token_urlsafe(32))")
    ADMIN_SECRET=$("$PYTHON" -c "import secrets; print(secrets.token_urlsafe(32))")

    # Budget VRAM MESURÉ au premier rendu seulement (un env existant n'est
    # jamais réécrit). Sans mesure : 48.0 Go sur le GPU 0, comme avant.
    TOTAL_VRAM_GB_VALUE="48.0"
    CUDA_DEVICES_VALUE="0"
    VRAM_BUDGET=""
    VRAM_UNIFIED=false
    if [[ "$GPU_VERDICT" == "detected" ]]; then
        VRAM_BUDGET="$(deploy_gpu_vram_budget "${INSTALL_REQUIRED_COMMANDS_GPU[0]}")" || VRAM_BUDGET=""
        if [[ -z "$VRAM_BUDGET" ]]; then
            VRAM_BUDGET="$(deploy_gpu_unified_vram_budget "${INSTALL_REQUIRED_COMMANDS_GPU[0]}")" \
                && VRAM_UNIFIED=true || VRAM_BUDGET=""
        fi
    fi
    if [[ -n "$VRAM_BUDGET" ]]; then
        TOTAL_VRAM_GB_VALUE="${VRAM_BUDGET%% *}"
        CUDA_DEVICES_VALUE="${VRAM_BUDGET#* }"
        if [[ "$VRAM_UNIFIED" == "true" ]]; then
            info "GPU à mémoire unifiée détecté (GB10/Jetson) : TOTAL_VRAM_GB=$TOTAL_VRAM_GB_VALUE (80 % de la RAM hôte, CUDA_VISIBLE_DEVICES=$CUDA_DEVICES_VALUE)."
        else
            info "VRAM mesurée : TOTAL_VRAM_GB=$TOTAL_VRAM_GB_VALUE (CUDA_VISIBLE_DEVICES=$CUDA_DEVICES_VALUE)."
        fi
    else
        warn "VRAM non mesurée : TOTAL_VRAM_GB=$TOTAL_VRAM_GB_VALUE par défaut, à aligner sur le matériel dans $CONFIG_FILE."
    fi

    # Le rendu vit dans deploy/env-template-lib.sh : il porte les trois
    # durcissements de SEC-002 et il est exerçable en test, hors root.
    # L'allowlist est dérivée du registre que la gateway lira réellement
    # (absent sur une installation neuve : le répertoire de modèles seul).
    deploy_render_env_file \
        "$CONFIG_FILE" "$DATA_DIR" "$LOG_DIR" "$CONFIG_DIR" \
        "$MODELS_DIR" "$DATA_DIR/models.yaml" "$INTERNAL_KEY" "$ADMIN_SECRET" \
        "$TOTAL_VRAM_GB_VALUE" "$CUDA_DEVICES_VALUE"

    chmod 640 "$CONFIG_FILE"
    chown root:"$SERVICE_USER" "$CONFIG_FILE"

    warn "Configuration générée dans $CONFIG_FILE"
    # Le secret n'est PAS affiché : la sortie d'un installeur finit dans un
    # journal de provisioning, un `tee`, un historique de console — et le fichier,
    # lui, est correctement protégé (640 root:$SERVICE_USER). Afficher la valeur
    # annulait cette protection par la bande. Même choix que install-agent.sh
    # pour AGENT_SECRET : on indique OÙ lire, pas la valeur.
    warn "ADMIN_SECRET généré dans $CONFIG_FILE (chmod 640, root:$SERVICE_USER)."
    warn "Le lire avec : sudo grep '^ADMIN_SECRET=' $CONFIG_FILE"
else
    info "Configuration existante conservée : $CONFIG_FILE"
fi

# ── 6a. Renonciation GPU explicite (OPS-012) ──────────────────────────────────
# Le choix est INSCRIT dans l'environnement, pas seulement subi par le shell qui
# a lancé l'installation : c'est ce qui permet à `doctor` de distinguer « pas de
# GPU, assumé » de « GPU attendu mais absent ». Écrit après la génération de la
# configuration pour couvrir aussi une réinstallation sur un env existant.
if [[ "$GPU_VERDICT" == "waived" ]]; then
    deploy_set_env_value "$CONFIG_FILE" "$GPU_WAIVER_ENV_KEY" true
    info "Absence de GPU inscrite dans $CONFIG_FILE ($GPU_WAIVER_ENV_KEY=true)."
elif [[ "$GPU_VERDICT" == "detected" ]]; then
    # Une renonciation périmée doit disparaître dès qu'un GPU est là, sinon
    # doctor tairait une vraie panne de pilote sur la foi d'un ancien choix.
    if [[ -n "$(deploy_env_value "$CONFIG_FILE" "$GPU_WAIVER_ENV_KEY")" ]]; then
        deploy_set_env_value "$CONFIG_FILE" "$GPU_WAIVER_ENV_KEY" false
        info "GPU détecté : renonciation $GPU_WAIVER_ENV_KEY remise à false."
    fi
fi

# ── 6c. Configuration cluster (optionnel, --cluster seulement) ────────────────

AGENT_SECRET_BEFORE="$(deploy_env_value "$CONFIG_FILE" AGENT_SECRET)"
deploy_apply_mode \
    "$EFFECTIVE_MODE" "$CONFIG_FILE" "$CONFIG_DIR" \
    "$SCRIPT_DIR/deploy/nodes.yaml.example"
chmod 640 "$CONFIG_FILE"
chown root:"$SERVICE_USER" "$CONFIG_FILE"

if [[ "$EFFECTIVE_MODE" == "cluster" ]]; then
    NODES_FILE="$(deploy_env_value "$CONFIG_FILE" CLUSTER_NODES_PATH)"
    chown root:"$SERVICE_USER" "$NODES_FILE"
    warn "Mode cluster actif; les fichiers existants et le secret partagé sont conservés."
    if deploy_secret_is_missing "$AGENT_SECRET_BEFORE"; then
        warn "Un AGENT_SECRET initial a été créé dans $CONFIG_FILE; il ne sera pas régénéré."
    fi
    warn "→ Éditez $NODES_FILE, configurez TLS, puis copiez AGENT_SECRET sur CHAQUE agent."
    warn "→ Installez chaque agent séparément; ce script ne modifie aucun nœud distant."
else
    info "Mode local actif : le gateway pilote llama-server sur cet hôte."
fi

# ── 6b. Registre des modèles (models.yaml) ────────────────────────────────────

CONFIGURED_MODELS_FILE="$(deploy_env_value "$CONFIG_FILE" MODELS_CONFIG_PATH)"
LEGACY_MODELS_FILE="$CONFIG_DIR/models.yaml"
MODELS_FILE="${CONFIGURED_MODELS_FILE:-$DATA_DIR/models.yaml}"

# Les mutations admin sont atomiques (tempfile + rename) et exigent donc un
# dossier writable par llmservice. Une ancienne installation sous /etc est
# copiée sans suppression vers /var/lib, puis le chemin env est ajusté.
if [[ "$MODELS_FILE" == "$LEGACY_MODELS_FILE" ]]; then
    MODELS_FILE="$DATA_DIR/models.yaml"
    if [[ -f "$LEGACY_MODELS_FILE" && ! -f "$MODELS_FILE" ]]; then
        cp "$LEGACY_MODELS_FILE" "$MODELS_FILE"
    fi
    deploy_set_env_value "$CONFIG_FILE" MODELS_CONFIG_PATH "$MODELS_FILE"
    warn "Registre migré sans suppression vers $MODELS_FILE pour permettre les mises à jour atomiques."
elif [[ -z "$CONFIGURED_MODELS_FILE" ]]; then
    deploy_set_env_value "$CONFIG_FILE" MODELS_CONFIG_PATH "$MODELS_FILE"
fi

if [[ ! -f "$MODELS_FILE" ]]; then
    # Registre VIDE (deploy/env-template-lib.sh) : un modèle n'y entre qu'après
    # téléchargement, vérification et premier token (evaruntime setup).
    info "Création du registre de modèles initial (vide)…"
    deploy_render_fresh_registry "$MODELS_FILE"
    chmod 640 "$MODELS_FILE"
    chown "$SERVICE_USER:$SERVICE_USER" "$MODELS_FILE"
    info "Registre des modèles créé : $MODELS_FILE (aucun modèle déclaré)."
else
    info "Registre de modèles existant conservé : $MODELS_FILE"
fi

if [[ "$MODELS_FILE" == "$DATA_DIR/"* ]]; then
    chown "$SERVICE_USER:$SERVICE_USER" "$MODELS_FILE"
    chmod 640 "$MODELS_FILE"
else
    warn "Registre personnalisé conservé : vérifiez que llmservice peut écrire dans $(dirname "$MODELS_FILE") pour les mutations admin."
fi

# ── 7. Service systemd ────────────────────────────────────────────────────────

info "Installation du service systemd…"
if [[ "$EFFECTIVE_MODE" == "cluster" ]]; then
    cp "$SCRIPT_DIR/deploy/llm-gateway-cluster.service" /etc/systemd/system/llm-gateway.service
else
    cp "$SCRIPT_DIR/deploy/llm-gateway.service" /etc/systemd/system/llm-gateway.service
fi
systemctl daemon-reload
systemctl enable llm-gateway.service
# Réinstallation sur un hôte où l'unité était en `failed` : sans cette remise à
# zéro, le `systemctl start` que l'opérateur lance à l'étape finale peut se voir
# refuser par le start-limit systemd (COR-017).
systemctl reset-failed llm-gateway.service 2>/dev/null || true
info "Service systemd installé et activé."

# ── 8. Nginx (opt-in : --nginx) ──────────────────────────────────────────────
# Sans --nginx, rien n'est écrit sous /etc/nginx : la gateway écoute en local
# et `evaruntime setup` n'a pas besoin de reverse-proxy. Avec --nginx, voir
# nginx_install_site : vhost modifié jamais écrasé, site invalide jamais actif.

if [[ "$INSTALL_NGINX" == true ]]; then
    info "Configuration nginx (--nginx)…"
    # HTTP/2 est activé sous la forme que comprend le nginx local (OPS-009) :
    # la conf livrée reste neutre, le script écrit la bonne directive.
    NGINX_RENDERED="$(mktemp)"
    trap 'rm -f "${NGINX_RENDERED:-}"' EXIT
    NGINX_STATUS=0
    if nginx_render_conf "$SCRIPT_DIR/deploy/nginx.conf" "$NGINX_RENDERED"; then
        info "nginx ${NGINX_DETECTED_VERSION:-?} — HTTP/2 : ${NGINX_HTTP2_FORM}"
        nginx_install_site "$NGINX_RENDERED" "$NGINX_SITE" "$NGINX_LINK" "$NGINX_REFERENCE" || NGINX_STATUS=$?
    else
        NGINX_STATUS=1
    fi
    rm -f "$NGINX_RENDERED"
    NGINX_RENDERED=""
    trap - EXIT
    case "$NGINX_STATUS" in
        0)
            if nginx -s reload 2>/dev/null; then
                info "Site nginx valide, actif et rechargé : $NGINX_SITE"
            else
                warn "Site nginx valide et actif, mais nginx n'a pas été rechargé (arrêté ?) : sudo systemctl reload nginx"
            fi
            ;;
        2)
            warn "Vhost existant conservé ; comparez-le à la version livrée : diff -u $NGINX_SITE $NGINX_SITE.new"
            ;;
        *)
            warn "Site nginx NON activé (sortie de « nginx -t » ci-dessus) : nos changements ont été annulés."
            warn "→ Certificat attendu par défaut : /etc/ssl/certs/llm-gateway.crt + /etc/ssl/private/llm-gateway.key."
            warn "→ Posez le certificat TLS (docs/deployment.md §7-8) puis relancez avec --nginx."
            ;;
    esac
else
    info "nginx non configuré (opt-in) : relancez avec --nginx pour poser le reverse-proxy HTTPS."
fi

# ── 8b. Rotation des logs journald ────────────────────────────────────────────
# Réglages GLOBAUX au journal système (journald n'a pas de quota par-service).
# Créé si absent ; jamais écrasé pour préserver un ajustement local (SystemMaxUse
# dépend de l'espace disque de /var/log/journal).

JOURNALD_DROPIN="/etc/systemd/journald.conf.d/llm-gateway.conf"
if [[ ! -f "$JOURNALD_DROPIN" ]]; then
    info "Installation de la rotation journald…"
    mkdir -p /etc/systemd/journald.conf.d
    cp "$SCRIPT_DIR/deploy/journald-llm-gateway.conf" "$JOURNALD_DROPIN"
    systemctl_restart systemd-journald
    info "Rotation journald installée (SystemMaxUse=500M, rétention 30 j)."
else
    info "Configuration journald existante conservée : $JOURNALD_DROPIN"
fi

# ── 9. Initialisation de la DB ────────────────────────────────────────────────

info "Initialisation de la base de données…"
cd "$INSTALL_DIR" && \
    DB_PATH="$DATA_DIR/gateway.db" \
    "$INSTALL_DIR/venv/bin/python" -c "
import asyncio, sys
sys.path.insert(0, '.')
import database
asyncio.run(database.init_db())
print('DB initialisée.')
"
chown "$SERVICE_USER:$SERVICE_USER" "$DATA_DIR/gateway.db" 2>/dev/null || true

# ── 9b. Timer de sauvegarde quotidienne de la DB ──────────────────────────────
# Le service oneshot exécute /opt/llm-gateway/deploy/llm-gateway-backup.sh ; le
# script doit donc être déployé dans INSTALL_DIR (pas seulement dans le dépôt).
#
# ORDRE (OPS-008) : cette étape suit délibérément l'initialisation de la base.
# Le timer est armé avec `--now`, et sur une RÉinstallation le stamp
# `Persistent=true` peut être périmé — systemd rattraperait alors l'occurrence
# manquée immédiatement. Armer après l'étape 9 garantit qu'une sauvegarde
# déclenchée aussitôt trouve une base déjà initialisée.

info "Installation du timer de sauvegarde SQLite…"
deploy_sync_gateway_operational_files "$SCRIPT_DIR" "$INSTALL_DIR"
chown -R root:"$SERVICE_USER" "$INSTALL_DIR/deploy"
chmod 750 "$INSTALL_DIR/deploy" "$INSTALL_DIR/deploy/llm-gateway-backup.sh" \
          "$INSTALL_DIR/deploy/smoke_test.sh" "$INSTALL_DIR/deploy/uninstall.sh"
chmod 640 "$INSTALL_DIR/deploy/deploy-mode-lib.sh" \
          "$INSTALL_DIR/deploy/nginx-lib.sh" \
          "$INSTALL_DIR/deploy/cli-shim-lib.sh" \
          "$INSTALL_DIR/deploy/uninstall-lib.sh" \
          "$INSTALL_DIR/deploy/runtime-variants.yaml.example"
cp "$SCRIPT_DIR/deploy/llm-gateway-backup.service" /etc/systemd/system/
cp "$SCRIPT_DIR/deploy/llm-gateway-backup.timer"   /etc/systemd/system/
systemctl daemon-reload
# `--now` est INDISPENSABLE : `enable` seul crée le lien dans timers.target mais
# laisse le timer `inactive` jusqu'au prochain reboot — absent de `list-timers`,
# aucune sauvegarde. Sur une installation neuve, ce premier `start` ne déclenche
# PAS de rattrapage : sans stamp préexistant, systemd pose le stamp sans exécuter
# le job.
if command -v sqlite3 &>/dev/null; then
    if systemctl_enable_now llm-gateway-backup.timer; then
        info "Timer de sauvegarde armé (quotidien 03:15, rétention 14 j)."
    else
        warn "Timer de sauvegarde NON armé — vérifiez puis relancez :"
        warn "  sudo systemctl enable --now llm-gateway-backup.timer"
    fi
else
    warn "sqlite3 introuvable — timer copié mais NON armé. Après 'apt install sqlite3' :"
    warn "  sudo systemctl enable --now llm-gateway-backup.timer"
fi

# ── 10. Commande `evaruntime` ────────────────────────────────────────────────
# Shim POSIX généré (deploy/cli-shim-lib.sh) : il fixe EVARUNTIME_HOME,
# EVARUNTIME_ENV_FILE, EVARUNTIME_SRC… puis relance via sudo. L'alias `eva`
# n'est créé que s'il ne masque rien. Un `evaruntime` étranger a déjà été
# refusé au préflight : ce cas ne peut plus se présenter ici.

info "Installation de la commande evaruntime dans $BIN_DIR…"
deploy_install_cli_shim "$BIN_DIR" "$INSTALL_DIR" "$CONFIG_FILE" "$SRC_DIR" \
    linux-systemd "$SERVICE_USER" || \
    error "Commande evaruntime non installée dans $BIN_DIR (voir ci-dessus)."
CLI="evaruntime"
if [[ "$DEPLOY_CLI_ALIAS_READY" == true ]]; then
    CLI="eva"
    info "Commandes installées : $BIN_DIR/evaruntime et son alias $BIN_DIR/eva."
else
    info "Commande installée : $BIN_DIR/evaruntime (alias eva non créé)."
fi

# ── 10b. Mise à jour du runtime depuis la console ────────────────────────────
# La gateway ne peut pas écrire dans /opt/llama.cpp (ProtectSystem=strict) :
# elle dépose une demande dans $RUNTIME_UPDATE_DIR, que l'unité root
# evaruntime-runtime-update exécute (`evaruntime runtime update --from-console`).
# Placée APRÈS l'étape 10 pour que le shim $BIN_DIR/evaruntime existe déjà.
# Mode local seulement : en cluster, le runtime vit sur les nœuds. Non fatal.

# Échappe &, | et \ pour une chaîne de remplacement sed utilisant « | ».
sed_escape() {
    printf '%s\n' "$1" | sed -e 's/[&|\\]/\\&/g'
}

# Dérive le répertoire du canal runtime-update depuis DB_PATH de l'env
# (même règle que runtime_channel.channel_dir et uninstall.sh), sinon DATA_DIR.
resolve_runtime_update_dir() {
    local configured_db_path data_dir
    configured_db_path="$(deploy_env_value "$CONFIG_FILE" DB_PATH)"
    data_dir="$DATA_DIR"
    [[ -z "$configured_db_path" ]] || data_dir="$(dirname "$configured_db_path")"
    printf '%s/runtime-update\n' "${data_dir%/}"
}

# Rend le canal non inscriptible par la gateway (lecture seule : le statut
# historique reste lisible, mais runtime_channel.available() renvoie False).
lock_runtime_update_dir() {
    local channel_dir="$1"
    if [[ -L "$channel_dir" ]]; then
        warn "Canal runtime-update ignoré (lien symbolique refusé) : $channel_dir"
        return 0
    fi
    if [[ -d "$channel_dir" ]]; then
        chown root:"$SERVICE_USER" "$channel_dir"
        chmod 0750 "$channel_dir"
    fi
}

RUNTIME_UPDATE_DIR="$(resolve_runtime_update_dir)"
if [[ "$EFFECTIVE_MODE" == "cluster" ]]; then
    info "Mode cluster : mise à jour du runtime depuis la console non installée."
    disabled_runtime_unit=false
    for unit in evaruntime-runtime-update.path evaruntime-runtime-update.service; do
        if [[ -e "/etc/systemd/system/$unit" || -L "/etc/systemd/system/$unit" ]] \
           || systemctl is-enabled --quiet "$unit" 2>/dev/null \
           || systemctl is-active --quiet "$unit" 2>/dev/null; then
            systemctl stop "$unit" 2>/dev/null || true
            systemctl disable "$unit" 2>/dev/null || true
            info "Unité existante arrêtée et désactivée (mode cluster) : $unit"
            disabled_runtime_unit=true
        fi
    done
    if [[ "$disabled_runtime_unit" == true ]]; then
        systemctl daemon-reload 2>/dev/null || true
    fi
    lock_runtime_update_dir "$RUNTIME_UPDATE_DIR"
elif [[ -L "$RUNTIME_UPDATE_DIR" ]]; then
    warn "Canal runtime-update refusé (lien symbolique) : $RUNTIME_UPDATE_DIR — unité non installée."
else
    # État AVANT copie : distingue « jamais installé » de « désactivé par l'opérateur ».
    RUNTIME_UPDATE_STATE="$(systemctl is-enabled evaruntime-runtime-update.path 2>/dev/null || true)"
    install -d -m 0750 -o root -g "$SERVICE_USER" "$RUNTIME_UPDATE_DIR"
    ESCAPED_RUNTIME_UPDATE_DIR="$(sed_escape "$RUNTIME_UPDATE_DIR")"
    ESCAPED_BIN_DIR="$(sed_escape "$BIN_DIR")"
    for unit in evaruntime-runtime-update.path evaruntime-runtime-update.service; do
        sed -e "s|/var/lib/llm-gateway/runtime-update|${ESCAPED_RUNTIME_UPDATE_DIR}|g" \
            -e "s|/usr/local/bin|${ESCAPED_BIN_DIR}|g" \
            "$SCRIPT_DIR/deploy/$unit" > "/etc/systemd/system/$unit"
        chmod 644 "/etc/systemd/system/$unit"
    done
    systemctl daemon-reload
    case "$RUNTIME_UPDATE_STATE" in
        disabled|masked)
            lock_runtime_update_dir "$RUNTIME_UPDATE_DIR"
            warn "evaruntime-runtime-update.path désactivé (choix opérateur) — canal laissé en lecture seule."
            ;;
        *)
            if systemctl_enable_now evaruntime-runtime-update.path; then
                chown "$SERVICE_USER:$SERVICE_USER" "$RUNTIME_UPDATE_DIR"
                chmod 0750 "$RUNTIME_UPDATE_DIR"
                info "Mise à jour du runtime depuis la console activée (evaruntime-runtime-update.path)."
            else
                lock_runtime_update_dir "$RUNTIME_UPDATE_DIR"
                warn "evaruntime-runtime-update.path NON activé (canal laissé en lecture seule) : sudo systemctl enable --now evaruntime-runtime-update.path"
            fi
            ;;
    esac
fi

# ── 11. Démarrage du service (mode local) ────────────────────────────────────
# `evaruntime setup` parle à la gateway : elle doit tourner. /health répond
# sans runtime ni modèle ; /ready reste rouge tant que setup n'a rien prouvé.
# `restart` et non `start` : une réinstallation charge ainsi le code neuf.
# En cluster, la topologie et AGENT_SECRET doivent d'abord être renseignés.

if [[ "$EFFECTIVE_MODE" == "local" ]]; then
    info "Démarrage du service llm-gateway…"
    if systemctl_restart llm-gateway.service; then
        info "Service démarré (/health disponible; /ready attend un modèle prouvé)."
    else
        error "Le service n'a pas démarré. Diagnostic : sudo journalctl -u llm-gateway -n 100 --no-pager"
    fi
fi

# ── 12. Résumé ────────────────────────────────────────────────────────────────

echo ""
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  Installation terminée !${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo ""
echo "  Mode installé : $EFFECTIVE_MODE"
echo "  Code          : $INSTALL_DIR (checkout source : $SRC_DIR)"
echo "  Configuration : $CONFIG_FILE"
echo "  Registre      : $MODELS_FILE"
echo ""
echo "  Prochaines étapes :"
echo ""
if [[ "$EFFECTIVE_MODE" == "local" ]]; then
    echo "  1. Runtime llama.cpp, premier modèle, première clé et premier token :"
    echo "       sudo evaruntime setup"
    echo ""
    echo "  2. Exploitation courante :"
    echo "       $CLI status          # service, /health, /ready, runtime, modèles"
    echo "       $CLI logs -f         # journal du service"
    echo "       $CLI doctor          # préflight complet de l'hôte"
    echo "       $CLI uninstall       # désinstallation (données conservées)"
    echo ""
else
    echo "  1. Éditer la topologie et installer chaque node-agent séparément :"
    echo "       sudoedit $(deploy_env_value "$CONFIG_FILE" CLUSTER_NODES_PATH)"
    echo "       sudo bash node_agent/deploy/install-agent.sh --node-id <id> \\"
    echo "         --llama-min-build <premier_build_corrige> \\"
    echo "         --agent-secret-file /root/evaruntime-agent-secret --orchestrator-cidr <IP>/32"
    echo ""
    echo "  2. Copier les mêmes GGUF, aux mêmes chemins, sur CHAQUE nœud éligible;"
    echo "     déclarer les modèles dans $MODELS_FILE (exemples : gateway/models.yaml du dépôt);"
    echo "     configurer AGENT_SECRET et TLS :"
    echo "       sudoedit $CONFIG_FILE"
    echo "       sudoedit $MODELS_FILE"
    echo ""
    echo "  3. Démarrer puis créer le premier utilisateur (la commande passe par sudo) :"
    echo "       $CLI start && $CLI status"
    echo "       $CLI add-user alice --email alice@example.com"
    echo "       $CLI create-key alice --name premiere-cle"
    echo ""
fi
if [[ "$INSTALL_NGINX" == true ]]; then
    echo "  HTTPS : vhost $NGINX_SITE — certificat TLS et server_name à fournir"
    echo "  (défaut : /etc/ssl/certs/llm-gateway.crt et /etc/ssl/private/llm-gateway.key)."
else
    echo "  HTTPS plus tard (nginx, opt-in) : sudo apt install nginx, puis"
    echo "       sudo bash $SCRIPT_DIR/deploy/install.sh --mode $EFFECTIVE_MODE --nginx"
    echo "  et fournir le certificat TLS (docs/deployment.md §7-8)."
fi
echo ""
