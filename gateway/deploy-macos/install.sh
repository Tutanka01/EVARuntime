#!/usr/bin/env bash
# install.sh — Installation d'EVARuntime sur macOS (Mac Studio)
# Testé sur : macOS 14+ (Sonoma) / Apple Silicon (M2/M3/M4 Ultra)
#
# Prérequis :
#   - Homebrew installé (https://brew.sh)
#   - Python 3.11+ via Homebrew
#   - llama.cpp compilé et installé via Homebrew (brew install llama.cpp)
#
# Usage :
#   bash install.sh --mode local    # mono-nœud (SEUL mode supporté sur macOS)
#   bash install.sh --dry-run       # affiche le plan sans modifier le système
#
# Ce script est idempotent : le relancer ne casse pas une installation existante.
# Il pose la commande `evaruntime` (et l'alias `eva`) dans $(brew --prefix)/bin :
# `evaruntime setup` enchaîne ensuite runtime, modèle, clé et premier token.
#
# IMPORTANT : Le mode cluster n'est PAS supporté sur macOS. Seul le mode local
# (mono-nœud) est fonctionnel. Toute tentative d'installer en mode cluster échouera.

set -euo pipefail
IFS=$'\n\t'

# ── Arguments ─────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Checkout d'où l'installation est lancée : inscrit dans le shim (EVARUNTIME_SRC).
SRC_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=deploy-mode-lib.sh
source "$SCRIPT_DIR/deploy-macos/deploy-mode-lib.sh"
# shellcheck source=gpu-preflight-lib.sh
source "$SCRIPT_DIR/deploy-macos/gpu-preflight-lib.sh"
# shellcheck source=env-template-lib.sh
source "$SCRIPT_DIR/deploy-macos/env-template-lib.sh"
# shellcheck source=code-layout-lib.sh
source "$SCRIPT_DIR/deploy-macos/code-layout-lib.sh"
# Source unique Linux/macOS (deploy/) : génération du shim `evaruntime`.
# shellcheck source=launchd-lib.sh
source "$SCRIPT_DIR/deploy-macos/launchd-lib.sh"
# shellcheck source=../deploy/cli-shim-lib.sh
source "$SCRIPT_DIR/deploy/cli-shim-lib.sh"

usage() {
    cat <<EOF
Usage: $0 [--mode local] [--dry-run] [-h|--help]

  --mode local       Gateway mono-nœud (SEUL mode supporté sur macOS).
  --dry-run          Affiche le plan sans modifier l'hôte.

Sur macOS, EVARuntime s'installe dans ~/Library/Application Support/evaruntime/
et utilise launchd pour la gestion du service. Homebrew est requis pour nginx
(optionnel) et python3.

Le binaire llama-server doit être installé via Homebrew avant de lancer ce script :
  brew install llama.cpp

IMPORTANT : Le mode cluster n'est PAS supporté sur macOS. Seul le mode local
            (mono-nœud) est fonctionnel.
EOF
}

REQUESTED_MODE="local"
MODE_WAS_EXPLICIT=false
DRY_RUN=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            [[ $# -ge 2 ]] || { echo "--mode requiert local" >&2; usage; exit 2; }
            deploy_validate_mode "$2" || { echo "Mode invalide : $2" >&2; usage; exit 2; }
            REQUESTED_MODE="$2"; MODE_WAS_EXPLICIT=true; shift 2 ;;
        --mode=*)
            value="${1#*=}"
            deploy_validate_mode "$value" || { echo "Mode invalide : $value" >&2; usage; exit 2; }
            REQUESTED_MODE="$value"; MODE_WAS_EXPLICIT=true; shift ;;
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
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# Le préflight ne s'arrête pas au premier défaut : il les liste TOUS, pour que
# l'opérateur corrige en une passe (et que --dry-run serve de check-list).
PREFLIGHT_BLOCKERS=0
blocker() {
    echo -e "${RED}[BLOQUANT]${NC} $*" >&2
    PREFLIGHT_BLOCKERS=$((PREFLIGHT_BLOCKERS + 1))
}

# ── Configuration macOS ───────────────────────────────────────────────────────

INSTALL_DIR="${EVARUNE_INSTALL_DIR:-$HOME/Library/Application Support/evaruntime/gateway}"
DATA_DIR="${EVARUNE_DATA_DIR:-$HOME/Library/Application Support/evaruntime/data}"
LOG_DIR="${EVARUNE_LOG_DIR:-$HOME/Library/Application Support/evaruntime/logs}"
CONFIG_DIR="${EVARUNE_CONFIG_DIR:-$HOME/.config/evaruntime}"
MODELS_DIR="${EVARUNE_MODELS_DIR:-$HOME/Library/Application Support/evaruntime/models}"
PLIST_PATH="${EVARUNE_PLIST_PATH:-/Library/LaunchDaemons/com.evaruntime.gateway.plist}"
SERVICE_USER="$(whoami)"  # macOS : on utilise l'utilisateur courant
PYTHON="${PYTHON:-python3}"
CONFIG_FILE="$CONFIG_DIR/env"
CURRENT_MODE="$(deploy_env_value "$CONFIG_FILE" CLUSTER_MODE 2>/dev/null || true)"
EFFECTIVE_MODE="$REQUESTED_MODE"
USER_NAME="$(whoami)"
GROUP_NAME="$(id -gn)"

if [[ -n "$CURRENT_MODE" ]] && ! deploy_validate_mode "$CURRENT_MODE"; then
    error "Valeur CLUSTER_MODE invalide dans $CONFIG_FILE : '$CURRENT_MODE'"
fi
if [[ -n "$CURRENT_MODE" && "$CURRENT_MODE" != "$EFFECTIVE_MODE" ]]; then
    if [[ "$MODE_WAS_EXPLICIT" != true ]]; then
        error "Installation existante en mode $CURRENT_MODE. Relancez avec --mode $CURRENT_MODE."
    fi
fi

echo ""
echo "EVARuntime — préflight installation (macOS)"
echo "  Mode demandé : $EFFECTIVE_MODE"
echo "  Mode existant  : ${CURRENT_MODE:-<aucun>}"
echo "  Configuration  : $CONFIG_FILE"
echo "  Conservation   : env, models.yaml et secrets existants"

if [[ "$DRY_RUN" == true ]]; then
    echo "  Action         : aucune (--dry-run : préflight en lecture seule)"
    if [[ -n "$CURRENT_MODE" && "$CURRENT_MODE" != "$EFFECTIVE_MODE" ]]; then
        echo "  Migration      : $CURRENT_MODE → $EFFECTIVE_MODE; l'exécution exigera --mode $CURRENT_MODE"
    fi
    echo ""
fi

# ── Préflight (lecture seule : rien n'est modifié avant son verdict) ──────────

# Prérequis Homebrew
BREW_OK=false
info "Vérification des prérequis Homebrew…"
if command -v brew &>/dev/null; then
    BREW_OK=true
    info "Homebrew OK : $(brew --version | head -n1)"
else
    blocker "Homebrew est requis mais introuvable. Installez-le depuis https://brew.sh"
fi

# Prérequis Python
info "Vérification de Python…"
if command -v "$PYTHON" &>/dev/null; then
    PYTHON_VERSION="$("$PYTHON" --version 2>&1 | cut -d' ' -f2 || true)"
    PYTHON_MAJOR="$(echo "$PYTHON_VERSION" | cut -d'.' -f1)"
    PYTHON_MINOR="$(echo "$PYTHON_VERSION" | cut -d'.' -f2)"
    if ! [[ "$PYTHON_MAJOR" =~ ^[0-9]+$ && "$PYTHON_MINOR" =~ ^[0-9]+$ ]]; then
        blocker "Version de Python illisible ($PYTHON --version : '${PYTHON_VERSION}')."
    elif (( PYTHON_MAJOR < 3 || (PYTHON_MAJOR == 3 && PYTHON_MINOR < 11) )); then
        blocker "Python 3.11+ requis, $PYTHON est en $PYTHON_VERSION. Désignez un interpréteur récent : PYTHON=\"\$(brew --prefix)/bin/python3.12\" bash \"$0\""
    elif ! "$PYTHON" -c 'import ensurepip, venv' &>/dev/null; then
        blocker "Python $PYTHON_VERSION sans module venv/ensurepip : installez python@3.12 via Homebrew."
    else
        info "Python $PYTHON_VERSION OK."
    fi
else
    blocker "Interpréteur Python introuvable : $PYTHON (installez-le via Homebrew : brew install python@3.12)"
fi

# Prérequis llama-server (non bloquant : installé ensuite par `evaruntime setup`)
LLAMA_BIN="$(deploy_env_value "$CONFIG_FILE" LLAMA_SERVER_BIN 2>/dev/null || true)"
if [[ -z "$LLAMA_BIN" && "$BREW_OK" == true ]]; then
    LLAMA_BIN="$(brew --prefix 2>/dev/null)/bin/llama-server"
fi

if [[ -z "$LLAMA_BIN" || ! -x "$LLAMA_BIN" ]]; then
    warn "llama-server introuvable (${LLAMA_BIN:-non défini})."
    warn "→ Installez-le avec « evaruntime setup » ou « brew install llama.cpp »."
    warn "→ Le socle sera installé, mais /ready restera rouge jusqu'à ce que le binaire soit disponible."
fi

# Préflight GPU Metal
GPU_VERDICT="$(deploy_gpu_verdict "$EFFECTIVE_MODE" "")" || true
if [[ "$GPU_VERDICT" == "metal-detected" ]]; then
    info "GPU Apple Silicon détecté (Metal) — accélération GPU activée."
else
    warn "Accélération GPU non détectée ($GPU_VERDICT). Les performances seront limitées au CPU."
fi

# Commande `evaruntime` : un fichier étranger dans le bin Homebrew n'est jamais
# remplacé — refus AVANT toute modification plutôt qu'une installation sans commande.
BIN_DIR=""
if [[ "$BREW_OK" == true ]]; then
    BIN_DIR="$(brew --prefix)/bin"
    if deploy_cli_shim_is_foreign "$BIN_DIR"; then
        blocker "$BIN_DIR/$DEPLOY_CLI_NAME existe et n'a pas été écrit par EVARuntime : retirez-le ou renommez-le, il ne sera jamais écrasé."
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

# ── 1. Création des répertoires ───────────────────────────────────────────────

info "Création des répertoires…"
for dir in "$INSTALL_DIR" "$DATA_DIR" "$LOG_DIR" "$CONFIG_DIR"; do
    mkdir -p "$dir"
done
if [[ "$EFFECTIVE_MODE" == "local" ]]; then
    mkdir -p "$MODELS_DIR"
fi
info "Répertoires créés."

# ── 2. Copie du code source ───────────────────────────────────────────────────

info "Copie du code source vers ${INSTALL_DIR}…"
deploy_sync_gateway_code "$SCRIPT_DIR" "$INSTALL_DIR"

# Fichiers statiques (dashboard admin servi par /admin/dashboard)
deploy_sync_static_files "$SCRIPT_DIR" "$INSTALL_DIR"

# Fichiers opérationnels (backup, smoke test, désinstalleur macOS, etc.)
info "Copie des fichiers opérationnels…"
deploy_sync_gateway_operational_files "$SCRIPT_DIR" "$INSTALL_DIR"
deploy_sync_macos_uninstaller "$SCRIPT_DIR" "$INSTALL_DIR"

deploy_set_file_permissions "$INSTALL_DIR"

# ── 3. Environnement virtuel Python ──────────────────────────────────────────

info "Création/mise à jour de l'environnement virtuel…"
if [[ ! -d "$INSTALL_DIR/venv" ]]; then
    "$PYTHON" -m venv "$INSTALL_DIR/venv"
fi

"$INSTALL_DIR/venv/bin/pip" install --require-hashes \
    -r "$INSTALL_DIR/requirements.lock" --quiet
info "Dépendances installées."

# ── 4. Fichier de configuration ───────────────────────────────────────────────

CONFIG_FILE="$CONFIG_DIR/env"

if [[ ! -f "$CONFIG_FILE" ]]; then
    info "Génération de la configuration initiale…"

    INTERNAL_KEY=$("$PYTHON" -c "import secrets; print('llmgw-internal-' + secrets.token_urlsafe(32))")
    ADMIN_SECRET=$("$PYTHON" -c "import secrets; print(secrets.token_urlsafe(32))")

    # Allowlist dérivée du registre que la gateway lira réellement (absent sur
    # une installation neuve : le répertoire de modèles seul).
    deploy_render_env_file \
        "$CONFIG_FILE" "$DATA_DIR" "$LOG_DIR" "$CONFIG_DIR" \
        "$MODELS_DIR" "$DATA_DIR/models.yaml" "$INTERNAL_KEY" "$ADMIN_SECRET"
    info "Budget GPU : TOTAL_VRAM_GB=$(deploy_env_value "$CONFIG_FILE" TOTAL_VRAM_GB 2>/dev/null || true) (plafond Metal « wired », pas la RAM totale)."

    chmod 600 "$CONFIG_FILE"

    warn "Configuration générée dans $CONFIG_FILE"
    # Le secret n'est PAS affiché : la sortie d'un installeur finit dans un
    # journal, un `tee` ou l'historique de console, alors que le fichier est
    # protégé (chmod 600). Même arbitrage que deploy/install.sh.
    warn "ADMIN_SECRET généré dans $CONFIG_FILE (chmod 600)."
    warn "Le lire avec : grep '^ADMIN_SECRET=' \"$CONFIG_FILE\""
else
    info "Configuration existante conservée : $CONFIG_FILE"
fi

# ── 4b. Symlink .env vers INSTALL_DIR pour pydantic-settings ──────────────────
# pydantic-settings cherche un fichier .env dans le working directory.
# Sur macOS, l'env file est dans ~/.config/evaruntime/env, pas dans INSTALL_DIR.
# On crée un symlink pour que la configuration soit trouvée au démarrage.
if [[ ! -L "$INSTALL_DIR/.env" ]]; then
    info "Création du symlink .env vers la configuration..."
    ln -sf "$CONFIG_FILE" "$INSTALL_DIR/.env"
fi

# ── 5. Registre des modèles (models.yaml) ─────────────────────────────────────

CONFIGURED_MODELS_FILE="$(deploy_env_value "$CONFIG_FILE" MODELS_CONFIG_PATH 2>/dev/null || true)"
MODELS_FILE="${CONFIGURED_MODELS_FILE:-$DATA_DIR/models.yaml}"

if [[ ! -f "$MODELS_FILE" ]]; then
    # Registre VIDE (même contrat que deploy/install.sh) : un modèle n'y entre
    # qu'après téléchargement, vérification et premier token (evaruntime setup).
    info "Création du registre de modèles initial (vide)…"
    deploy_render_fresh_registry "$MODELS_FILE"
    chmod 640 "$MODELS_FILE"
    info "Registre des modèles créé : $MODELS_FILE (aucun modèle déclaré)."
else
    info "Registre de modèles existant conservé : $MODELS_FILE"
fi

# ── 6. Initialisation de la DB (AVANT démarrage du LaunchDaemon) ──────────────

info "Initialisation de la base de données…"
(
    cd "$INSTALL_DIR" && \
        DB_PATH="$DATA_DIR/gateway.db" \
        "$INSTALL_DIR/venv/bin/python" -c "
import asyncio, sys
sys.path.insert(0, '.')
import database
asyncio.run(database.init_db())
print('DB initialisée.')
"
)

# ── 7. Commande `evaruntime` ─────────────────────────────────────────────────
# Shim POSIX généré (deploy/cli-shim-lib.sh, source unique) dans le bin
# Homebrew, inscriptible sans sudo. Pas d'escalade dans le shim sur macOS :
# seules les actions launchd passent par sudo, à l'intérieur de la commande.

info "Installation de la commande evaruntime dans ${BIN_DIR}…"
deploy_install_cli_shim "$BIN_DIR" "$INSTALL_DIR" "$CONFIG_FILE" "$SRC_DIR" macos-launchd "" || \
    error "Commande evaruntime non installée dans $BIN_DIR (voir ci-dessus)."
CLI="evaruntime"
if [[ "$DEPLOY_CLI_ALIAS_READY" == true ]]; then
    CLI="eva"
    info "Commandes installées : $BIN_DIR/evaruntime et son alias $BIN_DIR/eva."
else
    info "Commande installée : $BIN_DIR/evaruntime (alias eva non créé)."
fi

# ── 8. Service launchd (idempotent : bootout si déjà chargé, puis bootstrap) ──

info "Installation du service launchd…"

# Copier le template plist et substituer les variables
info "Génération du plist launchd…"
sed -e "s|@INSTALL_DIR@|$INSTALL_DIR|g" \
    -e "s|@CONFIG_FILE@|$CONFIG_FILE|g" \
    -e "s|@LOG_DIR@|$LOG_DIR|g" \
    -e "s|@USER_NAME@|$USER_NAME|g" \
    -e "s|@GROUP_NAME@|$GROUP_NAME|g" \
    "$SCRIPT_DIR/deploy-macos/com.evaruntime.gateway.plist" \
    | sudo tee "$PLIST_PATH" >/dev/null
sudo chown root:wheel "$PLIST_PATH"
sudo chmod 644 "$PLIST_PATH"

# Décharger d'abord si le service existe déjà dans le domaine system (réinstallation)
if launchctl print system/com.evaruntime.gateway &>/dev/null || \
        sudo launchctl list com.evaruntime.gateway &>/dev/null; then
    info "Déchargement de l'instance launchd existante (les réponses en cours se terminent d'abord)…"
    deploy_launchd_stop system/com.evaruntime.gateway "$PLIST_PATH" || \
        warn "L'instance existante n'est pas arrêtée : le chargement peut échouer."
fi

# Charger le service dans launchd (nécessite sudo pour LaunchDaemons)
if ! sudo launchctl bootstrap system "$PLIST_PATH" 2>/dev/null; then
    warn "Échec de launchctl bootstrap. Tentative avec launchctl load…"
    if ! sudo launchctl load "$PLIST_PATH"; then
        error "Échec du chargement du service launchd. Vérifiez les permissions et les logs dans \"$LOG_DIR\"."
    fi
fi
info "Service launchd installé et chargé."

# ── 9. Nginx (optionnel) ─────────────────────────────────────────────────────

if command -v nginx &>/dev/null; then
    info "nginx détecté — configuration optionnelle disponible."
    warn "Pour activer nginx comme reverse-proxy :"
    warn "  1. Copier gateway/deploy-macos/nginx.conf.macOS dans $(brew --prefix)/etc/nginx/servers/"
    warn "  2. Modifier les chemins de certificat TLS si nécessaire"
    warn "  3. Recharger : brew services restart nginx"
else
    info "nginx non installé — la gateway est accessible directement sur http://127.0.0.1:8000"
fi

# ── 10. Résumé ───────────────────────────────────────────────────────────────

echo ""
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  Installation terminée !${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo ""
echo "  Mode installé : $EFFECTIVE_MODE"
echo "  Installé dans : $INSTALL_DIR (checkout source : $SRC_DIR)"
echo "  Configuration : $CONFIG_FILE"
echo "  Registre      : $MODELS_FILE"
echo ""
echo "  Prochaines étapes :"
echo ""
echo "  1. Runtime llama.cpp (Metal), premier modèle, première clé et premier token :"
echo "       evaruntime setup"
echo ""
echo "  2. Exploitation courante :"
echo "       $CLI status          # service, /health, /ready, runtime, modèles"
echo "       $CLI logs -f         # journaux du service"
echo "       $CLI doctor          # diagnostic de l'installation"
echo "       $CLI uninstall       # désinstallation (données et modèles conservés)"
echo ""
echo "  HTTPS plus tard (nginx, opt-in) : brew install nginx, puis"
echo "       bash \"$SCRIPT_DIR/deploy-macos/update.sh\" --nginx"
echo "  et activer la recette TLS commentée de deploy-macos/nginx.conf.macOS."
echo ""
