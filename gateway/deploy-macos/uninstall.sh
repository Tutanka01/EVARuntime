#!/usr/bin/env bash
# uninstall.sh — Désinstallation d'EVARuntime sur macOS
#
# Usage :
#   bash uninstall.sh            # demande confirmation, conserve données et modèles
#   bash uninstall.sh --yes      # sans question (automatisation)
#   bash uninstall.sh --purge    # supprime AUSSI configuration, données, journaux
#
# Installé sous ~/Library/Application Support/evaruntime/gateway/deploy/ (copie
# qu'exécute `evaruntime uninstall`) ; exécutable aussi depuis le checkout.
#
# La confirmation précède TOUTE action — y compris l'arrêt du service : un
# refus ne modifie rien. Retire le service launchd, le code et le venv, la
# commande `evaruntime` et l'alias `eva` S'ILS SONT À NOUS. Conserve par défaut
# l'état propre à EVARuntime : configuration (secrets), base et registre,
# journaux, sauvegardes de mise à jour ; --purge les supprime après une SECONDE
# confirmation qui liste les chemins (--yes vaut pour les deux).
#
# Ne supprime JAMAIS, même avec --purge : les modèles GGUF, le runtime
# llama.cpp ni le checkout source. Leurs chemins, leur taille et la commande
# pour les supprimer soi-même sont affichés à la fin.
#
# Chemins : ceux de l'installation réelle — EVARUNTIME_HOME et
# EVARUNTIME_ENV_FILE (posés par `evaruntime`, sinon relus dans le shim), puis
# DB_PATH, LOG_DIR et MODELS_CONFIG_PATH lus dans ce fichier d'environnement ;
# à défaut, ceux d'install.sh.
#
# Options historiques acceptées : --force (= --yes) ; --keep-data et
# --keep-config sont désormais le comportement par défaut.

set -euo pipefail
IFS=$'\n\t'

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# cli-shim-lib.sh est une source unique (deploy/) : livrée à côté de la copie
# installée, dans ../deploy/ depuis le checkout.
if [[ -f "$SELF_DIR/cli-shim-lib.sh" ]]; then
    # shellcheck source=../deploy/cli-shim-lib.sh
    source "$SELF_DIR/cli-shim-lib.sh"
else
    # shellcheck source=../deploy/cli-shim-lib.sh
    source "$SELF_DIR/../deploy/cli-shim-lib.sh"
fi
# deploy_env_value : lit une clé sans sourcer l'env (qui contient des secrets).
# Présente à côté de la copie installée comme dans deploy-macos/.
# shellcheck source=deploy-mode-lib.sh
source "$SELF_DIR/deploy-mode-lib.sh"

usage() {
    cat <<EOF
Usage: bash $0 [--yes] [--purge]

  --yes     Ne pose aucune question (vaut aussi pour la confirmation de --purge).
  --purge   Supprime AUSSI la configuration et les secrets, la base et le
            registre, les journaux et les sauvegardes de mise à jour.
            Seconde confirmation, chemins listés.

Jamais supprimés, même avec --purge : les modèles GGUF, le runtime llama.cpp et
le checkout source (chemins et commande de suppression affichés à la fin).
EOF
}

ASSUME_YES=false
PURGE=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --yes|-y|--force) ASSUME_YES=true; shift ;;
        --purge) PURGE=true; shift ;;
        --keep-data|--keep-config) shift ;;   # comportement par défaut désormais
        -h|--help) usage; exit 0 ;;
        *) echo "Option inconnue : $1" >&2; usage >&2; exit 2 ;;
    esac
done

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# ── Garde-fous et chemins de l'installation réelle ───────────────────────────
# Fonctions identiques dans deploy/uninstall.sh (parité testée).

# normalize_path <chemin> : écrit le chemin absolu sans « / » répété ni final
# (« /opt/ » et « //opt » deviennent « /opt »). Échoue sur un chemin relatif
# ou qui contient une composante « . » ou « .. » : sa cible serait devinée.
normalize_path() {
    local rest="$1" part="" out=""
    [[ "$rest" == /* ]] || return 1
    while [[ -n "$rest" ]]; do
        rest="${rest#/}"
        part="${rest%%/*}"
        rest="${rest#"$part"}"
        case "$part" in
            "") ;;
            .|..) return 1 ;;
            *) out="$out/$part" ;;
        esac
    done
    printf '%s\n' "${out:-/}"
}

# remove_tree <chemin> : supprime le chemin normalisé, jamais s'il est ambigu,
# a moins de deux composantes, figure dans PROTECTED_PATHS, ou contient le
# checkout source.
remove_tree() {
    local target src protected
    target="$(normalize_path "$1")" || {
        warn "Suppression refusée : chemin relatif ou ambigu « $1 »."
        return 1
    }
    case "$target" in
        /*/*) ;;
        *) warn "Suppression refusée : chemin trop proche de la racine « $target »."; return 1 ;;
    esac
    for protected in "${PROTECTED_PATHS[@]}"; do
        if [[ "$target" == "$(normalize_path "$protected")" ]]; then
            warn "Suppression refusée : chemin protégé « $target »."
            return 1
        fi
    done
    if [[ -n "$SRC_DIR" ]]; then
        src="$(normalize_path "$SRC_DIR")" || {
            warn "Checkout source « $SRC_DIR » ambigu : $target conservé."
            return 1
        }
        case "$src/" in
            "$target"/*)
                warn "$target contient le checkout source $SRC_DIR : conservé."
                return 1 ;;
        esac
    fi
    [[ -e "$target" || -L "$target" ]] || return 0
    rm -rf -- "$target"
    info "Supprimé : $target"
}

# installed_value <VARIABLE> : valeur de l'installation réelle, exportée par le
# shim (`evaruntime uninstall`) ou, à défaut, relue dans le shim lui-même (un
# appel direct via sudo ne transmet pas l'environnement).
installed_value() {
    local value="${!1:-}"
    if [[ -z "$value" && -n "$BIN_DIR" ]]; then
        value="$(deploy_cli_shim_value "$BIN_DIR/$DEPLOY_CLI_NAME" "$1")"
    fi
    printf '%s\n' "$value"
}

# show_kept <libellé> <chemin> : répertoire que ce script ne supprime jamais.
# Affiche sa taille et la commande exacte pour le supprimer soi-même.
show_kept() {
    local label="$1" dir="$2" size=""
    [[ -e "$dir" ]] || return 0
    if command -v du &>/dev/null; then
        size="$(du -sh -- "$dir" 2>/dev/null | awk '{print $1}' || true)"
    fi
    echo "    - $label : $dir${size:+ ($size)}"
    printf '      pour le supprimer : %s %q\n' "$REMOVE_COMMAND" "$dir"
}

# ── Configuration macOS ───────────────────────────────────────────────────────
# Les surcharges EVARUNE_*_DIR sont celles d'install.sh : elles ne servent que
# si l'installation réelle est inconnue.

ROOT_DIR="$HOME/Library/Application Support/evaruntime"
BIN_DIR=""
if command -v brew &>/dev/null; then
    BIN_DIR="$(brew --prefix 2>/dev/null)/bin"
fi
INSTALL_DIR="$(installed_value EVARUNTIME_HOME)"
INSTALL_DIR="${INSTALL_DIR:-${EVARUNE_INSTALL_DIR:-$ROOT_DIR/gateway}}"
ENV_FILE="$(installed_value EVARUNTIME_ENV_FILE)"
ENV_FILE="${ENV_FILE:-${EVARUNE_CONFIG_DIR:-$HOME/.config/evaruntime}/env}"
CONFIG_DIR="$(dirname "$ENV_FILE")"
# État du service : tel que l'env le déclare, sinon défauts d'install.sh.
DB_PATH="$(deploy_env_value "$ENV_FILE" DB_PATH)"
DATA_DIR="${EVARUNE_DATA_DIR:-$ROOT_DIR/data}"
[[ -z "$DB_PATH" ]] || DATA_DIR="$(dirname "$DB_PATH")"
LOG_DIR="$(deploy_env_value "$ENV_FILE" LOG_DIR)"
LOG_DIR="${LOG_DIR:-${EVARUNE_LOG_DIR:-$ROOT_DIR/logs}}"
REGISTRY="$(deploy_env_value "$ENV_FILE" MODELS_CONFIG_PATH)"
BACKUP_DIR="$ROOT_DIR/backup"
# Jamais supprimés : un EVARUNE_MODELS_DIR peut désigner un répertoire de
# l'utilisateur, llama.cpp peut contenir ses propres builds.
MODELS_DIR="${EVARUNE_MODELS_DIR:-$ROOT_DIR/models}"
LLAMA_DIR="$ROOT_DIR/llama.cpp"
REMOVE_COMMAND="rm -rf --"
# EVARUNE_PLIST_PATH : chemin alternatif (tests) — défaut LaunchDaemon système.
PLIST_PATH="${EVARUNE_PLIST_PATH:-/Library/LaunchDaemons/com.evaruntime.gateway.plist}"
LABEL="com.evaruntime.gateway"
PROTECTED_PATHS=("$HOME" "$HOME/Library" "$HOME/Library/Application Support" "$HOME/.config"
                 /Applications /Library /System /Users /opt /opt/homebrew /usr /usr/local
                 /private /tmp /var)

# Checkout source : celui qu'a inscrit le shim, sinon celui d'où l'on s'exécute.
SRC_DIR="$(installed_value EVARUNTIME_SRC)"
if [[ -z "$SRC_DIR" && -d "$SELF_DIR/../../.git" ]]; then
    SRC_DIR="$(cd "$SELF_DIR/../.." && pwd)"
fi

# Ce que --purge supprime : l'état propre à EVARuntime, rien d'autre.
PURGE_PATHS=("$CONFIG_DIR" "$DATA_DIR" "$LOG_DIR" "$BACKUP_DIR")
PURGE_LABELS=("configuration et secrets" "base et registre" "journaux"
              "sauvegardes de mise à jour")
# Registre déclaré hors du répertoire de données : son fichier seul.
if [[ -n "$REGISTRY" && "$REGISTRY" != "$DATA_DIR"/* ]]; then
    PURGE_PATHS+=("$REGISTRY")
    PURGE_LABELS+=("registre des modèles")
fi

# Le répertoire courant peut être le répertoire d'installation : il va disparaître.
cd /

# ── Plan, puis confirmation AVANT toute action ───────────────────────────────

echo ""
echo "EVARuntime — désinstallation (macOS)"
echo "  Retiré :"
echo "    - service launchd $LABEL ($PLIST_PATH, via sudo)"
echo "    - code et environnement Python : $INSTALL_DIR"
if [[ -n "$BIN_DIR" ]]; then
    echo "    - commande $BIN_DIR/$DEPLOY_CLI_NAME et alias $DEPLOY_CLI_ALIAS (s'ils sont à EVARuntime)"
fi
if [[ "$PURGE" == true ]]; then
    echo "  Supprimé AUSSI (--purge) : voir la seconde confirmation."
else
    echo "  Conservé (--purge pour supprimer) :"
    for i in "${!PURGE_PATHS[@]}"; do
        echo "    - ${PURGE_LABELS[$i]} : ${PURGE_PATHS[$i]}"
    done
fi
echo "  Jamais supprimé, même avec --purge :"
echo "    - modèles GGUF : $MODELS_DIR"
echo "    - runtime llama.cpp : $LLAMA_DIR"
echo "    - checkout source : ${SRC_DIR:-<inconnu>}"
echo ""

# confirm <question> : vrai seulement sur une réponse explicite. Une entrée
# fermée (pas de terminal, pipe vide) vaut refus.
confirm() {
    local answer=""
    [[ "$ASSUME_YES" == true ]] && return 0
    printf '%s [o/N] ' "$1"
    IFS= read -r answer || answer=""
    case "$answer" in
        o|O|oui|Oui|OUI|y|Y|yes|Yes|YES) return 0 ;;
        *) return 1 ;;
    esac
}

confirm "Désinstaller EVARuntime ?" || { echo "Annulé : rien n'a été modifié."; exit 1; }

if [[ "$PURGE" == true ]]; then
    echo ""
    echo "--purge supprimera DÉFINITIVEMENT :"
    for i in "${!PURGE_PATHS[@]}"; do
        echo "    ${PURGE_PATHS[$i]}   (${PURGE_LABELS[$i]})"
    done
    echo "  Conservés : $MODELS_DIR, $LLAMA_DIR et le checkout source."
    confirm "Supprimer définitivement ces données ?" || { echo "Annulé : rien n'a été modifié."; exit 1; }
fi

# ── 1. Service launchd ────────────────────────────────────────────────────────

if [[ -f "$PLIST_PATH" ]]; then
    info "Arrêt du service (sudo)…"
    if sudo launchctl print "system/$LABEL" &>/dev/null; then
        sudo launchctl bootout "system/$LABEL" 2>/dev/null || \
            warn "launchctl bootout a échoué : le service tourne peut-être encore (sudo launchctl print system/$LABEL)."
    fi
    sudo rm -f "$PLIST_PATH"
    info "Service launchd arrêté et plist retiré."
else
    info "Aucun service launchd installé."
fi

# ── 2. Commande evaruntime / eva ──────────────────────────────────────────────

if [[ -n "$BIN_DIR" ]]; then
    deploy_remove_cli_shim "$BIN_DIR"
    info "Commande evaruntime traitée (seuls nos fichiers sont retirés)."
else
    warn "Homebrew introuvable : commande evaruntime non vérifiée."
fi

# ── 3. Code et venv ───────────────────────────────────────────────────────────

remove_tree "$INSTALL_DIR" || true

# ── 4. Données (--purge seulement) ────────────────────────────────────────────

if [[ "$PURGE" == true ]]; then
    for path in "${PURGE_PATHS[@]}"; do
        remove_tree "$path" || true
    done
    # Racine supprimée seulement si vide (le checkout source y vit souvent).
    rmdir "$ROOT_DIR" 2>/dev/null || true
fi

# ── Résumé ────────────────────────────────────────────────────────────────────

echo ""
echo -e "${GREEN}EVARuntime désinstallé.${NC}"
if [[ "$PURGE" != true ]]; then
    echo "  Conservé (une réinstallation le réutilise) :"
    for path in "${PURGE_PATHS[@]}"; do
        echo "    $path"
    done
    echo "  Pour les supprimer plus tard (la commande evaruntime est retirée) :"
    printf '    env EVARUNTIME_ENV_FILE=%q bash %q --purge\n' \
        "$ENV_FILE" "${SRC_DIR:-<checkout>}/gateway/deploy-macos/uninstall.sh"
fi
echo "  Jamais supprimés par ce script :"
show_kept "modèles GGUF" "$MODELS_DIR"
show_kept "runtime llama.cpp" "$LLAMA_DIR"
show_kept "checkout source" "$SRC_DIR"
echo ""
