#!/usr/bin/env bash
# uninstall.sh — Désinstallation d'EVARuntime (Linux, systemd)
#
# Usage :
#   sudo bash uninstall.sh            # demande confirmation, conserve les données
#   sudo bash uninstall.sh --yes      # sans question (automatisation)
#   sudo bash uninstall.sh --purge    # supprime AUSSI configuration, données, journaux
#
# Installé sous /opt/llm-gateway/deploy/ (c'est cette copie qu'exécute
# `evaruntime uninstall`) ; exécutable aussi depuis le checkout.
#
# Retire : le service llm-gateway, le timer de sauvegarde et l'unité
# evaruntime-runtime-update (unités systemd),
# le drop-in journald, /opt/llm-gateway (code, venvs), la commande `evaruntime`
# et l'alias `eva` S'ILS SONT À NOUS, le vhost nginx S'IL EST À NOUS ET INTACT.
#
# Conserve par défaut l'état propre à EVARuntime : configuration (env,
# secrets), données (base, registre, sauvegardes), journaux et compte
# llmservice. --purge les supprime après une SECONDE confirmation qui liste
# les chemins (--yes vaut pour les deux).
#
# Ne supprime JAMAIS, même avec --purge : les modèles (/models, souvent
# partagé avec d'autres piles), le runtime llama.cpp (/opt/llama.cpp, qui peut
# contenir des builds de l'opérateur) ni le checkout source. Leurs chemins,
# leur taille et la commande pour les supprimer soi-même sont affichés à la fin.
#
# Chemins : ceux de l'installation réelle — EVARUNTIME_HOME et
# EVARUNTIME_ENV_FILE (posés par `evaruntime`, sinon relus dans le shim), puis
# DB_PATH, LOG_DIR et MODELS_CONFIG_PATH lus dans ce fichier d'environnement ;
# à défaut, ceux d'install.sh.
# La confirmation précède TOUTE action : un refus ne modifie rien.

set -euo pipefail
IFS=$'\n\t'

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=cli-shim-lib.sh
source "$SELF_DIR/cli-shim-lib.sh"
# normalize_path, remove_tree, installed_value, show_kept, confirm.
# shellcheck source=uninstall-lib.sh
source "$SELF_DIR/uninstall-lib.sh"
# shellcheck source=nginx-lib.sh
source "$SELF_DIR/nginx-lib.sh"
# deploy_env_value : lit une clé sans sourcer l'env (qui contient des secrets).
# shellcheck source=deploy-mode-lib.sh
source "$SELF_DIR/deploy-mode-lib.sh"

usage() {
    cat <<EOF
Usage: sudo bash $0 [--yes] [--purge]

  --yes     Ne pose aucune question (vaut aussi pour la confirmation de --purge).
  --purge   Supprime AUSSI la configuration et les secrets, la base, le
            registre et les sauvegardes, les journaux et le compte llmservice.
            Seconde confirmation, chemins listés.

Jamais supprimés, même avec --purge : les modèles, le runtime llama.cpp et le
checkout source (chemins et commande de suppression affichés à la fin).
EOF
}

ASSUME_YES=false
PURGE=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --yes|-y) ASSUME_YES=true; shift ;;
        --purge) PURGE=true; shift ;;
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

# ── Chemins ───────────────────────────────────────────────────────────────────
# LLM_GATEWAY_SYSROOT : racine alternative (tests, chroot) — vide en production.
# Les surcharges LLM_GATEWAY_*_DIR sont celles d'install.sh : elles ne servent
# que si l'installation réelle est inconnue (sudo les filtre de toute façon).

[[ "$(id -u)" -eq 0 ]] || error "Désinstallation réservée à root : sudo bash $0"

ROOT="${LLM_GATEWAY_SYSROOT:-}"
BIN_DIR="${LLM_GATEWAY_BIN_DIR:-$ROOT/usr/local/bin}"
INSTALL_DIR="$(installed_value EVARUNTIME_HOME)"
INSTALL_DIR="${INSTALL_DIR:-${LLM_GATEWAY_INSTALL_DIR:-$ROOT/opt/llm-gateway}}"
ENV_FILE="$(installed_value EVARUNTIME_ENV_FILE)"
ENV_FILE="${ENV_FILE:-${LLM_GATEWAY_CONFIG_DIR:-$ROOT/etc/llm-gateway}/env}"
CONFIG_DIR="$(dirname "$ENV_FILE")"
# État du service : tel que l'env le déclare, sinon défauts d'install.sh.
DB_PATH="$(deploy_env_value "$ENV_FILE" DB_PATH)"
DATA_DIR="${LLM_GATEWAY_DATA_DIR:-$ROOT/var/lib/llm-gateway}"
[[ -z "$DB_PATH" ]] || DATA_DIR="$(dirname "$DB_PATH")"
LOG_DIR="$(deploy_env_value "$ENV_FILE" LOG_DIR)"
LOG_DIR="${LOG_DIR:-${LLM_GATEWAY_LOG_DIR:-$ROOT/var/log/llm-gateway}}"
REGISTRY="$(deploy_env_value "$ENV_FILE" MODELS_CONFIG_PATH)"
# Jamais supprimés : /models est souvent partagé, /opt/llama.cpp peut contenir
# des builds de l'opérateur.
MODELS_DIR="${LLM_GATEWAY_MODELS_DIR:-$ROOT/models}"
LLAMA_DIR="$ROOT/opt/llama.cpp"
REMOVE_COMMAND="sudo rm -rf --"
SYSTEMD_DIR="$ROOT/etc/systemd/system"
JOURNALD_DROPIN="$ROOT/etc/systemd/journald.conf.d/llm-gateway.conf"
NGINX_SITE="$ROOT/etc/nginx/sites-available/llm-gateway"
NGINX_LINK="$ROOT/etc/nginx/sites-enabled/llm-gateway"
NGINX_REFERENCE="$CONFIG_DIR/nginx-site.installed"
SERVICE_USER="llmservice"
UNITS=(llm-gateway.service llm-gateway-backup.timer llm-gateway-backup.service
       evaruntime-runtime-update.path evaruntime-runtime-update.service)
PROTECTED_PATHS=(/bin /boot /dev /etc /home /lib /lib64 /opt /proc /root /run /sbin /srv /sys /tmp /usr /usr/local /var /var/lib /var/log)

# Checkout source : celui qu'a inscrit le shim, sinon celui d'où l'on s'exécute.
SRC_DIR="$(installed_value EVARUNTIME_SRC)"
if [[ -z "$SRC_DIR" && -d "$SELF_DIR/../../.git" ]]; then
    SRC_DIR="$(cd "$SELF_DIR/../.." && pwd)"
fi

# Ce que --purge supprime : l'état propre à EVARuntime, rien d'autre.
PURGE_PATHS=("$CONFIG_DIR" "$DATA_DIR" "$LOG_DIR")
PURGE_LABELS=("configuration, ADMIN_SECRET, clés internes"
              "base des utilisateurs et des clés, registre, sauvegardes"
              "journaux")
# Registre déclaré hors du répertoire de données : son fichier seul.
if [[ -n "$REGISTRY" && "$REGISTRY" != "$DATA_DIR"/* ]]; then
    PURGE_PATHS+=("$REGISTRY")
    PURGE_LABELS+=("registre des modèles")
fi

# Le répertoire courant peut être /opt/llm-gateway (shim) : il va disparaître.
cd /

# ── Plan, puis confirmation AVANT toute action ───────────────────────────────

echo ""
echo "EVARuntime — désinstallation"
echo "  Retiré :"
echo "    - service llm-gateway, timer de sauvegarde et unité evaruntime-runtime-update ($SYSTEMD_DIR)"
echo "    - rotation journald : $JOURNALD_DROPIN"
echo "    - code et environnements Python : $INSTALL_DIR"
echo "    - commande $BIN_DIR/$DEPLOY_CLI_NAME et alias $DEPLOY_CLI_ALIAS (s'ils sont à EVARuntime)"
echo "    - vhost nginx $NGINX_SITE (s'il est à EVARuntime et intact)"
if [[ "$PURGE" == true ]]; then
    echo "  Supprimé AUSSI (--purge) : voir la seconde confirmation."
else
    echo "  Conservé (--purge pour supprimer) :"
    for i in "${!PURGE_PATHS[@]}"; do
        echo "    - ${PURGE_LABELS[$i]} : ${PURGE_PATHS[$i]}"
    done
    echo "    - compte système : $SERVICE_USER"
fi
echo "  Jamais supprimé, même avec --purge :"
echo "    - modèles : $MODELS_DIR"
echo "    - runtime llama.cpp : $LLAMA_DIR"
echo "    - checkout source : ${SRC_DIR:-<inconnu>}"
echo ""

confirm "Désinstaller EVARuntime ?" || { echo "Annulé : rien n'a été modifié."; exit 1; }

if [[ "$PURGE" == true ]]; then
    echo ""
    echo "--purge supprimera DÉFINITIVEMENT :"
    for i in "${!PURGE_PATHS[@]}"; do
        echo "    ${PURGE_PATHS[$i]}   (${PURGE_LABELS[$i]})"
    done
    echo "    compte système $SERVICE_USER"
    echo "  Conservés : $MODELS_DIR, $LLAMA_DIR et le checkout source."
    confirm "Supprimer définitivement ces données ?" || { echo "Annulé : rien n'a été modifié."; exit 1; }
fi

# ── 1. Service et timer ───────────────────────────────────────────────────────

for unit in "${UNITS[@]}"; do
    systemctl stop "$unit" 2>/dev/null || true
    systemctl disable "$unit" 2>/dev/null || true
done
removed_units=false
for unit in "${UNITS[@]}"; do
    if [[ -f "$SYSTEMD_DIR/$unit" ]]; then
        rm -f "$SYSTEMD_DIR/$unit"
        removed_units=true
    fi
done
systemctl daemon-reload 2>/dev/null || true
for unit in "${UNITS[@]}"; do
    systemctl reset-failed "$unit" 2>/dev/null || true
done
if [[ "$removed_units" == true ]]; then
    info "Service llm-gateway, timer de sauvegarde et unité evaruntime-runtime-update arrêtés et retirés."
else
    info "Aucune unité EVARuntime installée."
fi

# ── 2. Rotation journald ──────────────────────────────────────────────────────

if [[ -f "$JOURNALD_DROPIN" ]]; then
    rm -f "$JOURNALD_DROPIN"
    systemctl reset-failed systemd-journald 2>/dev/null || true
    systemctl restart systemd-journald 2>/dev/null || \
        warn "journald non redémarré : réglages précédents actifs jusqu'au prochain démarrage."
    info "Rotation journald EVARuntime retirée."
fi

# ── 3. Vhost nginx (seulement s'il est à nous et intact) ─────────────────────

had_site=false
[[ -e "$NGINX_SITE" || -L "$NGINX_LINK" ]] && had_site=true
NGINX_STATUS=0
nginx_remove_site "$NGINX_SITE" "$NGINX_LINK" "$NGINX_REFERENCE" || NGINX_STATUS=$?
if [[ "$NGINX_STATUS" -ne 0 ]]; then
    warn "Vhost nginx conservé : il proxifie désormais vers une gateway absente."
elif [[ "$had_site" == true ]]; then
    info "Vhost nginx EVARuntime retiré."
    if command -v nginx &>/dev/null; then
        if nginx -t &>/dev/null && nginx -s reload &>/dev/null; then
            info "nginx rechargé."
        else
            warn "nginx non rechargé : vérifiez « sudo nginx -t » puis « sudo systemctl reload nginx »."
        fi
    fi
fi

# ── 4. Commande evaruntime / eva ──────────────────────────────────────────────

deploy_remove_cli_shim "$BIN_DIR"
info "Commande evaruntime traitée (seuls nos fichiers sont retirés)."

# ── 5. Code et venvs ──────────────────────────────────────────────────────────

remove_tree "$INSTALL_DIR" || true

# ── 6. Données (--purge seulement) ────────────────────────────────────────────

if [[ "$PURGE" == true ]]; then
    for path in "${PURGE_PATHS[@]}"; do
        remove_tree "$path" || true
    done
    if id "$SERVICE_USER" &>/dev/null; then
        if userdel "$SERVICE_USER"; then
            info "Compte système $SERVICE_USER supprimé."
        else
            warn "Compte $SERVICE_USER non supprimé : sudo userdel $SERVICE_USER"
        fi
    fi
fi

# ── Résumé ────────────────────────────────────────────────────────────────────

echo ""
echo -e "${GREEN}EVARuntime désinstallé.${NC}"
if [[ "$PURGE" != true ]]; then
    echo "  Conservé (une réinstallation le réutilise) :"
    for path in "${PURGE_PATHS[@]}"; do
        echo "    $path"
    done
    echo "    compte système $SERVICE_USER"
    echo "  Pour les supprimer plus tard (la commande evaruntime est retirée) :"
    printf '    sudo env EVARUNTIME_ENV_FILE=%q bash %q --purge\n' \
        "$ENV_FILE" "${SRC_DIR:-<checkout>}/gateway/deploy/uninstall.sh"
fi
echo "  Jamais supprimés par ce script :"
show_kept "modèles" "$MODELS_DIR"
show_kept "runtime llama.cpp" "$LLAMA_DIR"
show_kept "checkout source" "$SRC_DIR"
echo ""
