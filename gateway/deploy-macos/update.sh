#!/usr/bin/env bash
# update.sh — Mise à jour transactionnelle de la gateway sur macOS
#
# Usage :
#   bash update.sh [--nginx] [--no-pull]
#
# --nginx dépose la conf nginx livrée dans $(brew --prefix)/etc/nginx/servers/
# SEULEMENT si aucun vhost llm-gateway n'y existe (un vhost présent et différent
# est conservé, la version livrée est écrite dans ~/.config/evaruntime/), et la
# retire aussitôt si « nginx -t » échoue.
# --no-pull ignore le « git pull --ff-only » préalable sur le checkout source.
#
# Ce script est idempotent et préserve :
#   - ~/.config/evaruntime/env  (hors clés de mode explicitement demandées)
#   - ~/Library/Application Support/evaruntime/data/gateway.db  (base de données)
#   - ~/Library/Application Support/evaruntime/models/  (modèles GGUF)
#
# Validation de la version déployée (COR-006) :
#   Code, fichiers statiques et venv sont sauvegardés avant toute mutation.
#   Si `pip install`, le redémarrage launchd, `/ready` ou `deploy/smoke_test.sh`
#   échoue, la version précédente (code + venv) est restaurée, le service est
#   redémarré et le script sort avec un code non nul.

set -Eeuo pipefail
IFS=$'\n\t'

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

info()    { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }
section() { echo -e "\n${CYAN}▶ $*${NC}"; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# shellcheck source=deploy-macos/deploy-mode-lib.sh
source "$SCRIPT_DIR/deploy-macos/deploy-mode-lib.sh"
# shellcheck source=deploy-macos/code-layout-lib.sh
source "$SCRIPT_DIR/deploy-macos/code-layout-lib.sh"
# env-template-lib fournit DEPLOY_HARDENING_KEYS (signal SEC-002), comme la
# copie Linux qui source deploy/env-template-lib.sh dans son update.sh.
# shellcheck source=deploy-macos/env-template-lib.sh
source "$SCRIPT_DIR/deploy-macos/env-template-lib.sh"
# Source unique Linux/macOS (deploy/) : génération du shim `evaruntime`.
# shellcheck source=deploy-macos/launchd-lib.sh
source "$SCRIPT_DIR/deploy-macos/launchd-lib.sh"
# shellcheck source=deploy/cli-shim-lib.sh
source "$SCRIPT_DIR/deploy/cli-shim-lib.sh"

usage() {
    cat <<EOF
Usage: $0 [--nginx] [--no-pull] [-h|--help]

  --nginx    Dépose le vhost nginx macOS s'il est absent (jamais écrasé).
  --no-pull  Ne lance pas « git pull --ff-only » avant de déployer.
  -h, --help Affiche cette aide.
EOF
}

UPDATE_NGINX=false
NO_PULL=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --nginx) UPDATE_NGINX=true; shift ;;
        --no-pull) NO_PULL=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Option inconnue : $1" >&2; usage >&2; exit 2 ;;
    esac
done

# ── Configuration macOS ───────────────────────────────────────────────────────

INSTALL_DIR="${EVARUNTIME_HOME:-${EVARUNE_INSTALL_DIR:-$HOME/Library/Application Support/evaruntime/gateway}}"
BASE_DIR="$(dirname "$INSTALL_DIR")"
DATA_DIR="${EVARUNE_DATA_DIR:-$BASE_DIR/data}"
LOG_DIR="${EVARUNE_LOG_DIR:-$BASE_DIR/logs}"
CONFIG_DIR="${EVARUNE_CONFIG_DIR:-$HOME/.config/evaruntime}"
CONFIG_FILE="${EVARUNTIME_ENV_FILE:-$CONFIG_DIR/env}"
PLIST_PATH="${EVARUNE_PLIST_PATH:-/Library/LaunchDaemons/com.evaruntime.gateway.plist}"
GATEWAY_PORT="$(deploy_env_value "$CONFIG_FILE" GATEWAY_PORT 2>/dev/null || true)"
GATEWAY_PORT="${GATEWAY_PORT:-8000}"

[[ -d "$INSTALL_DIR" ]] || error "$INSTALL_DIR n'existe pas — lancez d'abord deploy-macos/install.sh"

# ── 0. Mise à jour du dépôt git (optionnelle) ─────────────────────────────────

if [[ "$NO_PULL" != true && -d "$REPO_DIR/.git" ]]; then
    section "Mise à jour du dépôt git…"
    if [[ -n "$(git -c safe.directory="$REPO_DIR" -C "$REPO_DIR" status --porcelain --untracked-files=normal)" ]]; then
        error "Checkout Git modifié dans $REPO_DIR : committez ou stash-ez les changements (ou relancez avec --no-pull)."
    fi
    BEFORE="$(git -c safe.directory="$REPO_DIR" -C "$REPO_DIR" rev-parse HEAD)"
    if git -c safe.directory="$REPO_DIR" -C "$REPO_DIR" symbolic-ref -q HEAD >/dev/null; then
        git -c safe.directory="$REPO_DIR" -C "$REPO_DIR" pull --ff-only
    else
        info "Checkout figé sur ${BEFORE:0:8} (aucune branche suivie) : déploiement sans git pull."
    fi
    AFTER="$(git -c safe.directory="$REPO_DIR" -C "$REPO_DIR" rev-parse HEAD)"
    if [[ "$BEFORE" != "$AFTER" ]]; then
        info "Mise à jour : ${BEFORE:0:8} → ${AFTER:0:8}"
    else
        info "Dépôt déjà à jour (HEAD = ${AFTER:0:8})."
    fi
fi

# ── Préflight : vérifier que le service actuel est chargé ─────────────────────

section "Vérification du service en cours…"

SERVICE_WAS_LOADED=false
LAUNCHD_RC=0
launchctl print system/com.evaruntime.gateway &>/dev/null || LAUNCHD_RC=$?
if [[ "$LAUNCHD_RC" -eq 0 ]]; then
    SERVICE_WAS_LOADED=true
elif [[ "$LAUNCHD_RC" -ne 113 ]] && sudo launchctl list com.evaruntime.gateway &>/dev/null; then
    SERVICE_WAS_LOADED=true
fi

if [[ "$SERVICE_WAS_LOADED" != true ]]; then
    warn "Service com.evaruntime.gateway non chargé dans launchd."
    warn "→ L'update continuera mais le service ne sera pas redémarré automatiquement."
fi

# ── Durcissements absents d'un environnement antérieur à SEC-002 ──────────────
# Même sémantique que deploy/update.sh : update.sh ne régénère JAMAIS le fichier
# d'environnement. Sur une installation antérieure à SEC-002, ces clés peuvent
# manquer. Elles ne sont PAS ajoutées d'autorité — écrire « CORS_ALLOW_ORIGINS= »
# sur une installation qui sert un client navigateur la casserait en silence,
# au milieu d'une mise à jour. On signale, l'opérateur tranche.
if [[ -f "$CONFIG_FILE" ]]; then
    MISSING_HARDENING=()
    for hardening_key in "${DEPLOY_HARDENING_KEYS[@]}"; do
        if ! grep -qE "^[[:space:]]*${hardening_key}=" "$CONFIG_FILE"; then
            MISSING_HARDENING+=("$hardening_key")
        fi
    done
    if (( ${#MISSING_HARDENING[@]} > 0 )); then
        warn "Durcissements SEC-002 absents de $CONFIG_FILE : ${MISSING_HARDENING[*]}"
        warn "→ Cette mise à jour ne les ajoute pas : les poser sans vous demander"
        warn "  pourrait couper un client navigateur ou refuser le démarrage."
        warn "→ Voir docs/deployment.md §5, puis « bash \"$SCRIPT_DIR/deploy-macos/doctor-macos.sh\" »."
    fi
fi

# ── Fonctions de redémarrage et rollback transactionnel ───────────────────────

CODE_MUTATED=false
PLIST_MUTATED=false
VENV_MUTATED=false
SERVICE_RESTARTED=false
SNAPSHOT_CODE=""
SNAPSHOT_VENV=""

snapshot_installed_code() {
    local src="$1" dst="$2"
    mkdir -p "$dst"
    local py_file
    for py_file in "$src"/*.py; do
        [[ -f "$py_file" ]] || continue
        cp -p "$py_file" "$dst/"
    done
    for req_file in requirements.txt requirements.lock; do
        [[ ! -f "$src/$req_file" ]] || cp -p "$src/$req_file" "$dst/"
    done
    for sub_dir in cluster bootstrap advisor static deploy; do
        [[ ! -d "$src/$sub_dir" ]] || cp -Rp "$src/$sub_dir" "$dst/$sub_dir"
    done
}

restore_installed_code() {
    local snapshot="$1" target="$2"
    rm -f "$target"/*.py "$target/requirements.txt" "$target/requirements.lock"
    rm -rf "$target/cluster" "$target/bootstrap" "$target/advisor" "$target/static" "$target/deploy"
    cp -Rp "$snapshot/." "$target/"
    deploy_set_file_permissions "$target"
}

restart_launchd_service() {
    local stop_wait="${1:-$DEPLOY_LAUNCHD_STOP_WAIT_S}"
    info "Arrêt du service : les réponses en cours se terminent d'abord (au plus $stop_wait s)…"
    if ! deploy_launchd_stop system/com.evaruntime.gateway "$PLIST_PATH" "$stop_wait"; then
        warn "Le service n'est pas arrêté."
        return 1
    fi

    info "Démarrage du service…"
    if ! sudo launchctl bootstrap system "$PLIST_PATH" 2>/dev/null; then
        warn "Échec de launchctl bootstrap. Tentative avec launchctl load…"
        if ! sudo launchctl load "$PLIST_PATH" 2>/dev/null; then
            warn "Impossible de démarrer le service via launchctl load."
            return 1
        fi
    fi
    return 0
}

wait_for_ready() {
    local port="$1" i
    for i in $(seq 1 30); do
        if curl -sf "http://127.0.0.1:${port}/ready" &>/dev/null; then
            info "Service opérationnel après $i secondes (port $port)."
            return 0
        fi
        sleep 1
    done
    return 1
}

rollback_update() {
    local reason="$1"
    trap - ERR
    set +e
    warn "ROLLBACK transactionnel : $reason"
    if [[ "$CODE_MUTATED" == true && -d "$SNAPSHOT_CODE" ]]; then
        info "Restauration du code précédent depuis ${SNAPSHOT_CODE}…"
        restore_installed_code "$SNAPSHOT_CODE" "$INSTALL_DIR"
    fi
    if [[ "$VENV_MUTATED" == true && -d "$SNAPSHOT_VENV" ]]; then
        info "Restauration du venv précédent depuis ${SNAPSHOT_VENV}…"
        rm -rf "$INSTALL_DIR/venv"
        cp -Rp "$SNAPSHOT_VENV" "$INSTALL_DIR/venv"
    fi
    if [[ "$PLIST_MUTATED" == true && -f "$SNAPSHOT_PLIST" ]]; then
        info "Restauration du plist launchd précédent…"
        sudo cp "$SNAPSHOT_PLIST" "$PLIST_PATH" || warn "Plist non restauré : $SNAPSHOT_PLIST"
    fi
    if [[ "$SERVICE_RESTARTED" == true ]]; then
        info "Redémarrage du service sur la version restaurée…"
        if restart_launchd_service "$DEPLOY_LAUNCHD_ROLLBACK_WAIT_S"; then
            if wait_for_ready "$GATEWAY_PORT"; then
                warn "Version précédente restaurée et opérationnelle (/ready OK)."
            else
                warn "Version précédente restaurée mais /ready ne répond pas après 30 s : consultez \"$LOG_DIR/gateway-error.log\""
            fi
        else
            warn "Impossible de redémarrer le service après rollback : vérifiez launchctl et \"$LOG_DIR/gateway-error.log\""
        fi
    fi
    error "Mise à jour annulée ($reason). Sauvegarde conservée dans : $BACKUP_DIR/$BACKUP_NAME/"
}

# ── 1. Sauvegarde de la version actuelle (avant toute mutation) ───────────────

section "Sauvegarde de la version actuelle…"

BACKUP_DIR="$BASE_DIR/backup"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_NAME="pre_update_${TIMESTAMP}"
SNAPSHOT_CODE="$BACKUP_DIR/$BACKUP_NAME/code"
SNAPSHOT_VENV="$BACKUP_DIR/$BACKUP_NAME/venv"
SNAPSHOT_PLIST="$BACKUP_DIR/$BACKUP_NAME/com.evaruntime.gateway.plist"

mkdir -p "$BACKUP_DIR/$BACKUP_NAME"

info "Sauvegarde du code et des fichiers statiques…"
snapshot_installed_code "$INSTALL_DIR" "$SNAPSHOT_CODE"

if [[ -d "$INSTALL_DIR/venv" ]]; then
    info "Sauvegarde du venv…"
    cp -Rp "$INSTALL_DIR/venv" "$SNAPSHOT_VENV"
fi

if [[ -f "$CONFIG_FILE" ]]; then
    info "Sauvegarde de la configuration…"
    # Le fichier d'env contient ADMIN_SECRET et INTERNAL_API_KEY : la source
    # est en 600, la sauvegarde doit l'être aussi (sinon umask → 644 lisible
    # par tous les comptes locaux).
    cp "$CONFIG_FILE" "$BACKUP_DIR/$BACKUP_NAME/env.bak"
    chmod 600 "$BACKUP_DIR/$BACKUP_NAME/env.bak"
fi

info "Sauvegarde terminée : $BACKUP_DIR/$BACKUP_NAME/"

trap 'rollback_update "erreur inattendue (code $?)"' ERR

# ── 2. Synchronisation du code ────────────────────────────────────────────────

section "Synchronisation du code…"

CODE_MUTATED=true
deploy_sync_gateway_code "$SCRIPT_DIR" "$INSTALL_DIR"
deploy_sync_static_files "$SCRIPT_DIR" "$INSTALL_DIR"

# Fichiers opérationnels (backup, smoke test, désinstalleur macOS, etc.)
info "Copie des fichiers opérationnels…"
deploy_sync_gateway_operational_files "$SCRIPT_DIR" "$INSTALL_DIR"
deploy_sync_macos_uninstaller "$SCRIPT_DIR" "$INSTALL_DIR"

deploy_set_file_permissions "$INSTALL_DIR"
info "Code synchronisé."

# ── 3. Mise à jour des dépendances Python ────────────────────────────────────

section "Mise à jour des dépendances…"

if [[ -f "$INSTALL_DIR/requirements.lock" ]]; then
    info "Installation des dépendances mises à jour…"
    VENV_MUTATED=true
    if ! "$INSTALL_DIR/venv/bin/pip" install --require-hashes \
            -r "$INSTALL_DIR/requirements.lock" --quiet; then
        rollback_update "pip install a échoué"
    fi
    info "Dépendances mises à jour."
else
    warn "requirements.lock introuvable — les dépendances ne sont pas modifiées."
fi

# ── 3b. Plist launchd : réglages d'arrêt propre ──────────────────────────────
# Le plist n'est écrit que par install.sh : sans cette étape, une installation
# existante garderait les 20 s par défaut de launchd et ses streams coupés.

if [[ -f "$PLIST_PATH" ]]; then
    PLIST_RC=0
    deploy_upgraded_plist "$INSTALL_DIR/venv/bin/python" \
        "$SCRIPT_DIR/deploy-macos/com.evaruntime.gateway.plist" "$PLIST_PATH" \
        "$BACKUP_DIR/$BACKUP_NAME/plist.new" || PLIST_RC=$?
    if [[ "$PLIST_RC" -eq 0 ]]; then
        cp "$PLIST_PATH" "$SNAPSHOT_PLIST"
        PLIST_MUTATED=true
        # cp sur le fichier existant : propriétaire root:wheel et mode conservés.
        sudo cp "$BACKUP_DIR/$BACKUP_NAME/plist.new" "$PLIST_PATH"
        info "Plist launchd complété (arrêt propre des réponses en cours)."
    elif [[ "$PLIST_RC" -ne 3 ]]; then
        warn "Plist launchd non mis à niveau ($PLIST_PATH illisible) : les réponses longues seront coupées à l'arrêt."
    fi
fi

# ── 4. Redémarrage du service ────────────────────────────────────────────────

section "Redémarrage du service…"

if [[ "$SERVICE_WAS_LOADED" == true ]]; then
    SERVICE_RESTARTED=true
    if ! restart_launchd_service; then
        rollback_update "impossible de redémarrer le service launchd"
    fi

    info "Attente du ready state sur http://127.0.0.1:${GATEWAY_PORT}/ready…"
    # `-f` : un 503 de /ready est un ÉCHEC, pas une réponse.
    if ! wait_for_ready "$GATEWAY_PORT"; then
        rollback_update "le service n'a pas répondu à /ready après 30 secondes"
    fi
    info "Service opérationnel — /ready OK."
else
    warn "Service non chargé — lancez manuellement :"
    warn "  sudo launchctl bootstrap system \"$PLIST_PATH\""
fi

# ── 5. Recette du premier token (smoke test) ──────────────────────────────────

section "Recette du premier token…"

# Source unique `deploy/smoke_test.sh` (issue #29), exécutée depuis le CHECKOUT
# ($SCRIPT_DIR/deploy/). deploy_sync_gateway_operational_files vient d'en
# copier le même fichier (octet pour octet) sous $INSTALL_DIR/deploy/ : c'est
# cette copie installée qu'un opérateur relance en incident, sans le checkout.
# Le défaut de configuration macOS est choisi par le script lui-même
# (`uname -s`) ; --env-file le rend explicite ici.
SMOKE_TEST_SCRIPT="$SCRIPT_DIR/deploy/smoke_test.sh"
SMOKE_RESIDUAL_RC=0

if [[ "$SERVICE_WAS_LOADED" != true ]]; then
    warn "Service non chargé — recette du premier token ignorée."
elif [[ -f "$SMOKE_TEST_SCRIPT" ]]; then
    info "Exécution de la recette du premier token…"
    SMOKE_RC=0
    # `|| …` et pas `set +e` : set +e ne désarme pas le trap ERR, qui lançait le
    # rollback même sur les codes 5 et 6, où la version doit être conservée.
    bash "$SMOKE_TEST_SCRIPT" --env-file "$CONFIG_FILE" || SMOKE_RC=$?
    case "$SMOKE_RC" in
        0)
            info "Recette du premier token réussie."
            ;;
        5|6)
            # La version sert ; seule la purge de l'identité ou du modèle
            # éphémère a échoué. On garde la version mais on sort non nul.
            warn "La version déployée sert mais le nettoyage du smoke test a échoué (code $SMOKE_RC)."
            SMOKE_RESIDUAL_RC="$SMOKE_RC"
            ;;
        *)
            rollback_update "la recette du premier token a échoué (code $SMOKE_RC)"
            ;;
    esac
else
    warn "smoke_test.sh introuvable — la recette est ignorée."
fi

trap - ERR

# ── 5b. Commande evaruntime ──────────────────────────────────────────────────
# Rafraîchie en dernier, comme sous Linux : un échec plus haut (pip, launchctl,
# /ready, smoke test) déclenche le rollback avant et laisse le shim précédent.
# Jamais fatal : un `evaruntime` étranger dans le bin Homebrew est laissé en place.
if command -v brew &>/dev/null && \
        deploy_install_cli_shim "$(brew --prefix)/bin" "$INSTALL_DIR" "$CONFIG_FILE" \
            "$REPO_DIR" macos-launchd ""; then
    info "Commande evaruntime rafraîchie ($(brew --prefix)/bin/evaruntime)."
else
    warn "Commande evaruntime NON rafraîchie (Homebrew absent ou fichier étranger) — la mise à jour continue."
fi

if [[ "$SMOKE_RESIDUAL_RC" -ne 0 ]]; then
    error "Résidu de smoke test (code $SMOKE_RESIDUAL_RC) : retirez l'identité ou le modèle éphémère indiqué ci-dessus."
fi

# ── 6. Nginx (optionnel) ─────────────────────────────────────────────────────

if [[ "$UPDATE_NGINX" == true ]] && command -v nginx &>/dev/null; then
    section "Mise à jour de la configuration nginx…"

    NGINX_CONF_DIR="$(brew --prefix 2>/dev/null)/etc/nginx/servers"
    NGINX_TARGET="$NGINX_CONF_DIR/llm-gateway"
    NGINX_SOURCE="$SCRIPT_DIR/deploy-macos/nginx.conf.macOS"
    # Homebrew inclut servers/* EN ENTIER : une copie « .new » posée à côté du
    # vhost serait chargée par nginx. Elle va donc dans la configuration.
    NGINX_PROPOSED="$(dirname "$CONFIG_FILE")/nginx-llm-gateway.conf.new"
    mkdir -p "$NGINX_CONF_DIR"

    if [[ ! -f "$NGINX_SOURCE" ]]; then
        warn "nginx.conf.macOS introuvable — mise à jour nginx ignorée."
    elif [[ -f "$NGINX_TARGET" && ! -L "$NGINX_TARGET" && "$(< "$NGINX_TARGET")" == "$(< "$NGINX_SOURCE")" ]]; then
        info "Vhost nginx déjà à jour : $NGINX_TARGET"
    elif [[ -e "$NGINX_TARGET" || -L "$NGINX_TARGET" ]]; then
        # Jamais écrasé : il a pu être personnalisé (server_name, TLS) ou être un lien symbolique.
        mkdir -p "$(dirname "$NGINX_PROPOSED")"
        cp "$NGINX_SOURCE" "$NGINX_PROPOSED"
        warn "Vhost existant conservé : $NGINX_TARGET"
        warn "→ Version livrée : $NGINX_PROPOSED (diff -u \"$NGINX_TARGET\" \"$NGINX_PROPOSED\")"
    else
        cp "$NGINX_SOURCE" "$NGINX_TARGET"
        if NGINX_TEST_OUTPUT="$(nginx -t 2>&1)"; then
            info "Configuration nginx posée et valide : $NGINX_TARGET"
            if brew services restart nginx 2>/dev/null || sudo nginx -s reload 2>/dev/null; then
                info "nginx rechargé."
            else
                warn "Configuration valide mais rechargement nginx en échec : lancez « brew services restart nginx » ou « sudo nginx -s reload »."
            fi
        else
            # Jamais laissé actif : servers/* est chargé tel quel par nginx.
            rm -f "$NGINX_TARGET"
            printf '%s\n' "$NGINX_TEST_OUTPUT" >&2
            warn "nginx -t a échoué (sortie ci-dessus) : vhost retiré, nginx inchangé."
        fi
    fi
fi

# ── 7. Nettoyage des anciennes sauvegardes ────────────────────────────────────

section "Nettoyage…"

# Garder uniquement les 3 dernières sauvegardes
cd "$BACKUP_DIR" 2>/dev/null || exit 0
backup_count=$(ls -1d pre_update_* 2>/dev/null | wc -l | tr -d ' ')
if [[ "${backup_count:-0}" -gt 3 ]]; then
    remove_count=$((backup_count - 3))
    info "Suppression de $remove_count ancienne(s) sauvegarde(s)…"
    ls -1dt pre_update_* | tail -n "$remove_count" | xargs rm -rf
fi

# ── Résumé ────────────────────────────────────────────────────────────────────

echo ""
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  Mise à jour terminée !${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
echo ""
echo "  Sauvegardes conservées : $BACKUP_DIR/"
echo "  Logs : $LOG_DIR/gateway.log"
echo ""
