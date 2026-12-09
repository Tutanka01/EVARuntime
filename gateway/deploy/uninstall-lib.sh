#!/usr/bin/env bash
# uninstall-lib.sh — garde-fous de suppression et helpers communs aux deux
# désinstalleurs (deploy/uninstall.sh, systemd ; deploy-macos/uninstall.sh,
# launchd).
#
# Source unique : livrée à côté des copies installées par
# deploy_sync_gateway_operational_files, sourcée depuis ../deploy/ quand le
# désinstalleur macOS tourne depuis le checkout.
#
# Contrat avec l'appelant : il définit info/warn, source cli-shim-lib.sh
# (deploy_cli_shim_value, DEPLOY_CLI_NAME) et pose, avant le premier appel,
# ASSUME_YES, BIN_DIR, SRC_DIR, PROTECTED_PATHS (tableau) et REMOVE_COMMAND
# — ces deux derniers sont les seules différences de plateforme.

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
