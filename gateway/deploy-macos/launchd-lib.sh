#!/usr/bin/env bash
# launchd-lib.sh — arrêt complet du service launchd et mise à niveau du plist.
#
# Sourcé par install.sh et update.sh (macOS). L'appelant définit info et warn.
#
# `launchctl bootout` rend la main AVANT la fin du processus : tant que la
# gateway termine ses réponses en cours, le job reste chargé et un `bootstrap`
# lancé trop tôt échoue (« 5: Input/output error »). Il faut donc attendre que
# le job ait réellement disparu.

# Au-delà d'ExitTimeOut (480 s, com.evaruntime.gateway.plist) : launchd a alors
# déjà tué le processus lui-même.
DEPLOY_LAUNCHD_STOP_WAIT_S=500
# Version rejetée (rollback) : ne pas retarder le retour à la précédente.
DEPLOY_LAUNCHD_ROLLBACK_WAIT_S=60

# deploy_launchd_wait_gone <cible> <secondes> : 0 dès que le job n'existe plus.
deploy_launchd_wait_gone() {
    local target="$1" deadline=$(( SECONDS + $2 ))
    while launchctl print "$target" &>/dev/null; do
        (( SECONDS < deadline )) || return 1
        sleep 1
    done
}

# deploy_launchd_stop <cible> <plist> [secondes]
# Arrête le job et attend sa disparition ; passé le délai, le tue.
deploy_launchd_stop() {
    local target="$1" plist="$2" wait_s="${3:-$DEPLOY_LAUNCHD_STOP_WAIT_S}" status=0
    sudo launchctl bootout "$target" 2>/dev/null || status=$?
    # 36 (EINPROGRESS) : arrêt accepté, encore en cours.
    if (( status != 0 && status != 36 )) && launchctl print "$target" &>/dev/null; then
        warn "Échec de l'arrêt du service via launchctl bootout (code $status)."
        if ! sudo launchctl unload "$plist" 2>/dev/null; then
            warn "Impossible d'arrêter le service via launchctl unload."
            return 1
        fi
    fi
    deploy_launchd_wait_gone "$target" "$wait_s" && return 0

    warn "Service toujours en arrêt après $wait_s s : arrêt forcé."
    sudo launchctl kill SIGKILL "$target" 2>/dev/null || true
    deploy_launchd_wait_gone "$target" 15
}

# deploy_upgraded_plist <python> <modèle livré> <plist installé> <sortie>
# Écrit dans <sortie> le plist installé complété des réglages d'arrêt propre du
# modèle livré (--timeout-graceful-shutdown, ExitTimeOut). Seul ce qui MANQUE est
# ajouté : port, hôte ou valeurs choisis par l'opérateur sont conservés.
# 0 : <sortie> écrite ; 3 : déjà à jour ; autre : plist illisible.
deploy_upgraded_plist() {
    "$1" - "$2" "$3" "$4" <<'PY'
import plistlib
import sys

FLAG = "--timeout-graceful-shutdown"
template_path, installed_path, output_path = sys.argv[1:]
with open(template_path, "rb") as handle:
    template = plistlib.load(handle)
with open(installed_path, "rb") as handle:
    installed = plistlib.load(handle)

changed = False
arguments = installed.get("ProgramArguments", [])
if "main:app" in arguments and not any(
    arg == FLAG or arg.startswith(FLAG + "=") for arg in arguments
):
    delivered = template["ProgramArguments"]
    arguments += [FLAG, delivered[delivered.index(FLAG) + 1]]
    changed = True
if "ExitTimeOut" not in installed:
    installed["ExitTimeOut"] = template["ExitTimeOut"]
    changed = True
if not changed:
    sys.exit(3)
with open(output_path, "wb") as handle:
    plistlib.dump(installed, handle, sort_keys=False)
PY
}
