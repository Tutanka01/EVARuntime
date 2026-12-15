#!/usr/bin/env bash
# agent-drain-lib.sh — ne pas couper une génération en mettant l'agent à jour
# (OPS-032).
#
# Sourcé par update-agent.sh. Testé pour de vrai par
# node_agent/tests/test_update_agent_drain.py, contre un agent HTTPS simulé.
#
# Arrêter l'agent arrête tous ses llama-server, donc tous les streams en cours
# sur le nœud. Avant cet arrêt, on demande à l'agent local si un llama-server
# traite encore une requête, et on attend au plus --drain-timeout.
#
# La requête est faite par `preflight.py --wait-idle`, pas par curl :
#   • AGENT_SECRET est lu dans l'EnvironmentFile par ce processus Python (root),
#     il ne passe jamais en argument (visible de tous via `ps`/procfs) ;
#   • le certificat de l'agent est épinglé avec la même politique que la sonde
#     de santé (son SAN ne couvre pas 127.0.0.1 : curl --cacert échouerait) ;
#   • elle lit /agent/health et /agent/metrics, déjà servis par les agents en
#     place : la mise à jour DEPUIS une version antérieure est protégée aussi.
# Seule une connexion REFUSÉE (rien n'écoute : agent arrêté) laisse continuer.
# Secret refusé, certificat différent, réponse illisible ou délai dépassé :
# l'agent sert peut-être, on n'arrête rien (code 4), sauf --force.

AGENT_DRAIN_EXIT_BUSY=3
AGENT_DRAIN_EXIT_UNKNOWN=4

# agent_drain_gate <python> <preflight.py> <env_file> <drain_timeout> <force> [poll_interval]
# 0 : on peut arrêter l'agent. 3 : toujours occupé après drain_timeout. 4 :
# activité impossible à établir. Dans les deux cas RIEN n'a été modifié.
# Autre : la vérification elle-même a échoué (configuration).
agent_drain_gate() {
    local python="$1" preflight="$2" env_file="$3" drain_timeout="$4" force="$5"
    local poll_interval="${6:-5}" status=0

    if [[ "$force" == true ]]; then
        printf '[WARN] %s\n' \
            "--force : arrêt de l'agent sans attendre ; les générations en cours sur ce nœud seront interrompues." >&2
        return 0
    fi

    printf '[INFO] %s\n' \
        "Attente de la fin des générations en cours (au plus ${drain_timeout} s)..."
    "$python" "$preflight" --env "$env_file" --wait-idle \
        --drain-timeout "$drain_timeout" --poll-interval "$poll_interval" || status=$?

    if (( status == AGENT_DRAIN_EXIT_BUSY )); then
        printf '[ERREUR] %s\n' \
            "Mise à jour abandonnée : des générations tournent encore sur ce nœud après ${drain_timeout} s ; rien n'a été modifié." \
            "  Drainez d'abord le nœud depuis la gateway (POST /admin/cluster/nodes/<id>/drain, attendre active_requests == 0), puis relancez." \
            "  --drain-timeout <s> attend plus longtemps ; --force arrête l'agent sans attendre (générations interrompues)." >&2
    elif (( status == AGENT_DRAIN_EXIT_UNKNOWN )); then
        printf '[ERREUR] %s\n' \
            "Mise à jour abandonnée : activité de l'agent impossible à établir (voir ci-dessus) ; rien n'a été modifié." \
            "  Corrigez la cause et relancez, ou --force pour arrêter l'agent quand même (générations interrompues)." >&2
    elif (( status != 0 )); then
        printf '[ERREUR] %s\n' \
            "Vérification de l'activité de l'agent impossible (code $status) ; rien n'a été modifié." >&2
    fi
    return "$status"
}
