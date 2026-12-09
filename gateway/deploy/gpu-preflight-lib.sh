#!/usr/bin/env bash
# Décision GPU du préflight d'installation (OPS-012).
#
# Pourquoi cette bibliothèque existe
# ----------------------------------
# Le préflight `command -v nvidia-smi` a bloqué les DEUX déploiements réels sur
# banc CPU, et les deux ont dû relâcher la ligne du script pour installer. Un
# garde-fou que tout le monde contourne ne protège plus personne : il apprend
# seulement à passer outre. On lui donne donc une échappatoire EXPLICITE
# (`--allow-no-gpu`), tracée dans l'environnement généré et remontée par
# `doctor` — plutôt qu'un contournement silencieux, invisible au diagnostic.
#
# La décision est isolée ici pour une raison de testabilité : le préflight
# d'`install.sh` vit derrière un contrôle root, donc inexerçable en test. Sourcée,
# cette fonction se pilote pour de vrai, dans ses deux branches, sans privilège
# ni GPU — cf. `gateway/tests/test_deploy_no_gpu.py`.

# Clé écrite dans /etc/llm-gateway/env quand l'absence de GPU est assumée.
# `gateway/doctor.py` lit EXACTEMENT cette clé (doctor.GPU_WAIVER_ENV_KEY).
GPU_WAIVER_ENV_KEY="ALLOW_NO_GPU"

# Même grammaire que `doctor.gpu_waiver_declared()`. La décision ne doit pas
# changer selon que le fichier d'environnement est lu par Python ou par bash.
deploy_gpu_waiver_declared() {
    case "${1:-}" in
        1|true|TRUE|True|yes|YES|Yes|on|ON|On) return 0 ;;
        *) return 1 ;;
    esac
}

# deploy_gpu_verdict <mode> <allow_no_gpu> [commande_de_sonde]
#
# Écrit le verdict sur stdout et retourne 0 :
#   delegated  mode cluster — les GPU vivent sur les nœuds, rien à exiger ici
#   detected   la sonde GPU répond sur cet hôte
#   waived     pas de GPU, absence ASSUMÉE par --allow-no-gpu
#
# Retourne 1 et écrit la conduite à tenir sur stderr quand le GPU manque sans
# échappatoire : c'est le refus historique, conservé tel quel, mais qui dit
# désormais quoi faire.
deploy_gpu_verdict() {
    local mode="$1" allow_no_gpu="$2" probe="${3:-nvidia-smi}"

    if [[ "$mode" == "cluster" ]]; then
        printf 'delegated\n'
        return 0
    fi
    # La sonde passe AVANT l'échappatoire : sur un hôte réellement équipé,
    # `--allow-no-gpu` ne doit pas faire croire à une machine sans GPU.
    if command -v "$probe" >/dev/null 2>&1; then
        printf 'detected\n'
        return 0
    fi
    if deploy_gpu_waiver_declared "$allow_no_gpu"; then
        printf 'waived\n'
        return 0
    fi

    cat >&2 <<EOF
Préflight local : $probe introuvable — aucun GPU NVIDIA utilisable sur cet hôte.

Conduite à tenir, au choix :
  1. Installer un pilote NVIDIA (>= 570), puis vérifier que « $probe » répond :
       sudo ubuntu-drivers install && sudo reboot   # puis : $probe
  2. Installer malgré tout sur un banc CPU, en assumant l'absence de GPU :
       sudo bash install.sh --mode local --allow-no-gpu
     Ce choix est inscrit dans /etc/llm-gateway/env ($GPU_WAIVER_ENV_KEY=true)
     et remonté par « evaruntime doctor » : aucun chargement de modèle ne sera
     offloadé sur GPU, et les temps de génération seront ceux d'un CPU.
  3. Déployer cet hôte en orchestrateur, sans GPU local :
       sudo bash install.sh --mode cluster
EOF
    return 1
}

# deploy_gpu_vram_budget [commande_de_sonde]
#
# Mesure, pour le PREMIER rendu de l'environnement, le budget VRAM réel :
# écrit « <TOTAL_VRAM_GB> <CUDA_VISIBLE_DEVICES> » sur stdout, par exemple
# « 44.9 0 » (une L40S : 46068 MiB) ou « 89.9 0,1 ». TOTAL_VRAM_GB est la somme
# des memory.total en Gio (MiB / 1024, comme `doctor`), arrondie par DÉFAUT au
# dixième : jamais au-dessus de ce que doctor mesure (vram_detected).
# CUDA_VISIBLE_DEVICES liste les mêmes GPU : un budget qui additionne des GPU
# que llama-server ne verrait pas serait refusé par doctor, et donc par la
# porte d'update.sh.
#
# Retourne 1 (rien sur stdout) si la sonde est absente, échoue, ou rend une
# valeur non numérique (« [N/A] » sur certains GPU à mémoire unifiée) :
# l'appelant garde alors le budget historique, à ajuster à la main.
deploy_gpu_vram_budget() {
    local probe="${1:-nvidia-smi}" output
    command -v "$probe" >/dev/null 2>&1 || return 1
    output="$("$probe" --query-gpu=index,memory.total --format=csv,noheader,nounits 2>/dev/null)" \
        || return 1
    printf '%s\n' "$output" | awk -F',' '
        NF == 0 || $0 ~ /^[[:space:]]*$/ { next }
        {
            if (NF != 2) { invalid = 1; exit }
            index_ = $1; memory = $2
            gsub(/[[:space:]]/, "", index_); gsub(/[[:space:]]/, "", memory)
            if (index_ !~ /^[0-9]+$/ || memory !~ /^[0-9]+$/) { invalid = 1; exit }
            total += memory
            devices = devices (count++ ? "," : "") index_
        }
        END {
            if (invalid || count == 0 || total <= 0) exit 1
            # Entiers seulement : « %.1f » suivrait LC_NUMERIC (« 44,9 » en fr_FR).
            tenths = int(total * 10 / 1024)
            if (tenths <= 0) exit 1
            printf "%d.%d %s\n", int(tenths / 10), tenths % 10, devices
        }'
}
