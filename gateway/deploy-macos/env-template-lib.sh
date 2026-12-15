#!/usr/bin/env bash
# env-template-lib.sh — Rendu du fichier d'environnement initial sur macOS
#
# Génère ~/.config/evaruntime/env avec les chemins et réglages adaptés à macOS.
# Les valeurs par défaut sont adaptées pour Apple Silicon (Metal, unified memory).

# ── Allowlist des répertoires de modèles ──────────────────────────────────────

deploy_model_dirs_from_registry() {
    local registry="$1" line value
    [[ -f "$registry" ]] || return 0
    while IFS= read -r line; do
        value="${line#*:}"          # retire la clé « path: »
        value="${value%%#*}"        # retire un commentaire de fin de ligne
        value="${value//\"/}"       # retire les guillemets YAML
        value="${value//\'/}"
        value="${value#"${value%%[![:space:]]*}"}"   # trim gauche
        value="${value%"${value##*[![:space:]]}"}"   # trim droite
        [[ "$value" == /*/* ]] || continue           # chemin absolu avec parent
        printf '%s\n' "${value%/*}"
    done < <(grep -E '^[[:space:]]*(path|mmproj_path):' "$registry" 2>/dev/null) \
        | sort -u
}

deploy_allowed_model_dirs() {
    local models_dir="$1" registry="$2" dir result=""
    result="$models_dir"
    while IFS= read -r dir; do
        [[ -n "$dir" && "$dir" != "$models_dir" ]] || continue
        case ",$result," in
            *",$dir,"*) continue ;;
        esac
        result="$result,$dir"
    done < <(deploy_model_dirs_from_registry "$registry")
    printf '%s\n' "$result"
}

# ── Budget mémoire GPU (Apple Silicon) ────────────────────────────────────────

# deploy_macos_gpu_budget_gb
#
# TOTAL_VRAM_GB d'une installation neuve, en Go entiers arrondis par défaut.
# La mémoire est unifiée, mais le GPU ne peut en verrouiller (« wired ») qu'une
# part : ~65–75 % de la RAM selon la machine (docs/deployment.md, « OOM mémoire
# unifiée »). Poser la RAM totale laissait le contrôle d'admission promettre
# plus que Metal ne peut allouer : crash de llama-server au chargement.
#   - iogpu.wired_limit_mb > 0 : plafond explicite de l'opérateur, retenu tel quel ;
#   - sinon : 65 % de hw.memsize, borne basse de la plage du défaut système ;
#   - sysctl muet : 16 Go, valeur prudente à ajuster à la main.
deploy_macos_gpu_budget_gb() {
    local wired_mb memsize gb
    wired_mb="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || true)"
    if [[ "$wired_mb" =~ ^[0-9]+$ ]] && (( wired_mb > 0 )); then
        gb=$(( wired_mb / 1024 ))
        echo $(( gb > 0 ? gb : 1 ))
        return 0
    fi
    memsize="$(sysctl -n hw.memsize 2>/dev/null || true)"
    if [[ "$memsize" =~ ^[0-9]+$ ]] && (( memsize > 0 )); then
        gb=$(( memsize / 1073741824 * 65 / 100 ))
        echo $(( gb > 0 ? gb : 1 ))
        return 0
    fi
    echo 16
}

# ── Rendu du fichier ──────────────────────────────────────────────────────────

deploy_render_env_file() {
    local target="$1" data_dir="$2" log_dir="$3" config_dir="$4"
    local models_dir="$5" registry="$6" internal_key="$7" admin_secret="$8"
    local allowed_dirs

    allowed_dirs="$(deploy_allowed_model_dirs "$models_dir" "$registry")"

    # Déterminer le chemin llama-server : Homebrew sur Apple Silicon
    local llama_bin="${LLAMA_BIN:-/opt/homebrew/bin/llama-server}"
    
    # Budget GPU : plafond « wired » de Metal, pas la RAM totale.
    local gpu_budget_gb
    gpu_budget_gb="$(deploy_macos_gpu_budget_gb)"

    cat > "$target" <<EOF
# EVARuntime — Configuration macOS
# Généré le $(date -u +"%Y-%m-%dT%H:%M:%SZ")
# Modifier selon votre environnement.
# Les modèles (chemins, paramètres llama-server) sont dans ${data_dir}/models.yaml

# ── Chemins ───────────────────────────────────────────────────────────────────
MODELS_CONFIG_PATH=${data_dir}/models.yaml
LLAMA_SERVER_BIN=${llama_bin}
DB_PATH=${data_dir}/gateway.db
LOG_DIR=${log_dir}

# ── Pool de ports multi-modèles ───────────────────────────────────────────────
BASE_LLAMA_PORT=8081
MAX_LOADED_MODELS=5

# ── Budget mémoire unifiée (Apple Silicon) ────────────────────────────────────
# Mémoire que le GPU peut verrouiller : iogpu.wired_limit_mb s'il est posé,
# sinon 65 % de la RAM (le défaut système est ~65–75 %). Pas la RAM totale :
# au-delà du plafond « wired », llama-server échoue au chargement. Après un
# « sudo sysctl iogpu.wired_limit_mb=… », alignez cette valeur à la main.
# La RAM système étant déjà exclue de TOTAL_VRAM_GB, l'overhead et la marge
# restent modestes (1 Go + 5 %) pour ne pas empiler les abattements.
TOTAL_VRAM_GB=${gpu_budget_gb}
VRAM_OVERHEAD_GB=1.0
VRAM_SAFETY_MARGIN=0.05

# ── Modèle par défaut (vide = premier modèle activé du registre) ─────────────
DEFAULT_MODEL_ID=

# ── Lifecycle ─────────────────────────────────────────────────────────────────
IDLE_TIMEOUT_SECONDS=300
MODEL_LOAD_TIMEOUT_SECONDS=180
IDLE_CHECK_INTERVAL_SECONDS=30

# ── Queue d'admission VRAM ───────────────────────────────────────────────────
CAPACITY_QUEUE_ENABLED=true
CAPACITY_QUEUE_TIMEOUT_SECONDS=120
CAPACITY_QUEUE_MAX_WAITERS=100
CAPACITY_QUEUE_RETRY_AFTER_SECONDS=10

# ── Borne de génération par requête ──────────────────────────────────────────
# max_tokens / max_completion_tokens / n_predict. 0 = aucune borne.
# Un dépassement ou une valeur négative/non entière est refusé en 400.
# Une génération sans borne reçoit cette limite (finish_reason: length).
MAX_NEW_TOKENS_PER_REQUEST=0

# ── Auto-tune planifié (labo de performance, mode local, opt-in) ─────────────
# Lance l'auto-tune du labo quand la gateway est inactive depuis
# AUTOTUNE_SCHEDULE_QUIET_MINUTES et que l'heure est parmi les plus calmes des
# 7 derniers jours. N'applique jamais rien : la recommandation reste à appliquer
# depuis la console. Un client qui arrive pendant la mesure annule celle-ci ; il
# reçoit une fois 503 + Retry-After, le suivant est servi.
# AUTOTUNE_SCHEDULE_MODELS : CSV ou tableau JSON ; vide = tous les modèles activés.
AUTOTUNE_SCHEDULE_ENABLED=false
AUTOTUNE_SCHEDULE_MODELS=
AUTOTUNE_SCHEDULE_MIN_INTERVAL_DAYS=7
AUTOTUNE_SCHEDULE_QUIET_MINUTES=30

# ── DURCISSEMENT 1/3 — allowlist des répertoires de modèles (SEC-002) ────────
ALLOWED_MODEL_DIRS=${allowed_dirs}

# ── DURCISSEMENT 2/3 — CORS explicite (SEC-002) ──────────────────────────────
CORS_ALLOW_ORIGINS=

# ── DURCISSEMENT 3/3 — plancher de version llama-server (SEC-002) ────────────
LLAMA_SERVER_MIN_BUILD=0

# ── Sécurité (NE PAS PARTAGER) ────────────────────────────────────────────────
INTERNAL_API_KEY=${internal_key}
ADMIN_SECRET=${admin_secret}

# ── Réseau ────────────────────────────────────────────────────────────────────
GATEWAY_HOST=127.0.0.1
GATEWAY_PORT=8000
LLAMA_SERVER_HOST=127.0.0.1

# ── Rate limiting par défaut ───────────────────────────────────────────────────
DEFAULT_RPM_LIMIT=20
DEFAULT_MONTHLY_TOKEN_LIMIT=0

# ── Cluster multi-nœuds (désactivé par défaut) ────────────────────────────────
CLUSTER_MODE=local
# CLUSTER_NODES_PATH=${config_dir}/nodes.yaml
# AGENT_SECRET=CHANGE_ME_GENERATE_WITH_python3_-c_import_secrets;_print(secrets.token_urlsafe(32))
# CLUSTER_REQUEST_TIMEOUT=10.0
# CLUSTER_LOAD_TIMEOUT=300.0
# CLUSTER_UNLOAD_TIMEOUT=30.0
# CLUSTER_HEALTH_INTERVAL=10
# CLUSTER_HEALTH_FAILURES_TO_OFFLINE=3
EOF
}

# ── Registre initial ──────────────────────────────────────────────────────────

# deploy_render_fresh_registry <cible>
#
# Registre d'une installation NEUVE : aucun modèle. L'exemple du dépôt
# (gateway/models.yaml, modèles 70B désactivés) n'est plus copié : il
# n'apprenait rien à l'hôte et élargissait l'allowlist à ses chemins. Un modèle
# n'y entre qu'après téléchargement, vérification et preuve (evaruntime setup).
# « models: [] » et non « models: » seul : la gateway refuse une liste nulle.
# N'écrase jamais : l'appelant vérifie l'absence du fichier au préalable.
deploy_render_fresh_registry() {
    local target="$1"
    cat > "$target" <<'EOF'
# Registre des modèles — EVARuntime.
#
# Vide à l'installation : « evaruntime setup » y ajoute un modèle seulement
# après l'avoir téléchargé, vérifié et prouvé par un premier token.
# Exemples commentés de toutes les clés : gateway/models.yaml du dépôt.

models: []
EOF
}

# ── Clés de durcissement attendues dans un environnement existant ─────────────
# Même contrat que deploy/env-template-lib.sh : update.sh ne régénère JAMAIS le
# fichier d'environnement. Sur une installation antérieure à SEC-002, ces clés
# peuvent manquer ; update.sh les signale, l'opérateur tranche. Elles ne sont
# jamais ajoutées d'autorité — voir la copie Linux pour la justification complète.
DEPLOY_HARDENING_KEYS=(ALLOWED_MODEL_DIRS CORS_ALLOW_ORIGINS LLAMA_SERVER_MIN_BUILD)
