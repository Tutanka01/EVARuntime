"""
Registre des modèles — chargé depuis un fichier YAML (models.yaml).

Principes de sécurité :
- yaml.safe_load() obligatoire (pas yaml.load — prévient l'injection YAML)
- model_id validé par regex stricte (pas de /, .., caractères spéciaux)
- path doit être absolu et avec extension .gguf
- Si allowed_model_dirs configuré : path doit être sous un répertoire autorisé
- Écriture atomique du YAML (tmp + rename) pour éviter la corruption

Structure du fichier YAML :
  models:
    - id: "llama-3.3-70b-instruct"
      path: "/models/Llama-3.3-70B-Instruct-Q4_K_M.gguf"
      description: "..."
      vram_gb: 42.0
      enabled: true
      capabilities: [text_generation, tool_calls, streaming]
      llama_params:
        n_gpu_layers: 999
        ctx_size: 32768
        ...
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import re
import logging
import stat
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

log = logging.getLogger(__name__)

# Regex stricte pour les model_id : minuscules, chiffres, tirets, points, underscores
_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")

# Un SHA-256 déclaré doit être exactement 64 caractères hexadécimaux.
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Taille de bloc pour le hachage incrémental des GGUF (1 Mo).
_HASH_CHUNK_SIZE = 1024 * 1024

# ── Persistance : sauvegardes des mutations admin (COR-020) ──────────────────
#
# Convention de nommage de `database._backup_path()` : « <nom>.<raison>.<horodatage>.bak ».
# Le motif est DISTINCT de celui de `bootstrap.registry_writer` (« .pre-bootstrap. ») :
# un exploitant doit pouvoir dire qui a écrit, et la purge de l'un ne doit pas
# manger les copies de l'autre.
_ADMIN_BACKUP_INFIX = ".pre-admin."
_ADMIN_BACKUP_SUFFIX = ".bak"

# Nombre de sauvegardes admin conservées. BORNÉ, contrairement aux
# `*.pre-migration.*.bak` des migrations SQLite qu'OPS-002 constate non purgées :
# le dashboard peut déclencher une écriture à chaque clic.
ADMIN_BACKUP_RETENTION = 5

# En-tête du fichier créé de toutes pièces, quand `models.yaml` n'existe pas
# encore. Se termine par la clé `models:` pour que l'ajout textuel s'y accroche.
_NEW_REGISTRY_HEADER = (
    "# Registre des modèles — EVA Inference Gateway.\n"
    "#\n"
    "# Fichier créé par l'API admin. Les commentaires ajoutés à la main sont\n"
    "# préservés : les mutations retouchent le texte au lieu de le réécrire.\n"
    "\n"
    "models:\n"
)

# Ligne de la clé racine `models:`, avec sa forme vide et un commentaire de fin
# éventuel. Non indentée : c'est une clé de premier niveau.
_MODELS_KEY_RE = re.compile(r"^models:[ \t]*(\[[ \t]*\])?[ \t]*(?P<comment>#.*)?$")


class IntegrityError(Exception):
    """Levée quand la vérification d'intégrité (SHA-256) d'un GGUF échoue."""


class RegistryWriteRefused(ValueError):
    """
    L'écriture de `models.yaml` est refusée : rien n'a été écrit (COR-020).

    Hérite de `ValueError` **à dessein** : `admin.py` traduit déjà les `ValueError`
    des mutations de registre en HTTP 422 avec le message. Un refus est
    exploitable par un opérateur — « la mise en page de votre fichier empêche une
    modification sûre » — et doit lui parvenir, pas se perdre dans une 500 muette.
    """


class ModelPathError(ValueError):
    """
    Un chemin d'artefact (`path`, `mmproj_path`, `speculative.draft_path`) est
    refusé par la validation du registre.

    `str(exc)` garde le diagnostic complet — chemin demandé, répertoires
    autorisés — destiné au journal et à l'opérateur de la machine qui valide.
    `public_message` dit la même règle sans aucun chemin : c'est lui que le
    node-agent renvoie en HTTP, pour que son arborescence ne remonte pas
    jusqu'aux routes admin de l'orchestrateur (SEC-020).

    Hérite de `ValueError` : tous les appelants qui traduisent déjà les
    `ValueError` du registre (admin, chargement YAML) restent inchangés.
    """

    def __init__(self, message: str, *, public_message: str) -> None:
        super().__init__(message)
        self.public_message = public_message

# Types valides pour la quantisation du KV cache
_CACHE_TYPES = {"f16", "bf16", "q8_0", "q5_0", "q4_0"}

# Formats de raisonnement supportés par llama-server (--reasoning-format)
_REASONING_FORMATS = {"auto", "deepseek", "none"}

# Borne haute de cache_ram_mib : 1 Tio, très au-delà de toute RAM hôte réaliste.
# Elle refuse une faute d'unité (octets pris pour des Mio) sans brider personne.
CACHE_RAM_MIB_MAX = 1024 * 1024

# Types de speculative decoding supportés :
#   - mtp          : Multi-Token Prediction (tête intégrée au GGUF, 0 VRAM en plus)
#   - draft        : modèle draft séparé (--spec-type draft-simple --spec-draft-model)
#   - eagle3       : tête EAGLE-3 convertie (--spec-type draft-eagle3 --spec-draft-model)
#   - dflash / dflash2 : tête DFlash / DFlash 2 convertie (--spec-type draft-dflash[2] --spec-draft-model)
#   - ngram-simple / ngram-cache / ngram-mod : prédiction par n-grammes (0 VRAM)
# eagle3, dflash et dflash2 suivent le tag épinglé ; mtp accepte aussi un fichier
# compagnon optionnel (ex. NemoChonk : --spec-type draft-mtp --spec-draft-model).
_SPEC_TYPES = {
    "mtp", "draft", "eagle3", "dflash", "dflash2",
    "ngram-simple", "ngram-cache", "ngram-mod",
}
_NGRAM_SPEC_TYPES = {"ngram-simple", "ngram-cache", "ngram-mod"}
# Types qui exigent un fichier GGUF à part (--spec-draft-model) : chemin obligatoire,
# confiné à ALLOWED_MODEL_DIRS, empreinte SHA-256 attestée.
DRAFT_MODEL_SPEC_TYPES = frozenset({"draft", "eagle3", "dflash", "dflash2"})
# Types dont le fichier draft GGUF est optionnel (MTP embarqué dans le GGUF cible
# ou livré en fichier compagnon comme sur NemoChonk).
OPTIONAL_DRAFT_SPEC_TYPES = frozenset({"mtp"})
DRAFT_CAPABLE_SPEC_TYPES = DRAFT_MODEL_SPEC_TYPES | OPTIONAL_DRAFT_SPEC_TYPES
_DRAFT_TYPES_TEXT = ", ".join(repr(t) for t in sorted(DRAFT_CAPABLE_SPEC_TYPES))
# Valeur de --spec-type de chaque type à fichier draft obligatoire.
_DRAFT_SPEC_TYPE_FLAGS: Mapping[str, str] = MappingProxyType({
    "draft": "draft-simple",
    "eagle3": "draft-eagle3",
    "dflash": "draft-dflash",
    "dflash2": "draft-dflash2",
})

# Réglages qui ont un effet réel sur llama-server, par type (llama.cpp épinglé,
# cf. bootstrap/runtime_pins.py). Les flags --spec-draft-* ne règlent que les
# méthodes à modèle draft (draft, mtp) ; chaque famille n-gramme a ses propres
# flags, et ngram-cache n'en a aucun (draft fixé à 8 tokens côté llama.cpp).
# Un champ hors de cette table doit garder sa valeur par défaut : sinon
# llama-server l'ignorerait en silence et l'opérateur croirait l'avoir réglé.
#
#   type          draft_max            draft_min            ngram_n                    ngram_m
#   mtp / draft   --spec-draft-n-max   --spec-draft-n-min   -                          -
#   eagle3/dflash --spec-draft-n-max   -                     -                          -
#   ngram-simple  -                    -                    --spec-ngram-simple-size-n --spec-ngram-simple-size-m
#   ngram-mod     --spec-ngram-mod-n-max --spec-ngram-mod-n-min --spec-ngram-mod-n-match -
#   ngram-cache   -                    -                    -                          -
SPEC_TUNABLE_FIELDS: Mapping[str, frozenset[str]] = MappingProxyType({
    "mtp": frozenset({
        "draft_max", "draft_min", "draft_p_min",
        "draft_path", "draft_sha256", "draft_gpu_layers",
        "draft_cache_type_k", "draft_cache_type_v",
    }),
    "draft": frozenset({
        "draft_max", "draft_min", "draft_p_min",
        "draft_path", "draft_sha256", "draft_gpu_layers",
        "draft_cache_type_k", "draft_cache_type_v",
    }),
    # docs/speculative.md ne documente pour EAGLE-3 / DFlash / DFlash 2 que le
    # modèle (-md), n-max (borné à la taille de bloc pour DFlash) et les flags
    # généraux du draft ; n-min et p-min n'y sont pas associés : refusés.
    "eagle3": frozenset({
        "draft_max", "draft_path", "draft_sha256", "draft_gpu_layers",
        "draft_cache_type_k", "draft_cache_type_v",
    }),
    "dflash": frozenset({
        "draft_max", "draft_path", "draft_sha256", "draft_gpu_layers",
        "draft_cache_type_k", "draft_cache_type_v",
    }),
    "dflash2": frozenset({
        "draft_max", "draft_path", "draft_sha256", "draft_gpu_layers",
        "draft_cache_type_k", "draft_cache_type_v",
    }),
    "ngram-simple": frozenset({"ngram_n", "ngram_m"}),
    "ngram-mod": frozenset({"draft_max", "draft_min", "ngram_n"}),
    "ngram-cache": frozenset(),
})
SPEC_FIELD_DEFAULTS: Mapping[str, Any] = MappingProxyType({
    "draft_max": 16,
    "draft_min": 0,
    "draft_p_min": 0.0,
    "draft_path": None,
    "draft_sha256": None,
    "draft_gpu_layers": None,
    "draft_cache_type_k": None,
    "draft_cache_type_v": None,
    "ngram_n": None,
    "ngram_m": None,
})
# Bornes imposées par llama-server aux réglages n-grammes (common/arg.cpp).
_NGRAM_LIMIT = 1024


def speculative_inert_fields_error(spec_type: str, values: Mapping[str, Any]) -> str | None:
    """
    Message d'erreur si un réglage speculative est renseigné mais sans effet
    pour ``spec_type`` ; ``None`` si tout est cohérent.

    Source unique partagée par ``SpeculativeParams`` (YAML, node agent) et par
    le schéma admin, pour que les deux chemins refusent exactement la même chose.
    """
    tunable = SPEC_TUNABLE_FIELDS.get(spec_type)
    if tunable is None:
        return None  # type inconnu : signalé par la validation du type
    inert = [
        name
        for name, default in SPEC_FIELD_DEFAULTS.items()
        if name not in tunable and values.get(name, default) != default
    ]
    if not inert:
        return None
    admis = ", ".join(sorted(tunable)) or "aucun"
    return (
        f"speculative.type={spec_type!r} : {', '.join(inert)} sans effet sur "
        f"llama-server pour ce type (laisser la valeur par défaut). "
        f"Réglages admis : {admis}."
    )


def speculative_limits_error(spec_type: str, values: Mapping[str, Any]) -> str | None:
    """Bornes que llama-server impose aux réglages n-grammes (sinon refus au démarrage)."""
    for name in ("ngram_n", "ngram_m"):
        value = values.get(name)
        if value is not None and value > _NGRAM_LIMIT:
            return f"{name} doit être ≤ {_NGRAM_LIMIT}, reçu : {value}"
    if spec_type == "ngram-mod":
        draft_max = values.get("draft_max", SPEC_FIELD_DEFAULTS["draft_max"])
        if draft_max > _NGRAM_LIMIT:
            return (
                f"draft_max doit être ≤ {_NGRAM_LIMIT} pour ngram-mod "
                f"(--spec-ngram-mod-n-max), reçu : {draft_max}"
            )
    return None

# Capacités exposées par le registre public. Une valeur inconnue est presque
# toujours une faute de frappe qui désactive silencieusement un garde-fou
# (notamment ``vision``), donc le YAML et l'API admin partagent cette liste.
MODEL_CAPABILITIES = frozenset({
    "text_generation",
    "streaming",
    "tool_calls",
    "vision",
    "embeddings",
})

# Clés admises dans une entrée de ``models.yaml``. Les clés inconnues sont
# refusées plutôt qu'ignorées : une faute de frappe dans un réglage ne doit pas
# produire une définition apparemment valide avec une valeur par défaut.
_MODEL_ENTRY_KEYS = frozenset({
    "id",
    "path",
    "description",
    "vram_gb",
    "enabled",
    "capabilities",
    "llama_params",
    "mmproj_path",
    "mmproj_sha256",
    "load_timeout_seconds",
    "idle_timeout_seconds",
    "pin_to_node",
    "speculative",
    "sha256",
})

# Clés de `to_dict()` lues par la seule gateway, sans effet sur le processus
# lancé : le placement (`pin_to_node`) et le délai d'inactivité
# (`idle_timeout_seconds`, appliqué par la gateway en cluster, CLU-008).
# Persistées dans le registre, mais jamais envoyées à un node-agent ni hachées
# dans le digest de déploiement (cf. `cluster_manager._runtime_definition`) :
# les changer ne recharge pas une copie en service.
GATEWAY_ONLY_KEYS = frozenset({"pin_to_node", "idle_timeout_seconds"})

# Bornes de `idle_timeout_seconds` (par modèle) : 0 = jamais déchargé pour
# inactivité, sinon 1 s à 24 h. Le plancher suit celui du réglage global
# (IDLE_TIMEOUT_SECONDS ≥ 1) ; la granularité réelle reste l'intervalle du
# moniteur (IDLE_CHECK_INTERVAL_SECONDS).
IDLE_TIMEOUT_MAX_SECONDS = 86_400


# Threads HTTP de llama-server au-delà des slots d'inférence. Son serveur HTTP
# (cpp-httplib) occupe un thread par connexion ouverte, y compris une connexion
# keep-alive au repos, jusqu'à l'expiration de celle-ci. Avec `threads_http`
# ≤ `parallel`, la sonde de santé, la collecte /metrics ou une connexion au
# repos du pool de la gateway suffisaient à faire attendre une requête avant
# même sa lecture, alors qu'un slot était libre. llama.cpp lui-même retient au
# moins `parallel + 2`.
HTTP_THREADS_HEADROOM = 4


def effective_threads_http(params: "LlamaParams") -> int:
    """
    Threads HTTP réellement passés à llama-server : `threads_http`, relevé si
    besoin à `parallel + HTTP_THREADS_HEADROOM`. Un plancher, jamais un
    plafond : une valeur plus haute du registre est conservée telle quelle.
    """
    return max(params.threads_http, params.parallel + HTTP_THREADS_HEADROOM)


def _strict_idle_timeout(model_id: str, value: object) -> int | None:
    """Valide `idle_timeout_seconds` : None, 0 (jamais) ou 1..24 h, entier réel."""
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= IDLE_TIMEOUT_MAX_SECONDS:
        raise ValueError(
            f"[{model_id}] idle_timeout_seconds doit être un entier compris entre 0 "
            f"(jamais déchargé pour inactivité) et {IDLE_TIMEOUT_MAX_SECONDS}, "
            f"reçu : {value!r}"
        )
    return value


def _strict_pin_to_node(model_id: str, value: object) -> str | None:
    """Valide `pin_to_node` : None ou un id de nœud (même grammaire que nodes.yaml)."""
    if value is None:
        return None
    if not isinstance(value, str) or not _MODEL_ID_RE.match(value):
        raise ValueError(
            f"[{model_id}] pin_to_node doit être un id de nœud (minuscules, chiffres, "
            f"tirets, points, underscores ; 63 caractères max), reçu : {value!r}"
        )
    return value


def _strict_sha256(model_id: str, field_name: str, value: object) -> str | None:
    """Valide une empreinte déclarée sans convertir les types YAML."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"[{model_id}] {field_name} doit être une chaîne de 64 caractères "
            f"hexadécimaux, reçu : {value!r}"
        )
    normalized = value.strip()
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError(
            f"[{model_id}] {field_name} invalide : {value!r}. "
            "Attendu : 64 caractères hexadécimaux."
        )
    return normalized.lower()


@dataclass
class LlamaParams:
    """Paramètres de lancement llama-server, configurables par modèle."""
    n_gpu_layers: int = 999
    ctx_size: int = 32768
    parallel: int = 4
    batch_size: int = 4096
    ubatch_size: int = 512
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    flash_attn: bool = True
    threads: int = 8
    threads_http: int = 4
    # Déporte les experts FFN des modèles MoE sur CPU (ex: MiniMax M2.7).
    # Les couches attention restent sur GPU. Sans ce flag, un MoE massif
    # ne tient pas en VRAM — llama-server échoue à charger.
    cpu_moe: bool = False
    # Offload granulaire des experts MoE sur CPU (--n-cpu-moe N) : llama-server
    # garde sur CPU les poids d'experts des N PREMIÈRES couches, le reste sur GPU.
    # Mutuellement exclusif avec cpu_moe=True.
    n_cpu_moe: int | None = None
    # Partage dynamique du KV cache entre les slots (--kv-unified) : évite de
    # figer ctx_size / parallel par requête quand un seul utilisateur est actif.
    kv_unified: bool = False
    # Force le moteur Jinja de templates (--jinja), requis pour un tool calling
    # fiable. Jinja est déjà ACTIF par défaut dans le llama-server épinglé :
    # False laisse ce défaut, il ne désactive rien.
    jinja: bool = False
    # Format d'extraction du raisonnement (--reasoning-format auto|deepseek|none).
    reasoning_format: str | None = None
    # Seuil de similarité pour réutiliser un slot de prompt cache
    # (--slot-prompt-similarity, entre 0.0 et 1.0). Utile pour les agents.
    slot_prompt_similarity: float | None = None
    # Plafond du prompt cache hôte, en Mio (--cache-ram). None laisse le défaut
    # de llama-server (8192 Mio par instance, cf. advisor.memory) ; -1 = sans
    # limite, 0 = désactivé. C'est de la RAM hôte, non comptée dans vram_gb.
    cache_ram_mib: int | None = None
    # Charge le modèle sans mmap (--load-mode none ; l'ancien --no-mmap n'existe
    # plus) : parfois utile sur mémoire unifiée ou stockage lent pour éviter les
    # fautes de page pendant la génération.
    no_mmap: bool = False
    # Défauts de sampling optionnels au niveau modèle (appliqués si le client
    # n'en précise pas dans sa requête OpenAI).
    temp: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "n_gpu_layers",
            "ctx_size",
            "parallel",
            "batch_size",
            "ubatch_size",
            "threads",
            "threads_http",
        ):
            value = getattr(self, field_name)
            if type(value) is not int:
                raise ValueError(
                    f"{field_name} doit être un entier YAML réel, reçu : {value!r}"
                )
        for field_name in ("cache_type_k", "cache_type_v"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise ValueError(
                    f"{field_name} doit être une chaîne, reçu : {value!r}"
                )
        for field_name in ("flash_attn", "cpu_moe", "kv_unified", "jinja", "no_mmap"):
            value = getattr(self, field_name)
            if type(value) is not bool:
                raise ValueError(
                    f"{field_name} doit être un booléen YAML réel, reçu : {value!r}"
                )
        if self.n_cpu_moe is not None:
            if type(self.n_cpu_moe) is not int:
                raise ValueError(
                    f"n_cpu_moe doit être un entier YAML réel, reçu : {self.n_cpu_moe!r}"
                )
            if self.n_cpu_moe < 1:
                raise ValueError(f"n_cpu_moe doit être ≥ 1, reçu : {self.n_cpu_moe}")
            if self.cpu_moe:
                raise ValueError(
                    "cpu_moe et n_cpu_moe sont mutuellement exclusifs : choisissez soit "
                    "cpu_moe=true (tous les experts sur CPU), soit n_cpu_moe=N."
                )
        if self.reasoning_format is not None:
            if not isinstance(self.reasoning_format, str):
                raise ValueError(
                    f"reasoning_format doit être une chaîne, reçu : {self.reasoning_format!r}"
                )
            if self.reasoning_format not in _REASONING_FORMATS:
                raise ValueError(
                    f"reasoning_format invalide : {self.reasoning_format!r}. "
                    f"Valeurs : {sorted(_REASONING_FORMATS)}"
                )
        if self.slot_prompt_similarity is not None:
            if (
                isinstance(self.slot_prompt_similarity, bool)
                or not isinstance(self.slot_prompt_similarity, (int, float))
                or not math.isfinite(float(self.slot_prompt_similarity))
            ):
                raise ValueError(
                    "slot_prompt_similarity doit être un nombre fini, reçu : "
                    f"{self.slot_prompt_similarity!r}"
                )
            if not (0.0 <= float(self.slot_prompt_similarity) <= 1.0):
                raise ValueError(
                    "slot_prompt_similarity doit être dans [0, 1], reçu : "
                    f"{self.slot_prompt_similarity}"
                )
            self.slot_prompt_similarity = float(self.slot_prompt_similarity)
        if self.cache_ram_mib is not None:
            if type(self.cache_ram_mib) is not int:
                raise ValueError(
                    f"cache_ram_mib doit être un entier YAML réel, reçu : {self.cache_ram_mib!r}"
                )
            if not (-1 <= self.cache_ram_mib <= CACHE_RAM_MIB_MAX):
                raise ValueError(
                    f"cache_ram_mib doit être dans [-1, {CACHE_RAM_MIB_MAX}] "
                    f"(-1 = sans limite, 0 = désactivé), reçu : {self.cache_ram_mib}"
                )
        if self.temp is not None:
            if (
                isinstance(self.temp, bool)
                or not isinstance(self.temp, (int, float))
                or not math.isfinite(float(self.temp))
            ):
                raise ValueError(f"temp doit être un nombre fini, reçu : {self.temp!r}")
            if float(self.temp) < 0.0:
                raise ValueError(f"temp doit être ≥ 0, reçu : {self.temp}")
            self.temp = float(self.temp)
        if self.top_p is not None:
            if (
                isinstance(self.top_p, bool)
                or not isinstance(self.top_p, (int, float))
                or not math.isfinite(float(self.top_p))
            ):
                raise ValueError(f"top_p doit être un nombre fini, reçu : {self.top_p!r}")
            if not (0.0 < float(self.top_p) <= 1.0):
                raise ValueError(f"top_p doit être dans (0, 1], reçu : {self.top_p}")
            self.top_p = float(self.top_p)
        if self.top_k is not None:
            if type(self.top_k) is not int:
                raise ValueError(f"top_k doit être un entier YAML réel, reçu : {self.top_k!r}")
            if self.top_k < 0:
                raise ValueError(f"top_k doit être ≥ 0, reçu : {self.top_k}")
        if self.min_p is not None:
            if (
                isinstance(self.min_p, bool)
                or not isinstance(self.min_p, (int, float))
                or not math.isfinite(float(self.min_p))
            ):
                raise ValueError(f"min_p doit être un nombre fini, reçu : {self.min_p!r}")
            if not (0.0 <= float(self.min_p) <= 1.0):
                raise ValueError(f"min_p doit être dans [0, 1], reçu : {self.min_p}")
            self.min_p = float(self.min_p)
        if self.presence_penalty is not None:
            if (
                isinstance(self.presence_penalty, bool)
                or not isinstance(self.presence_penalty, (int, float))
                or not math.isfinite(float(self.presence_penalty))
            ):
                raise ValueError(
                    f"presence_penalty doit être un nombre fini, reçu : {self.presence_penalty!r}"
                )
            if not (-2.0 <= float(self.presence_penalty) <= 2.0):
                raise ValueError(
                    f"presence_penalty doit être dans [-2, 2], reçu : {self.presence_penalty}"
                )
            self.presence_penalty = float(self.presence_penalty)
        if self.ubatch_size > self.batch_size:
            raise ValueError(
                f"ubatch_size ({self.ubatch_size}) doit être ≤ batch_size ({self.batch_size})"
            )
        if self.cache_type_k not in _CACHE_TYPES:
            raise ValueError(f"cache_type_k invalide : {self.cache_type_k!r}. Valeurs : {_CACHE_TYPES}")
        if self.cache_type_v not in _CACHE_TYPES:
            raise ValueError(f"cache_type_v invalide : {self.cache_type_v!r}. Valeurs : {_CACHE_TYPES}")
        if self.n_gpu_layers < 0:
            raise ValueError(f"n_gpu_layers doit être ≥ 0, reçu : {self.n_gpu_layers}")
        if self.ctx_size < 512:
            raise ValueError(f"ctx_size doit être ≥ 512, reçu : {self.ctx_size}")
        if self.parallel < 1:
            raise ValueError(f"parallel doit être ≥ 1, reçu : {self.parallel}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size doit être ≥ 1, reçu : {self.batch_size}")
        if self.ubatch_size < 1:
            raise ValueError(f"ubatch_size doit être ≥ 1, reçu : {self.ubatch_size}")
        if self.threads < 1:
            raise ValueError(f"threads doit être ≥ 1, reçu : {self.threads}")
        if self.threads_http < 1:
            raise ValueError(f"threads_http doit être ≥ 1, reçu : {self.threads_http}")


@dataclass
class SpeculativeParams:
    """
    Paramètres de speculative decoding supportés par llama-server :

    - ``mtp`` : tête Multi-Token Prediction intégrée au GGUF (0 VRAM additionnelle).
    - ``draft`` : modèle draft GGUF séparé (``--spec-draft-model``), validé
      contre ``ALLOWED_MODEL_DIRS`` et attesté par ``draft_sha256`` s'il est fourni.
    - ``ngram-simple`` / ``ngram-cache`` / ``ngram-mod`` : prédiction par n-grammes
      sur le contexte/cache (0 VRAM additionnelle, très efficace sur code et RAG).

    Chaque type n'accepte que les réglages qui ont un effet (cf.
    ``SPEC_TUNABLE_FIELDS``) ; ``build_llama_cmd`` les traduit en flags.
    """
    type: str = "mtp"
    draft_max: int = 16       # tokens draftés max (mtp/draft, ngram-mod)
    draft_min: int = 0        # tokens draftés min (mtp/draft, ngram-mod)
    draft_p_min: float = 0.0  # proba min greedy (mtp/draft uniquement)
    draft_path: Path | None = None
    draft_sha256: str | None = None
    draft_gpu_layers: int | None = None
    # Type du cache KV du draft (--spec-draft-type-k/-v). llama.cpp le laisse en
    # f16 quel que soit le cache de la cible, pour un contexte aussi long.
    draft_cache_type_k: str | None = None
    draft_cache_type_v: str | None = None
    ngram_n: int | None = None  # longueur du n-gramme cherché (ngram-simple, ngram-mod)
    ngram_m: int | None = None  # longueur du m-gramme drafté (ngram-simple)

    def __post_init__(self) -> None:
        if not isinstance(self.type, str):
            raise ValueError(f"type doit être une chaîne, reçu : {self.type!r}")
        if type(self.draft_max) is not int:
            raise ValueError(
                f"draft_max doit être un entier YAML réel, reçu : {self.draft_max!r}"
            )
        if type(self.draft_min) is not int:
            raise ValueError(
                f"draft_min doit être un entier YAML réel, reçu : {self.draft_min!r}"
            )
        if (
            isinstance(self.draft_p_min, bool)
            or not isinstance(self.draft_p_min, (int, float))
        ):
            raise ValueError(
                f"draft_p_min doit être un nombre YAML réel, reçu : {self.draft_p_min!r}"
            )
        if not math.isfinite(float(self.draft_p_min)):
            raise ValueError(
                f"draft_p_min doit être un nombre fini, reçu : {self.draft_p_min!r}"
            )
        if self.type not in _SPEC_TYPES:
            raise ValueError(
                f"type de speculative invalide : {self.type!r}. Valeurs : {sorted(_SPEC_TYPES)}"
            )
        if self.draft_max < 1:
            raise ValueError(f"draft_max doit être ≥ 1, reçu : {self.draft_max}")
        if self.draft_min < 0:
            raise ValueError(f"draft_min doit être ≥ 0, reçu : {self.draft_min}")
        if self.draft_min > self.draft_max:
            raise ValueError(
                f"draft_min ({self.draft_min}) doit être ≤ draft_max ({self.draft_max})"
            )
        if not (0.0 <= self.draft_p_min <= 1.0):
            raise ValueError(f"draft_p_min doit être dans [0, 1], reçu : {self.draft_p_min}")

        if self.type in DRAFT_MODEL_SPEC_TYPES:
            if self.draft_path is None:
                raise ValueError(
                    f"draft_path est obligatoire quand speculative.type={self.type!r}"
                )
        elif self.type not in OPTIONAL_DRAFT_SPEC_TYPES:
            if self.draft_path is not None:
                raise ValueError(
                    f"draft_path n'est admis que pour speculative.type in {_DRAFT_TYPES_TEXT} "
                    f"(reçu type={self.type!r})"
                )
            if self.draft_sha256 is not None:
                raise ValueError(
                    f"draft_sha256 n'est admis que pour speculative.type in {_DRAFT_TYPES_TEXT} "
                    f"(reçu type={self.type!r})"
                )
            if self.draft_gpu_layers is not None:
                raise ValueError(
                    f"draft_gpu_layers n'est admis que pour speculative.type in {_DRAFT_TYPES_TEXT} "
                    f"(reçu type={self.type!r})"
                )

        if self.draft_path is not None:
            if isinstance(self.draft_path, str):
                self.draft_path = Path(self.draft_path)
            elif not isinstance(self.draft_path, Path):
                raise ValueError(f"draft_path invalide : {self.draft_path!r}")
            if self.draft_sha256 is not None:
                self.draft_sha256 = _strict_sha256(
                    "speculative", "draft_sha256", self.draft_sha256
                )
            if self.draft_gpu_layers is not None:
                if type(self.draft_gpu_layers) is not int:
                    raise ValueError(
                        f"draft_gpu_layers doit être un entier réel, reçu : {self.draft_gpu_layers!r}"
                    )
                if self.draft_gpu_layers < 0:
                    raise ValueError(
                        f"draft_gpu_layers doit être ≥ 0, reçu : {self.draft_gpu_layers}"
                    )
        elif self.type in OPTIONAL_DRAFT_SPEC_TYPES:
            # MTP intégré (sans fichier compagnon) : les réglages du fichier
            # draft n'ont aucun effet sur llama-server et sont refusés.
            orphans = [
                name for name in (
                    "draft_sha256", "draft_gpu_layers",
                    "draft_cache_type_k", "draft_cache_type_v",
                )
                if getattr(self, name) is not None
            ]
            if orphans:
                raise ValueError(
                    f"speculative.type={self.type!r} sans draft_path : "
                    f"{', '.join(orphans)} requièrent draft_path."
                )
        for name in ("draft_cache_type_k", "draft_cache_type_v"):
            value = getattr(self, name)
            if value is not None and value not in _CACHE_TYPES:
                raise ValueError(f"{name} invalide : {value!r}. Valeurs : {sorted(_CACHE_TYPES)}")

        if self.type in _NGRAM_SPEC_TYPES:
            for name in ("ngram_n", "ngram_m"):
                val = getattr(self, name)
                if val is not None:
                    if type(val) is not int:
                        raise ValueError(f"{name} doit être un entier réel, reçu : {val!r}")
                    if val < 1:
                        raise ValueError(f"{name} doit être ≥ 1, reçu : {val}")
        else:
            if self.ngram_n is not None or self.ngram_m is not None:
                raise ValueError(
                    f"ngram_n/ngram_m ne sont admis que pour un type ngram-* (reçu type={self.type!r})"
                )

        values = {name: getattr(self, name) for name in SPEC_FIELD_DEFAULTS}
        for error in (
            speculative_limits_error(self.type, values),
            speculative_inert_fields_error(self.type, values),
        ):
            if error is not None:
                raise ValueError(error)


def _speculative_args(s: SpeculativeParams) -> list[str]:
    """
    Traduit un bloc speculative en flags llama-server (llama.cpp épinglé).

    Les flags historiques --draft-max/--draft-min et --spec-ngram-size-n/-m ont
    été retirés de llama.cpp : les passer fait échouer le démarrage. Le test
    ``test_llama_server_flags_pinned`` vérifie chaque flag émis contre la
    sortie ``--help`` du binaire épinglé.
    """
    if s.type == "mtp":
        # --spec-type draft-mtp active la tête MTP, intégrée au GGUF ou livrée
        # en fichier compagnon (--spec-draft-model, ex. NemoChonk).
        args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(s.draft_max)]
        if s.draft_path is not None:
            ngl = 999 if s.draft_gpu_layers is None else s.draft_gpu_layers
            args += ["--spec-draft-model", str(s.draft_path), "--spec-draft-ngl", str(ngl)]
        if s.draft_min:
            args += ["--spec-draft-n-min", str(s.draft_min)]
        if s.draft_p_min:
            args += ["--spec-draft-p-min", str(s.draft_p_min)]
        if s.draft_path is not None:
            if s.draft_cache_type_k is not None:
                args += ["--spec-draft-type-k", s.draft_cache_type_k]
            if s.draft_cache_type_v is not None:
                args += ["--spec-draft-type-v", s.draft_cache_type_v]
        return args
    if s.type in DRAFT_MODEL_SPEC_TYPES:
        # --spec-type est indispensable : sans lui, llama-server charge le
        # modèle draft mais ne drafte jamais (aucun gain, VRAM perdue).
        ngl = 999 if s.draft_gpu_layers is None else s.draft_gpu_layers
        args = [
            "--spec-type", _DRAFT_SPEC_TYPE_FLAGS[s.type],
            "--spec-draft-model", str(s.draft_path),
            "--spec-draft-n-max", str(s.draft_max),
            "--spec-draft-ngl", str(ngl),
        ]
        if s.draft_min:
            args += ["--spec-draft-n-min", str(s.draft_min)]
        if s.draft_p_min:
            args += ["--spec-draft-p-min", str(s.draft_p_min)]
        if s.draft_cache_type_k is not None:
            args += ["--spec-draft-type-k", s.draft_cache_type_k]
        if s.draft_cache_type_v is not None:
            args += ["--spec-draft-type-v", s.draft_cache_type_v]
        return args
    if s.type == "ngram-simple":
        args = ["--spec-type", "ngram-simple"]
        if s.ngram_n is not None:
            args += ["--spec-ngram-simple-size-n", str(s.ngram_n)]
        if s.ngram_m is not None:
            args += ["--spec-ngram-simple-size-m", str(s.ngram_m)]
        return args
    if s.type == "ngram-mod":
        # n-min et n-max toujours passés ensemble : le défaut llama.cpp de
        # n-min (48) dépasserait un n-max plus petit et bloquerait tout draft.
        args = [
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-max", str(s.draft_max),
            "--spec-ngram-mod-n-min", str(s.draft_min),
        ]
        if s.ngram_n is not None:
            args += ["--spec-ngram-mod-n-match", str(s.ngram_n)]
        return args
    if s.type == "ngram-cache":
        return ["--spec-type", "ngram-cache"]
    raise ValueError(f"type de speculative non géré : {s.type!r}")


def _verify_file_integrity(
    model_id: str,
    path: Path,
    declared: str,
    artifact_label: str,
) -> None:
    """Vérifie une empreinte SHA-256 de façon synchrone, hors event loop."""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(_HASH_CHUNK_SIZE), b""):
                digest.update(chunk)
    except FileNotFoundError as exc:
        raise IntegrityError(
            f"[{model_id}] Fichier {artifact_label} introuvable pour "
            f"vérification d'intégrité : {path}"
        ) from exc
    except OSError as exc:
        raise IntegrityError(
            f"[{model_id}] Lecture impossible du fichier {artifact_label} "
            f"pour vérification d'intégrité : {exc}"
        ) from exc

    actual = digest.hexdigest()
    if actual.lower() != declared.lower():
        raise IntegrityError(
            f"[{model_id}] Empreinte SHA-256 non conforme pour {path} : "
            f"attendu {declared.lower()}, obtenu {actual}. "
            f"Fichier {artifact_label} potentiellement corrompu ou substitué."
        )


@dataclass
class ModelDefinition:
    """
    Définition complète d'un modèle enregistré dans le registre.
    Immuable après création — toute modification passe par ModelRegistry.
    """
    id: str
    path: Path
    description: str
    vram_gb: float
    enabled: bool
    capabilities: list[str]
    llama_params: LlamaParams
    # Chemin vers le projector multimodal (requis pour la capability 'vision').
    # Sans ce fichier, llama-server retourne 500 sur toute requête avec image.
    mmproj_path: Path | None = None
    # Timeout de chargement spécifique au modèle (secondes).
    # Surcharge settings.model_load_timeout_seconds si défini.
    # Utile pour les modèles massifs (ex: MiniMax M2.7 — 248 GB, ~10 min).
    load_timeout_seconds: int | None = None
    # Inactivité avant déchargement (secondes), propre au modèle. None = réglage
    # global IDLE_TIMEOUT_SECONDS ; 0 = jamais déchargé pour inactivité (l'éviction
    # LRU, elle, s'applique toujours). Local : lu au chargement, un changement
    # vaut dès le prochain chargement. Cluster : appliqué par la gateway, qui
    # relit le registre à chaque tour (CLU-008) ; jamais envoyé à l'agent ni
    # haché dans le digest (GATEWAY_ONLY_KEYS).
    idle_timeout_seconds: int | None = None
    # Cluster : id du nœud qui doit héberger le modèle (nodes.yaml). Nœud
    # inconnu, hors ligne ou en drain ⇒ refus immédiat, jamais de repli
    # ailleurs. Métadonnée de placement, hors du digest de déploiement.
    # Ignoré en mode local.
    pin_to_node: str | None = None
    # Speculative decoding MTP (tête intégrée au GGUF). None = désactivé.
    # N'ajoute pas de VRAM (pas de modèle draft séparé) — vram_gb inchangé.
    speculative: SpeculativeParams | None = None
    # Empreinte SHA-256 attendue du fichier GGUF (opt-in). None = pas de
    # vérification d'intégrité. Sert de garde-fou supply-chain contre un GGUF
    # substitué ou corrompu (overflows de parsing GGUF → RCE). Vérifié hors du
    # chemin de construction de commande (I/O coûteuse).
    sha256: str | None = None
    # Empreinte du projecteur multimodal. Obligatoire avec la capability
    # ``vision`` afin que les deux artefacts servant l'inférence soient
    # attestables avant le lancement de llama-server.
    mmproj_sha256: str | None = None

    def verify_integrity(self) -> bool:
        """
        Vérifie que le SHA-256 du fichier GGUF correspond à `self.sha256`.

        No-op si `sha256` n'est pas déclaré (retourne True). Sinon calcule le
        hash par blocs de 1 Mo. Lève IntegrityError si le fichier est absent ou
        si l'empreinte ne correspond pas. Cette méthode synchrone est réservée
        aux outils hors event loop, notamment ``doctor`` ; le runtime utilise
        ``integrity.attest_gguf``. Une requête qui déclenche un chargement à
        froid peut attendre cette attestation, tandis qu'un modèle déjà READY
        ne la recalcule pas.
        """
        if self.sha256 is not None:
            _verify_file_integrity(self.id, self.path, self.sha256, "GGUF")

        if "vision" in self.capabilities:
            if self.mmproj_path is None or self.mmproj_sha256 is None:
                raise IntegrityError(
                    f"[{self.id}] Projecteur multimodal (mmproj) incomplet : "
                    "chemin et empreinte SHA-256 requis pour la capability vision."
                )
            _verify_file_integrity(
                self.id,
                self.mmproj_path,
                self.mmproj_sha256,
                "projecteur multimodal (mmproj)",
            )
        if (
            self.speculative is not None
            and self.speculative.type in DRAFT_CAPABLE_SPEC_TYPES
            and self.speculative.draft_path is not None
            and self.speculative.draft_sha256 is not None
        ):
            _verify_file_integrity(
                self.id,
                self.speculative.draft_path,
                self.speculative.draft_sha256,
                "modèle draft (speculative)",
            )
        return True

    def build_llama_cmd(
        self,
        binary: Path,
        host: str,
        port: int,
        log_path: Path,
    ) -> list[str]:
        """
        Construit la liste d'arguments pour lancer llama-server.

        La clé interne n'apparaît volontairement PAS ici : elle est transmise
        via la variable d'environnement LLAMA_API_KEY (cf. ServerManager).
        Les arguments de commande sont visibles via ps/procfs et dans les logs.
        """
        # Durcissement sécurité : `--context-shift` est délibérément ABSENT.
        # C'est le vecteur de la CVE `n_discard` (écriture hors-bornes non
        # authentifiée, GHSA-8947-pfff-2f3c). Ne PAS l'activer. Sans lui,
        # llama-server retourne une erreur propre au lieu de décaler le contexte
        # quand la fenêtre est pleine.
        p = self.llama_params
        cmd = [
            str(binary),
            "--model", str(self.path),
            # Le backend répond sous l'identifiant public : le proxy relaie alors
            # ses réponses telles quelles, sans réécrire le champ `model`.
            "--alias", self.id,
            "--host", host,
            "--port", str(port),
            "-ngl", str(p.n_gpu_layers),
            "-c", str(p.ctx_size),
            "--parallel", str(p.parallel),
            "-b", str(p.batch_size),
            "-ub", str(p.ubatch_size),
            "-ctk", p.cache_type_k,
            "-ctv", p.cache_type_v,
            "-t", str(p.threads),
            "--threads-http", str(effective_threads_http(p)),
            "--cont-batching",
            "--cache-prompt",
            "--metrics",
            # Niveau 4 (trace/info llama) : depuis llama.cpp b13468+, le défaut
            # (3) masque `load_tensors:`, `llama_kv_cache:`, `sched_reserve:` et
            # prive `LoadReportParser` des mesures mémoire réelles ; le niveau 4
            # les rétablit sans jamais journaliser les prompts.
            "-lv", "4",
            "--log-file", str(log_path),
        ]
        if p.flash_attn:
            cmd += ["-fa", "on"]
        if p.kv_unified:
            cmd += ["--kv-unified"]
        if p.jinja:
            cmd += ["--jinja"]
        if p.reasoning_format is not None:
            cmd += ["--reasoning-format", p.reasoning_format]
        if p.slot_prompt_similarity is not None:
            cmd += ["--slot-prompt-similarity", str(p.slot_prompt_similarity)]
        if p.cache_ram_mib is not None:
            cmd += ["--cache-ram", str(p.cache_ram_mib)]
        if p.cpu_moe:
            cmd += ["--cpu-moe"]
        elif p.n_cpu_moe is not None:
            cmd += ["--n-cpu-moe", str(p.n_cpu_moe)]
        if p.no_mmap:
            # --no-mmap a été retiré de llama.cpp : le mode « none » charge le
            # modèle par lecture classique, sans mmap.
            cmd += ["--load-mode", "none"]
        if p.temp is not None:
            cmd += ["--temp", str(p.temp)]
        if p.top_p is not None:
            cmd += ["--top-p", str(p.top_p)]
        if p.top_k is not None:
            cmd += ["--top-k", str(p.top_k)]
        if p.min_p is not None:
            cmd += ["--min-p", str(p.min_p)]
        if p.presence_penalty is not None:
            cmd += ["--presence-penalty", str(p.presence_penalty)]
        if self.mmproj_path is not None and "vision" in self.capabilities:
            cmd += ["--mmproj", str(self.mmproj_path)]
        if self.speculative is not None:
            cmd += _speculative_args(self.speculative)
        return cmd

    def to_dict(self) -> dict:
        """Sérialise vers le format YAML."""
        p = self.llama_params
        llama_dict: dict = {
            "n_gpu_layers": p.n_gpu_layers,
            "ctx_size": p.ctx_size,
            "parallel": p.parallel,
            "batch_size": p.batch_size,
            "ubatch_size": p.ubatch_size,
            "cache_type_k": p.cache_type_k,
            "cache_type_v": p.cache_type_v,
            "flash_attn": p.flash_attn,
            "threads": p.threads,
            "threads_http": p.threads_http,
        }
        if p.cpu_moe:
            llama_dict["cpu_moe"] = True
        if p.n_cpu_moe is not None:
            llama_dict["n_cpu_moe"] = p.n_cpu_moe
        if p.kv_unified:
            llama_dict["kv_unified"] = True
        if p.jinja:
            llama_dict["jinja"] = True
        if p.reasoning_format is not None:
            llama_dict["reasoning_format"] = p.reasoning_format
        if p.slot_prompt_similarity is not None:
            llama_dict["slot_prompt_similarity"] = p.slot_prompt_similarity
        if p.cache_ram_mib is not None:
            llama_dict["cache_ram_mib"] = p.cache_ram_mib
        if p.no_mmap:
            llama_dict["no_mmap"] = True
        if p.temp is not None:
            llama_dict["temp"] = p.temp
        if p.top_p is not None:
            llama_dict["top_p"] = p.top_p
        if p.top_k is not None:
            llama_dict["top_k"] = p.top_k
        if p.min_p is not None:
            llama_dict["min_p"] = p.min_p
        if p.presence_penalty is not None:
            llama_dict["presence_penalty"] = p.presence_penalty

        d: dict = {
            "id": self.id,
            "path": str(self.path),
            "description": self.description,
            "vram_gb": self.vram_gb,
            "enabled": self.enabled,
            "capabilities": list(self.capabilities),
            "llama_params": llama_dict,
        }
        if self.mmproj_path is not None:
            d["mmproj_path"] = str(self.mmproj_path)
        if self.load_timeout_seconds is not None:
            d["load_timeout_seconds"] = self.load_timeout_seconds
        if self.idle_timeout_seconds is not None:
            d["idle_timeout_seconds"] = self.idle_timeout_seconds
        if self.pin_to_node is not None:
            d["pin_to_node"] = self.pin_to_node
        if self.sha256 is not None:
            d["sha256"] = self.sha256
        if self.mmproj_sha256 is not None:
            d["mmproj_sha256"] = self.mmproj_sha256
        if self.speculative is not None:
            s = self.speculative
            spec_dict: dict[str, Any] = {
                "type": s.type,
                "draft_max": s.draft_max,
                "draft_min": s.draft_min,
                "draft_p_min": s.draft_p_min,
            }
            if s.draft_path is not None:
                spec_dict["draft_path"] = str(s.draft_path)
            if s.draft_sha256 is not None:
                spec_dict["draft_sha256"] = s.draft_sha256
            if s.draft_gpu_layers is not None:
                spec_dict["draft_gpu_layers"] = s.draft_gpu_layers
            for name in ("draft_cache_type_k", "draft_cache_type_v"):
                if getattr(s, name) is not None:
                    spec_dict[name] = getattr(s, name)
            if s.ngram_n is not None:
                spec_dict["ngram_n"] = s.ngram_n
            if s.ngram_m is not None:
                spec_dict["ngram_m"] = s.ngram_m
            d["speculative"] = spec_dict
        return d


@dataclass(frozen=True)
class RegistrySnapshot:
    """Instantané validé issu d'une lecture unique de ``models.yaml``."""

    path: Path
    sha256: str
    models: tuple[ModelDefinition, ...]

    def get(self, model_id: str) -> ModelDefinition | None:
        return next((model for model in self.models if model.id == model_id), None)

    def by_id(self) -> Mapping[str, ModelDefinition]:
        return MappingProxyType({model.id: model for model in self.models})


class ModelRegistry:
    """
    Registre des modèles disponibles sur la gateway.

    - Source de vérité : fichier YAML (models.yaml)
    - Chargé au démarrage, modifiable via l'API admin
    - Toute écriture est atomique (write tmp → rename)
    """

    def __init__(self, config_path: Path, allowed_model_dirs: list[str] | None = None) -> None:
        self._path = config_path
        # Résolus dès l'init : les chemins de modèles sont comparés après
        # resolve(), les répertoires autorisés doivent l'être aussi (sinon un
        # répertoire autorisé qui est un symlink rejetterait tous les modèles).
        self._allowed_dirs: list[Path] = [
            Path(d).resolve() for d in (allowed_model_dirs or [])
        ]
        self._models: dict[str, ModelDefinition] = {}
        self._load()

    # ── Chargement ────────────────────────────────────────────────────────────

    def _load(self) -> None:
        snapshot = self.read_snapshot()
        self.publish_snapshot(snapshot)
        enabled_count = sum(1 for model in snapshot.models if model.enabled)
        log.info(
            "Registre chargé depuis %s — %d modèle(s), %d activé(s)",
            self._path, len(snapshot.models), enabled_count,
        )

    def read_snapshot(self) -> RegistrySnapshot:
        """Lit, hache et parse les mêmes octets, sans muter la mémoire."""
        if not self._path.exists():
            raise FileNotFoundError(
                f"Fichier de registre des modèles introuvable : {self._path}\n"
                f"Créez ce fichier ou définissez MODELS_CONFIG_PATH dans .env"
            )

        raw = self._path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Encodage UTF-8 invalide dans {self._path} : {exc}") from exc
        data = yaml.safe_load(text)  # safe_load — jamais yaml.load()

        if not isinstance(data, dict) or "models" not in data:
            raise ValueError(f"Format invalide dans {self._path} : clé 'models' manquante")
        unknown_root_keys = sorted(set(data) - {"models"})
        if unknown_root_keys:
            raise ValueError(
                f"Format invalide dans {self._path} : clés racine inconnues : "
                f"{unknown_root_keys}"
            )
        if not isinstance(data["models"], list):
            raise ValueError(
                f"Format invalide dans {self._path} : 'models' doit être une liste"
            )

        models: dict[str, ModelDefinition] = {}
        for entry in data["models"]:
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Format invalide dans {self._path} : chaque modèle doit être un objet"
                )
            model = self._parse_entry(entry)
            if model.id in models:
                raise ValueError(f"ID de modèle dupliqué dans {self._path} : '{model.id}'")
            models[model.id] = model

        return RegistrySnapshot(
            path=self._path.resolve(),
            sha256=hashlib.sha256(raw).hexdigest(),
            models=tuple(models.values()),
        )

    def snapshot_is_current(self, snapshot: RegistrySnapshot) -> bool:
        """Recoupe l'instantané contre les octets actuellement publiés."""
        if snapshot.path != self._path.resolve():
            return False
        try:
            current = hashlib.sha256(self._path.read_bytes()).hexdigest()
        except OSError:
            return False
        return current == snapshot.sha256

    def memory_models(self) -> Mapping[str, ModelDefinition]:
        """Vue en lecture seule de la génération actuellement servie."""
        return MappingProxyType(dict(self._models))

    def publish_snapshot(
        self,
        snapshot: RegistrySnapshot,
        *,
        overrides: Mapping[str, ModelDefinition] | None = None,
    ) -> None:
        """Publie un snapshot en mémoire seulement ; n'écrit jamais le YAML."""
        if snapshot.path != self._path.resolve():
            raise ValueError(
                f"snapshot issu de {snapshot.path}, registre courant {self._path.resolve()}"
            )
        models = {model.id: model for model in snapshot.models}
        for model_id, model in (overrides or {}).items():
            if model_id not in models:
                raise ValueError(f"override inconnu dans le snapshot : '{model_id}'")
            if model.id != model_id:
                raise ValueError(
                    f"override incohérent : clé '{model_id}', modèle '{model.id}'"
                )
            models[model_id] = model
        self._models = models

    def _parse_entry(self, entry: dict) -> ModelDefinition:
        """Parse et valide une entrée du YAML. Lève ValueError si invalide."""
        if not isinstance(entry, dict):
            raise ValueError(
                f"Chaque modèle doit être un objet YAML, reçu : {type(entry).__name__}"
            )
        unknown_keys = sorted(set(entry) - _MODEL_ENTRY_KEYS)
        if unknown_keys:
            raise ValueError(f"Clés de modèle inconnues : {unknown_keys}")

        raw_id = entry.get("id", "")
        if not isinstance(raw_id, str):
            raise ValueError(
                f"L'ID de modèle doit être une chaîne, reçu : {raw_id!r}"
            )
        model_id = raw_id
        self._validate_model_id(model_id)

        raw_path = entry.get("path", "")
        if not isinstance(raw_path, str):
            raise ModelPathError(
                f"[{model_id}] path doit être une chaîne, reçu : {raw_path!r}",
                public_message=f"[{model_id}] path doit être une chaîne",
            )
        path = self._validate_model_path(raw_path, field_name="path", model_id=model_id)

        raw_vram = entry.get("vram_gb", 0)
        if (
            isinstance(raw_vram, bool)
            or not isinstance(raw_vram, (int, float))
            or not math.isfinite(float(raw_vram))
        ):
            raise ValueError(
                f"[{model_id}] vram_gb doit être un nombre fini, reçu : {raw_vram!r}"
            )
        vram_gb = float(raw_vram)
        if vram_gb <= 0:
            raise ValueError(f"[{model_id}] vram_gb doit être > 0, reçu : {vram_gb}")

        llama_raw = entry.get("llama_params", {})
        if not isinstance(llama_raw, dict):
            raise ValueError(
                f"[{model_id}] llama_params doit être un objet YAML, reçu : "
                f"{llama_raw!r}"
            )
        try:
            llama_params = LlamaParams(**llama_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"[{model_id}] llama_params invalide : {exc}") from exc

        raw_capabilities = entry.get("capabilities", ["text_generation"])
        if not isinstance(raw_capabilities, list):
            raise ValueError(
                f"[{model_id}] capabilities doit être une liste, reçu : "
                f"{raw_capabilities!r}"
            )
        if not raw_capabilities:
            raise ValueError(f"[{model_id}] capabilities ne peut pas être vide")
        if any(not isinstance(capability, str) or not capability for capability in raw_capabilities):
            raise ValueError(
                f"[{model_id}] capabilities doit contenir uniquement des chaînes "
                "non vides"
            )
        unknown_capabilities = sorted(set(raw_capabilities) - MODEL_CAPABILITIES)
        if unknown_capabilities:
            raise ValueError(
                f"[{model_id}] capabilities inconnues : {unknown_capabilities}. "
                f"Valeurs admises : {sorted(MODEL_CAPABILITIES)}"
            )
        capabilities = list(raw_capabilities)

        # mmproj_path — obligatoire structurellement si 'vision' est déclaré.
        raw_mmproj = entry.get("mmproj_path")
        mmproj_path: Path | None = None
        if raw_mmproj is not None:
            if not isinstance(raw_mmproj, str):
                raise ModelPathError(
                    f"[{model_id}] mmproj_path doit être une chaîne ou null, "
                    f"reçu : {raw_mmproj!r}",
                    public_message=(
                        f"[{model_id}] mmproj_path doit être une chaîne ou null"
                    ),
                )
            if not raw_mmproj:
                raise ValueError(f"[{model_id}] mmproj_path ne peut pas être vide")
            mmproj_path = self._validate_model_path(
                raw_mmproj, field_name="mmproj_path", model_id=model_id
            )

        mmproj_sha256 = _strict_sha256(
            model_id, "mmproj_sha256", entry.get("mmproj_sha256")
        )
        if "vision" in capabilities:
            if mmproj_path is None:
                raise ValueError(
                    f"[{model_id}] la capability 'vision' exige un projecteur multimodal (mmproj_path)"
                )
            if mmproj_sha256 is None:
                raise ValueError(
                    f"[{model_id}] la capability 'vision' exige un projecteur multimodal (mmproj_sha256)"
                )
        elif mmproj_sha256 is not None and mmproj_path is None:
            raise ValueError(
                f"[{model_id}] mmproj_sha256 ne peut pas être utilisé sans mmproj_path"
            )

        raw_timeout = entry.get("load_timeout_seconds")
        load_timeout_seconds: int | None = None
        if raw_timeout is not None:
            if type(raw_timeout) is not int:
                raise ValueError(
                    f"[{model_id}] load_timeout_seconds doit être un entier YAML réel, "
                    f"reçu : {raw_timeout!r}"
                )
            load_timeout_seconds = raw_timeout
            if load_timeout_seconds < 30:
                raise ValueError(
                    f"[{model_id}] load_timeout_seconds doit être ≥ 30, reçu : {load_timeout_seconds}"
                )

        idle_timeout_seconds = _strict_idle_timeout(
            model_id, entry.get("idle_timeout_seconds")
        )
        pin_to_node = _strict_pin_to_node(model_id, entry.get("pin_to_node"))

        # sha256 — empreinte GGUF optionnelle (opt-in supply-chain). Si présente,
        # doit être 64 caractères hexadécimaux. Normalisée en minuscules.
        sha256 = _strict_sha256(model_id, "sha256", entry.get("sha256"))

        # speculative — bloc optionnel (mtp, draft, ngram-*). Absent = comportement inchangé.
        spec_raw = entry.get("speculative")
        speculative = self._parse_speculative(model_id, spec_raw)

        enabled = entry.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError(
                f"[{model_id}] enabled doit être un booléen YAML réel "
                f"(true ou false non quoté), reçu : {enabled!r}"
            )

        description = entry.get("description", "")
        if not isinstance(description, str):
            raise ValueError(
                f"[{model_id}] description doit être une chaîne, reçu : {description!r}"
            )
        if len(description) > 200:
            raise ValueError(
                f"[{model_id}] description ne peut pas dépasser 200 caractères, "
                f"reçu : {len(description)}"
            )

        return ModelDefinition(
            id=model_id,
            path=path,
            description=description,
            vram_gb=vram_gb,
            enabled=enabled,
            capabilities=capabilities,
            llama_params=llama_params,
            mmproj_path=mmproj_path,
            load_timeout_seconds=load_timeout_seconds,
            idle_timeout_seconds=idle_timeout_seconds,
            pin_to_node=pin_to_node,
            speculative=speculative,
            sha256=sha256,
            mmproj_sha256=mmproj_sha256,
        )

    def _parse_speculative(
        self, model_id: str, spec_raw: Any
    ) -> SpeculativeParams | None:
        """Valide et construit un bloc SpeculativeParams (avec validation chemin draft)."""
        if spec_raw is None:
            return None
        if hasattr(spec_raw, "model_dump"):
            spec_raw = spec_raw.model_dump()
        if not isinstance(spec_raw, dict):
            raise ValueError(
                f"[{model_id}] speculative doit être un objet YAML ou null, "
                f"reçu : {spec_raw!r}"
            )
        spec_data = dict(spec_raw)
        if spec_data.get("draft_path") is not None:
            raw_draft = spec_data["draft_path"]
            if not isinstance(raw_draft, str):
                raise ModelPathError(
                    f"[{model_id}] speculative.draft_path doit être une chaîne, "
                    f"reçu : {raw_draft!r}",
                    public_message=(
                        f"[{model_id}] speculative.draft_path doit être une chaîne"
                    ),
                )
            spec_data["draft_path"] = self._validate_model_path(
                raw_draft, field_name="speculative.draft_path", model_id=model_id
            )
        if spec_data.get("draft_sha256") is not None:
            spec_data["draft_sha256"] = _strict_sha256(
                model_id, "speculative.draft_sha256", spec_data["draft_sha256"]
            )
        try:
            return SpeculativeParams(**spec_data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"[{model_id}] speculative invalide : {exc}") from exc

    def _validate_model_id(self, model_id: str) -> None:
        if not model_id:
            raise ValueError("L'ID de modèle ne peut pas être vide")
        if not _MODEL_ID_RE.match(model_id):
            raise ValueError(
                f"ID de modèle invalide : {model_id!r}. "
                f"Autorisé : lettres minuscules, chiffres, tirets, points, underscores. "
                f"Doit commencer par une lettre ou un chiffre. Max 63 caractères."
            )

    def _validate_model_path(
        self,
        raw_path: str,
        *,
        field_name: str = "path",
        model_id: str | None = None,
    ) -> Path:
        """
        Valide un chemin d'artefact GGUF et le renvoie en `Path`.

        Lève `ModelPathError` : le message complet cite le chemin et les
        répertoires autorisés, `public_message` (préfixé de `[model_id] champ`)
        n'en cite aucun — c'est la seule partie qu'un node-agent renvoie.
        """
        subject = f"[{model_id}] {field_name}" if model_id else field_name
        if not raw_path:
            raise ModelPathError(
                "Le chemin du modèle ne peut pas être vide",
                public_message=f"{subject} ne peut pas être vide",
            )

        path = Path(raw_path)

        if not path.is_absolute():
            raise ModelPathError(
                f"Le chemin du modèle doit être absolu : {raw_path!r}",
                public_message=f"{subject} doit être un chemin absolu",
            )
        if path.suffix.lower() != ".gguf":
            raise ModelPathError(
                f"Le chemin du modèle doit pointer vers un fichier .gguf : {raw_path!r}",
                public_message=f"{subject} doit pointer vers un fichier .gguf",
            )

        # Vérification des répertoires autorisés (si configuré)
        if self._allowed_dirs:
            allowed_str = ", ".join(str(d) for d in self._allowed_dirs)
            refused_public = (
                f"{subject} refusé : hors des répertoires autorisés "
                "(ALLOWED_MODEL_DIRS)"
            )
            # Fail-closed : un chemin non résolvable (octet NUL, boucle de liens…)
            # est refusé. Retomber sur le chemin brut laissait passer
            # `<autorisé>/../hors\x00.gguf`, `..` n'étant alors jamais résolu.
            try:
                resolved = path.resolve()
            except Exception:
                raise ModelPathError(
                    f"Chemin refusé : {raw_path!r} n'est pas sous un répertoire autorisé. "
                    f"Répertoires autorisés : {allowed_str}",
                    public_message=refused_public,
                ) from None
            if not any(
                resolved == allowed or resolved.is_relative_to(allowed)
                for allowed in self._allowed_dirs
            ):
                raise ModelPathError(
                    f"Chemin refusé : {raw_path!r} n'est pas sous un répertoire autorisé. "
                    f"Répertoires autorisés : {allowed_str}",
                    public_message=refused_public,
                )

        return path

    # ── Lecture ────────────────────────────────────────────────────────────────

    def get(self, model_id: str) -> ModelDefinition | None:
        """Retourne un modèle par son ID, ou None s'il n'existe pas."""
        return self._models.get(model_id)

    def list_all(self) -> list[ModelDefinition]:
        """Liste tous les modèles enregistrés (activés et désactivés)."""
        return list(self._models.values())

    def list_enabled(self) -> list[ModelDefinition]:
        """Liste uniquement les modèles activés."""
        return [m for m in self._models.values() if m.enabled]

    def first_enabled_id(self) -> str | None:
        """Retourne l'ID du premier modèle activé (pour le modèle par défaut)."""
        for model in self._models.values():
            if model.enabled:
                return model.id
        return None

    # ── Écriture (API admin) ──────────────────────────────────────────────────

    def add(self, entry: dict) -> ModelDefinition:
        """
        Ajoute un modèle au registre et persiste le YAML.
        Lève ValueError si l'ID existe déjà ou si les données sont invalides.
        """
        model = self._parse_entry(entry)
        if model.id in self._models:
            raise ValueError(f"Un modèle avec l'ID '{model.id}' existe déjà dans le registre.")
        precedent = dict(self._models)
        self._models[model.id] = model
        self._save(precedent)
        log.info("Modèle enregistré : '%s' (vram=%.1f GB, enabled=%s)", model.id, model.vram_gb, model.enabled)
        return model

    def set_enabled(self, model_id: str, enabled: bool) -> ModelDefinition:
        """Active ou désactive un modèle dans le registre."""
        model = self._models.get(model_id)
        if not model:
            raise KeyError(f"Modèle inconnu : '{model_id}'")
        # Recréer avec le nouveau flag enabled — préserver tous les champs optionnels
        updated = ModelDefinition(
            id=model.id,
            path=model.path,
            description=model.description,
            vram_gb=model.vram_gb,
            enabled=enabled,
            capabilities=model.capabilities,
            llama_params=model.llama_params,
            mmproj_path=model.mmproj_path,
            load_timeout_seconds=model.load_timeout_seconds,
            idle_timeout_seconds=model.idle_timeout_seconds,
            pin_to_node=model.pin_to_node,
            speculative=model.speculative,
            sha256=model.sha256,
            mmproj_sha256=model.mmproj_sha256,
        )
        precedent = dict(self._models)
        self._models[model_id] = updated
        self._save(precedent)
        log.info("Modèle '%s' : enabled → %s", model_id, enabled)
        return updated

    def update(self, model_id: str, **kwargs) -> ModelDefinition:
        """
        Met à jour les champs d'un modèle (vram_gb, description, enabled,
        llama_params, speculative, capabilities, mmproj_path, mmproj_sha256,
        load_timeout_seconds, idle_timeout_seconds, pin_to_node, sha256).
        Ne modifie pas l'ID ni le path (pour ça, supprimer et re-créer).

        llama_params — remplacement complet si fourni (dict ou objet avec .model_dump()).
        speculative — remplacement complet si fourni ; None explicite le désactive.
        L'appelant est responsable de décharger le modèle si les paramètres de
        lancement changent.
        """
        model = self._models.get(model_id)
        if not model:
            raise KeyError(f"Modèle inconnu : '{model_id}'")

        # Résoudre les nouveaux llama_params si fournis
        new_llama_params = model.llama_params
        if "llama_params" in kwargs and kwargs["llama_params"] is not None:
            lp_raw = kwargs["llama_params"]
            if hasattr(lp_raw, "model_dump"):
                lp_raw = lp_raw.model_dump()
            try:
                new_llama_params = LlamaParams(**lp_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"llama_params invalide : {exc}") from exc

        # Résoudre speculative (distingue absent vs None explicite pour désactiver)
        new_speculative = model.speculative
        if "speculative" in kwargs:
            new_speculative = self._parse_speculative(model_id, kwargs["speculative"])

        # Résoudre capabilities
        new_capabilities = model.capabilities
        if "capabilities" in kwargs and kwargs["capabilities"] is not None:
            raw_caps = kwargs["capabilities"]
            if not isinstance(raw_caps, list) or not raw_caps:
                raise ValueError(f"[{model_id}] capabilities doit être une liste non vide")
            if any(not isinstance(c, str) or not c for c in raw_caps):
                raise ValueError(
                    f"[{model_id}] capabilities doit contenir uniquement des chaînes non vides"
                )
            unknown_caps = sorted(set(raw_caps) - MODEL_CAPABILITIES)
            if unknown_caps:
                raise ValueError(
                    f"[{model_id}] capabilities inconnues : {unknown_caps}. "
                    f"Valeurs admises : {sorted(MODEL_CAPABILITIES)}"
                )
            new_capabilities = list(raw_caps)

        # Résoudre mmproj_path et mmproj_sha256
        new_mmproj_path = model.mmproj_path
        if "mmproj_path" in kwargs:
            raw_mmproj = kwargs["mmproj_path"]
            if raw_mmproj is None:
                new_mmproj_path = None
            else:
                if not isinstance(raw_mmproj, str) or not raw_mmproj:
                    raise ValueError(f"[{model_id}] mmproj_path invalide : {raw_mmproj!r}")
                new_mmproj_path = self._validate_model_path(
                    raw_mmproj, field_name="mmproj_path", model_id=model_id
                )

        new_mmproj_sha256 = model.mmproj_sha256
        if "mmproj_sha256" in kwargs:
            new_mmproj_sha256 = _strict_sha256(
                model_id, "mmproj_sha256", kwargs["mmproj_sha256"]
            )

        if "vision" in new_capabilities:
            if new_mmproj_path is None:
                raise ValueError(
                    f"[{model_id}] la capability 'vision' exige un projecteur multimodal (mmproj_path)"
                )
            if new_mmproj_sha256 is None:
                raise ValueError(
                    f"[{model_id}] la capability 'vision' exige un projecteur multimodal (mmproj_sha256)"
                )
        elif new_mmproj_sha256 is not None and new_mmproj_path is None:
            raise ValueError(
                f"[{model_id}] mmproj_sha256 ne peut pas être utilisé sans mmproj_path"
            )

        # Résoudre load_timeout_seconds et sha256
        new_timeout = model.load_timeout_seconds
        if "load_timeout_seconds" in kwargs:
            raw_timeout = kwargs["load_timeout_seconds"]
            if raw_timeout is None:
                new_timeout = None
            else:
                if type(raw_timeout) is not int or raw_timeout < 30:
                    raise ValueError(
                        f"[{model_id}] load_timeout_seconds doit être un entier ≥ 30, reçu : {raw_timeout!r}"
                    )
                new_timeout = raw_timeout

        new_idle_timeout = model.idle_timeout_seconds
        if "idle_timeout_seconds" in kwargs:
            new_idle_timeout = _strict_idle_timeout(
                model_id, kwargs["idle_timeout_seconds"]
            )

        new_pin = model.pin_to_node
        if "pin_to_node" in kwargs:
            new_pin = _strict_pin_to_node(model_id, kwargs["pin_to_node"])

        new_sha256 = model.sha256
        if "sha256" in kwargs:
            new_sha256 = _strict_sha256(model_id, "sha256", kwargs["sha256"])

        new_description = kwargs.get("description", model.description)
        if not isinstance(new_description, str) or len(new_description) > 200:
            raise ValueError(f"[{model_id}] description invalide (max 200 caractères)")

        updated = ModelDefinition(
            id=model.id,
            path=model.path,
            description=new_description,
            vram_gb=kwargs.get("vram_gb", model.vram_gb),
            enabled=kwargs.get("enabled", model.enabled),
            capabilities=new_capabilities,
            llama_params=new_llama_params,
            mmproj_path=new_mmproj_path,
            load_timeout_seconds=new_timeout,
            idle_timeout_seconds=new_idle_timeout,
            pin_to_node=new_pin,
            speculative=new_speculative,
            sha256=new_sha256,
            mmproj_sha256=new_mmproj_sha256,
        )
        if updated.vram_gb <= 0:
            raise ValueError(f"vram_gb doit être > 0, reçu : {updated.vram_gb}")

        precedent = dict(self._models)
        self._models[model_id] = updated
        self._save(precedent)
        return updated

    _KEEP: Any = object()

    def trial_definition(
        self,
        model_id: str,
        *,
        llama_params: Mapping[str, Any] | None = None,
        speculative: Any = _KEEP,
        vram_gb: float | None = None,
    ) -> ModelDefinition:
        """
        Variante d'essai validée comme `update`, JAMAIS persistée ni enregistrée.

        Sert au labo de performance (`perf_lab.py`) : les contrôles d'un PATCH
        (types et bornes de `LlamaParams`, chemin du draft sous
        ALLOWED_MODEL_DIRS) avant de lancer llama-server avec une configuration
        qui n'est pas celle du registre. `llama_params` est fusionné dans la
        configuration courante ; `speculative=None` désactive le speculative.
        """
        model = self._models.get(model_id)
        if not model:
            raise KeyError(f"Modèle inconnu : '{model_id}'")
        new_llama_params = model.llama_params
        if llama_params is not None:
            try:
                new_llama_params = LlamaParams(**{**asdict(model.llama_params), **llama_params})
            except (TypeError, ValueError) as exc:
                raise ValueError(f"llama_params invalide : {exc}") from exc
        new_speculative = model.speculative
        if speculative is not self._KEEP:
            new_speculative = self._parse_speculative(model_id, speculative)
        new_vram = model.vram_gb if vram_gb is None else float(vram_gb)
        if not new_vram > 0:
            raise ValueError(f"vram_gb doit être > 0, reçu : {new_vram}")
        return replace(
            model,
            llama_params=new_llama_params,
            speculative=new_speculative,
            vram_gb=new_vram,
        )

    def remove(self, model_id: str) -> None:
        """
        Supprime un modèle du registre.
        L'appelant doit s'assurer que le modèle est déchargé avant d'appeler cette méthode.
        """
        if model_id not in self._models:
            raise KeyError(f"Modèle inconnu : '{model_id}'")
        precedent = dict(self._models)
        del self._models[model_id]
        self._save(precedent)
        log.info("Modèle '%s' supprimé du registre.", model_id)

    def reload(self) -> None:
        """Recharge le registre depuis le fichier YAML (utile après édition manuelle)."""
        self._load()

    # ── Persistance : retouche textuelle, jamais réécriture globale (COR-020) ──

    def _save(self, precedent: dict[str, ModelDefinition]) -> None:
        """
        Persiste la mutation en PRÉSERVANT le fichier de l'exploitant (COR-020).

        Avant ce correctif, `_save()` sérialisait la mémoire par `yaml.dump` et
        écrasait le fichier : les 55 lignes d'en-tête opérationnel du `models.yaml`
        livré — budget VRAM, table RAM hôte, procédure de réactivation de
        `minimax-m2.7` — et tous les commentaires d'entrée disparaissaient au
        premier clic du dashboard. Sans sauvegarde, sans `fsync`, et avec un
        basculement silencieux des permissions en 0600.

        Ce qui est fait à la place, dans l'ordre :

        1. le fichier est relu, texte ET structure. Illisible ou non conforme
           (« models » absent, liste attendue) ⇒ **refus**, rien n'est écrit ;
        2. l'écart entre le disque et la mémoire est réduit à des opérations
           TEXTUELLES minimales : suppression du bloc d'une entrée retirée,
           retouche des seules lignes de champ qui changent, ajout en fin de
           document pour une entrée nouvelle ;
        3. le texte candidat est reparsé et comparé au document attendu. S'il ne
           signifie pas exactement ce qui était prévu ⇒ **refus**. Jamais de repli
           sur une réécriture globale : c'est elle, le défaut ;
        4. sauvegarde horodatée et **bornée** (`ADMIN_BACKUP_RETENTION`) ;
        5. écriture atomique — temporaire dans le même répertoire, `fsync` du
           fichier, validation par `ModelRegistry` lui-même, `os.replace`, puis
           `fsync` du **répertoire parent** sans lequel le renommage n'est pas
           durable —, mode d'origine réappliqué, propriétaire et groupe rétablis.

        `precedent` est l'état mémoire d'avant la mutation : un refus le restaure,
        pour qu'une écriture refusée ne laisse jamais la mémoire en avance sur le
        disque. Il sert aussi de verrou optimiste : si le sens du fichier a changé
        depuis son chargement, la mutation refuse d'écraser l'édition concurrente.
        """
        try:
            self._write_preserving_layout(precedent)
        except Exception as exc:
            self._models = precedent
            log.error("Échec de la sauvegarde du registre %s : %s", self._path, exc)
            raise

    def _write_preserving_layout(self, precedent: dict[str, ModelDefinition]) -> None:
        """Corps de `_save()`, sans la restauration mémoire (cf. sa docstring)."""
        rw = _text_write_policy()
        horodatage = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        try:
            # Comportement historique du chemin admin : fins de ligne traduites,
            # fichier réécrit en LF (antérieur à la retouche CRLF du bootstrap).
            document = rw._read_document(self._path, universal_newlines=True)
        except Exception as exc:
            raise RegistryWriteRefused(
                f"{self._path} n'a pas pu être relu avant écriture ({exc}). Rien n'a été "
                "écrit : la gateway ne remplace pas un registre qu'elle ne comprend pas."
            ) from exc

        try:
            texte, attendu = self._plan_registry_text(rw, document, horodatage, precedent)
        except rw.RegistryWriterError as exc:
            # Refus de la politique d'écriture textuelle (commentaire qui serait
            # perdu, champ non isolable…) : un refus, donc un 422, jamais un 500.
            raise RegistryWriteRefused(str(exc)) from exc

        if document.exists and texte == document.text:
            # Mutation sans effet sur le disque (valeur réécrite à l'identique) :
            # ni sauvegarde, ni churn de fichier. Idempotence.
            return

        try:
            rw._assert_candidate_matches(texte, attendu, f"écriture de {self._path.name}")
        except Exception as exc:
            raise RegistryWriteRefused(str(exc)) from exc

        avant = os.stat(self._path) if self._path.exists() else None
        if avant is not None:
            _backup_registry(self._path, horodatage, ADMIN_BACKUP_RETENTION)

        rw._atomic_write(self._path, texte, self._allowed_dirs, horodatage)

        if avant is not None:
            _restore_ownership(self._path, avant)

    # ── Planification de l'écriture ───────────────────────────────────────────

    def _plan_registry_text(
        self,
        rw,
        document,
        horodatage: str,
        precedent: dict[str, ModelDefinition],
    ) -> tuple[str, dict]:
        """
        Rend `(texte candidat, document attendu)` pour l'état mémoire courant.

        Le « document attendu » n'est PAS `{"models": [m.to_dict() …]}` : ce serait
        redire la sortie de `yaml.dump` qu'on cherche justement à ne plus produire.
        C'est le document **brut du disque** auquel on applique le même écart que
        celui appliqué au texte. Les deux se recoupent ensuite, structure comprise.
        """
        brutes = [copy.deepcopy(entree) for entree in document.models]
        positions: dict[str, int] = {}
        for position, entree in enumerate(brutes):
            if not isinstance(entree, dict) or not entree.get("id"):
                raise RegistryWriteRefused(
                    f"{self._path} : une entrée sans clé « id » exploitable empêche toute "
                    "retouche sûre. Rien n'a été écrit."
                )
            identifiant = str(entree["id"])
            if identifiant in positions:
                raise RegistryWriteRefused(
                    f"{self._path} : « {identifiant} » figure plusieurs fois. Le fichier est "
                    "déjà incohérent, la gateway n'y touchera pas."
                )
            positions[identifiant] = position

        self._assert_disk_matches_precedent(brutes, positions, precedent)

        retires = [identifiant for identifiant in positions if identifiant not in self._models]
        ajoutes = [identifiant for identifiant in self._models if identifiant not in positions]
        communs = [identifiant for identifiant in positions if identifiant in self._models]

        if document.exists and document.text.strip():
            texte = document.text if document.text.endswith("\n") else document.text + "\n"
        else:
            texte = _NEW_REGISTRY_HEADER

        # 1. Suppressions. Elles décalent les lignes : chaque opération repart du
        #    texte courant plutôt que d'un index calculé une fois pour toutes.
        for identifiant in retires:
            texte = _delete_entry_block(rw, texte, identifiant)

        # Seules les suppressions perdent des commentaires, et à dessein : ceux
        # internes au bloc supprimé (gardés par la sauvegarde). Au-delà de ce
        # point, plus aucune ligne de commentaire ne peut disparaître.
        avant_retouches = texte

        # 2. Mises à jour, champ par champ.
        for identifiant in communs:
            brute = brutes[positions[identifiant]]
            ecart = self._entry_delta(brute, self._models[identifiant])
            if ecart is None:
                continue
            scalaires, llama, llama_absent, spec_info, new_caps = ecart
            for champ, valeur in scalaires.items():
                texte = _set_entry_scalar(rw, texte, identifiant, champ, valeur)
                brute[champ] = valeur
            if new_caps is not None:
                texte = _set_entry_sequence(rw, texte, identifiant, "capabilities", new_caps)
                brute["capabilities"] = list(new_caps)
            if llama:
                if llama_absent:
                    complet = self._models[identifiant].to_dict()["llama_params"]
                    texte = _insert_entry_mapping(rw, texte, identifiant, "llama_params", complet)
                    brute["llama_params"] = dict(complet)
                else:
                    for champ, valeur in llama.items():
                        texte = _set_entry_nested_scalar(
                            rw, texte, identifiant, "llama_params", champ, valeur
                        )
                    sous = dict(brute.get("llama_params") or {})
                    sous.update(llama)
                    brute["llama_params"] = sous
            if spec_info is not None:
                spec_mode, spec_payload = spec_info
                if spec_mode == "clear":
                    texte = _clear_entry_mapping(rw, texte, identifiant, "speculative")
                    brute["speculative"] = None
                elif spec_mode == "insert":
                    texte = _insert_entry_mapping(
                        rw, texte, identifiant, "speculative", spec_payload
                    )
                    brute["speculative"] = dict(spec_payload)
                elif spec_mode == "patch":
                    for champ, valeur in spec_payload.items():
                        texte = _set_entry_nested_scalar(
                            rw, texte, identifiant, "speculative", champ, valeur
                        )
                    sous_spec = dict(brute.get("speculative") or {})
                    sous_spec.update(spec_payload)
                    brute["speculative"] = sous_spec

        restantes = [brutes[positions[i]] for i in positions if i not in retires]

        # 3. Ajouts, en fin de document. `models:` doit porter la bonne forme :
        #    « models: [] » quand la liste est vide, « models: » sinon.
        texte = _set_models_key(texte, vide=not (restantes or ajoutes))
        for identifiant in ajoutes:
            entree = self._models[identifiant].to_dict()
            texte = _append_entry_block(rw, texte, entree, horodatage)
            restantes.append(entree)

        rw._assert_comments_kept(avant_retouches, texte, f"écriture de {self._path.name}")
        attendu = copy.deepcopy(document.data) if document.exists else {}
        attendu["models"] = restantes
        return texte, attendu

    def _assert_disk_matches_precedent(
        self,
        brutes: list[dict],
        positions: dict[str, int],
        precedent: dict[str, ModelDefinition],
    ) -> None:
        """
        Refuse une mutation si le registre a changé depuis son chargement.

        Les commentaires peuvent évoluer : ils ne changent pas le document YAML
        normalisé et seront préservés par la retouche textuelle. Une différence
        de valeur, d'entrée ajoutée ou supprimée est en revanche une édition
        concurrente ; la gateway ne peut pas distinguer une intention opérateur
        d'un ancien snapshot mémoire, donc elle demande un `reload()` explicite.
        """
        ids_disque = set(positions)
        ids_precedents = set(precedent)
        if ids_disque != ids_precedents:
            ajoutes = sorted(ids_disque - ids_precedents)
            retires = sorted(ids_precedents - ids_disque)
            details = []
            if ajoutes:
                details.append(f"entrées ajoutées sur disque : {ajoutes}")
            if retires:
                details.append(f"entrées retirées du disque : {retires}")
            raise RegistryWriteRefused(
                f"{self._path} a changé depuis son chargement ({'; '.join(details)}). "
                "La mutation admin est refusée pour ne pas écraser une édition concurrente ; "
                "rechargez le registre puis rejouez-la. Rien n'a été écrit."
            )

        for identifiant, modele_precedent in precedent.items():
            brute = brutes[positions[identifiant]]
            try:
                actuel = self._parse_entry(brute).to_dict()
            except (ValueError, TypeError) as exc:
                raise RegistryWriteRefused(
                    f"{self._path} : l'entrée « {identifiant} » modifiée sur disque n'est "
                    f"plus lisible ({exc}). Rien n'a été écrit."
                ) from exc
            attendu = modele_precedent.to_dict()
            if actuel == attendu:
                continue
            champs = sorted(
                champ for champ in set(actuel) | set(attendu)
                if actuel.get(champ) != attendu.get(champ)
            )
            raise RegistryWriteRefused(
                f"{self._path} : l'entrée « {identifiant} » a changé depuis son chargement "
                f"(champs : {champs}). La mutation admin est refusée pour ne pas écraser "
                "une édition concurrente ; rechargez le registre puis rejouez-la. Rien n'a "
                "été écrit."
            )

    def _entry_delta(
        self, brute: dict, model: ModelDefinition
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        bool,
        tuple[str, dict[str, Any]] | None,
        list[str] | None,
    ] | None:
        """
        Écart entre l'entrée du disque et le modèle en mémoire, ou `None` si nul.

        La comparaison est **normalisée** : l'entrée du disque est reparsée puis
        resérialisée, si bien qu'un champ omis qui vaut son défaut ne compte pas
        pour une divergence. Sans cette normalisation, toute mutation aurait
        « touché » chaque entrée du fichier livré.

        Rend ``(scalaires, llama_params, llama_params_absent_du_disque,
        speculative_info, new_capabilities)``.

        Note : ``_assert_disk_matches_precedent`` a déjà garanti que le disque
        correspondait au snapshot précédent ; tout écart observé ici provient
        donc exclusivement de la mutation admin en cours.
        """
        cible = model.to_dict()
        try:
            actuel = self._parse_entry(brute).to_dict()
        except (ValueError, TypeError) as exc:
            raise RegistryWriteRefused(
                f"{self._path} : l'entrée « {brute.get('id')} » présente sur le disque n'est "
                f"plus lisible ({exc}). Rien n'a été écrit."
            ) from exc

        if actuel == cible:
            return None

        # Champs scalaires optionnels pouvant être remis à null via PATCH admin.
        _clearable_scalars = {
            "load_timeout_seconds",
            "idle_timeout_seconds",
            "pin_to_node",
            "sha256",
            "mmproj_path",
            "mmproj_sha256",
        }
        disparus = sorted(
            champ
            for champ in actuel
            if champ not in cible
            and champ not in _clearable_scalars
            and champ != "speculative"
        )
        if disparus:
            raise RegistryWriteRefused(
                f"« {model.id} » : les champs {disparus} devraient disparaître du registre. "
                "La gateway ne supprime pas de champ par retouche textuelle — modifiez "
                "l'entrée à la main. Rien n'a été écrit."
            )

        scalaires: dict[str, Any] = {}
        for champ in _clearable_scalars:
            if champ in actuel and champ not in cible:
                scalaires[champ] = None

        for champ, valeur in cible.items():
            if champ in ("llama_params", "speculative", "capabilities"):
                continue
            if champ in actuel and actuel[champ] == valeur:
                continue
            if valeur is None or isinstance(valeur, (str, int, float, bool)):
                scalaires[champ] = valeur
            else:
                raise RegistryWriteRefused(
                    f"« {model.id} » : le champ « {champ} » diverge du disque et n'est pas un "
                    "scalaire. La gateway refuse de réécrire le bloc. Rien n'a été écrit."
                )

        new_caps: list[str] | None = None
        if actuel.get("capabilities") != cible.get("capabilities"):
            new_caps = list(cible["capabilities"])

        llama_cible = cible["llama_params"]
        llama_actuel = actuel["llama_params"]
        llama: dict[str, Any] = {
            champ: valeur
            for champ, valeur in llama_cible.items()
            if champ not in llama_actuel or llama_actuel[champ] != valeur
        }
        for champ in llama_actuel:
            if champ not in llama_cible:
                # `to_dict()` omet les booléens faux et scalaires None. Les écrire
                # explicitement (`false` / `null`) est plus sûr que d'effacer la
                # ligne : même sens, et le commentaire de fin de ligne survit.
                llama[champ] = getattr(model.llama_params, champ, None)

        sous_disque = brute.get("llama_params")
        absent = not isinstance(sous_disque, dict) or not sous_disque

        spec_info: tuple[str, dict[str, Any]] | None = None
        spec_actuel = actuel.get("speculative")
        spec_cible = cible.get("speculative")
        if spec_actuel != spec_cible:
            if spec_cible is None:
                spec_info = ("clear", {})
            else:
                spec_disque = brute.get("speculative")
                if not isinstance(spec_disque, dict) or not spec_disque:
                    spec_info = ("insert", dict(spec_cible))
                else:
                    spec_diff: dict[str, Any] = {
                        champ: valeur
                        for champ, valeur in spec_cible.items()
                        if champ not in (spec_actuel or {}) or (spec_actuel or {})[champ] != valeur
                    }
                    for champ in (spec_actuel or {}):
                        if champ not in spec_cible:
                            spec_diff[champ] = None
                    spec_info = ("patch", spec_diff)

        return scalaires, llama, absent, spec_info, new_caps


# ── Politique d'écriture partagée ────────────────────────────────────────────

def _text_write_policy():
    """
    Rend le module qui porte la politique d'écriture textuelle de `models.yaml`.

    Il n'existe volontairement **qu'une** politique dans le dépôt, celle
    d'AUT-007 : ajout textuel, retouche de ligne, reparse comparatif, écriture
    atomique validée par le registre lui-même. La dupliquer ici aurait produit
    deux politiques divergentes sur le même fichier — exactement la classe de
    défaut que COR-020 corrige.

    Import tardif, comme `cli.py` le fait déjà pour ce paquet : `registry_writer`
    importe `model_registry` au chargement, un import au niveau module serait
    circulaire.

    Indisponible ⇒ **refus d'écrire**. Pas de repli sur un `yaml.dump` global :
    ce repli est le défaut.
    """
    try:
        from bootstrap import registry_writer
    except ImportError as exc:  # pragma: no cover - le paquet est livré avec la gateway
        raise RegistryWriteRefused(
            "la politique d'écriture de models.yaml (bootstrap.registry_writer) est "
            f"introuvable : {exc}. Le registre n'a pas été modifié — une réécriture "
            "globale détruirait les commentaires d'exploitation du fichier."
        ) from exc
    return registry_writer


# ── Retouches textuelles ─────────────────────────────────────────────────────

def _lines(texte: str) -> list[str]:
    return texte.splitlines()


def _join(lignes: list[str]) -> str:
    return ("\n".join(lignes) + "\n") if lignes else ""


_YAML_EOL_AT_END_RE = re.compile(r"(?:\r\n|[\r\n\x85\u2028\u2029])\Z")


def scalar_content_lines(lignes: list[str]) -> set[int]:
    """
    Rangs des lignes qui CONTINUENT un scalaire multiligne (bloc `|`/`>`, plain
    replié, entre guillemets), selon PyYAML.

    `lignes` doit être découpé aux fins de ligne que PyYAML compte — `splitlines()`
    (chemin admin) ou `registry_writer._split_keepends()` (chemin bootstrap) —,
    fins de ligne gardées ou non. Une telle ligne est de la VALEUR : ni un tiret
    de séquence, ni une clé `id:`, ni une ligne moins indentée qui fermerait
    l'entrée, ni un commentaire. Texte que le parseur refuse : ensemble vide.
    """
    texte = "\n".join(_YAML_EOL_AT_END_RE.sub("", ligne) for ligne in lignes)
    try:
        racine = yaml.compose(texte, Loader=yaml.SafeLoader)
    except yaml.YAMLError:
        return set()
    contenu: set[int] = set()
    pile = [racine] if racine is not None else []
    while pile:
        noeud = pile.pop()
        if isinstance(noeud, yaml.MappingNode):
            for cle, valeur in noeud.value:
                pile.extend((cle, valeur))
        elif isinstance(noeud, yaml.SequenceNode):
            pile.extend(noeud.value)
        elif isinstance(noeud, yaml.ScalarNode):
            derniere = noeud.end_mark.line - (1 if noeud.end_mark.column == 0 else 0)
            contenu.update(range(noeud.start_mark.line + 1, derniere + 1))
    return contenu


def _entry_bounds(lignes: list[str], model_id: str) -> tuple[int, int, int]:
    """
    Bornes textuelles de l'entrée `model_id` : (début, fin exclue, indentation des champs).

    Localisateur de référence, pour le chemin admin comme pour le bootstrap :
    `registry_writer._entry_block_bounds` délègue ici depuis COR-028. Il ancrait
    auparavant sa recherche sur une ligne « - id: <model_id> », donc sur des
    entrées dont `id` est la PREMIÈRE clé. C'est vrai du `models.yaml` livré et
    de ce que le bootstrap écrit, mais pas d'un fichier produit par
    `yaml.safe_dump`, qui trie les clés par ordre alphabétique et place
    `capabilities` en tête — c'est-à-dire pas d'un fichier déjà passé par une
    mutation admin d'avant COR-020. L'étape `enable_model` du parcours
    d'amorçage refusait donc sur un registre pourtant valide.

    On délimite donc les éléments de la séquence, puis on cherche la ligne `id:`
    à l'indentation des champs À L'INTÉRIEUR de chaque élément. Zéro ou plusieurs
    correspondances ⇒ **refus** : la gateway ne retouche pas un fichier dont elle
    n'identifie pas l'entrée avec certitude.
    """
    # Les suites de scalaires multilignes sont de la valeur (une description
    # en bloc peut contenir « - x » ou « id: y », ou une ligne en colonne 0
    # après un U+2028 entre guillemets) : elles ne délimitent rien.
    contenu = scalar_content_lines(lignes)
    debuts: list[tuple[int, int]] = []  # (ligne, indentation des champs)
    indent_liste: int | None = None
    for index, ligne in enumerate(lignes):
        if index in contenu:
            continue
        match = re.match(r"^(\s*)-(\s+)(?=\S)", ligne)
        if not match:
            continue
        tiret_indent = len(match.group(1))
        if indent_liste is None:
            indent_liste = tiret_indent
        if tiret_indent != indent_liste:
            continue
        debuts.append((index, tiret_indent + 1 + len(match.group(2))))

    trouves: list[tuple[int, int, int]] = []
    for rang, (debut, champ_indent) in enumerate(debuts):
        fin = debuts[rang + 1][0] if rang + 1 < len(debuts) else len(lignes)
        # Une ligne moins indentée et signifiante ferme la séquence avant
        # l'élément suivant (une autre clé racine, par exemple).
        for curseur in range(debut + 1, fin):
            depouillee = lignes[curseur].strip()
            if not depouillee or depouillee.startswith("#") or curseur in contenu:
                continue
            if len(lignes[curseur]) - len(lignes[curseur].lstrip()) < champ_indent:
                fin = curseur
                break
        motif = re.compile(
            r"^(\s*)id:\s*[\"']?" + re.escape(model_id) + r"[\"']?\s*(#.*)?$"
        )
        for curseur in range(debut, fin):
            if curseur in contenu:
                continue
            candidate = lignes[curseur]
            if curseur == debut:
                candidate = " " * champ_indent + candidate[champ_indent:]
            match_id = motif.match(candidate)
            if match_id and len(match_id.group(1)) == champ_indent:
                trouves.append((debut, fin, champ_indent))
                break

    if len(trouves) != 1:
        raise RegistryWriteRefused(
            f"« {model_id} » : {len(trouves)} entrée(s) identifiée(s) dans le texte du "
            "registre, une seule est attendue. La gateway ne retouche pas un fichier dont "
            "elle n'identifie pas l'entrée avec certitude ; rien n'a été écrit."
        )
    return trouves[0]


def _set_models_key(texte: str, *, vide: bool) -> str:
    """
    Met la clé racine `models:` à la forme qu'exige la liste résultante.

    Supprimer la dernière entrée laisserait `models:` seul, que YAML lit comme
    `None` et que `read_snapshot()` refuse : le fichier deviendrait illisible par
    la gateway qui vient de l'écrire. Symétriquement, ajouter sous un
    `models: []` produirait un document invalide. Le commentaire de fin de ligne
    éventuel est conservé.
    """
    lignes = _lines(texte)
    for index, ligne in enumerate(lignes):
        match = _MODELS_KEY_RE.match(ligne)
        if not match:
            continue
        commentaire = match.group("comment")
        suffixe = f"  {commentaire.strip()}" if commentaire else ""
        lignes[index] = ("models: []" if vide else "models:") + suffixe
        return _join(lignes)
    raise RegistryWriteRefused(
        "la clé racine « models: » est introuvable en début de ligne dans le registre. "
        "La gateway ne retouche pas un fichier dont elle n'identifie pas la structure ; "
        "rien n'a été écrit."
    )


def _delete_entry_block(rw, texte: str, model_id: str) -> str:
    """
    Retire les lignes de l'entrée `model_id`, et elles seules.

    Deux ajustements sur les bornes de `registry_writer._entry_block_bounds`,
    qui sont taillées pour la RETOUCHE et non pour la suppression :

    - vers le haut, les commentaires collés juste au-dessus du tiret documentent
      cette entrée : les laisser en place les orphelinerait sur la suivante ;
    - vers le bas, la borne haute court jusqu'à l'élément suivant et englobe donc
      la ligne vide de séparation et les commentaires de l'entrée SUIVANTE. On la
      ramène sur la dernière ligne de champ.

    Ce qui est **perdu** : les commentaires internes au bloc supprimé. Ils
    décrivent l'entrée qui disparaît, et la sauvegarde horodatée les conserve.
    Ce qui est **gardé** : un commentaire placé après le dernier champ reste dans
    le fichier plutôt que d'être supprimé — un commentaire orphelin se relit, un
    commentaire effacé ne se retrouve pas.
    """
    lignes = _lines(texte)
    debut, fin, _ = _entry_bounds(lignes, model_id)

    tiret_indent = len(lignes[debut]) - len(lignes[debut].lstrip())
    while debut > 0:
        precedente = lignes[debut - 1]
        depouillee = precedente.strip()
        if not depouillee.startswith("#"):
            break
        if len(precedente) - len(precedente.lstrip()) != tiret_indent:
            break
        debut -= 1

    while fin > debut:
        derniere = lignes[fin - 1].strip()
        if derniere and not derniere.startswith("#"):
            break
        fin -= 1

    del lignes[debut:fin]
    return _join(lignes)


def _set_entry_scalar(rw, texte: str, model_id: str, champ: str, valeur: Any) -> str:
    """Remplace (ou insère) un champ scalaire de premier niveau dans l'entrée."""
    lignes = _lines(texte)
    debut, fin, champ_indent = _entry_bounds(lignes, model_id)
    lignes = rw._set_scalar_field(
        lignes, debut, fin, champ_indent, champ, rw._render_scalar(valeur)
    )
    return _join(lignes)


def _sub_block_bounds(
    lignes: list[str], debut: int, fin: int, champ_indent: int, champ: str
) -> tuple[int, int, int] | None:
    """Bornes du sous-bloc `champ:` d'une entrée, ou `None` s'il est absent/vide."""
    motif = re.compile(r"^(\s*)" + re.escape(champ) + r":\s*(#.*)?$")
    for index in range(debut, fin):
        match = motif.match(lignes[index])
        if not match or len(match.group(1)) != champ_indent:
            continue
        sous_debut = index + 1
        sous_indent: int | None = None
        curseur = sous_debut
        while curseur < fin:
            ligne = lignes[curseur]
            if not ligne.strip():
                curseur += 1
                continue
            indent = len(ligne) - len(ligne.lstrip())
            if indent <= champ_indent:
                break
            if sous_indent is None:
                sous_indent = indent
            curseur += 1
        if sous_indent is None:
            return None
        return sous_debut, curseur, sous_indent
    return None


def _set_entry_nested_scalar(
    rw, texte: str, model_id: str, bloc: str, champ: str, valeur: Any
) -> str:
    """Remplace (ou insère) un scalaire DANS le sous-bloc `bloc:` de l'entrée."""
    lignes = _lines(texte)
    debut, fin, champ_indent = _entry_bounds(lignes, model_id)
    bornes = _sub_block_bounds(lignes, debut, fin, champ_indent, bloc)
    if bornes is None:
        raise RegistryWriteRefused(
            f"« {model_id} » : le bloc « {bloc} » est introuvable dans le texte du registre "
            f"alors que le champ « {champ} » doit y changer. Rien n'a été écrit."
        )
    sous_debut, sous_fin, sous_indent = bornes
    lignes = rw._set_scalar_field(
        lignes, sous_debut, sous_fin, sous_indent, champ, rw._render_scalar(valeur)
    )
    return _join(lignes)


def _insert_entry_mapping(
    rw, texte: str, model_id: str, champ: str, mapping: Mapping[str, Any]
) -> str:
    """
    Insère un sous-bloc `champ:` complet dans une entrée qui n'en a pas.

    Cas réel : une entrée écrite à la main qui s'appuie sur les défauts de
    `LlamaParams`, dont l'exploitant change `ctx_size` via le dashboard. Il n'y a
    alors aucune ligne à retoucher — il faut créer le bloc, avec ses paramètres
    EFFECTIFS. Les autres lignes de l'entrée ne sont pas touchées.
    """
    lignes = _lines(texte)
    debut, fin, champ_indent = _entry_bounds(lignes, model_id)

    rendu = yaml.safe_dump(
        dict(mapping), allow_unicode=True, default_flow_style=False, sort_keys=False, width=rw._NO_FOLD
    )
    bloc = [f"{' ' * champ_indent}{champ}:"]
    bloc += [
        f"{' ' * (champ_indent + 2)}{ligne}" if ligne else ""
        for ligne in rendu.rstrip("\n").split("\n")
    ]

    # Une ligne `champ:` vide ou `champ: null` / `champ: {}` peut déjà exister :
    # on la normalise en `champ:` (en gardant le commentaire de fin) et on insère dessous.
    motif = re.compile(
        r"^(\s*)" + re.escape(champ) + r":\s*(?:null|~|\{\})?\s*(#.*)?$"
    )
    for index in range(debut, fin):
        match = motif.match(lignes[index])
        if match and len(match.group(1)) == champ_indent:
            commentaire = match.group(2)
            suffixe = f"  {commentaire.strip()}" if commentaire else ""
            lignes[index] = f"{' ' * champ_indent}{champ}:{suffixe}"
            lignes[index + 1:index + 1] = bloc[1:]
            return _join(lignes)

    lignes[fin:fin] = bloc
    return _join(lignes)


def _clear_entry_mapping(rw, texte: str, model_id: str, champ: str) -> str:
    """
    Remplace un sous-bloc `champ:` existant par `champ: null` (sans perdre le
    commentaire de la ligne clé). Si des commentaires existent dans les lignes
    internes supprimées, `_assert_comments_kept` refusera l'écriture.
    """
    lignes = _lines(texte)
    debut, fin, champ_indent = _entry_bounds(lignes, model_id)
    motif = re.compile(r"^(\s*)" + re.escape(champ) + r":\s*(?P<rest>.*)$")
    for index in range(debut, fin):
        match = motif.match(lignes[index])
        if not match or len(match.group(1)) != champ_indent:
            continue
        bornes = _sub_block_bounds(lignes, debut, fin, champ_indent, champ)
        # Conserver un éventuel commentaire en fin de ligne clé
        rest = match.group("rest")
        commentaire = ""
        if "#" in rest:
            _, _, com = rest.partition("#")
            commentaire = f"  #{com.rstrip()}"
        lignes[index] = f"{' ' * champ_indent}{champ}: null{commentaire}"
        if bornes is not None:
            sous_debut, sous_fin, _ = bornes
            del lignes[sous_debut:sous_fin]
        return _join(lignes)
    return _join(lignes)


def _set_entry_sequence(
    rw, texte: str, model_id: str, champ: str, values: list[str]
) -> str:
    """Remplace (ou insère) une liste YAML `champ:` dans une entrée."""
    lignes = _lines(texte)
    debut, fin, champ_indent = _entry_bounds(lignes, model_id)
    bloc_items = [
        f"{' ' * (champ_indent + 2)}- {rw._render_scalar(v)}" for v in values
    ]
    motif = re.compile(r"^(\s*)" + re.escape(champ) + r":\s*(?P<rest>.*)$")
    for index in range(debut, fin):
        match = motif.match(lignes[index])
        if not match or len(match.group(1)) != champ_indent:
            continue
        bornes = _sub_block_bounds(lignes, debut, fin, champ_indent, champ)
        rest = match.group("rest")
        commentaire = ""
        if "#" in rest and not rest.lstrip().startswith("["):
            _, _, com = rest.partition("#")
            commentaire = f"  #{com.rstrip()}"
        lignes[index] = f"{' ' * champ_indent}{champ}:{commentaire}"
        if bornes is not None:
            sous_debut, sous_fin, _ = bornes
            lignes[sous_debut:sous_fin] = bloc_items
        else:
            lignes[index + 1:index + 1] = bloc_items
        return _join(lignes)

    lignes[fin:fin] = [f"{' ' * champ_indent}{champ}:", *bloc_items]
    return _join(lignes)


def _append_entry_block(rw, texte: str, entree: Mapping[str, Any], horodatage: str) -> str:
    """
    Ajoute une entrée en fin de document, sans toucher un octet de l'existant.

    L'indentation reprend celle de la liste du fichier, quelle qu'elle soit : un
    registre écrit à 0 colonne par `yaml.safe_dump` et le fichier livré, indenté
    de 2, restent tous deux cohérents.
    """
    indent = rw._list_indent(texte)
    prefixe = " " * indent
    rendu = yaml.safe_dump(
        [dict(entree)], allow_unicode=True, default_flow_style=False, sort_keys=False, width=rw._NO_FOLD
    )
    bloc = [f"{prefixe}# Entrée ajoutée par l'API admin le {horodatage}."]
    bloc += [prefixe + ligne if ligne else "" for ligne in rendu.rstrip("\n").split("\n")]

    separateur = "" if texte.endswith("\n\n") or not texte.strip() else "\n"
    return texte + separateur + "\n".join(bloc) + "\n"


# ── Sauvegarde bornée et propriété du fichier ────────────────────────────────

def _backup_name_re(cible: Path, infix: str, suffixe: str) -> re.Pattern[str]:
    """Motif strict `<cible><infix>AAAAMMJJTHHMMSSZ[-N]<suffixe>` des sauvegardes."""
    return re.compile(
        r"^" + re.escape(cible.name + infix)
        + r"(?P<stamp>\d{8}T\d{6}Z)(?:-(?P<essai>\d+))?" + re.escape(suffixe) + r"$"
    )


def open_registry_backup(
    cible: Path, infix: str, suffixe: str, horodatage: str
) -> tuple[int, Path] | None:
    """
    Réserve (`O_EXCL`) le nom de la prochaine sauvegarde ; `None` après 100 essais.

    Commun aux sauvegardes `.pre-admin.` et `.pre-bootstrap.`. Le numéro `-N`
    repart AU-DELÀ du plus grand déjà présent pour cet horodatage, jamais du
    premier trou : après une purge, réemployer un nom libéré rendait l'ordre
    des noms d'une même seconde sans rapport avec l'ordre de création.
    """
    motif = _backup_name_re(cible, infix, suffixe)
    dernier = -1
    for chemin in cible.parent.iterdir():
        match = motif.match(chemin.name)
        if match is not None and match.group("stamp") == horodatage:
            dernier = max(dernier, int(match.group("essai") or 0))
    for essai in range(dernier + 1, dernier + 101):
        nom = horodatage if essai == 0 else f"{horodatage}-{essai}"
        chemin = cible.with_name(f"{cible.name}{infix}{nom}{suffixe}")
        try:
            return os.open(chemin, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), chemin
        except FileExistsError:
            continue
    return None


def _backup_registry(cible: Path, horodatage: str, retention: int) -> Path:
    """
    Copie horodatée du registre AVANT toute écriture, puis purge bornée.

    `O_EXCL` : une sauvegarde existante n'est jamais recouverte — deux mutations
    dans la même seconde prennent des suffixes distincts. Le mode d'origine est
    repris : une sauvegarde ne doit pas être plus largement lisible que l'original.
    """
    contenu = cible.read_bytes()
    mode = os.stat(cible).st_mode & 0o777

    reservee = open_registry_backup(cible, _ADMIN_BACKUP_INFIX, _ADMIN_BACKUP_SUFFIX, horodatage)
    if reservee is not None:
        descripteur, chemin = reservee
    else:
        raise RegistryWriteRefused(
            f"impossible de créer une sauvegarde libre pour {cible} — 100 tentatives. "
            "Rien n'a été écrit."
        )
    with os.fdopen(descripteur, "wb") as fichier:
        fichier.write(contenu)
        fichier.flush()
        os.fsync(fichier.fileno())
    os.chmod(chemin, mode)

    _purge_admin_backups(cible, retention)
    return chemin


def _purge_admin_backups(cible: Path, retention: int) -> tuple[str, ...]:
    """
    Ne conserve que les `retention` sauvegardes admin les plus récentes.

    Motif strict, et propre à `.pre-admin.` : les `*.pre-bootstrap.*.bak`
    d'AUT-007 ne sont pas touchées, et les `*.pre-migration.*.bak` que le dépôt
    laisse s'accumuler (OPS-002) non plus. Le dashboard peut déclencher une
    écriture à chaque clic : ne pas borner ici recréerait ce défaut en pire.
    """
    return purge_registry_backups(cible, _ADMIN_BACKUP_INFIX, _ADMIN_BACKUP_SUFFIX, retention)


def purge_registry_backups(
    cible: Path, infix: str, suffixe: str, retention: int
) -> tuple[str, ...]:
    """
    Purge bornée commune aux sauvegardes `.pre-admin.` et `.pre-bootstrap.`.

    Seuls les fichiers `<cible><infix>AAAAMMJJTHHMMSSZ[-N]<suffixe>` du même
    répertoire sont candidats. L'ordre n'est PAS celui des noms : `…Z-1.bak` se
    trie avant `…Z.bak`, si bien qu'au-delà de `retention` mutations dans la même
    seconde les pré-états les plus récents étaient effacés aussitôt créés. On
    trie par `mtime_ns`, puis par horodatage et numéro d'essai (`-N`) décodés du
    nom — départage d'un système de fichiers à mtime grossière, fiable parce que
    `open_registry_backup` ne réemploie jamais un numéro inférieur.
    """
    motif = _backup_name_re(cible, infix, suffixe)
    candidates: list[tuple[int, str, int, Path]] = []
    for chemin in cible.parent.iterdir():
        match = motif.match(chemin.name)
        if match is None:
            continue
        try:
            etat = chemin.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(etat.st_mode):
            continue
        candidates.append(
            (etat.st_mtime_ns, match.group("stamp"), int(match.group("essai") or 0), chemin)
        )
    candidates.sort(key=lambda c: c[:3])
    supprimees: list[str] = []
    for *_, vieille in candidates[:-retention] if retention < len(candidates) else []:
        try:
            vieille.unlink()
            supprimees.append(vieille.name)
        except OSError:
            # Une sauvegarde non supprimable occupe de la place, elle ne casse rien.
            continue
    return tuple(supprimees)


def _restore_ownership(chemin: Path, avant: os.stat_result) -> None:
    """
    Rétablit propriétaire et groupe après `os.replace`.

    Le fichier publié est l'inode du temporaire : il porte l'uid du processus et
    le gid du répertoire (ou du processus). Sur un hôte où `models.yaml` est
    `root:eva-gateway` en 0640, une écriture par le service dédié le ferait
    basculer en `eva-gateway:eva-gateway` — le mode 0640, réappliqué par
    l'écriture atomique, ne protégerait alors plus rien.

    Best-effort : un service non privilégié ne peut pas toujours redonner un uid.
    L'échec est journalisé, jamais silencieux, et n'annule pas une écriture déjà
    publiée et valide.
    """
    apres = os.stat(chemin)
    uid = avant.st_uid if apres.st_uid != avant.st_uid else -1
    gid = avant.st_gid if apres.st_gid != avant.st_gid else -1
    if uid == -1 and gid == -1:
        return
    try:
        os.chown(chemin, uid, gid)
    except OSError as exc:
        log.warning(
            "Registre %s : propriété d'origine non rétablie (%s). Vérifiez uid/gid "
            "et les permissions du fichier.", chemin, exc,
        )
