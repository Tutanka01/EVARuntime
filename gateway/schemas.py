"""
Schémas Pydantic pour les endpoints admin.
Les schémas OpenAI (chat/completions) sont proxiés tels quels vers llama-server,
on ne les revalide pas pour éviter de casser la compatibilité avec les futurs champs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from insights_schemas import UserInsights
from model_registry import (
    CACHE_RAM_MIB_MAX,
    DRAFT_CAPABLE_SPEC_TYPES,
    DRAFT_MODEL_SPEC_TYPES,
    MODEL_CAPABILITIES,
    OPTIONAL_DRAFT_SPEC_TYPES,
    speculative_inert_fields_error,
    speculative_limits_error,
)


MAX_SQLITE_INTEGER = 2**63 - 1


# ── Utilisateurs ──────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    username: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: Optional[str] = None
    rpm_limit: Optional[int] = Field(None, ge=1, le=1000, strict=True)
    monthly_token_limit: Optional[int] = Field(
        None, ge=0, le=MAX_SQLITE_INTEGER, strict=True
    )
    notes: Optional[str] = Field(None, max_length=500)


class UserUpdate(BaseModel):
    email: Optional[str] = None
    is_active: Optional[bool] = None
    rpm_limit: Optional[int] = Field(None, ge=1, le=1000, strict=True)
    monthly_token_limit: Optional[int] = Field(
        None, ge=0, le=MAX_SQLITE_INTEGER, strict=True
    )
    notes: Optional[str] = Field(None, max_length=500)


class UserResponse(BaseModel):
    id: int
    username: str
    email: Optional[str]
    created_at: str
    is_active: bool
    rpm_limit: int
    monthly_token_limit: int
    notes: Optional[str]
    # Non NULL = compte anonymisé (RGPD, DEC-001) : permet de le distinguer d'un
    # compte simplement désactivé. `username` est alors un pseudonyme, `email` et
    # `notes` sont définitivement effacés.
    anonymized_at: Optional[str] = None


class UserAnonymizeResponse(BaseModel):
    """
    Réponse de `DELETE /admin/users/{username}`.

    La route porte le verbe `DELETE` pour compatibilité, mais son effet est une
    anonymisation irréversible : ce corps de réponse énumère explicitement ce qui
    est effacé et ce qui est conservé, pour qu'aucun opérateur ne puisse croire à
    une suppression de ligne.
    """
    status: Literal["anonymized", "already_anonymized"]
    message: str
    user_id: int
    anonymized_username: str = Field(
        ..., description="Pseudonyme stable qui remplace le nom d'utilisateur effacé."
    )
    anonymized_at: str
    keys_revoked: int = Field(..., description="Clés encore actives révoquées par cet appel.")
    keys_total: int = Field(..., description="Clés attachées au compte, toutes révoquées.")
    erased_fields: list[str]
    retained: list[str]


# ── Clés API ──────────────────────────────────────────────────────────────────

class KeyCreate(BaseModel):
    name: Optional[str] = Field(None, max_length=64)
    expires_at: Optional[str] = None  # ISO 8601

    @field_validator("expires_at", mode="before")
    @classmethod
    def validate_expiry(cls, v: object) -> str | None:
        if v is None or v == "":
            return None
        if isinstance(v, datetime):
            dt = v
        else:
            try:
                dt = datetime.fromisoformat(str(v))
            except ValueError:
                raise ValueError(
                    "expires_at doit être une date ISO 8601 valide "
                    "(ex: 2026-12-31 ou 2026-12-31T23:59:59+00:00)"
                )
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()


class KeyCreateResponse(BaseModel):
    """
    Retournée une seule fois à la création.
    api_key est la clé brute — après ça, elle est perdue côté serveur.
    """
    api_key: str = Field(..., description="Clé API brute — à sauvegarder maintenant, non récupérable ensuite.")
    key_prefix: str
    name: Optional[str]
    created_at: str
    expires_at: Optional[str]


class KeyResponse(BaseModel):
    """Sans la clé brute — pour lister les clés."""
    id: int
    key_prefix: str
    name: Optional[str]
    created_at: str
    last_used: Optional[str]
    is_active: bool
    expires_at: Optional[str]


# ── Usage / reporting ─────────────────────────────────────────────────────────

class UsageEntry(BaseModel):
    id: int
    timestamp: str
    username: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    duration_ms: Optional[int]
    status_code: Optional[int]
    request_id: Optional[str]


class UsageSummaryEntry(BaseModel):
    username: str
    request_count: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    avg_duration_ms: Optional[float]
    first_request: Optional[str]
    last_request: Optional[str]


class UsageDailyEntry(BaseModel):
    day: str
    model: str
    request_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    error_count: int


class UsageCounters(BaseModel):
    request_count: int
    error_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class UserUsageTotals(UsageCounters):
    active_days: int
    first_request: Optional[str]
    last_request: Optional[str]
    tokens_per_second: Optional[float]
    cache_hit_ratio: Optional[float]


class UserUsagePrevious(UsageCounters):
    from_time: str
    to_time: str


class UserUsagePercentiles(BaseModel):
    p50: Optional[int]
    p95: Optional[int]
    p99: Optional[int]


class UserUsageRate(BaseModel):
    """Débit, au sens du limiteur : requêtes sur 60 secondes glissantes."""
    rpm_limit: int
    current_rpm: int
    peak_rpm: int
    peak_rpm_at: Optional[str]


class UserUsageQuota(BaseModel):
    """Quota de tokens sur 30 jours glissants, indépendant de la période demandée."""
    monthly_token_limit: int
    used_30d: int
    used_7d: int
    in_flight_tokens: int


class AccountResponse(BaseModel):
    """Compte du porteur de la clé (`GET /v1/me`). 0 = sans limite."""
    object: str
    username: str
    rpm_limit: int
    monthly_token_limit: int
    used_30d: int


class UserUsagePoint(UsageCounters):
    bucket: str
    peak_rpm: int


class UserUsageModel(UsageCounters):
    model: str
    avg_duration_ms: Optional[float]
    tokens_per_second: Optional[float]
    last_request: Optional[str]


class UserUsageKey(UsageCounters):
    # NULL pour les lignes d'usage écrites sans clé.
    key_prefix: Optional[str]
    name: Optional[str]
    is_active: Optional[bool]
    expires_at: Optional[str]
    last_request: Optional[str]


class UserUsageStatus(BaseModel):
    status_code: Optional[int]
    request_count: int
    last_request: Optional[str]


class UserUsageHeatCell(BaseModel):
    weekday: int = Field(..., description="0 = lundi … 6 = dimanche (UTC)")
    hour: int
    request_count: int
    total_tokens: int


class UserUsageResponse(BaseModel):
    """Statistiques d'un utilisateur : `GET /admin/users/{username}/usage`."""
    from_date: Optional[str]
    to_date: str
    bucket: Literal["hour", "day"]
    totals: UserUsageTotals
    previous: Optional[UserUsagePrevious]
    duration_ms: UserUsagePercentiles
    ttft_ms: UserUsagePercentiles
    rate: UserUsageRate
    quota: UserUsageQuota
    series: list[UserUsagePoint]
    by_model: list[UserUsageModel]
    by_key: list[UserUsageKey]
    status_codes: list[UserUsageStatus]
    heatmap: list[UserUsageHeatCell]
    insights: UserInsights


# ── Registre des modèles ──────────────────────────────────────────────────────

class LlamaParamsSchema(BaseModel):
    """Paramètres llama-server configurables par modèle."""
    model_config = ConfigDict(strict=True, extra="forbid")

    n_gpu_layers: int = Field(999, ge=0)
    ctx_size: int = Field(32768, ge=512)
    parallel: int = Field(4, ge=1)
    batch_size: int = Field(4096, ge=1)
    ubatch_size: int = Field(512, ge=1)
    cache_type_k: Literal["f16", "bf16", "q8_0", "q5_0", "q4_0"] = "q8_0"
    cache_type_v: Literal["f16", "bf16", "q8_0", "q5_0", "q4_0"] = "q8_0"
    flash_attn: bool = True
    threads: int = Field(8, ge=1)
    threads_http: int = Field(4, ge=1)
    cpu_moe: bool = False  # Déporte tous les experts FFN des modèles MoE sur CPU
    n_cpu_moe: Optional[int] = Field(None, ge=1)  # Experts MoE des N premières couches sur CPU
    kv_unified: bool = False  # Partage dynamique du KV cache entre slots (--kv-unified)
    jinja: bool = False  # Force --jinja (déjà actif par défaut : False ne le désactive pas)
    reasoning_format: Optional[Literal["auto", "deepseek", "none"]] = None
    slot_prompt_similarity: Optional[float] = Field(None, ge=0.0, le=1.0)
    # Plafond du prompt cache hôte en Mio (--cache-ram) : -1 sans limite, 0 désactivé.
    cache_ram_mib: Optional[int] = Field(None, ge=-1, le=CACHE_RAM_MIB_MAX)
    no_mmap: bool = False  # Chargement sans mmap (--load-mode none)
    temp: Optional[float] = Field(None, ge=0.0)
    top_p: Optional[float] = Field(None, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(None, ge=0)
    min_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    presence_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)

    @field_validator("ubatch_size")
    @classmethod
    def ubatch_lte_batch(cls, v: int, info) -> int:
        batch = (info.data or {}).get("batch_size", v)
        if v > batch:
            raise ValueError(f"ubatch_size ({v}) doit être ≤ batch_size ({batch})")
        return v

    @model_validator(mode="after")
    def validate_moe_exclusivity(self):
        if self.cpu_moe and self.n_cpu_moe is not None:
            raise ValueError(
                "cpu_moe et n_cpu_moe sont mutuellement exclusifs : choisissez soit "
                "cpu_moe=true, soit n_cpu_moe=N."
            )
        return self


class SpeculativeParamsSchema(BaseModel):
    """Bloc speculative decoding optionnel (MTP, modèle draft, tête EAGLE-3/DFlash/DFlash 2, ou n-gram)."""
    model_config = ConfigDict(strict=True, extra="forbid")

    type: Literal[
        "mtp", "draft", "eagle3", "dflash", "dflash2",
        "ngram-simple", "ngram-cache", "ngram-mod",
    ] = "mtp"
    draft_max: int = Field(16, ge=1)
    draft_min: int = Field(0, ge=0)
    draft_p_min: float = Field(0.0, ge=0.0, le=1.0)
    draft_path: Optional[str] = None
    draft_sha256: Optional[str] = None
    draft_gpu_layers: Optional[int] = Field(None, ge=0)
    # --spec-draft-type-k/-v : sans elles, le cache du draft reste en f16.
    draft_cache_type_k: Optional[Literal["f16", "bf16", "q8_0", "q5_0", "q4_0"]] = None
    draft_cache_type_v: Optional[Literal["f16", "bf16", "q8_0", "q5_0", "q4_0"]] = None
    ngram_n: Optional[int] = Field(None, ge=1)
    ngram_m: Optional[int] = Field(None, ge=1)

    @field_validator("draft_sha256", mode="before")
    @classmethod
    def validate_draft_sha256(cls, value: object) -> str | None:
        return _normalize_sha256(value)

    @model_validator(mode="after")
    def validate_speculative_fields(self):
        if self.draft_min > self.draft_max:
            raise ValueError(
                f"draft_min ({self.draft_min}) doit être ≤ draft_max ({self.draft_max})"
            )
        if self.type in DRAFT_MODEL_SPEC_TYPES:
            if not self.draft_path:
                raise ValueError(
                    f"draft_path est obligatoire quand speculative.type={self.type!r}"
                )
        elif self.type in OPTIONAL_DRAFT_SPEC_TYPES:
            if not self.draft_path:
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
        else:
            if (
                self.draft_path is not None
                or self.draft_sha256 is not None
                or self.draft_gpu_layers is not None
            ):
                raise ValueError(
                    "draft_path, draft_sha256 et draft_gpu_layers ne sont admis que "
                    f"pour speculative.type in {sorted(DRAFT_CAPABLE_SPEC_TYPES)}"
                )
        if not self.type.startswith("ngram-"):
            if self.ngram_n is not None or self.ngram_m is not None:
                raise ValueError("ngram_n et ngram_m ne sont admis que pour un type ngram-*")
        # Mêmes règles que SpeculativeParams (source unique dans model_registry).
        values = self.model_dump(exclude={"type"})
        for error in (
            speculative_limits_error(self.type, values),
            speculative_inert_fields_error(self.type, values),
        ):
            if error is not None:
                raise ValueError(error)
        return self


_SHA256_SCHEMA_RE = re.compile(r"^[0-9a-f]{64}$")


def _normalize_sha256(value: object) -> str | None:
    """Aligne les champs d'empreinte admin sur le parseur du registre."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("l'empreinte SHA-256 doit être une chaîne")
    normalized = value.strip().lower()
    if not _SHA256_SCHEMA_RE.fullmatch(normalized):
        raise ValueError("l'empreinte SHA-256 doit contenir 64 caractères hexadécimaux")
    return normalized


class ModelEntryCreate(BaseModel):
    """Corps de requête pour POST /admin/models."""
    model_config = ConfigDict(strict=True, extra="forbid")

    id: str = Field(
        ...,
        pattern=r"^[a-z0-9][a-z0-9._-]{0,62}$",
        description="Identifiant unique du modèle (minuscules, chiffres, tirets, points, underscores)",
    )
    path: str = Field(..., description="Chemin absolu vers le fichier .gguf sur le serveur")
    description: str = Field("", max_length=200)
    vram_gb: float = Field(..., gt=0.0, description="VRAM estimée en GB (poids + KV cache à charge nominale)")
    enabled: bool = True
    capabilities: list[str] = Field(
        default_factory=lambda: ["text_generation"], min_length=1
    )
    llama_params: LlamaParamsSchema = Field(default_factory=LlamaParamsSchema)
    mmproj_path: Optional[str] = None
    mmproj_sha256: Optional[str] = None
    load_timeout_seconds: Optional[int] = Field(None, ge=30)
    idle_timeout_seconds: Optional[int] = Field(None, ge=0, le=86_400)
    pin_to_node: Optional[str] = Field(
        None,
        pattern=r"^[a-z0-9][a-z0-9._-]{0,62}$",
        description=(
            "Cluster : id du nœud (nodes.yaml) qui doit héberger le modèle. "
            "Ignoré en mode local."
        ),
    )
    speculative: Optional[SpeculativeParamsSchema] = None
    sha256: Optional[str] = None

    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, value: list[str]) -> list[str]:
        if any(not capability for capability in value):
            raise ValueError("capabilities doit contenir uniquement des chaînes non vides")
        unknown = sorted(set(value) - MODEL_CAPABILITIES)
        if unknown:
            raise ValueError(
                f"capabilities inconnues : {unknown}. "
                f"Valeurs admises : {sorted(MODEL_CAPABILITIES)}"
            )
        return value

    @field_validator("sha256", "mmproj_sha256", mode="before")
    @classmethod
    def validate_sha256(cls, value: object) -> str | None:
        return _normalize_sha256(value)

    @model_validator(mode="after")
    def validate_vision_artifacts(self):
        if "vision" in self.capabilities:
            if self.mmproj_path is None:
                raise ValueError(
                    "la capability 'vision' exige un projecteur multimodal (mmproj_path)"
                )
            if self.mmproj_sha256 is None:
                raise ValueError(
                    "la capability 'vision' exige un projecteur multimodal (mmproj_sha256)"
                )
        elif self.mmproj_sha256 is not None and self.mmproj_path is None:
            raise ValueError("mmproj_sha256 ne peut pas être utilisé sans mmproj_path")
        return self


class ModelEntryUpdate(BaseModel):
    """
    Corps de requête pour PATCH /admin/models/{model_id}.

    llama_params / speculative — remplacement complet du bloc.
    Envoyer explicitement ``speculative: null`` désactive le speculative decoding.
    Si un paramètre de lancement change (llama_params, speculative, mmproj_path),
    le modèle chargé est déchargé et rechargé à la prochaine requête.
    """
    model_config = ConfigDict(strict=True, extra="forbid")

    enabled: Optional[bool] = None
    vram_gb: Optional[float] = Field(None, gt=0.0)
    description: Optional[str] = Field(None, max_length=200)
    capabilities: Optional[list[str]] = Field(None, min_length=1)
    llama_params: Optional[LlamaParamsSchema] = None
    speculative: Optional[SpeculativeParamsSchema] = None
    mmproj_path: Optional[str] = None
    mmproj_sha256: Optional[str] = None
    load_timeout_seconds: Optional[int] = Field(None, ge=30)
    idle_timeout_seconds: Optional[int] = Field(None, ge=0, le=86_400)
    pin_to_node: Optional[str] = Field(
        None,
        pattern=r"^[a-z0-9][a-z0-9._-]{0,62}$",
        description=(
            "Cluster : id du nœud (nodes.yaml) qui doit héberger le modèle. "
            "Ignoré en mode local."
        ),
    )
    sha256: Optional[str] = None

    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        if value is None:
            return None
        if any(not capability for capability in value):
            raise ValueError("capabilities doit contenir uniquement des chaînes non vides")
        unknown = sorted(set(value) - MODEL_CAPABILITIES)
        if unknown:
            raise ValueError(
                f"capabilities inconnues : {unknown}. "
                f"Valeurs admises : {sorted(MODEL_CAPABILITIES)}"
            )
        return value

    @field_validator("sha256", "mmproj_sha256", mode="before")
    @classmethod
    def validate_sha256(cls, value: object) -> str | None:
        return _normalize_sha256(value)


class BootstrapModelSync(BaseModel):
    """Transition live étroite du bootstrap, sans aucune écriture YAML."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["activate", "rollback", "confirm"]
    digest: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    vram_gb: Optional[float] = Field(None, gt=0.0, strict=True)
    lease_seconds: Optional[int] = Field(None, ge=30, le=3600, strict=True)

    @model_validator(mode="after")
    def validate_action_fields(self):
        if self.action == "activate" and self.vram_gb is None:
            raise ValueError("vram_gb est obligatoire pour action=activate")
        if self.action == "activate" and self.lease_seconds is None:
            raise ValueError("lease_seconds est obligatoire pour action=activate")
        if self.action != "activate" and self.vram_gb is not None:
            raise ValueError("vram_gb n'est admis que pour action=activate")
        if self.action != "activate" and self.lease_seconds is not None:
            raise ValueError("lease_seconds n'est admis que pour action=activate")
        return self


# ── Statut système multi-modèles ──────────────────────────────────────────────

class ModelIncidentSummary(BaseModel):
    """Dernier incident non acquitté d'un modèle (échec de chargement, crash)."""
    kind: Literal["load_failed", "crashed"]
    created_at: str


class ModelStatusResponse(BaseModel):
    """État live d'un modèle (chargé ou non)."""
    id: str
    description: str
    enabled: bool
    vram_gb: float
    capabilities: list[str]
    state: str  # "unloaded" | "loading" | "ready" | "unloading"
    path: str
    pid: Optional[int]
    port: Optional[int]
    uptime_seconds: Optional[float]
    idle_seconds: Optional[float]
    # Durée du dernier chargement réussi du modèle, en secondes. Mesurée côté
    # gateway en local ; côté orchestrateur (RPC réseau inclus) en cluster.
    # None si le modèle n'a jamais atteint « ready » — ou en cluster si le nœud
    # l'avait déjà chargé au moment du placement (durée d'origine inconnue).
    last_load_seconds: Optional[float] = None
    llama_params: Optional[dict]
    speculative: Optional[dict] = None
    mmproj_path: Optional[str] = None
    load_timeout_seconds: Optional[int] = None
    # Inactivité avant déchargement propre au modèle (None = réglage global,
    # 0 = jamais déchargé pour inactivité).
    idle_timeout_seconds: Optional[int] = None
    # Cluster : nœud imposé par le registre (None = placement libre).
    pin_to_node: Optional[str] = None
    sha256_configured: Optional[bool] = None
    # Cluster uniquement : nœud d'hébergement et charge live. `llama_url` reste
    # volontairement hors de ce schéma (détail d'infra interne) — il n'est
    # exposé que par GET /admin/cluster.
    node: Optional[str] = None
    active_requests: Optional[int] = None
    # Local : modèle réservé par le labo de performance (mesure exclusive en
    # cours, clients refusés en 503 + Retry-After).
    reserved_by_lab: Optional[bool] = None
    # Journal des événements (`model_events.py`) : incidents (échec de
    # chargement, crash) non encore acquittés par un opérateur, et le dernier.
    unacked_incidents: Optional[int] = None
    last_incident: Optional[ModelIncidentSummary] = None


ModelEventKind = Literal[
    "load_ok", "load_failed", "crashed", "evicted", "idle_unloaded", "config_changed",
]


class ModelEventResponse(BaseModel):
    """Un événement du cycle de vie d'un modèle (GET /admin/models/{id}/events)."""
    id: int
    created_at: str
    model_id: str
    kind: ModelEventKind
    source: str = Field(..., description="admin | v1 | benchmark | lab | watchdog | unknown")
    detail: Optional[str] = Field(
        None, description="Diagnostic assaini (ni chemin, ni URL, ni contenu de requête)",
    )
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="returncode, exit, exit_hint, load_seconds, evicted_for, request_id, "
                    "changed_keys, idle_seconds, node",
    )
    acknowledged_at: Optional[str] = None


class ModelEventsAckResponse(BaseModel):
    model_id: str
    acknowledged: int


class GpuVramSampleResponse(BaseModel):
    """Mesure d'un GPU local, conservant son identité UUID."""

    index: Optional[int] = None
    uuid: str
    name: str = ""
    memory_used_mb: Optional[float] = None
    memory_total_mb: Optional[float] = None
    memory_used_bytes: Optional[int] = None
    memory_total_bytes: Optional[int] = None
    driver_version: str = ""
    compute_capability: str = ""
    mig_mode_current: str = ""
    visible: bool


class GpuVramMeasurementResponse(BaseModel):
    """Résultat de la sonde GPU, y compris l'état ``unavailable``."""

    status: Literal["measured", "unavailable"]
    reason: str
    measured_at: Optional[str] = None
    cuda_visible_devices: Optional[str] = None
    visible_uuids: list[str] = Field(default_factory=list)
    devices: list[GpuVramSampleResponse] = Field(default_factory=list)
    visible_used_mb: Optional[float] = None
    visible_total_mb: Optional[float] = None
    detail: Optional[str] = None


class VramBudgetResponse(BaseModel):
    """
    Budget VRAM global de la gateway — commun aux modes local et cluster.

    Seuls `total_gb`, `used_gb` et `available_gb` ont un sens dans les deux
    modes et restent donc obligatoires.

    - `overhead_gb` / `budget_net_gb` : toujours fournis (config de l'hôte en
      local, agrégation des nœuds ONLINE en cluster). Optionnels au niveau du
      schéma pour qu'un manager dégradé produise un statut partiel plutôt
      qu'une ResponseValidationError (→ 500) sur une route d'observabilité.
    - `safety_margin` : ratio de configuration mono-hôte. Absent en cluster, où
      la réserve des nœuds est déjà agrégée en GB dans `overhead_gb`.
    - `nodes` / `nodes_online` : cluster uniquement.
    - `gpu_measurement` : état et inventaire par UUID de la dernière sonde
      locale. Le statut `unavailable` est conservé explicitement ; les agrégats
      ne comptent que les UUID exposés par `CUDA_VISIBLE_DEVICES`.
    - `gpu_used_mb_measured` / `vram_drift_mb` : compatibilité locale, seulement
      si une sonde nvidia-smi a réussi.
    """
    total_gb: float
    overhead_gb: Optional[float] = None
    safety_margin: Optional[float] = None
    used_gb: float
    available_gb: float
    budget_net_gb: Optional[float] = None
    # Cluster uniquement — sans ces champs, /admin/status masquerait la
    # topologie (ils étaient silencieusement supprimés par le response model).
    nodes: Optional[int] = None
    nodes_online: Optional[int] = None
    # Local uniquement — réconciliation nvidia-smi consommée par le dashboard.
    gpu_used_mb_measured: Optional[float] = None
    vram_drift_mb: Optional[float] = None
    gpu_measurement: Optional[GpuVramMeasurementResponse] = None


class CapacityQueueStatusResponse(BaseModel):
    """État de la queue d'admission VRAM locale."""
    enabled: bool
    waiters: int
    max_waiters: int
    timeout_seconds: int


class BootstrapTransitionStatus(BaseModel):
    """
    Transition bootstrap-sync non terminée de ce worker.

    `rolling_back` signifie admission fermée et registre verrouillé (409) : le
    déchargement est refusé tant qu'une requête est en vol, et la gateway le
    retente seule jusqu'à `rolled_back`.
    """
    model_id: str
    phase: Literal["active", "rolling_back"]
    lease_expired: bool
    rollback_attempts: int


class GatewayStatus(BaseModel):
    """Statut complet de la gateway — retourné par GET /admin/status."""
    status: str
    vram_budget: VramBudgetResponse
    models: list[ModelStatusResponse]
    capacity_queue: Optional[CapacityQueueStatusResponse] = None
    bootstrap_transitions: list[BootstrapTransitionStatus] = Field(default_factory=list)


# ── Inspection GGUF, presets de tuning & benchmark 1-clic ─────────────────────

class ModelInspectRequest(BaseModel):
    """Corps de requête pour POST /admin/models/inspect."""
    model_config = ConfigDict(strict=True, extra="forbid")

    path: str = Field(..., min_length=1, description="Chemin absolu vers un fichier .gguf autorisé")


class GgufSummaryResponse(BaseModel):
    path: str
    file_size_gb: float
    architecture: Optional[str] = None
    model_name: Optional[str] = None
    block_count: Optional[int] = None
    context_length: Optional[int] = None
    is_moe: bool = False
    expert_count: Optional[int] = None
    expert_used_count: Optional[int] = None
    has_mtp: bool = False
    nextn_predict_layers: Optional[int] = None
    quantization_types: list[str] = Field(default_factory=list)


class HardwareProfileResponse(BaseModel):
    budget_net_gb: float
    total_vram_gb: float
    unified_memory: bool
    cpu_cores: int
    gpu_name: str = ""
    platform_system: str = ""
    ram_total_gb: Optional[float] = None


class TuningPresetResponse(BaseModel):
    id: Literal["balanced", "max_speed", "max_quality"]
    label: str
    summary: str
    estimated_vram_gb: float
    fits_budget: bool
    warnings: list[str] = Field(default_factory=list)
    llama_params: dict
    speculative: Optional[dict] = None


class ModelInspectResponse(BaseModel):
    gguf: GgufSummaryResponse
    hardware: HardwareProfileResponse
    presets: list[TuningPresetResponse]


class ModelFileEntry(BaseModel):
    path: str
    name: str
    size_gb: float
    is_mmproj: bool = False


class ModelFilesResponse(BaseModel):
    allowed_dirs: list[str] = Field(default_factory=list)
    files: list[ModelFileEntry] = Field(default_factory=list)


class WorkloadStatResponse(BaseModel):
    """Répétitions d'une mesure : médiane, étendue et dispersion relative (%)."""
    median: float
    min: float
    max: float
    n: int
    spread_pct: float


class WorkloadSpecResponse(BaseModel):
    decode_tokens: int
    decode_repeats: int
    prefill_sizes: list[int]
    prefill_repeats: int
    concurrency: int
    concurrency_tokens: int
    warmup: bool
    concurrency_source: Optional[Literal["traffic", "slots"]] = Field(
        None,
        description="Niveau de concurrence tiré du trafic observé (p95) ou de tous les slots",
    )
    conversation_turns: Optional[int] = Field(
        None, description="Tours du scénario de conversation (0 : non exécuté)",
    )
    conversation_words: Optional[int] = None


class WorkloadPrefillPointResponse(BaseModel):
    tokens: int
    requested_tokens: int
    # False : runtime sans prompt en tokens, taille approchée par un texte.
    exact: bool
    tps: Optional[WorkloadStatResponse] = None
    ttft_ms: Optional[WorkloadStatResponse] = None


class WorkloadConcurrencyResponse(BaseModel):
    streams: int
    aggregate_tps: float
    per_stream_tps: Optional[WorkloadStatResponse] = None
    ttft_ms: Optional[WorkloadStatResponse] = None
    wall_s: float


class WorkloadSpeculativeResponse(BaseModel):
    drafted: int
    accepted: int
    acceptance: float
    source: Literal["timings", "metrics"]


class WorkloadConversationResponse(BaseModel):
    """Conversation synthétique à cache de prompt actif (labo seulement)."""
    turns: int
    warm_cached_share: Optional[float] = Field(
        None, description="Part des tokens de prompt resservis par le cache, tours chauds (0..1)",
    )
    warm_cached_tokens: Optional[int] = None
    warm_processed_tokens: Optional[int] = None
    warm_ttft_ms: Optional[WorkloadStatResponse] = None


class WorkloadResultResponse(BaseModel):
    """Charge déterministe exécutée contre llama-server (`perf_workload.py`)."""
    spec: WorkloadSpecResponse
    decode_tps: Optional[WorkloadStatResponse] = None
    ttft_ms: Optional[WorkloadStatResponse] = None
    prefill: list[WorkloadPrefillPointResponse] = Field(default_factory=list)
    concurrency: Optional[WorkloadConcurrencyResponse] = None
    speculative: Optional[WorkloadSpeculativeResponse] = None
    conversation: Optional[WorkloadConversationResponse] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    foreign_requests: int = 0
    disturbed: bool = False
    notes: list[str] = Field(default_factory=list)


class MeasuredMemoryResponse(BaseModel):
    """Relevé mémoire du chargement (journal de llama-server), en Mio."""
    device_total_mib: Optional[float] = None
    host_total_mib: Optional[float] = None
    kv_bytes_per_token: Optional[float] = None
    layers_offloaded: Optional[int] = None
    layers_total: Optional[int] = None
    measured_at: Optional[str] = None


class BenchmarkJobResponse(BaseModel):
    job_id: str
    model_id: str
    status: Literal["pending", "running", "completed", "failed"]
    phase: str
    started_at: str
    finished_at: Optional[str] = None
    error: Optional[str] = None
    cold_start_seconds: Optional[float] = None
    short_ttft_ms: Optional[float] = None
    decode_tokens_per_second: Optional[float] = None
    prefill_tokens_per_second: Optional[float] = None
    long_ttft_ms: Optional[float] = None
    prompt_tokens_measured: Optional[int] = None
    completion_tokens_measured: Optional[int] = None
    vram_peak_gb: Optional[float] = None
    recommended_vram_gb: Optional[float] = None
    speculative_acceptance_ratio: Optional[float] = None
    decode_spread_pct: Optional[float] = None
    aggregate_tokens_per_second: Optional[float] = None
    concurrency_streams: Optional[int] = None
    foreign_requests: int = 0
    workload: Optional[WorkloadResultResponse] = None
    memory: Optional[MeasuredMemoryResponse] = None
    notes: list[str] = Field(default_factory=list)
    delta_decode_pct: Optional[float] = None
    delta_ttft_pct: Optional[float] = None
    llama_params: Optional[dict] = None
    speculative: Optional[dict] = None


# ── Labo de performance (/admin/models/{id}/experiments) ──────────────────────

class ExperimentPatchRequest(BaseModel):
    """Patch d'une variante : même forme que le patch d'un constat du conseiller."""
    model_config = ConfigDict(extra="forbid")

    llama_params: Optional[dict[str, Any]] = Field(
        None, description="Paramètres fusionnés dans la configuration courante",
    )
    speculative: Optional[dict[str, Any]] = Field(
        None, description="Bloc speculative complet ; null explicite le désactive",
    )
    vram_gb: Optional[float] = Field(
        None,
        description=(
            "Ignoré pendant la mesure (le labo calcule la réservation de chaque essai) ; "
            "repris tel quel dans la recommandation"
        ),
    )


class ExperimentVariantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., min_length=1, max_length=120)
    patch: ExperimentPatchRequest


class ExperimentRequest(BaseModel):
    """Corps de POST /admin/models/{id}/experiments."""
    model_config = ConfigDict(extra="forbid")

    kind: Literal["baseline", "ab", "autotune"]
    variants: list[ExperimentVariantRequest] = Field(default_factory=list, max_length=4)
    objective: Literal["auto", "latency", "decode", "prefill", "throughput"] = "auto"
    max_trials: int = Field(6, ge=2, le=12, description="Budget d'essais de l'auto-tune")
    force: bool = Field(
        False,
        description="Réserver le modèle même si des requêtes restent actives après le drain",
    )


class ExperimentObjectiveResponse(BaseModel):
    key: Literal["latency", "decode", "prefill", "throughput"]
    prompt_tokens: int
    completion_tokens: int
    cache_ratio: Optional[float] = Field(
        None,
        description="« latency » : part du prompt servie par le cache dans le trafic observé (0..1)",
    )
    description: str


class ExperimentTrialResponse(BaseModel):
    trial_id: str
    label: str
    patch: dict[str, Any]
    source: str
    dimension: Optional[str] = None
    status: Literal["pending", "running", "completed", "failed", "skipped"]
    phase: Optional[str] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    cold_start_seconds: Optional[float] = None
    estimated_vram_gb: Optional[float] = None
    memory: Optional[MeasuredMemoryResponse] = None
    workload: Optional[WorkloadResultResponse] = None
    score: Optional[float] = None
    noise_pct: Optional[float] = None
    delta_pct: Optional[float] = None
    verdict: Optional[
        Literal["baseline", "control", "faster", "slower", "same", "failed", "skipped"]
    ] = None
    reference: Optional[str] = None
    resampled: Optional[bool] = Field(
        None, description="Seconde passe prise parce que le verdict était serré",
    )
    fidelity_pct: Optional[float] = Field(
        None, description="Accord des réponses gloutonnes avec celles de t0 (%)",
    )
    alters_output: Optional[bool] = Field(
        None, description="Fidélité sous le plancher de plus de 5 points",
    )
    warm_cached_share: Optional[float] = Field(
        None, description="Part des tokens resservis par le cache sur les tours chauds (0..1)",
    )


class SearchOptionResponse(BaseModel):
    label: str
    patch: dict[str, Any]
    source: str


class SearchDimensionResponse(BaseModel):
    key: str
    label: str
    options: list[SearchOptionResponse]


class ExperimentRecommendationResponse(BaseModel):
    trial_id: str
    label: str
    patch: dict[str, Any]
    gain_pct: Optional[float] = None
    fidelity_pct: Optional[float] = None
    alters_output: Optional[bool] = None
    note: Optional[str] = None


class ExperimentResponse(BaseModel):
    experiment_id: str
    model_id: str
    kind: Literal["baseline", "ab", "autotune"]
    objective: ExperimentObjectiveResponse
    workload_spec: WorkloadSpecResponse
    max_trials: int
    status: Literal["pending", "running", "completed", "failed"]
    phase: str
    started_at: str
    finished_at: Optional[str] = None
    error: Optional[str] = None
    trials: list[ExperimentTrialResponse]
    plan: list[SearchDimensionResponse] = Field(default_factory=list)
    recommendation: Optional[ExperimentRecommendationResponse] = None
    was_loaded: Optional[bool] = None
    restored: Optional[bool] = None
    notes: list[str] = Field(default_factory=list)
    llama_params: Optional[dict] = None
    speculative: Optional[dict] = None
    drift_pct: Optional[float] = Field(
        None, description="Écart (%) entre la première mesure de la référence et le contrôle final",
    )
    fidelity_floor_pct: Optional[float] = Field(
        None, description="Accord (%) de deux passes de fidélité de la référence",
    )
    origin: Optional[Literal["manual", "scheduled"]] = Field(
        None,
        description="Lancée depuis la console (manual) ou par l'ordonnanceur (scheduled) ; "
        "absente des runs persistés avant son introduction",
    )


class AutotuneScheduleModelResponse(BaseModel):
    """Dernier auto-tune connu d'un modèle candidat de l'ordonnanceur."""
    model_id: str
    last_autotune_at: Optional[str] = None
    last_experiment_id: Optional[str] = None
    last_origin: Optional[Literal["manual", "scheduled"]] = None
    config_changed: Optional[bool] = None
    due: Optional[bool] = None
    last_scheduled_status: Optional[str] = None
    last_scheduled_experiment_id: Optional[str] = None


class AutotuneScheduleResponse(BaseModel):
    """État de l'auto-tune planifié (GET /admin/autotune/schedule), lecture seule."""
    enabled: bool
    running: bool
    reason: Optional[str] = None
    last_decision_at: Optional[str] = None
    last_decision: Optional[str] = None
    next_model: Optional[str] = None
    quiet_hours_utc: Optional[list[int]] = None
    backoff_until: Optional[str] = None
    current_experiment_id: Optional[str] = None
    models: list[AutotuneScheduleModelResponse] = Field(default_factory=list)


class SystemHardwareResponse(BaseModel):
    hardware: HardwareProfileResponse
    cluster_mode: str
    llama_build: Optional[int] = None
    llama_version_raw: Optional[str] = None
    vram_budget: VramBudgetResponse


# ── Runtime llama.cpp (/admin/runtime*) ───────────────────────────────────────

class RuntimeReleaseInfo(BaseModel):
    """Une release sous `releases/` désignée par `current` ou `previous`."""
    name: str = Field(..., description="Répertoire de la release, ex. b13468-cuda-13.5")
    tag: str
    build: int
    backend: str
    local: bool = Field(..., description="Compilée sur l'hôte (`runtime build`) plutôt que binaire officiel")


class RuntimeJobStatus(BaseModel):
    """Dernière opération demandée depuis la console, telle que publiée par l'unité root."""
    action: Literal["update", "rollback"]
    state: Literal["running", "succeeded", "failed"]
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    message: str = ""
    steps: list[str] = Field(default_factory=list)


class RuntimeStatusResponse(BaseModel):
    current: Optional[RuntimeReleaseInfo] = None
    previous: Optional[RuntimeReleaseInfo] = None
    llama_build: Optional[int] = Field(None, description="Build annoncé par le binaire servi (--version)")
    pinned_tag: str = Field(..., description="Release épinglée : socle de setup et plancher de sécurité")
    console_updates: bool = Field(
        ..., description="L'unité evaruntime-runtime-update est installée : la console peut déclencher",
    )
    pending: bool = Field(..., description="Une demande attend d'être prise en charge par l'unité")
    job: Optional[RuntimeJobStatus] = None
    command: str = Field(..., description="Commande équivalente sur l'hôte")


class RuntimeLatestResponse(BaseModel):
    tag: str
    build: int
    published_at: str
    backends: list[str] = Field(..., description="Binaires publiés, « backend/architecture »")
    newer: bool = Field(..., description="Plus récente que la release servie")


class RuntimeActionRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    action: Literal["update", "rollback"]


class RuntimeActionResponse(BaseModel):
    action: Literal["update", "rollback"]
    requested_at: str


# ── Hugging Face depuis la console (/admin/hub/*) ─────────────────────────────

class HubResolveRequest(BaseModel):
    """Corps de requête pour POST /admin/hub/resolve."""
    model_config = ConfigDict(strict=True, extra="forbid")

    reference: str = Field(
        ..., min_length=3, max_length=300,
        description="Dépôt Hugging Face : org/nom, org/nom:quantisation ou l'URL de sa page",
    )
    ctx_size: Optional[int] = Field(
        None, ge=512, le=1_048_576,
        description="Contexte servi pour l'estimation (défaut : 8 192, borné par celui du modèle)",
    )


class HubLicenseRefResponse(BaseModel):
    id: str
    url: Optional[str] = None
    repo_id: Optional[str] = None
    permissive: bool


class HubLicenseResponse(BaseModel):
    base_model: HubLicenseRefResponse
    fine_tune: HubLicenseRefResponse
    permissive: bool
    acceptance_required: bool
    usage_terms: Optional[str] = None
    notes: Optional[str] = None


class HubVariantResponse(BaseModel):
    label: str
    file_count: int
    size_bytes: int
    estimated_gb: float = Field(..., description="Mémoire estimée au contexte demandé (poids + KV + surcoût, ×1,2)")
    fits: bool = Field(..., description="L'estimation tient dans le budget d'un hôte d'inférence")
    max_ctx_size: Optional[int] = Field(
        None, description="Plus grand contexte qui tient (0 : aucun) ; null si le coût KV est inconnu",
    )
    degraded: bool = Field(..., description="Moins de ~3 bits par poids : qualité nettement dégradée")
    unquantized: bool
    catalogued: bool = Field(..., description="Entrée revue du catalogue EVARuntime")
    model_id: str
    registered: bool


class HubProjectorResponse(BaseModel):
    label: str = Field(..., description="Format du projecteur (F16, BF16, Q8_0…), ou son nom de fichier")
    file_name: str = Field(..., description="Nom du fichier dans le dépôt")
    size_bytes: int
    compat: Literal["compatible", "incompatible", "unknown"] = Field(
        ...,
        description=(
            "Lu sur les en-têtes distants : la dimension produite par le projecteur doit être celle "
            "du modèle texte (règle de llama.cpp). unknown : vérifiée seulement au chargement"
        ),
    )
    detail: str
    has_audio: Optional[bool] = Field(None, description="Le projecteur encode aussi l'audio (non exposé)")


class HubVisionResponse(BaseModel):
    available: bool = Field(
        ..., description="Un projecteur utilisable est publié, et l'entrée n'est pas fixée par le catalogue",
    )
    default_enabled: bool = Field(..., description="La console coche la vision d'office")
    recommended: Optional[str] = Field(None, description="Projecteur retenu sans choix explicite")
    task: Optional[str] = Field(None, description="Tâche déclarée par Hugging Face (ex. image-text-to-text)")
    projectors: list[HubProjectorResponse]


class HubResolveResponse(BaseModel):
    requested_repo_id: str
    repo_id: str = Field(..., description="Dépôt GGUF retenu (une conversion si le dépôt demandé n'en a pas)")
    repo_url: str = Field(..., description="Page du dépôt retenu sur Hugging Face")
    revision: str
    converted: bool
    architecture: Optional[str] = None
    is_moe: bool
    context_length: Optional[int] = None
    estimation_basis: Literal["gguf_header", "file_size"]
    kv_bytes_per_token: Optional[int] = None
    runtime_overhead_bytes: int
    safety_margin: float
    budget_gb: float
    ctx_size: int
    default_variant: str
    recommended: Optional[str] = Field(None, description="La quantisation la plus fidèle qui tient ; null : aucune")
    variants: list[HubVariantResponse]
    license: HubLicenseResponse
    download_dir: Optional[str] = None
    download_problem: Optional[str] = None
    outbound_proxy: Optional[str] = Field(
        None,
        description=(
            "Proxy HTTP par lequel la gateway joint Hugging Face (DOWNLOAD_PROXY, sinon https_proxy "
            "du service) ; null : connexion directe"
        ),
    )
    vision: HubVisionResponse = Field(
        ..., description="Projecteurs multimodaux (mmproj) du dépôt : la vision proposée à l'opérateur",
    )


class HubPullRequest(BaseModel):
    """Corps de requête pour POST /admin/hub/pulls."""
    model_config = ConfigDict(strict=True, extra="forbid")

    reference: str = Field(
        ..., min_length=3, max_length=300,
        description="org/nom:quantisation, tel que rendu par l'estimation",
    )
    revision: str = Field(
        ..., pattern=r"^[0-9a-f]{40}$",
        description="Révision lue par l'estimation : un dépôt modifié depuis est refusé",
    )
    ctx_size: int = Field(..., ge=512, le=1_048_576)
    accept_license: bool = Field(False, description="Acceptation explicite de la licence affichée")
    purpose: Literal["model", "draft"] = Field(
        "model",
        description="draft : le fichier est téléchargé sans être inscrit au registre, "
                    "pour servir de modèle draft à un autre",
    )
    vision: bool = Field(
        False,
        description="Télécharge aussi le projecteur multimodal (mmproj) du dépôt et inscrit la "
                    "capability vision ; refusé pour un draft",
    )
    projector: Optional[str] = Field(
        None, min_length=1, max_length=205, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="Projecteur choisi (libellé ou nom de fichier rendu par l'estimation) ; "
                    "défaut : celui que l'estimation recommande",
    )


class HubPullJobResponse(BaseModel):
    job_id: str
    purpose: Literal["model", "draft"] = "model"
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    phase: Literal["queued", "license", "downloading", "registering", "done"]
    reference: str
    repo_id: str
    revision: str
    variant: str
    vision: bool = Field(False, description="Le projecteur multimodal est téléchargé avec les poids")
    projector: Optional[str] = None
    model_id: str
    ctx_size: int
    total_bytes: int
    downloaded_bytes: int
    estimated_gb: float
    estimation_basis: str
    vram_gb: Optional[float] = None
    download_dir: str
    artifact_path: Optional[str] = Field(
        None, description="Fichier téléchargé (premier shard), une fois le job terminé",
    )
    cancel_requested: bool
    started_at: str
    finished_at: Optional[str] = None
    error: Optional[str] = None


# ── Conseiller (GET /admin/models/{id}/advice) ────────────────────────────────

class AdviceFinding(BaseModel):
    """Un constat chiffré, avec sa correction prête à appliquer."""
    id: str
    category: Literal[
        "memory", "context", "throughput", "acceleration", "quality", "measurement", "stability",
    ]
    severity: Literal["blocker", "warning", "opportunity", "info"]
    title: str
    detail: str
    confidence: Literal["measured", "computed", "heuristic"] = Field(
        ..., description="measured : relevé de llama-server ; computed : déduit de l'en-tête ; "
                         "heuristic : bonne pratique à confirmer par une mesure",
    )
    patch: Optional[dict[str, Any]] = Field(
        None,
        description="Changement du registre : llama_params (fusionné dans la config courante), "
                    "speculative (remplacé, null le désactive), vram_gb",
    )
    action: Optional[dict[str, Any]] = Field(
        None, description="benchmark | baseline | ab_test | search_hub_drafts | convert",
    )
    evidence: dict[str, Any] = Field(default_factory=dict)
    docs: Optional[str] = None
    memory_delta_gb: Optional[float] = Field(
        None, description="Variation de l'empreinte si le patch est appliqué",
    )
    fits_after: Optional[bool] = None


class MemoryComponentResponse(BaseModel):
    key: str
    label: str
    device_gb: float
    host_gb: float
    source: Literal["measured", "computed", "estimated"]
    note: Optional[str] = None


class MemoryPlanResponse(BaseModel):
    components: list[MemoryComponentResponse]
    device_gb: float
    host_gb: float
    footprint_gb: float
    budget_gb: float
    headroom_gb: float
    fits: bool
    unified: bool
    ram_total_gb: Optional[float] = None
    recommended_vram_gb: float
    kv_bytes_per_token: Optional[float] = None
    kv_source: Optional[Literal["measured", "computed", "estimated"]] = None
    draft_kv_bytes_per_token: Optional[float] = None
    measured_share: float
    # Plafond du cache de prompt de llama-server (RAM de l'hôte, hors empreinte) :
    # -1 = sans limite, 0 = désactivé.
    prompt_cache_mib: Optional[int] = None
    prompt_cache_configured: Optional[bool] = None
    ctx_size: int
    notes: list[str] = Field(default_factory=list)


class DraftCompatResponse(BaseModel):
    status: Literal["compatible", "incompatible", "unknown"]
    confidence: Literal["verified", "partial", "none"]
    reasons: list[str] = Field(default_factory=list)


class DraftCandidateResponse(BaseModel):
    origin: Literal["local", "hub"]
    label: str
    size_bytes: int
    size_gb: float
    size_ratio: float
    useful: bool
    compat: DraftCompatResponse
    path: Optional[str] = None
    reference: Optional[str] = None
    repo_id: Optional[str] = None
    revision: Optional[str] = None
    quant: Optional[str] = None
    license: Optional[str] = None
    family: Optional[str] = None
    provenance: Optional[Literal["curated", "operator", "discovered"]] = Field(
        None,
        description="Candidat Hugging Face : table revue (curated), dépôt saisi (operator) "
                    "ou recherche par éditeur et famille (discovered). Null sur disque.",
    )
    spec_type: Literal["draft", "mtp", "eagle3", "dflash", "dflash2"] = Field(
        "draft",
        description=(
            "Type de speculative decoding attendu par ce fichier "
            "(draft, mtp compagnon, eagle3, dflash, dflash2)."
        ),
    )


class AdvancedDraftOptionResponse(BaseModel):
    method: Literal["eagle3", "dflash"]
    repo_id: str
    target_hint: str
    spec_type: str
    convert_command: str


class DraftFamilyResponse(BaseModel):
    key: str
    bases: list[str]


class AdviceDraftsResponse(BaseModel):
    local: list[DraftCandidateResponse]
    advanced: list[AdvancedDraftOptionResponse]
    hub_families: list[DraftFamilyResponse]


class UsageProfileResponse(BaseModel):
    window_hours: int
    requests: int
    errors: int
    significant: bool
    peak_concurrency: int
    p95_concurrency: float
    p50_prompt_tokens: int
    p95_prompt_tokens: int
    p95_completion_tokens: int
    max_total_tokens: int
    generation_share: float
    # Lignes chronométrées par llama-server ; vides (None) sous 30 lignes.
    timed_requests: int = 0
    cache_hit_ratio: Optional[float] = Field(
        None, description="Part des tokens de prompt servie par le cache de prompt (0 à 1)",
    )
    p50_wait_ms: Optional[int] = Field(
        None, description="Attente médiane : durée - traitement du prompt - génération",
    )
    p95_wait_ms: Optional[int] = None
    prefill_time_share: Optional[float] = Field(
        None, description="Part du temps de calcul passée à traiter le prompt (0 à 1)",
    )
    concurrency_from_timings: bool = Field(
        False, description="La concurrence reconstruite vient surtout de lignes chronométrées",
    )


class AdviceSummaryResponse(BaseModel):
    blocker: int
    warning: int
    opportunity: int
    info: int


class ModelAdviceResponse(BaseModel):
    model_id: str
    generated_at: str
    header_readable: bool
    gguf: Optional[dict[str, Any]] = None
    draft_gguf: Optional[dict[str, Any]] = None
    hardware: dict[str, Any]
    config: dict[str, Any]
    memory: Optional[MemoryPlanResponse] = None
    measured: Optional[dict[str, Any]] = Field(
        None, description="Relevé du dernier chargement (buffers par appareil, caches KV)",
    )
    live: Optional[dict[str, Any]] = None
    usage: Optional[UsageProfileResponse] = None
    events: Optional[dict[str, Any]] = Field(
        None, description="Journal des 24 dernières heures : comptes par type, dernier crash, "
                          "dernier échec de chargement",
    )
    drafts: AdviceDraftsResponse
    findings: list[AdviceFinding]
    summary: AdviceSummaryResponse


class DraftSearchRequest(BaseModel):
    """Corps de POST /admin/models/{id}/drafts/search."""
    model_config = ConfigDict(strict=True, extra="forbid")

    reference: Optional[str] = Field(
        None, min_length=3, max_length=300,
        description="Dépôt supplémentaire à essayer (org/nom), en plus des familles connues",
    )


class DraftSearchResponse(BaseModel):
    candidates: list[DraftCandidateResponse]
    problems: list[str]
    searched: list[str] = Field(
        default_factory=list,
        description="Recherches Hub faites au-delà de la table (« éditeur · famille »)",
    )
    explanation: Optional[str] = Field(
        None, description="Pourquoi aucun candidat n'est utilisable ; null s'il y en a un",
    )
    alternatives: list[AdviceFinding] = Field(
        default_factory=list,
        description="Accélérations sans draft à télécharger (MTP, EAGLE-3/DFlash, ngram-mod), "
                    "rendues quand aucun candidat n'est utilisable",
    )


# ── Fiches de configuration mesurées (/admin/models/{id}/config-card) ─────────

_CARD_SHA256 = r"^[0-9a-f]{64}$"
CARD_LLAMA_PARAMS_MAX = 40


class _CardBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConfigCardRuntime(_CardBase):
    llama_cpp_release: Optional[str] = Field(None, max_length=32)


class ConfigCardHardware(_CardBase):
    gpu_names: list[str] = Field(default_factory=list, max_length=8)
    total_vram_gb: float = Field(..., ge=0, le=100_000)
    unified_memory: bool
    cpu_cores: int = Field(..., ge=1, le=100_000)
    os_family: str = Field("", max_length=32)

    @field_validator("gpu_names")
    @classmethod
    def _short_names(cls, names: list[str]) -> list[str]:
        if any(len(name) > 120 for name in names):
            raise ValueError("un nom de GPU dépasse 120 caractères")
        return names


class ConfigCardModel(_CardBase):
    architecture: str = Field(..., min_length=1, max_length=64)
    general_name: Optional[str] = Field(None, max_length=200)
    basename: Optional[str] = Field(None, max_length=200)
    size_label: Optional[str] = Field(None, max_length=32)
    quantization: list[str] = Field(default_factory=list, max_length=16)
    file_size_bytes: int = Field(..., ge=1, le=MAX_SQLITE_INTEGER)
    sha256: Optional[str] = Field(
        None, pattern=_CARD_SHA256, description="Empreinte attestée au registre, jamais calculée",
    )

    @field_validator("quantization")
    @classmethod
    def _short_quants(cls, values: list[str]) -> list[str]:
        if any(len(v) > 32 for v in values):
            raise ValueError("un type de quantisation dépasse 32 caractères")
        return values


class ConfigCardDraft(_CardBase):
    """Identité d'un draft d'après son en-tête : jamais son chemin ni son empreinte."""
    architecture: Optional[str] = Field(None, max_length=64)
    general_name: Optional[str] = Field(None, max_length=200)
    size_label: Optional[str] = Field(None, max_length=32)
    quantization: list[str] = Field(default_factory=list, max_length=16)
    file_size_bytes: Optional[int] = Field(None, ge=1, le=MAX_SQLITE_INTEGER)


class ConfigCardSpeculative(_CardBase):
    """Type et réglages du speculative decoding, sans fichier draft."""
    type: str = Field(..., min_length=1, max_length=32)
    draft_max: Optional[int] = Field(None, ge=0, le=1024)
    draft_min: Optional[int] = Field(None, ge=0, le=1024)
    draft_p_min: Optional[float] = Field(None, ge=0, le=1)
    draft_gpu_layers: Optional[int] = Field(None, ge=-1, le=10_000)
    draft_cache_type_k: Optional[str] = Field(None, max_length=16)
    draft_cache_type_v: Optional[str] = Field(None, max_length=16)
    ngram_n: Optional[int] = Field(None, ge=0, le=1024)
    ngram_m: Optional[int] = Field(None, ge=0, le=1024)


class ConfigCardConfig(_CardBase):
    llama_params: dict[str, Any] = Field(default_factory=dict)
    speculative: Optional[ConfigCardSpeculative] = None
    requires_draft: bool = Field(
        False, description="Le speculative de la fiche s'appuie sur un fichier draft non transféré",
    )
    draft: Optional[ConfigCardDraft] = None
    vram_gb: float = Field(..., gt=0, le=100_000)

    @field_validator("llama_params")
    @classmethod
    def _bounded_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        if len(params) > CARD_LLAMA_PARAMS_MAX:
            raise ValueError(f"au plus {CARD_LLAMA_PARAMS_MAX} paramètres llama.cpp")
        for key, value in params.items():
            if len(key) > 48:
                raise ValueError("nom de paramètre trop long")
            if value is not None and not isinstance(value, (bool, int, float, str)):
                raise ValueError(f"{key} : seuls les scalaires sont admis")
            if isinstance(value, str) and len(value) > 64:
                raise ValueError(f"{key} : valeur trop longue")
        return params


class ConfigCardStat(_CardBase):
    median: float
    min: Optional[float] = None
    max: Optional[float] = None
    n: Optional[int] = Field(None, ge=0, le=10_000)
    spread_pct: Optional[float] = None


class ConfigCardPrefill(_CardBase):
    tokens: int = Field(..., ge=0, le=10_000_000)
    tps: Optional[ConfigCardStat] = None


class ConfigCardObjective(_CardBase):
    key: Literal["latency", "decode", "prefill", "throughput"]
    prompt_tokens: Optional[int] = Field(None, ge=0, le=10_000_000)
    completion_tokens: Optional[int] = Field(None, ge=0, le=10_000_000)
    cache_ratio: Optional[float] = Field(None, ge=0, le=1)


class ConfigCardMemory(_CardBase):
    device_total_mib: Optional[float] = None
    host_total_mib: Optional[float] = None
    kv_bytes_per_token: Optional[float] = None
    layers_offloaded: Optional[int] = None
    layers_total: Optional[int] = None


class ConfigCardMeasurement(_CardBase):
    """Fait mesuré sur la machine d'origine : indicatif, jamais repris comme vérité locale."""
    source: Literal["benchmark", "experiment"]
    measured_at: Optional[str] = Field(None, max_length=40)
    objective: Optional[ConfigCardObjective] = None
    decode_tps: Optional[ConfigCardStat] = None
    prefill: list[ConfigCardPrefill] = Field(default_factory=list, max_length=16)
    aggregate_tps: Optional[float] = None
    concurrency_streams: Optional[int] = Field(None, ge=0, le=10_000)
    memory: Optional[ConfigCardMemory] = None
    drift_pct: Optional[float] = None
    fidelity_floor_pct: Optional[float] = None
    disturbed: bool = False


class ConfigCard(_CardBase):
    """Fiche de configuration : une configuration, ce qu'elle a mesuré, sans rien d'identifiant."""
    schema_version: Literal[1]
    created_at: str = Field(..., max_length=40)
    runtime: ConfigCardRuntime
    hardware: ConfigCardHardware
    model: ConfigCardModel
    config: ConfigCardConfig
    measurements: list[ConfigCardMeasurement] = Field(..., min_length=1, max_length=4)

