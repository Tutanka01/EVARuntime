"""
Authentification par Bearer token.

Flux :
1. Client envoie : Authorization: Bearer llmgw-<token>
2. On hash SHA-256 le token
3. On cherche le hash dans api_keys (+ user actif + clé active + non expirée)
4. On retourne le dict user+key ou on lève une 401

On ne stocke jamais la clé brute — seulement son hash.
La mise à jour de last_used est faite en fire-and-forget (hors critical path),
au plus une fois par clé et par minute.
"""
from __future__ import annotations

import logging
import secrets
import time
from collections import OrderedDict

from fastapi import HTTPException, Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import database as db
import live_stats
from background import fire_and_forget

log = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Security(_bearer),
    # `Request` et non `Request | None` : FastAPI ne l'injecte que sous ce type.
    request: Request = None,
) -> dict:
    """
    Dependency FastAPI : injecte le dict user+key dans les routes protégées.
    Lève HTTPException 401 si invalide.

    Passage obligé de toute requête d'inférence, exactement une fois : c'est
    ici que son arrivée est comptée. `endpoint` est vide sur les autres routes
    (`/v1/models`, `/v1/capacity`), qui ne comptent ni arrivée ni refus.
    """
    endpoint = live_stats.endpoint_for_scope(request.scope) if request is not None else ""
    if endpoint:
        live_stats.note_arrival()

    if not credentials or credentials.scheme.lower() != "bearer":
        if endpoint:
            live_stats.record_refusal("auth_missing", 401, endpoint=endpoint)
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "En-tête Authorization manquant ou invalide. "
                               "Format attendu : Bearer <votre_clé_api>",
                    "type": "authentication_error",
                    "code": "401",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    raw_key = credentials.credentials
    try:
        user = await db.lookup_key(raw_key)
    except Exception:
        if endpoint:
            live_stats.record_refusal("internal", 500, endpoint=endpoint)
        raise

    if user is None:
        if endpoint:
            live_stats.record_refusal("auth_invalid", 401, endpoint=endpoint)
        log.warning("Tentative d'authentification avec une clé invalide ou révoquée.")
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Clé API invalide, révoquée ou expirée.",
                    "type": "authentication_error",
                    "code": "401",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Mise à jour last_used en arrière-plan — non bloquant, et au plus une
    # écriture par clé et par minute (voir `_should_touch_last_used`).
    if _should_touch_last_used(user["key_id"]):
        fire_and_forget(db.touch_key_last_used(user["key_id"]), name="touch_key_last_used")

    return user


# `last_used` est une information d'administration (« cette clé sert-elle
# encore ? »), pas un journal : l'écrire à CHAQUE requête coûtait une
# transaction SQLite par appel authentifié, en concurrence avec `log_usage`
# pour l'unique verrou d'écriture. Une écriture par clé et par minute suffit ;
# la précision affichée par l'admin et la CLI devient ~1 min. L'historique
# exact des appels reste dans `usage_log`.
LAST_USED_DEBOUNCE_SECONDS = 60.0
# Borne de la table en mémoire. Ordonnée par date d'écriture (la plus
# ancienne en tête) : l'éviction retire la tête, en O(1) amorti. Évincer une
# clé encore récente coûte au pire une écriture `last_used` de plus.
_LAST_USED_MAX_ENTRIES = 10_000
_last_used_written: OrderedDict[int, float] = OrderedDict()
# Horloge injectable : les tests la remplacent sans toucher à `time.monotonic`
# du processus (que la boucle asyncio utilise aussi).
_clock = time.monotonic


def _should_touch_last_used(key_id: int) -> bool:
    """
    True si `last_used` de cette clé doit être réécrit maintenant.

    État par processus : un redémarrage provoque au pire une écriture de plus
    par clé. Aucun cache d'authentification n'est introduit — `lookup_key`
    interroge toujours la base, une révocation reste effective immédiatement.
    """
    now = _clock()
    last = _last_used_written.get(key_id)
    if last is not None and now - last < LAST_USED_DEBOUNCE_SECONDS:
        return False
    _last_used_written[key_id] = now
    _last_used_written.move_to_end(key_id)
    cutoff = now - LAST_USED_DEBOUNCE_SECONDS
    while _last_used_written:
        oldest_key = next(iter(_last_used_written))
        if (
            _last_used_written[oldest_key] >= cutoff
            and len(_last_used_written) <= _LAST_USED_MAX_ENTRIES
        ):
            break
        del _last_used_written[oldest_key]
    return True


async def require_admin(
    credentials: HTTPAuthorizationCredentials | None = Security(_bearer),
) -> None:
    """
    Dependency pour les routes /admin.
    Vérifie que le header Authorization: Bearer <ADMIN_SECRET> est correct.
    En production, ces routes sont également filtrées par IP dans nginx.

    Fail-closed : si ADMIN_SECRET est vide, laissé à sa valeur d'exemple ou
    trop court (< SECRET_MIN_LENGTH), les routes admin sont désactivées plutôt
    que protégées par un secret prévisible.
    """
    from config import SECRET_MIN_LENGTH, settings  # import local pour éviter la circularité

    if settings.admin_secret_is_weak():
        log.critical(
            "Tentative d'accès admin alors qu'ADMIN_SECRET est absent, "
            "placeholder ou plus court que %d caractères. Routes admin "
            "désactivées (fail-closed).",
            SECRET_MIN_LENGTH,
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Administration désactivée : ADMIN_SECRET non configuré ou "
                "trop faible sur le serveur."
            ),
        )

    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=403, detail="Accès refusé.")

    # Comparaison constant-time — évite les attaques par timing sur le secret
    if not secrets.compare_digest(
        credentials.credentials.encode(), settings.admin_secret.encode()
    ):
        raise HTTPException(status_code=403, detail="Secret admin incorrect.")
