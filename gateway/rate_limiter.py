"""
Rate limiting par fenêtre glissante en mémoire.

Algorithme : sliding window log
- On conserve une deque de timestamps de requêtes par user_id
- À chaque requête, on purge les entrées hors de la fenêtre d'1 minute
- Si le nombre restant >= rpm_limit, on refuse

Pas de Redis nécessaire à l'échelle universitaire (centaines d'users).
L'état est en mémoire : redémarrer la gateway remet les compteurs à zéro.
C'est acceptable — les limites sont par minute, pas par heure.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque

from fastapi import Depends, HTTPException, Request

import database as db
import live_stats
from auth import get_current_user


class SlidingWindowRateLimiter:
    def __init__(self) -> None:
        # user_id → deque de timestamps (float, monotonic)
        self._windows: dict[int, deque[float]] = {}
        self._lock = asyncio.Lock()

    async def is_allowed(self, user_id: int, rpm_limit: int) -> bool:
        """
        Retourne True si la requête est autorisée.
        Enregistre le timestamp si autorisée.
        """
        now = time.monotonic()
        window_start = now - 60.0

        async with self._lock:
            if user_id not in self._windows:
                self._windows[user_id] = deque()

            window = self._windows[user_id]

            # Purger les entrées expirées (oldest-first dans deque)
            while window and window[0] < window_start:
                window.popleft()

            if len(window) >= rpm_limit:
                return False

            window.append(now)
            return True

    def current_count(self, user_id: int) -> int:
        """Requêtes admises dans les 60 dernières secondes, sans en enregistrer une."""
        window_start = time.monotonic() - 60.0
        return sum(1 for t in self._windows.get(user_id, ()) if t >= window_start)


# Instance unique pour toute l'application
_limiter = SlidingWindowRateLimiter()


def current_rpm(user_id: int) -> int:
    """Débit instantané vu par le limiteur (console d'administration)."""
    return _limiter.current_count(user_id)


# ── Suivi des tokens en vol (quota mensuel strict) ───────────────────────────
#
# `database.tokens_used_for_quota` ne connaît que les requêtes déjà écrites en
# base. Ce registre mémoire suit en plus les tokens en cours de consommation
# (prompts réservés, sorties bornées en non-streaming, tokens comptés au fil de
# l'eau en streaming) pour empêcher plusieurs requêtes parallèles de dépasser
# `monthly_token_limit` et couper un stream dès que le plafond est atteint.
_in_flight_tokens: dict[object, int] = {}


def in_flight_tokens(user_id: object) -> int:
    """Tokens actuellement réservés ou streamés (non encore persistés) pour `user_id`."""
    return _in_flight_tokens.get(user_id, 0)


def total_in_flight_tokens() -> int:
    """Tokens réservés par toutes les requêtes en vol des comptes à quota."""
    return sum(_in_flight_tokens.values())


def reset_in_flight_quotas() -> None:
    """Réinitialise le registre en vol (tests)."""
    _in_flight_tokens.clear()


def _add_in_flight(user_id: object, delta: int) -> None:
    if delta == 0:
        return
    new_total = _in_flight_tokens.get(user_id, 0) + delta
    if new_total <= 0:
        _in_flight_tokens.pop(user_id, None)
    else:
        _in_flight_tokens[user_id] = new_total


class QuotaLease:
    """
    Réservation de quota en vol pour UNE requête d'un compte limité.

    Chaque méthode est synchrone (aucun `await`) : sur la boucle asyncio
    mono-processus, la vérification et la mise à jour de `_in_flight_tokens`
    sont atomiques. `release()` est idempotent et doit toujours être appelé en
    fin de vie (après `db.log_usage` si une ligne est écrite, sinon aussitôt).
    """

    def __init__(
        self,
        *,
        user_id: object,
        monthly_limit: int,
        base_used: int,
        base_logged: int,
        prompt_estimate: int,
        initial_reserved: int,
    ) -> None:
        self.user_id = user_id
        self.monthly_limit = monthly_limit
        self._base_used = base_used
        self._base_logged = base_logged
        self.prompt_estimate = prompt_estimate
        self.streamed_tokens = 0
        self._reserved = max(0, initial_reserved)
        self._released = False
        _add_in_flight(user_id, self._reserved)

    def current_total_used(self) -> int:
        """Total courant (persisté + en vol de toutes les requêtes du compte)."""
        persisted = db.quota_used_live(self.user_id, self._base_used, self._base_logged)
        return persisted + in_flight_tokens(self.user_id)

    @property
    def reserved_tokens(self) -> int:
        """Réservation encore tenue en vol (prompt + sortie non encore imputée)."""
        return self._reserved

    def consume_stream_tokens(self, count: int = 1) -> bool:
        """
        Débite `count` tokens générés en streaming AVANT de les relayer au client.

        Retourne False sans rien débiter si cet ajout dépasserait `monthly_limit` :
        l'appelant doit alors couper le stream immédiatement.
        """
        if self._released or count <= 0:
            return True
        if self.current_total_used() + count > self.monthly_limit:
            return False
        self.streamed_tokens += count
        self._reserved += count
        _add_in_flight(self.user_id, count)
        return True

    def set_tokens(self, tokens: int) -> None:
        """
        Ajuste la réservation au total réellement consommé juste avant l'écriture
        asynchrone de `usage_log`, pour libérer immédiatement l'excédent réservé.
        """
        if self._released:
            return
        target = max(0, int(tokens))
        delta = target - self._reserved
        if delta != 0:
            self._reserved = target
            _add_in_flight(self.user_id, delta)

    def release(self) -> None:
        """Libère la part encore tenue en mémoire. Idempotent."""
        if self._released:
            return
        self._released = True
        if self._reserved:
            _add_in_flight(self.user_id, -self._reserved)
            self._reserved = 0


async def acquire_quota_lease(
    *,
    user_id: object,
    monthly_limit: int,
    prompt_estimate: int,
    is_streaming: bool,
    requested_output: int | None,
    max_output_fallback: int | None = None,
    require_output_room: bool = True,
) -> tuple[QuotaLease | None, int, int]:
    """
    Vérifie le quota mensuel (persisté + en vol) et crée une réservation atomique.

    Retourne `(lease, output_budget, used_snapshot)` :
      - `lease is None` signifie que le quota ne permet pas cette requête
        (`used_snapshot` sert au message 429) ;
      - sinon `output_budget` est le plafond maximal de tokens de sortie autorisé
        pour cette requête (à appliquer sur `max_tokens`/`n_predict`).
    """
    base_used = await db.tokens_used_for_quota(user_id)
    base_logged = db.quota_logged_counter(user_id)
    # Aucun await entre ce point et la création du QuotaLease : la décision
    # d'admission et la réservation en vol sont atomiques.
    used_now = base_used + in_flight_tokens(user_id)
    remaining = monthly_limit - used_now
    if remaining <= 0:
        return None, 0, used_now

    prompt_est = max(0, int(prompt_estimate))
    output_budget = remaining - prompt_est
    if require_output_room:
        # Si le client demande explicitement 0 token de sortie, seul le prompt
        # doit tenir ; sinon il faut au moins 1 token générable.
        if requested_output == 0:
            if output_budget < 0:
                return None, 0, used_now
        elif output_budget <= 0:
            return None, 0, used_now
    elif output_budget < 0:
        return None, 0, used_now

    output_budget = max(0, output_budget)
    if is_streaming or not require_output_room:
        # En streaming, la sortie est comptée token par token avant envoi : on
        # ne bloque pas tout le budget restant au départ (évite la famine entre
        # streams parallèles). Pour les embeddings, il n'y a pas de sortie.
        initial_reserved = prompt_est
    else:
        # En non-streaming, la sortie n'est connue qu'à la fin : on réserve la
        # borne effective (demandée par le client, sinon ctx_size du modèle),
        # plafonnée au contexte du modèle ET au budget restant. Sans le plafond
        # ctx_size, un client demandant max_tokens=50000 sur ctx_size=4096
        # immobiliserait une réserve fantôme et serait surfacturé sur échec.
        effective_cap = output_budget
        if max_output_fallback is not None and max_output_fallback > 0:
            effective_cap = min(effective_cap, max_output_fallback)
        if requested_output is not None:
            output_reserve = min(requested_output, effective_cap)
        else:
            output_reserve = effective_cap
        initial_reserved = prompt_est + output_reserve

    lease = QuotaLease(
        user_id=user_id,
        monthly_limit=monthly_limit,
        base_used=base_used,
        base_logged=base_logged,
        prompt_estimate=prompt_est,
        initial_reserved=initial_reserved,
    )
    return lease, output_budget, used_now


async def check_rate_limit(
    user: dict = Depends(get_current_user),
    request: Request = None,
) -> dict:
    """
    Dependency FastAPI combinant auth + rate limiting + quota mensuel.
    Injecter cette dependency dans toutes les routes /v1/*.
    """
    endpoint = live_stats.endpoint_for_scope(request.scope) if request is not None else ""

    def refused(reason: str, status: int) -> None:
        if endpoint:
            live_stats.record_refusal(
                reason, status, endpoint=endpoint, user_id=user["user_id"]
            )

    rpm_limit = user.get("rpm_limit", 20)

    if rpm_limit > 0 and not await _limiter.is_allowed(user["user_id"], rpm_limit):
        refused("rate_limit", 429)
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "message": f"Limite de débit dépassée. Maximum {rpm_limit} requêtes/minute.",
                    "type": "rate_limit_error",
                    "code": "429",
                }
            },
            headers={
                "Retry-After": "60",
                "X-RateLimit-Limit": str(rpm_limit),
                "X-RateLimit-Reset": "60",
            },
        )

    # Quota mensuel de tokens — fenêtre glissante de 30 jours, cohérente avec
    # le dashboard (tokens_30d). 0 = illimité. Inclut les tokens en vol.
    monthly_limit = int(user.get("monthly_token_limit") or 0)
    if monthly_limit > 0:
        try:
            persisted = await db.tokens_used_for_quota(user["user_id"])
        except Exception:
            refused("internal", 500)
            raise
        used = persisted + in_flight_tokens(user["user_id"])
        if used >= monthly_limit:
            refused("quota", 429)
            raise HTTPException(
                status_code=429,
                detail={
                    "error": {
                        "message": (
                            f"Quota de tokens atteint "
                            f"({used:,}/{monthly_limit:,} sur 30 jours glissants)."
                        ),
                        "type": "rate_limit_error",
                        "code": "429",
                    }
                },
            )

    return user
