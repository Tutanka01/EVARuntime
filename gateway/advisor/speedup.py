"""
Gain attendu du speculative decoding par un modèle draft (Leviathan et al., 2023).

À chaque itération, la cible fait UNE passe de vérification et le draft `g`
passes. Avec `a` la probabilité qu'un token proposé soit accepté (supposée
identique d'un token à l'autre), le nombre attendu de tokens produits par
itération est ``(1 - a**(g+1)) / (1 - a)`` ; le coût d'une itération vaut
``g*c + 1`` passes de la cible, `c` étant le coût d'une passe du draft rapporté
à celui d'une passe de la cible. Le gain est le rapport des deux : au-dessus de
1, le draft accélère ; en dessous, il ralentit.

Module pur. Les entrées réelles sont des approximations (taux observé
accepted/drafted pour `a`, rapport des tailles de fichier pour `c`) : le
résultat est une estimation, à confirmer par une mesure A/B.
"""
from __future__ import annotations

import math
from typing import Any

# En deçà, `a` est confondu avec 1 : la somme géométrique vaut alors g + 1.
_ALMOST_ONE = 1e-9


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def expected_speedup(acceptance: float, draft_tokens: int, cost_ratio: float) -> float | None:
    """
    Accélération attendue de la génération, ou None si une entrée est invalide.

    `acceptance` : taux d'acceptation par token, dans [0, 1] ; `draft_tokens` :
    tokens proposés par itération (`draft_max`), entier ≥ 1 ; `cost_ratio` : coût
    d'une passe du draft rapporté à une passe de la cible, ≥ 0.
    """
    if not (_is_number(acceptance) and _is_number(cost_ratio)):
        return None
    if isinstance(draft_tokens, bool) or not isinstance(draft_tokens, int) or draft_tokens < 1:
        return None
    a, c = float(acceptance), float(cost_ratio)
    if not 0.0 <= a <= 1.0 or c < 0.0:
        return None
    if 1.0 - a < _ALMOST_ONE:
        tokens = float(draft_tokens + 1)
    else:
        tokens = (1.0 - a ** (draft_tokens + 1)) / (1.0 - a)
    return tokens / (draft_tokens * c + 1.0)
