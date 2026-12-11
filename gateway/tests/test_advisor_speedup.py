"""Gain attendu du speculative decoding (Leviathan et al. 2023) : formule et bornes."""
from __future__ import annotations

import math

import pytest

from advisor.speedup import expected_speedup


def test_formule_de_leviathan() -> None:
    # a = 0,8, g = 4, c = 0,1 : (1 - 0,8^5) / (0,2 × 1,4) = 0,67232 / 0,28.
    assert expected_speedup(0.8, 4, 0.1) == pytest.approx((1 - 0.8 ** 5) / (0.2 * 1.4))


def test_draft_gratuit_donne_le_nombre_attendu_de_tokens() -> None:
    assert expected_speedup(0.5, 3, 0.0) == pytest.approx(1 + 0.5 + 0.25 + 0.125)


def test_acceptation_nulle_ne_fait_que_couter() -> None:
    # Un seul token par itération (celui de la cible), pour g passes de draft en plus.
    assert expected_speedup(0.0, 4, 0.25) == pytest.approx(1 / 2.0)


def test_acceptation_totale_est_la_limite_g_plus_un() -> None:
    assert expected_speedup(1.0, 4, 0.1) == pytest.approx(5 / 1.4)
    # Continuité avec la formule générale au voisinage de 1.
    assert expected_speedup(1 - 1e-6, 4, 0.1) == pytest.approx(expected_speedup(1.0, 4, 0.1), rel=1e-4)


def test_le_point_d_equilibre_depend_du_cout_du_draft() -> None:
    # Même acceptation (50 %), même g : un draft léger accélère, un lourd ralentit.
    assert expected_speedup(0.5, 8, 0.02) > 1.0
    assert expected_speedup(0.5, 8, 0.3) < 1.0
    # L'acceptation fait basculer un même draft de part et d'autre de 1.
    assert expected_speedup(0.3, 8, 0.1) < 1.0 < expected_speedup(0.7, 8, 0.1)


@pytest.mark.parametrize(
    ("acceptance", "draft_tokens", "cost_ratio"),
    [
        (-0.1, 4, 0.1), (1.1, 4, 0.1), (math.nan, 4, 0.1), (math.inf, 4, 0.1),
        (0.5, 0, 0.1), (0.5, -2, 0.1), (0.5, 2.5, 0.1), (0.5, True, 0.1),
        (0.5, 4, -0.1), (0.5, 4, math.nan), (0.5, 4, math.inf),
        ("0.5", 4, 0.1), (0.5, 4, None),
    ],
)
def test_entrees_invalides_rendent_none(acceptance, draft_tokens, cost_ratio) -> None:
    assert expected_speedup(acceptance, draft_tokens, cost_ratio) is None
    # Contrôle positif : les mêmes valeurs valides donnent bien un nombre.
    assert expected_speedup(0.5, 4, 0.1) is not None
