"""Tests de metrics.py sur de petits exemples calculés à la main."""

import pytest

from posebench.metrics import domain_gap, pose_auc, pose_error_deg, summarize


def test_pose_error_takes_max_and_failure_value():
    assert pose_error_deg(2.0, 7.0, True, 180) == 7.0
    assert pose_error_deg(0.1, 0.1, False, 180) == 180.0


def test_auc_perfect_and_hopeless():
    # Erreur nulle partout -> AUC = 1 ; erreurs toutes au-dessus du seuil -> AUC = 0
    assert pose_auc([0, 0, 0], [5])[5] == pytest.approx(1.0)
    assert pose_auc([30, 50, 180], [5, 10, 20]) == pytest.approx({5: 0.0, 10: 0.0, 20: 0.0})


def test_auc_single_pair_hand_computed():
    # Courbe : points (0, 0), (5, 1), puis plat jusqu'à 10.
    # Aire = triangle 5 * 1 / 2 + rectangle 5 * 1 = 7,5 ; divisée par 10 -> 0,75
    assert pose_auc([5], [10])[10] == pytest.approx(0.75)


def test_auc_two_pairs_hand_computed():
    # Paires à 0° et 20°, seuil 10° : la moitié des paires est réussie dès 0°, l'autre jamais
    # -> courbe plate à 0,5 entre 0 et 10 -> AUC = 0,5
    assert pose_auc([0, 20], [10])[10] == pytest.approx(0.5)


def test_summarize():
    s = summarize([1.0, 3.0, 180.0, 180.0], [True, True, False, True], [5])
    assert s["median_error"] == pytest.approx(91.5)
    assert s["failure_rate"] == pytest.approx(0.25)
    assert s["n_pairs"] == 4
    assert 0 < s["auc@5"] < 0.5


def test_domain_gap_sign():
    assert domain_gap(0.30, 0.55) == pytest.approx(-0.25)
