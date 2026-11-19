"""Tests de plotting.py : placement des étiquettes sans chevauchement, format des nombres."""

import numpy as np

from posebench.plotting import fr, spread_labels


def test_spread_labels_keeps_far_labels_and_separates_close_ones():
    y = np.array([10.0, 50.0, 50.5, 90.0])
    out = spread_labels(y, min_gap=4.0)
    assert np.all(np.diff(np.sort(out)) >= 4.0 - 1e-9)
    assert np.allclose(out[[0, 3]], y[[0, 3]])          # étiquettes isolées : pas bougées
    assert np.argsort(out).tolist() == np.argsort(y).tolist()  # ordre gardé


def test_fr_format():
    assert fr(-24.44) == "−24,4"
    assert fr(2.0, 2) == "2,00"
