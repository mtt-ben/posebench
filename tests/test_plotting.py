"""Tests de plotting.py : placement des étiquettes sans chevauchement, format des nombres."""

from pathlib import Path

import numpy as np
import pytest

from posebench.config import load_config
from posebench.plotting import fr, lang_dir, level_label, num, spread_labels


def test_spread_labels_keeps_far_labels_and_separates_close_ones():
    y = np.array([10.0, 50.0, 50.5, 90.0])
    out = spread_labels(y, min_gap=4.0)
    assert np.all(np.diff(np.sort(out)) >= 4.0 - 1e-9)
    assert np.allclose(out[[0, 3]], y[[0, 3]])          # étiquettes isolées : pas bougées
    assert np.argsort(out).tolist() == np.argsort(y).tolist()  # ordre gardé


def test_fr_format():
    assert fr(-24.44) == "−24,4"
    assert fr(2.0, 2) == "2,00"


def test_num_english_uses_point():
    assert num(-24.44, 1, "en") == "−24.4"
    assert num(2.0, 2, "fr") == "2,00"


def test_lang_dir_and_level_label():
    base = Path("results/figures")
    assert lang_dir(base, "fr") == base
    assert lang_dir(base, "en") == base / "en"
    with pytest.raises(ValueError):
        lang_dir(base, "de")
    cfg = load_config()
    assert level_label(cfg, "easy", "fr") == "facile"
    assert level_label(cfg, "easy", "en") == "easy"
    assert level_label(cfg, "all", "en") == "all"
