"""Tests de la sélection des paires (pairs.py) et de la correction de la profondeur C3VD."""

import numpy as np
import pandas as pd
import pytest

from posebench.datasets.c3vd_undistort import undistort_depth
from posebench.pairs import (
    balanced_counts,
    c3vd_candidates,
    c3vd_keyframes,
    c3vd_overlap,
    eth3d_candidates,
    level_of,
    sample_per_level,
)
from tests.conftest import rotation_from_axis_angle

LEVELS = ["easy", "medium", "hard"]
K = np.array([[100.0, 0, 99.5], [0, 100.0, 99.5], [0, 0, 1]])


def cam_to_world(R_cw, position):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_cw, position
    return T


def test_level_of_uses_half_open_bins():
    bins = [[1, 3], [3, 6], [6, 12]]
    assert level_of(1.0, bins, LEVELS) == "easy"
    assert level_of(3.0, bins, LEVELS) == "medium"  # borne haute exclue
    assert level_of(11.99, bins, LEVELS) == "hard"
    assert level_of(0.5, bins, LEVELS) is None
    assert level_of(12.0, bins, LEVELS) is None


def test_sample_per_level_is_reproducible_and_capped():
    df = pd.DataFrame({"level": ["easy"] * 50 + ["medium"] * 5 + ["hard"] * 20, "id": range(75)})
    a = sample_per_level(df, LEVELS, 10, seed=0)
    b = sample_per_level(df, LEVELS, 10, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert a["level"].value_counts().to_dict() == {"easy": 10, "medium": 5, "hard": 10}
    assert a["id"].is_unique
    assert not a.equals(sample_per_level(df, LEVELS, 10, seed=1))


def test_c3vd_keyframes_skips_still_frames():
    # 0 -> 10 mm en 10 images (1 mm/image), puis 20 images presque immobiles (0,01 mm/image : 0,2 mm en tout)
    positions = [[0, 0, z] for z in range(11)] + [[0, 0, 10 + 0.01 * k] for k in range(1, 21)]
    poses = [cam_to_world(np.eye(3), p) for p in positions]
    assert c3vd_keyframes(poses, min_mm=0.25, min_deg=0.5) == list(range(11))
    # une rotation seule (1° par image, sans déplacement) suffit aussi à garder une image
    poses = [cam_to_world(rotation_from_axis_angle([0, 1, 0], k), [0, 0, 0]) for k in range(4)]
    assert c3vd_keyframes(poses, min_mm=0.25, min_deg=0.5) == [0, 1, 2, 3]


def test_c3vd_overlap_simple_cases():
    depth = np.full((200, 200), 50.0)  # mur plat à 50 mm, champ de vue ~90°
    assert c3vd_overlap(depth, depth, K, np.eye(3), np.zeros(3)) == pytest.approx(1.0)
    # déplacement latéral de la moitié de la largeur vue (le mur visible fait ~100 mm de large)
    assert c3vd_overlap(depth, depth, K, np.eye(3), np.array([-50.0, 0, 0])) == pytest.approx(0.5, abs=0.03)
    # caméra passée derrière le mur : rien n'est devant elle
    assert c3vd_overlap(depth, depth, K, np.eye(3), np.array([0, 0, -60.0])) == 0.0
    # un point qui tombe sur un pixel sans profondeur (coin noir) ne compte pas comme vu
    depth2 = depth.copy()
    depth2[:, 100:] = np.nan
    # (grille de 1 pixel sur 8 : 13 colonnes sur 25 à gauche -> 0,52)
    assert c3vd_overlap(depth, depth2, K, np.eye(3), np.zeros(3)) == pytest.approx(0.5, abs=0.03)


def test_c3vd_candidates_levels_and_overlap():
    # caméra qui avance tout droit le long de son axe (comme dans le côlon), 1 mm par image,
    # face à un mur à z = 40 mm : à la distance d, la part de l'image 1 encore visible vaut ((40-d)/40)²
    poses = [cam_to_world(np.eye(3), [0, 0, k]) for k in range(15)]
    depths = {k: np.full((200, 200), 40.0 - k) for k in range(15)}
    rows = c3vd_candidates("v", poses, [f"img{k}" for k in range(15)], depths, K,
                           [[1, 3], [3, 6], [6, 12]], LEVELS, keyframes=list(range(15)), min_overlap=0.6)
    pairs = {(r["image1"], r["image2"]): r for r in rows}
    assert pairs[("img0", "img1")]["level"] == "easy"
    assert pairs[("img0", "img5")]["level"] == "medium"
    assert pairs[("img0", "img8")]["level"] == "hard"           # recouvrement 0,64
    assert pairs[("img0", "img8")]["overlap"] == pytest.approx(0.64, abs=0.03)
    assert pairs[("img0", "img8")]["baseline"] == pytest.approx(8.0)
    assert pairs[("img0", "img8")]["rotation_deg"] == pytest.approx(0.0)
    assert ("img0", "img11") not in pairs                        # recouvrement 0,53 < 0,6
    assert ("img0", "img12") not in pairs                        # 12 mm : hors des intervalles
    assert all(1 <= r["baseline"] < 12 for r in rows)
    # même vidéo à l'envers (la caméra recule) : le recouvrement doit être le même (le plus petit des 2 sens)
    rev = list(reversed(range(15)))
    rows_back = c3vd_candidates("v", [poses[k] for k in rev], [f"img{k}" for k in rev], {i: depths[k] for i, k in enumerate(rev)},
                                K, [[1, 3], [3, 6], [6, 12]], LEVELS, keyframes=list(range(15)), min_overlap=0.6)
    back = {(r["image2"], r["image1"]): r["overlap"] for r in rows_back}
    assert back[("img0", "img8")] == pytest.approx(pairs[("img0", "img8")]["overlap"])
    assert ("img0", "img11") not in back


def _eth3d_image(name, yaw_deg, point_ids):
    """Caméra monde -> caméra placée à 5 unités de l'origine et tournée de yaw_deg autour de y."""
    R = rotation_from_axis_angle([0, 1, 0], yaw_deg)
    return {"path": name, "R": R, "t": np.array([0, 0, 5.0]), "point3d_ids": np.asarray(point_ids)}


def test_eth3d_candidates_levels_and_covisibility():
    images = [
        _eth3d_image("a", 0, range(0, 300)),
        _eth3d_image("b", 7, range(100, 400)),    # 7° de a, 200 points communs
        _eth3d_image("c", 15, range(250, 500)),   # 15° de a mais 50 points communs seulement
        _eth3d_image("d", 45, range(0, 300)),     # 45° de a : hors des intervalles
    ]
    rows = eth3d_candidates(images, "s", [[5, 10], [10, 20], [20, 30]], LEVELS, min_covisible=100)
    pairs = {(r["image1"], r["image2"]): r for r in rows}
    assert pairs[("a", "b")]["level"] == "easy"
    assert pairs[("a", "b")]["view_angle_deg"] == pytest.approx(7.0)
    assert pairs[("a", "b")]["n_covisible"] == 200
    assert pairs[("a", "b")]["overlap"] == pytest.approx(200 / 300)
    assert ("a", "c") not in pairs                       # trop peu de points communs
    assert pairs[("b", "c")]["level"] == "easy"           # 8°, 150 points communs
    assert ("a", "d") not in pairs and ("b", "d") not in pairs  # 45° et 38° : hors intervalles
    assert ("c", "d") not in pairs                       # 30° = borne haute exclue (et 50 points communs)


def test_undistort_depth_nearest_and_nan():
    depth = np.array([[10.0, 20.0], [np.nan, 40.0]])
    map_x = np.array([[0.2, 1.4], [0.0, 5.0]], np.float32)  # dernier pixel : hors de l'image
    map_y = np.array([[0.1, 0.0], [1.0, 0.0]], np.float32)
    out = undistort_depth(depth, map_x, map_y)
    assert out[0, 0] == 10.0 and out[0, 1] == 20.0           # plus proche voisin, pas de mélange
    assert np.isnan(out[1, 0]) and np.isnan(out[1, 1])        # pas de mesure / hors de l'image -> NaN


def test_eth3d_candidates_overlap_ratio_and_max_rotation():
    images = [
        _eth3d_image("a", 0, range(0, 3000)),
        _eth3d_image("b", 7, range(2850, 5850)),  # 150 points communs mais 5 % seulement -> limite
        _eth3d_image("c", 8, range(2900, 5900)),  # 100 points communs, 3,3 % -> rejeté si min 5 %
    ]
    rows = eth3d_candidates(images, "s", [[5, 10], [10, 20], [20, 30]], LEVELS, 100, min_overlap=0.05)
    names = {(r["image1"], r["image2"]) for r in rows}
    assert ("a", "b") in names and ("a", "c") not in names
    # photo prise penchée : même direction de visée à 7° près, mais tournée de 90° autour de son axe
    R_roll = rotation_from_axis_angle([0, 0, 1], 90) @ rotation_from_axis_angle([0, 1, 0], 7)
    tilted = {"path": "t", "R": R_roll, "t": np.array([0, 0, 5.0]), "point3d_ids": np.arange(3000)}
    rows = eth3d_candidates([images[0], tilted], "s", [[5, 10], [10, 20], [20, 30]], LEVELS, 100)
    assert rows and rows[0]["rotation_deg"] > 85         # sans limite : gardée
    assert eth3d_candidates([images[0], tilted], "s", [[5, 10], [10, 20], [20, 30]], LEVELS, 100,
                            max_rotation_deg=40) == []


def test_balanced_counts_water_filling():
    rng = np.random.default_rng(0)
    # 150 à répartir sur des scènes de tailles très différentes
    counts = balanced_counts([181, 23, 15, 20, 14, 4, 4, 0, 7, 7, 6, 7], 150, rng)
    assert counts.sum() == 150
    assert all(c == n for c, n in zip(counts, [181, 23, 15, 20, 14, 4, 4, 0, 7, 7, 6, 7]) if n <= 15)
    assert counts[0] < 60   # la grosse scène ne domine plus (au lieu de ~120 sur 150 au hasard)
    # division non exacte : écart d'au plus 1 entre les scènes qui ont assez de paires
    counts = balanced_counts([50, 50, 50], 100, rng)
    assert counts.sum() == 100 and counts.max() - counts.min() <= 1
    # pas assez de candidates : on prend tout
    np.testing.assert_array_equal(balanced_counts([3, 2], 10, rng), [3, 2])


def test_sample_per_level_balanced_by_scene():
    df = pd.DataFrame({"level": ["easy"] * 120, "scene": ["big"] * 100 + ["s1"] * 10 + ["s2"] * 10, "id": range(120)})
    a = sample_per_level(df, ["easy"], 30, seed=0, balance_scenes=True)
    assert a["scene"].value_counts().to_dict() == {"big": 10, "s1": 10, "s2": 10}
    pd.testing.assert_frame_equal(a, sample_per_level(df, ["easy"], 30, seed=0, balance_scenes=True))
