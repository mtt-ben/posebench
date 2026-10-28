"""Tests du chargeur C3VD (pose.txt) et de la correction de distorsion omnidirectionnelle."""

import cv2
import numpy as np
import pytest

from posebench.datasets.c3vd import load_poses, load_video
from posebench.datasets.c3vd_undistort import (
    build_undistort_maps,
    pinhole_intrinsics,
    pixel_to_ray,
    ray_to_pixel,
    undistort_image,
)
from tests.conftest import rotation_from_axis_angle

# Copie des valeurs de cfhq190l_omnidirectional_values.txt, pour que les tests tournent
# sans les données (data/ n'est pas versionné).
CALIB = {
    "width": 1350,
    "height": 1080,
    "center": np.array([679.544839263292, 543.975887548343]),
    "poly": np.array([769.243600037458, 0.0, -0.000812770624150226, 6.25674244578925e-07, -1.19662182144280e-09]),
    "stretch": np.array([[0.999986882249990, -0.00296316513429569], [0.00288273829525059, 1.0]]),
}


def test_load_poses_reads_column_major(tmp_path):
    T = np.eye(4)
    T[:3, :3] = rotation_from_axis_angle([1, 2, 3], 40)
    T[:3, 3] = [72.2, 168.7, -40.7]
    # écriture colonne par colonne, comme le code officiel
    (tmp_path / "pose.txt").write_text(",".join(f"{x:.10f}" for x in T.T.ravel()) + "\n")
    poses = load_poses(tmp_path / "pose.txt")
    assert poses.shape == (1, 4, 4)
    np.testing.assert_allclose(poses[0], T, atol=1e-9)


def test_load_video_checks_one_pose_per_image(tmp_path):
    (tmp_path / "pose.txt").write_text(",".join(["0"] * 15 + ["1"]) + "\n")
    for i in range(2):
        (tmp_path / f"{i:04d}_color.png").touch()
    with pytest.raises(ValueError):
        load_video(tmp_path)


def test_center_pixel_is_optical_axis():
    np.testing.assert_allclose(pixel_to_ray(CALIB["center"], CALIB), [[0, 0, 1]], atol=1e-12)


def test_pixel_ray_pixel_round_trip():
    # tous les pixels d'une grille couvrant l'image brute, coins compris
    u, v = np.meshgrid(np.linspace(0, 1349, 60), np.linspace(0, 1079, 50))
    uv = np.column_stack([u.ravel(), v.ravel()])
    back = ray_to_pixel(pixel_to_ray(uv, CALIB), CALIB)
    assert np.abs(back - uv).max() < 0.01


def test_ray_pixel_ray_round_trip():
    rng = np.random.default_rng(0)
    # directions jusqu'à 60° de l'axe optique
    angle = np.radians(rng.uniform(0, 60, 500))
    azimuth = rng.uniform(0, 2 * np.pi, 500)
    rays = np.column_stack([np.sin(angle) * np.cos(azimuth), np.sin(angle) * np.sin(azimuth), np.cos(angle)])
    back = pixel_to_ray(ray_to_pixel(rays, CALIB), CALIB)
    angle_error = np.degrees(np.arccos(np.clip(np.sum(back * rays, axis=1), -1, 1)))
    assert angle_error.max() < 1e-3


def test_pinhole_intrinsics_90_degrees():
    K = pinhole_intrinsics(1024, 90)
    np.testing.assert_allclose(K, [[512, 0, 511.5], [0, 512, 511.5], [0, 0, 1]])


def test_undistort_maps_match_model():
    map_x, map_y, K = build_undistort_maps(CALIB, 256, 90)
    # pixel corrigé (u, v) -> rayon K^-1 (u, v, 1) -> pixel brut : doit être ce que contient la table
    for u, v in [(0, 0), (255, 0), (128, 128), (17, 200)]:
        ray = np.linalg.inv(K) @ [u, v, 1]
        expected = ray_to_pixel(ray, CALIB)[0]
        np.testing.assert_allclose([map_x[v, u], map_y[v, u]], expected, atol=1e-3)


def test_straight_3d_line_becomes_straight_after_undistortion():
    # Une droite 3D est courbée dans l'image brute (fisheye) ; après correction elle doit être droite.
    s = np.linspace(0, 1, 2000)[:, None]
    line = np.array([-12.0, 6.0, 15.0]) + s * np.array([24.0, 3.0, 0.0])
    raw_px = ray_to_pixel(line, CALIB)
    raw = np.zeros((CALIB["height"], CALIB["width"]), np.uint8)
    cv2.polylines(raw, [np.round(raw_px).astype(np.int32)], False, 255, thickness=3)
    # la droite est bien courbée dans l'image brute (sinon le test ne prouverait rien)
    centered = raw_px - raw_px.mean(0)
    assert np.linalg.svd(centered, compute_uv=False)[1] / len(raw_px) ** 0.5 > 5

    map_x, map_y, _ = build_undistort_maps(CALIB, 1024, 90)
    corrected = undistort_image(raw, map_x, map_y).astype(float)
    # centre de la ligne colonne par colonne, puis écart à la meilleure droite
    cols = np.where(corrected.sum(0) > 0)[0][5:-5]
    rows = np.array([np.average(np.arange(1024), weights=corrected[:, c]) for c in cols])
    fit = np.polyfit(cols, rows, 1)
    assert np.abs(rows - np.polyval(fit, cols)).max() < 0.5
