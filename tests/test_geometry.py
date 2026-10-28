"""Tests de geometry.py : conventions de pose, erreurs angulaires, mise à l'échelle de K."""

import numpy as np
import pytest

from posebench.geometry import (
    relative_pose_from_cam_to_world,
    relative_pose_from_world_to_cam,
    rotation_error_deg,
    scale_intrinsics,
    translation_error_deg,
)
from tests.conftest import project, rotation_from_axis_angle


def random_world_to_cam(rng):
    R = rotation_from_axis_angle(rng.normal(size=3), rng.uniform(5, 60))
    return R, rng.normal(size=3)


def to_cam_to_world(R, t):
    """Matrice 4x4 caméra -> monde (convention C3VD) correspondant à une pose monde -> caméra."""
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t
    return T


def test_world_to_cam_convention_maps_points():
    # Un point vu par la caméra 1, transporté par (R_rel, t_rel), doit tomber sur le même point vu par la caméra 2
    rng = np.random.default_rng(1)
    R1, t1 = random_world_to_cam(rng)
    R2, t2 = random_world_to_cam(rng)
    X = rng.normal(size=(20, 3))
    R_rel, t_rel = relative_pose_from_world_to_cam(R1, t1, R2, t2)
    X1 = X @ R1.T + t1
    X2 = X @ R2.T + t2
    np.testing.assert_allclose(X1 @ R_rel.T + t_rel, X2, atol=1e-10)


def test_cam_to_world_convention_matches_world_to_cam():
    # Les deux conventions décrivent les mêmes caméras : elles doivent donner la même pose relative
    rng = np.random.default_rng(2)
    R1, t1 = random_world_to_cam(rng)
    R2, t2 = random_world_to_cam(rng)
    R_a, t_a = relative_pose_from_world_to_cam(R1, t1, R2, t2)
    R_b, t_b = relative_pose_from_cam_to_world(to_cam_to_world(R1, t1), to_cam_to_world(R2, t2))
    np.testing.assert_allclose(R_a, R_b, atol=1e-10)
    np.testing.assert_allclose(t_a, t_b, atol=1e-10)


def test_wrong_cam_to_world_order_gives_inverse_pose():
    # inv(T1) @ T2 (la mauvaise convention) donne la pose inverse, donc une erreur non nulle
    rng = np.random.default_rng(3)
    T1 = to_cam_to_world(*random_world_to_cam(rng))
    T2 = to_cam_to_world(*random_world_to_cam(rng))
    R_good, _ = relative_pose_from_cam_to_world(T1, T2)
    R_wrong = (np.linalg.inv(T1) @ T2)[:3, :3]
    np.testing.assert_allclose(R_wrong, R_good.T, atol=1e-10)
    assert rotation_error_deg(R_wrong, R_good) > 1.0


def test_rotation_error_known_angle():
    R = rotation_from_axis_angle([0, 0, 1], 30)
    assert rotation_error_deg(np.eye(3), np.eye(3)) == pytest.approx(0.0, abs=1e-6)
    assert rotation_error_deg(R, np.eye(3)) == pytest.approx(30.0)
    assert rotation_error_deg(np.eye(3), R) == pytest.approx(30.0)


def test_translation_error_ignores_scale_and_sign():
    t = np.array([1.0, 2.0, 3.0])
    assert translation_error_deg(5 * t, t) == pytest.approx(0.0, abs=1e-5)
    assert translation_error_deg(-t, t) == pytest.approx(0.0, abs=1e-5)
    assert translation_error_deg([1, 0, 0], [0, 1, 0]) == pytest.approx(90.0)
    assert translation_error_deg([1, 0, 0], [1, 1, 0]) == pytest.approx(45.0)


def test_translation_error_zero_raises():
    with pytest.raises(ValueError):
        translation_error_deg([0, 0, 0], [1, 0, 0])


def test_scale_intrinsics_matches_resized_projection():
    # Projeter avec K réduit = projeter avec K d'origine puis réduire les pixels
    K = np.array([[1200.0, 0, 960], [0, 1180.0, 540], [0, 0, 1]])
    X = np.random.default_rng(4).uniform([-1, -1, 3], [1, 1, 6], size=(10, 3))
    s = 1024 / 1920
    uv_full = project(K, np.eye(3), np.zeros(3), X)
    uv_small = project(scale_intrinsics(K, s), np.eye(3), np.zeros(3), X)
    np.testing.assert_allclose(uv_small, uv_full * s, atol=1e-9)
