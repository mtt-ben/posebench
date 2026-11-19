"""Tests de geometry.py : conventions de pose, erreurs angulaires, mise à l'échelle de K."""

import numpy as np
import pytest

from posebench.geometry import (
    angle_between_deg,
    epipolar_distance_px,
    quaternion_to_rotation,
    relative_pose_from_cam_to_world,
    relative_pose_from_world_to_cam,
    rotation_error_deg,
    scale_intrinsics,
    translation_error_deg,
    viewing_direction_cam_to_world,
    viewing_direction_world_to_cam,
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


def test_quaternion_to_rotation_matches_rodrigues():
    from scipy.spatial.transform import Rotation

    R_ref = rotation_from_axis_angle([0.3, -1.0, 0.5], 37.0)
    x, y, z, w = Rotation.from_matrix(R_ref).as_quat()  # scipy : ordre (x, y, z, w)
    np.testing.assert_allclose(quaternion_to_rotation(w, x, y, z), R_ref, atol=1e-12)
    # le signe du quaternion ne change pas la rotation ; un quaternion non normalisé non plus
    np.testing.assert_allclose(quaternion_to_rotation(-2 * w, -2 * x, -2 * y, -2 * z), R_ref, atol=1e-12)
    np.testing.assert_allclose(quaternion_to_rotation(1, 0, 0, 0), np.eye(3))


def test_viewing_directions_agree_between_conventions():
    # même caméra décrite dans les deux conventions -> même direction de visée
    R = rotation_from_axis_angle([1.0, 2.0, 0.5], 50.0)  # monde -> caméra
    t = np.array([0.4, -1.0, 2.0])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, -R.T @ t  # caméra -> monde
    d1, d2 = viewing_direction_world_to_cam(R), viewing_direction_cam_to_world(T)
    np.testing.assert_allclose(d1, d2, atol=1e-12)
    # un point devant la caméra, sur son axe, a bien z > 0 dans le repère caméra
    centre = -R.T @ t
    assert (R @ (centre + 3 * d1) + t)[2] == pytest.approx(3.0)


def test_angle_between_deg():
    assert angle_between_deg([1, 0, 0], [0, 2, 0]) == pytest.approx(90.0)
    assert angle_between_deg([1, 0, 0], [1, 0, 0]) == pytest.approx(0.0)
    assert angle_between_deg([1, 0, 0], [-3, 0, 0]) == pytest.approx(180.0)
    # deux caméras tournées de 20° autour de l'axe y : directions de visée à 20°
    R2 = rotation_from_axis_angle([0, 1, 0], 20.0)
    assert angle_between_deg(viewing_direction_world_to_cam(np.eye(3)),
                             viewing_direction_world_to_cam(R2)) == pytest.approx(20.0)


def test_epipolar_distance_zero_for_true_matches_and_large_for_shifted():
    """Vrais matches + vraie pose -> distance ~0 ; point 2 décalé perpendiculairement -> grande distance."""
    rng = np.random.default_rng(3)
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    X = rng.uniform([-2, -2, 6], [2, 2, 10], size=(50, 3))
    R = rotation_from_axis_angle([0, 1, 0], 10)
    t = np.array([1.0, 0.0, 0.0])  # mouvement latéral : lignes épipolaires presque horizontales
    pts1 = project(K, np.eye(3), np.zeros(3), X)
    pts2 = project(K, R, t, X)
    d = epipolar_distance_px(pts1, pts2, K, K, R, t)
    assert d.max() < 1e-6
    # l'échelle de t ne change rien (seule sa direction compte)
    assert np.allclose(epipolar_distance_px(pts1, pts2, K, K, R, 5 * t), d, atol=1e-9)
    # décalage vertical de 4 px, perpendiculaire aux lignes : il doit se voir
    d_shift = epipolar_distance_px(pts1, pts2 + [0.0, 4.0], K, K, R, t)
    assert np.all(d_shift > 2.0)
