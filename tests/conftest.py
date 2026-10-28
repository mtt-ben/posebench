"""Outils partagés par les tests : scène synthétique (points 3D + deux caméras de pose connue)."""

import cv2
import numpy as np
import pytest

from posebench.config import load_config


def rotation_from_axis_angle(axis, angle_deg):
    """Matrice de rotation d'angle angle_deg autour de l'axe donné."""
    axis = np.asarray(axis, float)
    rvec = axis / np.linalg.norm(axis) * np.radians(angle_deg)
    return cv2.Rodrigues(rvec)[0]


def project(K, R, t, X):
    """Projette des points 3D du monde (N, 3) dans une caméra monde -> caméra (R, t)."""
    Xc = X @ R.T + t
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3]


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def scene():
    """500 points 3D devant deux caméras ; caméra 1 = repère du monde.

    La caméra 2 est tournée de 12° et déplacée d'environ 1 unité (profondeur des points : 4 à 8).
    """
    rng = np.random.default_rng(0)
    n = 500
    X = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(4, 8, n)])
    K = np.array([[800.0, 0, 512], [0, 800.0, 384], [0, 0, 1]])
    R1, t1 = np.eye(3), np.zeros(3)
    R2 = rotation_from_axis_angle([0.2, 1.0, 0.1], 12.0)
    t2 = np.array([-1.0, 0.1, 0.2])
    return {
        "X": X, "K": K, "R1": R1, "t1": t1, "R2": R2, "t2": t2,
        "pts1": project(K, R1, t1, X), "pts2": project(K, R2, t2, X),
    }
