"""Test du pipeline complet sur une scène inventée : estimate.py doit retrouver la pose qu'on a fabriquée."""

import numpy as np

from posebench.estimate import estimate_relative_pose
from posebench.geometry import (
    relative_pose_from_world_to_cam,
    rotation_error_deg,
    translation_error_deg,
)


def errors_for(scene, pts1, pts2, config):
    R_gt, t_gt = relative_pose_from_world_to_cam(scene["R1"], scene["t1"], scene["R2"], scene["t2"])
    res = estimate_relative_pose(pts1, pts2, scene["K"], scene["K"],
                                 config["ransac"], config["failure"]["min_matches"])
    assert res["success"]
    return rotation_error_deg(res["R"], R_gt), translation_error_deg(res["t"], t_gt), res


def test_noise_free_recovers_exact_pose(scene, config):
    err_R, err_t, _ = errors_for(scene, scene["pts1"], scene["pts2"], config)
    assert err_R < 0.01
    assert err_t < 0.01


def test_noise_and_outliers(scene, config):
    # 1 px de bruit gaussien + 30 % de faux matches tirés au hasard dans l'image
    rng = np.random.default_rng(1)
    n = len(scene["pts1"])
    pts1 = scene["pts1"] + rng.normal(0, 1.0, (n, 2))
    pts2 = scene["pts2"] + rng.normal(0, 1.0, (n, 2))
    outliers = rng.choice(n, int(0.3 * n), replace=False)
    pts2[outliers] = rng.uniform([0, 0], [1024, 768], (len(outliers), 2))
    err_R, err_t, res = errors_for(scene, pts1, pts2, config)
    assert err_R < 2.0
    assert err_t < 2.0
    # RANSAC doit avoir écarté la plupart des faux matches
    assert res["n_inliers"] <= n - 0.8 * len(outliers)


def test_translation_sign_is_recovered(scene, config):
    # recoverPose choisit le signe de t (points devant les caméras) : le vrai angle doit être petit,
    # pas proche de 180° (ce que masquerait min(angle, 180 - angle))
    R_gt, t_gt = relative_pose_from_world_to_cam(scene["R1"], scene["t1"], scene["R2"], scene["t2"])
    _, _, res = errors_for(scene, scene["pts1"], scene["pts2"], config)
    assert np.dot(res["t"], t_gt) > 0


def test_too_few_matches_is_failure(scene, config):
    res = estimate_relative_pose(scene["pts1"][:4], scene["pts2"][:4], scene["K"], scene["K"],
                                 config["ransac"], config["failure"]["min_matches"])
    assert not res["success"]


def test_random_matches_give_large_error(scene, config):
    # Baseline aléatoire : des matches sans rapport avec la scène ne doivent pas donner une bonne pose
    rng = np.random.default_rng(2)
    pts1 = rng.uniform([0, 0], [1024, 768], (500, 2))
    pts2 = rng.uniform([0, 0], [1024, 768], (500, 2))
    R_gt, t_gt = relative_pose_from_world_to_cam(scene["R1"], scene["t1"], scene["R2"], scene["t2"])
    res = estimate_relative_pose(pts1, pts2, scene["K"], scene["K"],
                                 config["ransac"], config["failure"]["min_matches"])
    if res["success"]:
        assert max(rotation_error_deg(res["R"], R_gt), translation_error_deg(res["t"], t_gt)) > 5.0


def test_different_intrinsics_per_image(scene, config):
    # Image 2 vue par une autre caméra (autre focale, autre centre) : la pose retrouvée doit être la même
    K2 = np.array([[650.0, 0.0, 400.0], [0.0, 640.0, 310.0], [0.0, 0.0, 1.0]])
    K = scene["K"]
    normalized = (scene["pts2"] - K[[0, 1], [2, 2]]) / K[[0, 1], [0, 1]]
    pts2 = normalized * K2[[0, 1], [0, 1]] + K2[[0, 1], [2, 2]]
    R_gt, t_gt = relative_pose_from_world_to_cam(scene["R1"], scene["t1"], scene["R2"], scene["t2"])
    res = estimate_relative_pose(scene["pts1"], pts2, K, K2, config["ransac"], config["failure"]["min_matches"])
    assert res["success"]
    assert rotation_error_deg(res["R"], R_gt) < 0.01
    assert translation_error_deg(res["t"], t_gt) < 0.01


def test_ransac_receives_pixel_units(scene, config, monkeypatch):
    # USAC_MAGSAC d'OpenCV marche moins bien sur des coordonnées normalisées (essais du 11 nov) :
    # on vérifie que les points et le seuil lui sont bien passés en pixels (caméra virtuelle de focale moyenne).
    import cv2

    seen = {}
    original = cv2.findEssentialMat

    def spy(p1, p2, K, **kwargs):
        seen.update(spread=float(np.ptp(p1, axis=0).max()), threshold=kwargs["threshold"], focal=K[0, 0])
        return original(p1, p2, K, **kwargs)

    monkeypatch.setattr(cv2, "findEssentialMat", spy)
    estimate_relative_pose(scene["pts1"], scene["pts2"], scene["K"], scene["K"],
                           config["ransac"], config["failure"]["min_matches"])
    assert seen["threshold"] == config["ransac"]["threshold_px"]
    assert seen["focal"] == scene["K"][0, 0]
    assert seen["spread"] > 50  # étendue des points en pixels (elle vaudrait ~1 en coordonnées normalisées)
