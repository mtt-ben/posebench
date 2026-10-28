"""Estimation de pose : matrice essentielle + RANSAC + recoverPose (OpenCV), mêmes réglages pour tous."""

import cv2
import numpy as np


def normalize_points(pts, K):
    """Passe des pixels aux coordonnées normalisées (caméra idéale de focale 1) : K^-1 @ [u, v, 1]."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    K = np.asarray(K, float)
    return (pts - K[[0, 1], [2, 2]]) / K[[0, 1], [0, 1]]


def estimate_relative_pose(pts1, pts2, K1, K2, ransac_cfg, min_matches):
    """Estime la pose relative (R, t) de la caméra 1 vers la caméra 2 à partir des matches.

    pts1, pts2 : tableaux (N, 2) de pixels correspondants ; K1, K2 : matrices caméra 3x3.
    ransac_cfg : section `ransac` de configs/default.yaml ; min_matches : seuil d'échec.
    Renvoie un dictionnaire : success, R, t (direction, norme 1), n_inliers.
    En cas d'échec : success=False, R et t à None.
    """
    failure = {"success": False, "R": None, "t": None, "n_inliers": 0}
    pts1 = np.asarray(pts1, float).reshape(-1, 2)
    pts2 = np.asarray(pts2, float).reshape(-1, 2)
    if len(pts1) < min_matches:
        return failure

    # Les deux images peuvent avoir des K différents : on travaille en coordonnées normalisées,
    # et on convertit le seuil en pixels avec la focale moyenne.
    n1, n2 = normalize_points(pts1, K1), normalize_points(pts2, K2)
    mean_focal = np.mean([K1[0, 0], K1[1, 1], K2[0, 0], K2[1, 1]])
    threshold = ransac_cfg["threshold_px"] / mean_focal

    method = getattr(cv2, ransac_cfg["method"])
    E, mask = cv2.findEssentialMat(
        n1, n2, np.eye(3), method=method,
        prob=ransac_cfg["confidence"], threshold=threshold,
        maxIters=ransac_cfg["max_iters"],
    )
    if E is None or mask is None:
        return failure

    # findEssentialMat peut renvoyer plusieurs solutions empilées (3k x 3) :
    # on garde celle qui a le plus de points devant les deux caméras.
    best = failure
    for i in range(0, E.shape[0] - 2, 3):
        n_good, R, t, _ = cv2.recoverPose(E[i:i + 3], n1, n2, np.eye(3), mask=mask.copy())
        if n_good > best["n_inliers"]:
            best = {"success": True, "R": R, "t": t.ravel() / np.linalg.norm(t), "n_inliers": int(n_good)}
    return best
