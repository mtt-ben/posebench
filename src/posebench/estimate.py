"""Estimation de pose : matrice essentielle + RANSAC + recoverPose (OpenCV), mêmes réglages pour tous."""

import cv2
import numpy as np

from posebench.geometry import rotation_error_deg, translation_error_deg
from posebench.metrics import pose_error_deg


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

    # Les deux images peuvent avoir des K différents : on passe en coordonnées normalisées (K retiré),
    # puis on remultiplie par la focale moyenne. On obtient les points d'une caméra « virtuelle » commune
    # (focale = focale moyenne, point principal en (0, 0)) : la géométrie est exactement la même, mais les
    # points et le seuil restent en pixels. C'est nécessaire : USAC_MAGSAC d'OpenCV a des constantes internes
    # prévues pour des pixels et marche moins bien sur des coordonnées normalisées (essais du 11 nov, NOTES.md).
    mean_focal = float(np.mean([K1[0, 0], K1[1, 1], K2[0, 0], K2[1, 1]]))
    v1, v2 = normalize_points(pts1, K1) * mean_focal, normalize_points(pts2, K2) * mean_focal
    K_virtual = np.diag([mean_focal, mean_focal, 1.0])

    method = getattr(cv2, ransac_cfg["method"])
    E, mask = cv2.findEssentialMat(
        v1, v2, K_virtual, method=method,
        prob=ransac_cfg["confidence"], threshold=ransac_cfg["threshold_px"],
        maxIters=ransac_cfg["max_iters"],
    )
    if E is None or mask is None:
        return failure

    # findEssentialMat peut renvoyer plusieurs solutions empilées (3k x 3) :
    # on garde celle qui a le plus de points devant les deux caméras.
    best = failure
    for i in range(0, E.shape[0] - 2, 3):
        n_good, R, t, _ = cv2.recoverPose(E[i:i + 3], v1, v2, K_virtual, mask=mask.copy())
        if n_good > best["n_inliers"]:
            best = {"success": True, "R": R, "t": t.ravel() / np.linalg.norm(t), "n_inliers": int(n_good)}
    return best


def evaluate_matches(matches, gt, cfg):
    """Pose estimée à partir des matches d'une paire, comparée à la vérité terrain.

    matches : pts1, pts2 (pixels), time_s ; gt : K1, K2, R_gt, t_gt (convention recoverPose).
    Graine de RANSAC remise à cfg["seed"] avant l'estimation : même résultat quel que soit l'ordre
    des paires. Échec (trop peu de matches ou pas de pose) : les deux erreurs valent
    failure.error_if_failed (180°), la paire n'est jamais ignorée.
    """
    failed = float(cfg["failure"]["error_if_failed"])
    cv2.setRNGSeed(int(cfg["seed"]))
    res = estimate_relative_pose(matches["pts1"], matches["pts2"], gt["K1"], gt["K2"],
                                 cfg["ransac"], cfg["failure"]["min_matches"])
    if res["success"]:
        err_R = rotation_error_deg(res["R"], gt["R_gt"])
        err_t = translation_error_deg(res["t"], gt["t_gt"])
    else:
        err_R = err_t = failed
    return {
        "n_matches": int(len(matches["pts1"])), "n_inliers": int(res["n_inliers"]), "success": bool(res["success"]),
        "err_R_deg": float(err_R), "err_t_deg": float(err_t),
        "pose_error_deg": pose_error_deg(err_R, err_t, res["success"], failed),
        "match_time_s": float(matches.get("time_s", float("nan"))),
        "gpu_mem_mb": float(matches.get("gpu_mem_mb", float("nan"))),
    }
