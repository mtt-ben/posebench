"""Avant l'étape 5 : quelle est la précision de la vérité terrain C3VD ? (et convention sur les 4 vidéos)

On utilise les matches d'un matcher précis déjà en cache (RoMa par défaut) sur les paires C3VD du
benchmark (images corrigées, pinhole). Pour chaque paire :

1. Transfert par la profondeur : le point de l'image 1 est placé en 3D avec la carte de profondeur
   (corrigée comme l'image), déplacé avec la pose de vérité terrain, reprojeté dans l'image 2 ;
   on mesure la distance (px) au point trouvé par le matcher. Fait avec inv(T2) @ T1 (notre
   convention) et inv(T1) @ T2 (l'autre) : valide la convention sur chaque vidéo.
2. Pose « PnP » : avec les mêmes points 3D et les points de l'image 2, on calcule la pose qui colle
   le mieux aux matches (cv2.solvePnPRansac), sans utiliser la pose de vérité terrain de l'image 2.
   L'écart entre cette pose et la vérité terrain (rotation en degrés, direction de translation en
   degrés, position en mm) dit de combien la vérité terrain et les images sont en désaccord.
   Le transfert refait avec la pose PnP donne l'erreur propre au matcher (le plancher).

Limite : la profondeur et la pose de l'image 1 viennent du même recalage 3D que la vérité terrain ;
ce test mesure donc la cohérence « pose de l'image 2 / image 2 », pas une erreur absolue.

Usage : python scripts/checks/c3vd_gt_precision.py [--method roma]
"""

import argparse
import copy

import cv2
import numpy as np
import pandas as pd

from posebench.cache import MatchCache
from posebench.config import REPO_ROOT, load_config
from posebench.datasets.c3vd import depth_path, load_video, read_depth_mm
from posebench.datasets.c3vd_undistort import build_undistort_maps, load_omni_calibration, undistort_depth
from posebench.geometry import (relative_pose_from_cam_to_world, rotation_error_deg, rotation_angle_deg,
                                translation_error_deg)
from posebench.loading import read_pairs
from posebench.matchers import MATCHERS, build_matcher

# Paramètres de ce contrôle ponctuel (pas des réglages du benchmark)
PNP_THRESHOLD_PX = 3.0
PNP_MIN_POINTS = 50
OUT_CSV = REPO_ROOT / "results" / "tables" / "c3vd_gt_precision.csv"


def backproject(pts, depth, K):
    """Pixels (N, 2) + carte de profondeur (z, mm) -> points 3D caméra (mm) et masque des points valides."""
    cols, rows = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    inside = (cols >= 0) & (cols < depth.shape[1]) & (rows >= 0) & (rows < depth.shape[0])
    z = np.full(len(pts), np.nan)
    z[inside] = depth[rows[inside], cols[inside]]
    keep = np.isfinite(z)
    xy = (pts[keep] - K[[0, 1], [2, 2]]) / K[[0, 1], [0, 1]]
    return np.column_stack([xy * z[keep, None], z[keep]]), keep


def project(X, K):
    """Points 3D caméra -> pixels (points derrière la caméra -> NaN)."""
    z = np.where(X[:, 2] > 1e-6, X[:, 2], np.nan)
    return X[:, :2] / z[:, None] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]


def transfer_error(X1, pts2, R, t, K):
    return np.linalg.norm(project(X1 @ R.T + t, K) - pts2, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", default="roma", choices=sorted(MATCHERS))
    args = parser.parse_args()
    cfg = load_config()
    # le matcher n'est construit que pour connaître ses réglages (= dossier du cache) : sur CPU, pour
    # ne pas prendre de mémoire GPU à un run en cours (l'appareil n'entre pas dans la clé du cache)
    cpu_cfg = copy.deepcopy(cfg)
    cpu_cfg["matching"]["device"] = "cpu"
    cache = MatchCache(REPO_ROOT / cfg["outputs"]["matches_dir"], build_matcher(args.method, cpu_cfg).settings())
    calib = load_omni_calibration(REPO_ROOT / cfg["c3vd"]["calibration"])
    map_x, map_y, K = build_undistort_maps(calib, cfg["image"]["long_side"], cfg["c3vd"]["undistort_fov_deg"])

    pairs = read_pairs(cfg, "c3vd")
    pairs = pairs[[cache.exists(p) for p in pairs["pair_id"]]]
    print(f"{len(pairs)} paires C3VD avec matches {args.method} en cache")
    videos = {s: load_video(REPO_ROOT / cfg["c3vd"]["raw_dir"] / s) for s in pairs["scene"].unique()}
    rows = []
    for _, row in pairs.iterrows():
        video = videos[row["scene"]]
        i, j = int(row["image1"][-8:-4]), int(row["image2"][-8:-4])
        m = cache.load(row["pair_id"])
        depth1 = undistort_depth(read_depth_mm(depth_path(video["images"][i])), map_x, map_y)
        X1, keep = backproject(m["pts1"], depth1, K)
        pts2 = m["pts2"][keep]
        R_gt, t_gt = relative_pose_from_cam_to_world(video["poses"][i], video["poses"][j])
        R_sw, t_sw = relative_pose_from_cam_to_world(video["poses"][j], video["poses"][i])
        e_gt = transfer_error(X1, pts2, R_gt, t_gt, K)
        e_sw = transfer_error(X1, pts2, R_sw, t_sw, K)
        out = {"pair_id": row["pair_id"], "scene": row["scene"], "level": row["level"], "n": len(X1),
               "baseline_mm": np.linalg.norm(t_gt), "rotation_deg": rotation_angle_deg(R_gt),
               "transfer_gt_px": np.nanmedian(e_gt), "transfer_swapped_px": np.nanmedian(e_sw),
               "gt_below_3px": np.mean(e_gt < 3)}
        if len(X1) >= PNP_MIN_POINTS:
            cv2.setRNGSeed(int(cfg["seed"]))
            ok, rvec, tvec, inl = cv2.solvePnPRansac(X1, pts2, K, None, reprojectionError=PNP_THRESHOLD_PX,
                                                     iterationsCount=1000, confidence=0.9999)
            if ok and inl is not None and len(inl) >= PNP_MIN_POINTS:
                R_p, t_p = cv2.Rodrigues(rvec)[0], tvec.ravel()
                e_p = transfer_error(X1, pts2, R_p, t_p, K)
                good = inl.ravel()  # matches cohérents avec une scène rigide (choisis sans la pose GT)
                # écart de position de la caméra 2 (mm) : centre = -R.T @ t dans le repère caméra 1
                c_pnp, c_gt = -R_p.T @ t_p, -R_gt.T @ t_gt
                d = c_pnp - c_gt  # écart (mm) dans le repère caméra 1 : x droite, y bas, z avant
                dpos = np.linalg.norm(d)
                out.update(dpos_x_mm=d[0], dpos_y_mm=d[1], dpos_z_mm=d[2],
                           pnp_scale=np.linalg.norm(c_pnp) / np.linalg.norm(c_gt))
                out.update(pnp_inlier_frac=len(good) / len(X1), transfer_pnp_px=np.nanmedian(e_p[good]),
                           transfer_gt_good_px=np.nanmedian(e_gt[good]),
                           pnp_vs_gt_R_deg=rotation_error_deg(R_p, R_gt),
                           pnp_vs_gt_t_deg=translation_error_deg(t_p, t_gt), pnp_vs_gt_pos_mm=dpos)
        rows.append(out)
    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, float_format="%.4f")

    cols = ["transfer_gt_px", "transfer_swapped_px", "gt_below_3px", "pnp_inlier_frac", "transfer_pnp_px",
            "transfer_gt_good_px", "pnp_vs_gt_R_deg", "pnp_vs_gt_t_deg", "pnp_vs_gt_pos_mm"]
    with pd.option_context("display.width", 220, "display.max_columns", None):
        for key in ["scene", "level"]:
            print(f"\nMédianes par {key} (px dans l'image corrigée 1024 px, f = {K[0, 0]:.0f} px) :")
            g = df.groupby(key, sort=False)
            print(pd.concat([g.size().rename("paires"), g[cols].median()], axis=1).round(2).to_string())
        print("\nToutes les paires, écart PnP / vérité terrain — quantiles 50 / 75 / 90 / max :")
        print(df[["pnp_vs_gt_R_deg", "pnp_vs_gt_t_deg", "pnp_vs_gt_pos_mm", "transfer_gt_good_px", "transfer_pnp_px"]]
              .quantile([0.5, 0.75, 0.9, 1.0]).round(2).to_string())
        n_bad = int((df["transfer_gt_px"] >= df["transfer_swapped_px"]).sum())
        print(f"\nConvention : inv(T2) @ T1 meilleure que inv(T1) @ T2 sur {len(df) - n_bad} / {len(df)} paires")
    print(f"-> {OUT_CSV.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
