"""Étape 2b : vérifications de C3VD sur données réelles (à lancer après 01b_undistort_c3vd.py).

1. Images avant / après correction de distorsion.
2. Test de convention : 20 paires (i, i+5), SIFT + estimate.py, erreur avec inv(T2) @ T1
   et avec inv(T1) @ T2.
3. Test de transfert par la profondeur : un point SIFT de l'image 1 est placé en 3D avec la
   carte de profondeur, déplacé avec la pose de vérité terrain, reprojeté dans l'image 2 ;
   on mesure la distance (px) au point SIFT correspondant. Contrairement au test 2, ce test
   voit le signe de la translation. On compare aussi les deux ordres possibles de la matrice S.
4. Lignes épipolaires de la vérité terrain sur 2 paires.

Figures dans results/figures/checks/. Usage : python scripts/checks/c3vd_check.py [--lang en]
(en : refait seulement les images avant / après (1.) avec des légendes anglaises -> results/figures/checks/en/)
"""

import argparse
import copy

import cv2
import numpy as np

from posebench.config import REPO_ROOT, load_config
from posebench.datasets.c3vd import load_video, read_depth_mm  # noqa: F401 (réexporté pour c3vd_error_plots)
from posebench.datasets.c3vd_undistort import load_omni_calibration, pixel_to_ray, ray_to_pixel
from posebench.estimate import estimate_relative_pose
from posebench.matchers.sift import SiftMatcher
from posebench.geometry import relative_pose_from_cam_to_world, rotation_error_deg, translation_error_deg
from posebench.plotting import LANGS, lang_dir

# Paramètres de ce contrôle ponctuel (pas des réglages du benchmark)
VIDEO = "trans_t2_a"
MOVING_RANGE = (5, 67)            # images où la caméra bouge vraiment (NOTES.md, étape 2a)
GAP = 5
N_PAIRS = 20
FRAMES_BEFORE_AFTER = [10, 35, 60]
EPIPOLAR_PAIRS = [(20, 30), (45, 55)]
OUT_DIR = REPO_ROOT / "results" / "figures" / "checks"


def sift_matches(img1, img2, ratio):
    """Matches SIFT (le même matcher que le benchmark, matchers/sift.py) avec un test de Lowe donné."""
    cfg = copy.deepcopy(load_config())
    cfg["matching"]["sift_ratio"] = ratio
    out = SiftMatcher(cfg).match(img1, img2)
    return out["pts1"], out["pts2"]


def transfer_error_px(pts1, pts2, depth1, R, t, calib):
    """Distance (px, image brute) entre le point transféré par la profondeur et le point SIFT de l'image 2."""
    rays = pixel_to_ray(pts1, calib)
    rows, cols = np.round(pts1[:, 1]).astype(int), np.round(pts1[:, 0]).astype(int)
    z = depth1[rows, cols]
    keep = np.isfinite(z)
    X1 = rays[keep] * (z[keep] / rays[keep, 2])[:, None]   # point 3D dans la caméra 1 (mm)
    X2 = X1 @ R.T + t
    return np.linalg.norm(ray_to_pixel(X2, calib) - pts2[keep], axis=1)


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


# légendes des images avant / après (police OpenCV : pas d'accents ni de « ° »)
BEFORE_AFTER_TEXT = {"fr": ("brute (fisheye)", "corrigee (pinhole 90 deg)"),
                     "en": ("raw (fisheye)", "undistorted (pinhole 90 deg)")}


def save_before_after(video, processed_dir, out_dir=OUT_DIR, lang="fr"):
    left, right = BEFORE_AFTER_TEXT[lang]
    for i in FRAMES_BEFORE_AFTER:
        raw = cv2.imread(str(video["images"][i]))
        fixed = cv2.imread(str(processed_dir / f"{i:04d}.png"))
        h = fixed.shape[0]
        raw = cv2.resize(raw, (round(raw.shape[1] * h / raw.shape[0]), h))
        canvas = np.hstack([raw, np.full((h, 20, 3), 255, np.uint8), fixed])
        cv2.putText(canvas, left, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        cv2.putText(canvas, right, (raw.shape[1] + 40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        cv2.imwrite(str(out_dir / f"c3vd_undistort_{i:04d}.png"), canvas)


def convention_test(cfg, video, processed_dir, K):
    starts = np.linspace(MOVING_RANGE[0], MOVING_RANGE[1] - GAP, N_PAIRS).astype(int)
    errors = {"inv(T2) @ T1": [], "inv(T1) @ T2": []}
    print(f"\n== Test de convention : {N_PAIRS} paires (i, i+{GAP}), SIFT + estimate.py")
    print("   i   matches inliers | rot / trans (deg) inv(T2)@T1 | rot / trans (deg) inv(T1)@T2 | rot. vraie")
    for i in starts:
        T1, T2 = video["poses"][i], video["poses"][i + GAP]
        img1 = cv2.imread(str(processed_dir / f"{i:04d}.png"))
        img2 = cv2.imread(str(processed_dir / f"{i + GAP:04d}.png"))
        pts1, pts2 = sift_matches(img1, img2, cfg["matching"]["sift_ratio"])
        est = estimate_relative_pose(pts1, pts2, K, K, cfg["ransac"], cfg["failure"]["min_matches"])
        row = []
        for name, (T_a, T_b) in [("inv(T2) @ T1", (T1, T2)), ("inv(T1) @ T2", (T2, T1))]:
            R_gt, t_gt = relative_pose_from_cam_to_world(T_a, T_b)
            if est["success"]:
                e_r, e_t = rotation_error_deg(est["R"], R_gt), translation_error_deg(est["t"], t_gt)
            else:
                e_r = e_t = cfg["failure"]["error_if_failed"]
            errors[name].append(max(e_r, e_t))
            row.append(f"{e_r:6.2f} / {e_t:6.2f}")
        true_rot = rotation_error_deg(np.eye(3), relative_pose_from_cam_to_world(T1, T2)[0])
        print(f"  {i:3d}  {len(pts1):6d} {est['n_inliers']:6d}   |        {row[0]}       |        {row[1]}       | {true_rot:.2f}")
    for name, e in errors.items():
        print(f"  Erreur de pose médiane (max des deux erreurs) avec {name} : {np.median(e):.2f} deg")


def depth_transfer_test(cfg, video, calib):
    raw_dir = video["images"][0].parent
    starts = np.linspace(MOVING_RANGE[0], MOVING_RANGE[1] - GAP, N_PAIRS).astype(int)
    calib_alt = dict(calib, stretch=calib["stretch"].T)  # autre ordre possible de S
    variants = {
        "inv(T2) @ T1, S officiel": (False, calib),
        "inv(T1) @ T2, S officiel": (True, calib),
        "inv(T2) @ T1, S transposé": (False, calib_alt),
    }
    errors = {name: [] for name in variants}
    for i in starts:
        T1, T2 = video["poses"][i], video["poses"][i + GAP]
        img1, img2 = cv2.imread(str(video["images"][i])), cv2.imread(str(video["images"][i + GAP]))
        pts1, pts2 = sift_matches(img1, img2, cfg["matching"]["sift_ratio"])
        depth1 = read_depth_mm(raw_dir / f"{i:04d}_depth.tiff")
        for name, (swap, cal) in variants.items():
            R, t = relative_pose_from_cam_to_world(*((T2, T1) if swap else (T1, T2)))
            errors[name].append(transfer_error_px(pts1, pts2, depth1, R, t, cal))
    print(f"\n== Test de transfert par la profondeur ({N_PAIRS} paires (i, i+{GAP}), SIFT sur images brutes)")
    print("   distance (px) entre point transféré et point SIFT : médiane | % < 3 px")
    for name, e in errors.items():
        e = np.concatenate(e)
        print(f"  {name:28s} : {np.median(e):7.2f} px | {100 * np.mean(e < 3):5.1f} %   ({len(e)} matches)")


def epipolar_figure(cfg, video, processed_dir, K):
    rng = np.random.default_rng(cfg["seed"])
    K_inv = np.linalg.inv(K)
    print("\n== Lignes épipolaires de la vérité terrain (inv(T2) @ T1)")
    for i, j in EPIPOLAR_PAIRS:
        R, t = relative_pose_from_cam_to_world(video["poses"][i], video["poses"][j])
        F = K_inv.T @ skew(t) @ R @ K_inv
        img1 = cv2.imread(str(processed_dir / f"{i:04d}.png"))
        img2 = cv2.imread(str(processed_dir / f"{j:04d}.png"))
        pts1, pts2 = sift_matches(img1, img2, cfg["matching"]["sift_ratio"])
        # distance de chaque point de l'image 2 à la ligne épipolaire de son correspondant
        lines = np.column_stack([pts1, np.ones(len(pts1))]) @ F.T
        dist = np.abs(np.sum(lines * np.column_stack([pts2, np.ones(len(pts2))]), axis=1)) / np.linalg.norm(lines[:, :2], axis=1)
        print(f"  paire ({i}, {j}) : {len(pts1)} matches SIFT ; distance point-ligne médiane {np.median(dist):.2f} px ; "
              f"{100 * np.mean(dist < 2):.0f} % à moins de 2 px")
        # dessin : 15 matches au hasard parmi les matches plausibles (sinon on dessine surtout les faux matches)
        chosen = rng.choice(np.where(dist < 5)[0], size=min(15, int(np.sum(dist < 5))), replace=False)
        w = img1.shape[1]
        for k in chosen:
            color = tuple(int(c) for c in rng.integers(64, 256, 3))
            a, b, c = lines[k]
            cv2.line(img2, (0, int(round(-c / b))), (w, int(round(-(c + a * w) / b))), color, 2)
            cv2.circle(img1, tuple(np.round(pts1[k]).astype(int)), 8, color, 3)
            cv2.circle(img2, tuple(np.round(pts2[k]).astype(int)), 8, color, 3)
        cv2.imwrite(str(OUT_DIR / f"c3vd_epipolar_{i:04d}_{j:04d}.png"),
                    np.hstack([img1, np.full((img1.shape[0], 20, 3), 255, np.uint8), img2]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=LANGS, default="fr", help="en : seulement les images avant / après")
    lang = parser.parse_args().lang
    cfg = load_config()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    video = load_video(REPO_ROOT / cfg["c3vd"]["raw_dir"] / VIDEO)
    processed_dir = REPO_ROOT / cfg["c3vd"]["processed_dir"] / VIDEO
    K = np.loadtxt(processed_dir / "K.txt")
    calib = load_omni_calibration(REPO_ROOT / cfg["c3vd"]["calibration"])

    if lang != "fr":
        out_dir = lang_dir(OUT_DIR, lang)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_before_after(video, processed_dir, out_dir, lang)
        print(f"-> {out_dir}/c3vd_undistort_*.png")
        return
    save_before_after(video, processed_dir)
    convention_test(cfg, video, processed_dir, K)
    depth_transfer_test(cfg, video, calib)
    epipolar_figure(cfg, video, processed_dir, K)
    print(f"\nFigures dans {OUT_DIR}")


if __name__ == "__main__":
    main()
