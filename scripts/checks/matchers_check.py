"""Contrôle des 4 matchers (étape 4b) : installation, 1 paire par dataset, temps, mémoire, dessins.

Pour chaque méthode :
1. création du matcher (télécharge les poids la première fois) ;
2. test de convention des coordonnées : une image ETH3D déformée par une transformation connue ;
   chaque match doit tomber là où la transformation l'envoie. Deux transformations :
   - « rotation » : rotation 8°, échelle 0,9, décalage (cas réaliste) ;
   - « échelle 0,5 » : image réduite de moitié. Un décalage d de convention de pixels, présent dans
     les DEUX images, y apparaît comme une erreur d'environ d / 2 (contre ~0,16 d pour la rotation) :
     ce test voit donc une erreur d'un demi-pixel (≈ 0,25 px de décalage médian) ;
3. 1 paire ETH3D et 1 paire C3VD (niveau moyen) : nombre de matches, part des matches compatibles
   avec la vraie pose (distance à la ligne épipolaire < 3 px), temps (2e passage, après « chauffe »)
   et pic de mémoire GPU ; dessin dans results/figures/checks/matches_<méthode>_<dataset>.png.

Usage : python scripts/checks/matchers_check.py [--methods sift roma ...] [--lang en]
(en : titres des dessins en anglais -> results/figures/checks/en/ ; les matchers sont relancés, donc
le temps affiché peut différer légèrement de la version française)
"""

import argparse
import time

import cv2
import numpy as np

from posebench.config import REPO_ROOT, load_config
from posebench.geometry import epipolar_distance_px
from posebench.plotting import LANGS, lang_dir, match_canvas
from posebench.loading import load_pair, read_pairs, subset_per_level
from posebench.matchers import MATCHERS, build_matcher

OUT_DIR = REPO_ROOT / "results" / "figures" / "checks"
EPI_PX = 3.0  # seuil « compatible avec la vraie pose »
# titre des dessins (police OpenCV : pas d'accents)
TITLE = {"fr": "{method} | {pid} | {n} matches, {pct:.0f} % compatibles avec la vraie pose (vert, < {px:.0f} px) | {dt:.2f} s",
         "en": "{method} | {pid} | {n} matches, {pct:.0f} % consistent with the true pose (green, < {px:.0f} px) | {dt:.2f} s"}


def draw_matches(img1, img2, pts1, pts2, good, title, out, n_max=300, seed=0):
    """Image 1 | image 2, au plus n_max matches tirés au hasard : vert = compatible, rouge = non."""
    canvas = match_canvas(img1, img2, pts1, pts2, good, n_max, seed)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(canvas, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), canvas)


def timed_match(matcher, img1, img2):
    matcher.match(img1, img2)  # chauffe (initialisations GPU, compilation...)
    matcher.reset_peak_memory()
    matcher.synchronize()
    t0 = time.perf_counter()
    out = matcher.match(img1, img2)
    matcher.synchronize()
    return out, time.perf_counter() - t0, matcher.peak_memory_mb()


TRANSFORMS = {"rotation": (8.0, 0.9, (20.0, -10.0)), "échelle 0,5": (0.0, 0.5, (0.0, 0.0))}


def homography_test(matcher, img, angle_deg, scale, shift):
    h, w = img.shape[:2]
    c = np.array([(w - 1) / 2, (h - 1) / 2])  # centre de l'image (convention OpenCV)
    a = np.radians(angle_deg)
    A = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    H = np.eye(3)
    H[:2, :2], H[:2, 2] = A, c - A @ c + np.array(shift)
    warped = cv2.warpPerspective(img, H, (w, h))  # convention OpenCV : centres des pixels entiers
    out = matcher.match(img, warped)
    if len(out["pts1"]) == 0:
        return 0, np.nan, np.nan, np.array([np.nan, np.nan])
    pred = cv2.perspectiveTransform(out["pts1"].reshape(-1, 1, 2), H).reshape(-1, 2)
    diff = out["pts2"] - pred
    err = np.linalg.norm(diff, axis=1)
    good = err < 3
    bias = np.median(diff[good], axis=0) if good.any() else np.array([np.nan, np.nan])
    return len(err), np.median(err), good.mean(), bias


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=list(MATCHERS), choices=list(MATCHERS))
    parser.add_argument("--lang", choices=LANGS, default="fr", help="langue des titres des dessins")
    args = parser.parse_args()
    cfg = load_config()
    out_dir = lang_dir(OUT_DIR, args.lang)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {ds: subset_per_level(read_pairs(cfg, ds), 5, cfg["seed"]) for ds in ["eth3d", "c3vd"]}
    pairs = {ds: load_pair(df[df["level"] == "medium"].iloc[0], cfg) for ds, df in rows.items()}
    ids = {ds: df[df["level"] == "medium"].iloc[0]["pair_id"] for ds, df in rows.items()}
    print("Paires de contrôle :", ids)

    for method in args.methods:
        t0 = time.perf_counter()
        matcher = build_matcher(method, cfg)
        print(f"\n== {method} : chargé en {time.perf_counter() - t0:.1f} s ; réglages {matcher.settings()}")
        for tname, params in TRANSFORMS.items():
            n, med, frac, bias = homography_test(matcher, pairs["eth3d"]["img1"], *params)
            print(f"  test de convention ({tname}) : {n} matches, erreur médiane {med:.2f} px, "
                  f"{100 * frac:.0f} % < 3 px, décalage médian des bons matches ({bias[0]:+.2f}, {bias[1]:+.2f}) px")
        for ds, data in pairs.items():
            out, dt, mem = timed_match(matcher, data["img1"], data["img2"])
            d = epipolar_distance_px(out["pts1"], out["pts2"], data["K1"], data["K2"], data["R_gt"], data["t_gt"])
            good = d < EPI_PX
            print(f"  {ds:5s} {ids[ds]} : {len(d)} matches, {100 * good.mean() if len(d) else 0:.0f} % à < {EPI_PX:.0f} px "
                  f"de leur ligne épipolaire, temps {dt:.3f} s, mémoire GPU {mem:.0f} Mo")
            title = TITLE[args.lang].format(method=method, pid=ids[ds], n=len(d), px=EPI_PX, dt=dt,
                                            pct=100 * good.mean() if len(d) else 0)
            draw_matches(data["img1"], data["img2"], out["pts1"], out["pts2"], good, title,
                         out_dir / f"matches_{method}_{ds}.png")
        del matcher


if __name__ == "__main__":
    main()
