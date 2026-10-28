"""Graphiques de répartition des erreurs des contrôles C3VD de l'étape 2b.

Recalcule les erreurs avec les fonctions de c3vd_check.py (mêmes paires, même SIFT) et
produit 4 figures dans results/figures/checks/ (explications : results/README.md) :
- c3vd_errors_transfer.png  : transfert par la profondeur, bonne vs mauvaise convention
- c3vd_errors_lowe.png      : même chose (bonne convention) selon la sévérité du test de Lowe
- c3vd_errors_pose.png      : erreurs de rotation et de translation de SIFT + estimate.py, paire par paire
- c3vd_errors_epipolar.png  : distance point - ligne épipolaire sur les 2 paires dessinées

Usage : python scripts/checks/c3vd_error_plots.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).parent))
from c3vd_check import (  # noqa: E402
    EPIPOLAR_PAIRS, GAP, MOVING_RANGE, N_PAIRS, OUT_DIR, VIDEO,
    read_depth_mm, sift_matches, skew, transfer_error_px,
)

from posebench.config import REPO_ROOT, load_config  # noqa: E402
from posebench.datasets.c3vd import load_video  # noqa: E402
from posebench.datasets.c3vd_undistort import load_omni_calibration  # noqa: E402
from posebench.estimate import estimate_relative_pose  # noqa: E402
from posebench.geometry import (  # noqa: E402
    relative_pose_from_cam_to_world, rotation_error_deg, translation_error_deg,
)

# Couleurs : palette de référence (bleu = bonne convention / vérité terrain, orange = mauvaise)
GOOD, BAD = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#2b2b29", "#6b6a65", "#e4e3de"
GOOD_PX = 3  # seuil « bien placé » utilisé dans les textes


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)


def log_bins(lo=0.1, hi=1000, n=40):
    return np.logspace(np.log10(lo), np.log10(hi), n)


def mark_clipped(ax, err, hi=1000):
    """Les erreurs >= hi sont regroupées dans la dernière barre : on l'écrit au-dessus."""
    n = int(np.sum(err >= hi))
    if n:
        ax.annotate(f"{n} matches\n>= {hi} px", xy=(hi * 0.85, ax.get_ylim()[1] * 0.97), ha="right", va="top",
                    fontsize=8, color=MUTED)


def plot_transfer(err_good, err_bad):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = log_bins()
    for err, color, name in [(err_good, GOOD, "inv(T2) @ T1"), (err_bad, BAD, "inv(T1) @ T2")]:
        n_far = int(np.sum(err >= 1000))
        ax.hist(np.clip(err, 0.1, 999), bins=bins, histtype="step", linewidth=2, color=color,
                label=f"{name} : médiane {np.median(err):.1f} px, {100 * np.mean(err < GOOD_PX):.0f} % < {GOOD_PX} px"
                      f" ({n_far} matches >= 1000 px dans la dernière barre)")
    ax.axvline(GOOD_PX, color=MUTED, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    style(ax, f"Transfert par la profondeur : {len(err_good)} matches SIFT, {N_PAIRS} paires (i, i+{GAP})",
          "distance entre point transféré et point SIFT (px, échelle log)", "nombre de matches")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "c3vd_errors_transfer.png", dpi=150)
    plt.close(fig)


def plot_lowe(err_by_ratio):
    ratios = list(err_by_ratio)
    fig, axes = plt.subplots(1, len(ratios), figsize=(12, 3.8), sharex=True)
    bins = log_bins()
    for ax, ratio in zip(axes, ratios):
        err = err_by_ratio[ratio]
        ax.hist(np.clip(err, 0.1, 999), bins=bins, color=GOOD, edgecolor="white", linewidth=0.5)
        ax.axvline(GOOD_PX, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xscale("log")
        mark_clipped(ax, err)
        style(ax, f"Lowe {ratio} : {len(err)} matches\nmédiane {np.median(err):.1f} px, "
                  f"{100 * np.mean(err < GOOD_PX):.0f} % < {GOOD_PX} px",
              "erreur de transfert (px, log)", "nombre de matches" if ax is axes[0] else "")
    fig.suptitle("Bonne convention inv(T2) @ T1 : deux bosses = bons matches (gauche) et faux matches SIFT (droite)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "c3vd_errors_lowe.png", dpi=150)
    plt.close(fig)


def plot_pose(starts, rot, trans, inliers):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, err, name in [(axes[0], rot, "rotation"), (axes[1], trans, "direction de translation")]:
        ax.bar(starts, err, width=2, color=GOOD)
        ax.axhline(np.median(err), color=MUTED, linestyle="--", linewidth=1)
        ax.text(starts[-1] + 1.5, np.median(err), f"médiane {np.median(err):.1f}°", color=MUTED, va="bottom", ha="right")
        style(ax, f"Erreur de {name} (SIFT + estimate.py, vérité terrain inv(T2) @ T1)", "", "degrés")
    for x, n in zip(starts, inliers):
        axes[1].text(x, -1, str(n), ha="center", va="top", fontsize=8, color=MUTED)
    axes[1].set_xlabel(f"image de départ i de la paire (i, i+{GAP}) ; petits chiffres = nombre d'inliers RANSAC", color=MUTED)
    axes[1].set_ylim(bottom=-5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "c3vd_errors_pose.png", dpi=150)
    plt.close(fig)


def plot_epipolar(dists):
    fig, axes = plt.subplots(1, len(dists), figsize=(10, 3.8), sharex=True)
    bins = log_bins(0.01, 1000, 40)
    for ax, ((i, j), d) in zip(axes, dists.items()):
        ax.hist(np.clip(d, 0.01, 1000), bins=bins, color=GOOD, edgecolor="white", linewidth=0.5)
        ax.axvline(2, color=MUTED, linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        style(ax, f"Paire ({i}, {j}) : {len(d)} matches\nmédiane {np.median(d):.1f} px, {100 * np.mean(d < 2):.0f} % < 2 px",
              "distance point - ligne épipolaire (px, log)", "nombre de matches" if ax is axes[0] else "")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "c3vd_errors_epipolar.png", dpi=150)
    plt.close(fig)


def main():
    cfg = load_config()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    video = load_video(REPO_ROOT / cfg["c3vd"]["raw_dir"] / VIDEO)
    raw_dir = video["images"][0].parent
    processed_dir = REPO_ROOT / cfg["c3vd"]["processed_dir"] / VIDEO
    K = np.loadtxt(processed_dir / "K.txt")
    calib = load_omni_calibration(REPO_ROOT / cfg["c3vd"]["calibration"])
    starts = np.linspace(MOVING_RANGE[0], MOVING_RANGE[1] - GAP, N_PAIRS).astype(int)
    ratio = cfg["matching"]["sift_ratio"]

    # 1 et 2 : transfert par la profondeur (images brutes)
    err_by_ratio, err_bad = {}, []
    for r in [ratio, 0.7, 0.6]:
        err_good = []
        for i in starts:
            T1, T2 = video["poses"][i], video["poses"][i + GAP]
            pts1, pts2 = sift_matches(cv2.imread(str(video["images"][i])), cv2.imread(str(video["images"][i + GAP])), r)
            depth1 = read_depth_mm(raw_dir / f"{i:04d}_depth.tiff")
            err_good.append(transfer_error_px(pts1, pts2, depth1, *relative_pose_from_cam_to_world(T1, T2), calib))
            if r == ratio:
                err_bad.append(transfer_error_px(pts1, pts2, depth1, *relative_pose_from_cam_to_world(T2, T1), calib))
        err_by_ratio[r] = np.concatenate(err_good)
    plot_transfer(err_by_ratio[ratio], np.concatenate(err_bad))
    plot_lowe(err_by_ratio)

    # 3 : erreurs de pose de SIFT + estimate.py (images corrigées)
    rot, trans, inliers = [], [], []
    for i in starts:
        img1 = cv2.imread(str(processed_dir / f"{i:04d}.png"))
        img2 = cv2.imread(str(processed_dir / f"{i + GAP:04d}.png"))
        pts1, pts2 = sift_matches(img1, img2, ratio)
        est = estimate_relative_pose(pts1, pts2, K, K, cfg["ransac"], cfg["failure"]["min_matches"])
        R_gt, t_gt = relative_pose_from_cam_to_world(video["poses"][i], video["poses"][i + GAP])
        failed = cfg["failure"]["error_if_failed"]
        rot.append(rotation_error_deg(est["R"], R_gt) if est["success"] else failed)
        trans.append(translation_error_deg(est["t"], t_gt) if est["success"] else failed)
        inliers.append(est["n_inliers"])
    plot_pose(starts, np.array(rot), np.array(trans), inliers)

    # 4 : distance aux lignes épipolaires de la vérité terrain
    K_inv = np.linalg.inv(K)
    dists = {}
    for i, j in EPIPOLAR_PAIRS:
        R, t = relative_pose_from_cam_to_world(video["poses"][i], video["poses"][j])
        F = K_inv.T @ skew(t) @ R @ K_inv
        pts1, pts2 = sift_matches(cv2.imread(str(processed_dir / f"{i:04d}.png")),
                                  cv2.imread(str(processed_dir / f"{j:04d}.png")), ratio)
        lines = np.column_stack([pts1, np.ones(len(pts1))]) @ F.T
        dists[(i, j)] = np.abs(np.sum(lines * np.column_stack([pts2, np.ones(len(pts2))]), axis=1)) \
            / np.linalg.norm(lines[:, :2], axis=1)
    plot_epipolar(dists)
    print(f"4 figures c3vd_errors_*.png dans {OUT_DIR}")


if __name__ == "__main__":
    main()
