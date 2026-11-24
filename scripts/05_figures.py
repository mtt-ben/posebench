"""Étape 6 : figures du rapport et des slides -> results/figures/ (versionnées).

À partir de results/poses.csv et results/tables/ (lancer 04_metrics.py avant) :
1. auc_curves.png : courbes cumulées « part des paires dont l'erreur de pose est < x » (0 à 20°),
   ETH3D | C3VD. L'AUC@x est l'aire sous cette courbe entre 0 et x, divisée par x. Sur C3VD, courbe
   grise = désaccord entre la vérité terrain et une pose PnP indépendante (profondeur + matches RoMa,
   scripts/checks/c3vd_gt_precision.py) : ordre de grandeur du bruit de la vérité terrain (affichée ou non
   selon la langue : figures.gt_noise_curve dans la config ; retirée de la version anglaise) ;
   + auc_curves_eth3d.png et auc_curves_c3vd.png : les mêmes panneaux en deux images séparées (une slide
   par dataset), même échelle verticale (0-100 %) pour pouvoir les comparer ;
2. domain_gap.png : écart de domaine par méthode (AUC@10 C3VD − AUC@10 ETH3D, en points) ;
3. auc_by_level.png : AUC@10 par niveau de difficulté, ETH3D | C3VD ;
5. c3vd_robustness.png (si results/tables/c3vd_drift_check.csv existe) : AUC@10 C3VD de chaque méthode
   sur toutes les paires, sans les paires à plus de 100 images d'écart, sans la vidéo trans_t2_c
   (scripts/checks/c3vd_drift_check.py) : le classement tient-il sans la dérive de la vérité terrain ?
4. c3vd_error_vs_baseline.png : erreur de direction de translation sur C3VD en fonction de la distance
   parcourue, une case par méthode ; courbe grise = erreur que produirait à elle seule une erreur de
   position de 0,36 mm (écart médian mesuré entre vérité terrain et PnP).

Couleurs, ordre et noms des méthodes : section `figures` de configs/default.yaml.
Usage : python scripts/05_figures.py [--lang en]   (en : textes en anglais -> results/figures/en/)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from posebench.config import REPO_ROOT, load_config
from posebench.loading import read_pairs
from posebench.plotting import (GRID, INK, MUTED, LANGS, apply_style, color, label, lang_dir, level_label, methods,
                                num, spread_labels)

DATASETS = ["eth3d", "c3vd"]
LEVELS = ["easy", "medium", "hard"]

# tous les textes des figures, en français et en anglais ({...} = valeurs remplies au moment du dessin)
TEXT = {
    "fr": dict(
        gt_noise="bruit de la\nvérité terrain",
        pose_error_axis="Erreur de pose (°), max(rotation, direction de t)",
        pairs_below="Paires sous l'erreur (%)",
        curves_title="Part des paires bien estimées en fonction de l'erreur tolérée   (entre parenthèses : AUC@10°)",
        curves_title_single="Part des paires bien estimées selon l'erreur tolérée\n(entre parenthèses : AUC@10°)",
        gap_bar="{v} points   ({a} → {b})",
        gap_axis="Écart de domaine = AUC@10° C3VD − AUC@10° ETH3D (points de %)",
        gap_title="Perte d'AUC@10° en passant des photos naturelles à l'endoscopie",
        level_eth3d="ETH3D : angle de vue 5-10° / 10-20° / 20-30°",
        level_c3vd="C3VD : distance parcourue 1-3 / 3-6 / 6-12 mm",
        level_title="AUC@10° par niveau de difficulté (les niveaux ne sont pas équivalents entre datasets)",
        distance_axis="Distance parcourue (mm)",
        t_error_axis="Erreur de direction de t (°)",
        gt_pos_note="erreur due à {mm} mm\nd'erreur de position",
        baseline_title="C3VD : plus le déplacement est court, plus la direction de t est imprécise (même pour RoMa)",
        robust_summary="profondes {lo}–{hi}\nSIFT {sift}",
        subsets={"toutes": "toutes les paires"},
        robust_axis="AUC@10° sur C3VD (%)",
        robust_title="Sans les paires suspectes, les 3 méthodes profondes se rapprochent ; SIFT reste loin",
    ),
    "en": dict(
        gt_noise="ground-truth\nnoise",
        pose_error_axis="Pose error (°), max(rotation, direction of t)",
        pairs_below="Pairs below the error (%)",
        curves_title="Fraction of correctly estimated pairs vs. tolerated error   (in brackets: AUC@10°)",
        curves_title_single="Fraction of correctly estimated pairs vs. tolerated error\n(in brackets: AUC@10°)",
        gap_bar="{v} points   ({a} → {b})",
        gap_axis="Domain gap = AUC@10° C3VD − AUC@10° ETH3D (percentage points)",
        gap_title="AUC@10° lost when going from natural photos to endoscopy",
        level_eth3d="ETH3D: viewing angle 5-10° / 10-20° / 20-30°",
        level_c3vd="C3VD: distance travelled 1-3 / 3-6 / 6-12 mm",
        level_title="AUC@10° by difficulty level (levels are not equivalent between datasets)",
        distance_axis="Distance travelled (mm)",
        t_error_axis="Translation direction error (°)",
        gt_pos_note="error caused by {mm} mm\nof position error",
        baseline_title="C3VD: the shorter the motion, the less accurate the direction of t (even for RoMa)",
        robust_summary="deep {lo}–{hi}\nSIFT {sift}",
        # noms des sous-ensembles écrits par scripts/checks/c3vd_drift_check.py (en français)
        subsets={"toutes": "all pairs", "sans trans_t2_c": "without trans_t2_c"},
        robust_axis="AUC@10° on C3VD (%)",
        robust_title="Without the suspicious pairs, the 3 deep methods get closer; SIFT stays far behind",
    ),
}


def subset_name(sub, lang):
    """Nom affiché d'un sous-ensemble de c3vd_drift_check.csv (« écart <= N images » -> « gap <= N frames »)."""
    names = TEXT[lang]["subsets"]
    if sub in names:
        return names[sub]
    if lang == "en" and sub.startswith("écart <= "):
        return sub.replace("écart <= ", "gap <= ").replace(" images", " frames")
    return sub


def cumulative(errors, x):
    """Part (%) des paires dont l'erreur est <= chaque valeur de x."""
    e = np.sort(np.asarray(errors, float))
    return 100.0 * np.searchsorted(e, x, side="right") / len(e)


def auc10(metrics, ds, m, level):
    """AUC@10 (0-1) d'une ligne de metrics.csv."""
    row = metrics[(metrics["dataset"] == ds) & (metrics["method"] == m) & (metrics["level"] == level)]
    return float(row["auc@10"].item())


def end_labels(ax, x_end, ys, texts, colors, min_gap, x_pad):
    """Noms écrits au bout des courbes (décalés pour ne pas se chevaucher)."""
    for y, yl, text, c in zip(ys, spread_labels(ys, min_gap), texts, colors):
        ax.annotate(text, xy=(x_end, y), xytext=(x_end + x_pad, yl), va="center",
                    ha="left", fontsize=12, color="#2b2b29",
                    arrowprops=dict(arrowstyle="-", color=c, lw=1, shrinkA=0, shrinkB=2))


def draw_auc_panel(ax, poses, metrics, gt_noise, cfg, ds, lang):
    """Un panneau de courbes cumulées (un dataset), avec l'AUC@10 au bout de chaque courbe."""
    fcfg, txt = cfg["figures"], TEXT[lang]
    x = np.linspace(0, fcfg["curve_max_deg"], 801)
    d = poses[poses["dataset"] == ds]
    ms = methods(cfg, d["method"])
    ends, texts = [], []
    for m in ms:
        y = cumulative(d.loc[d["method"] == m, "pose_error_deg"], x)
        ax.plot(x, y, color=color(cfg, m), lw=2.2, label=label(cfg, m))
        auc = auc10(metrics, ds, m, "all")
        ends.append(y[-1])
        texts.append(f"{label(cfg, m)}  ({num(100 * auc, 1, lang)})")
    if ds == "c3vd" and gt_noise is not None and fcfg["gt_noise_curve"][lang]:
        y = cumulative(gt_noise, x)
        ax.plot(x, y, color=MUTED, lw=1.8, ls="--")
        i = np.searchsorted(y, 50)
        ax.annotate(txt["gt_noise"], xy=(x[i], 50), xytext=(x[i] + 2.2, 30), fontsize=11,
                    color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    end_labels(ax, x[-1], ends, texts, [color(cfg, m) for m in ms], min_gap=6.5, x_pad=1.0)
    for t in cfg["metrics"]["auc_thresholds"]:
        ax.axvline(t, color=GRID, lw=1.4, zorder=0)
    ax.set_title(fcfg["dataset_labels"][ds], loc="left", fontweight="bold")
    ax.set_xlim(0, fcfg["curve_max_deg"])
    ax.set_ylim(0, 101)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel(txt["pose_error_axis"])


def fig_auc_curves(poses, metrics, gt_noise, cfg, out, lang="fr"):
    """Les deux datasets côte à côte."""
    txt = TEXT[lang]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        draw_auc_panel(ax, poses, metrics, gt_noise, cfg, ds, lang)
    axes[0].set_ylabel(txt["pairs_below"])
    fig.suptitle(txt["curves_title"], x=0.06, ha="left", fontsize=14, color=MUTED)
    fig.tight_layout(w_pad=5)
    fig.savefig(out, dpi=cfg["figures"]["dpi"])
    plt.close(fig)


def fig_auc_curves_single(poses, metrics, gt_noise, cfg, ds, out, lang="fr"):
    """Un seul dataset par image (même taille de panneau et même échelle que la figure double)."""
    txt = TEXT[lang]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    draw_auc_panel(ax, poses, metrics, gt_noise, cfg, ds, lang)
    ax.set_ylabel(txt["pairs_below"])
    fig.suptitle(txt["curves_title_single"], x=0.02, ha="left", fontsize=13, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=cfg["figures"]["dpi"])
    plt.close(fig)


def fig_domain_gap(gaps, cfg, out, lang="fr"):
    fcfg, txt = cfg["figures"], TEXT[lang]
    ms = methods(cfg, gaps["method"])
    g = gaps.set_index("method").loc[ms]
    vals = 100 * g["domain_gap_auc@10"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ypos = np.arange(len(ms))[::-1]
    ax.barh(ypos, vals, height=0.6, color=[color(cfg, m) for m in ms], edgecolor="white", linewidth=2)
    for y, v, m in zip(ypos, vals, ms):
        r = g.loc[m]
        ax.text(v - 1, y, txt["gap_bar"].format(v=num(v, 1, lang), a=num(100 * r["auc@10_eth3d"], 1, lang),
                                               b=num(100 * r["auc@10_c3vd"], 1, lang)),
                va="center", ha="right", fontsize=12, color="#2b2b29")
    ax.set_yticks(ypos, [label(cfg, m) for m in ms])
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlim(min(vals.min() * 1.6, -10), 0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(txt["gap_axis"])
    ax.set_title(txt["gap_title"], loc="left",
                 fontsize=14, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=fcfg["dpi"])
    plt.close(fig)


def fig_auc_by_level(metrics, cfg, out, lang="fr"):
    fcfg, txt = cfg["figures"], TEXT[lang]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    xs = np.arange(len(LEVELS))
    for ax, ds in zip(axes, DATASETS):
        d = metrics[metrics["dataset"] == ds]
        ms = methods(cfg, d["method"])
        ends = []
        for m in ms:
            y = [100 * auc10(d, ds, m, lv) for lv in LEVELS]
            ax.plot(xs, y, color=color(cfg, m), lw=2.2, marker="o", ms=8, mec="white", mew=1.5)
            ends.append(y[-1])
        end_labels(ax, xs[-1], ends, [label(cfg, m) for m in ms], [color(cfg, m) for m in ms], min_gap=6, x_pad=0.12)
        ax.set_xticks(xs, [level_label(cfg, lv, lang) for lv in LEVELS])
        ax.set_xlim(-0.2, len(LEVELS) - 1 + 0.75)
        ax.set_ylim(0, 101)
        ax.grid(axis="x", visible=False)
        ax.set_title(fcfg["dataset_labels"][ds], loc="left", fontweight="bold")
    axes[0].set_xlabel(txt["level_eth3d"])
    axes[1].set_xlabel(txt["level_c3vd"])
    axes[0].set_ylabel("AUC@10° (%)")
    fig.suptitle(txt["level_title"],
                 x=0.06, ha="left", fontsize=14, color=MUTED)
    fig.tight_layout(w_pad=4)
    fig.savefig(out, dpi=fcfg["dpi"])
    plt.close(fig)


def fig_error_vs_baseline(poses, cfg, gt_pos_mm, out, lang="fr"):
    fcfg, txt = cfg["figures"], TEXT[lang]
    pairs = read_pairs(cfg, "c3vd")[["pair_id", "baseline"]]
    d = poses[poses["dataset"] == "c3vd"].merge(pairs, on="pair_id")
    ms = methods(cfg, d["method"])
    fig, axes = plt.subplots(1, len(ms), figsize=(14, 4.3), sharex=True, sharey=True)
    b = np.linspace(1, 12, 200)
    ref = np.degrees(np.arctan(gt_pos_mm / b))  # erreur max. due à une erreur de position gt_pos_mm
    for ax, m in zip(axes, ms):
        dm = d[d["method"] == m]
        ax.scatter(dm["baseline"], dm["err_t_deg"].clip(upper=90), s=14, color=color(cfg, m), alpha=0.6,
                   edgecolors="none")
        ax.plot(b, ref, color=MUTED, lw=1.6, ls="--")
        ax.set_title(label(cfg, m), loc="left", fontweight="bold")
        ax.set_yscale("log")
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.set_xlabel(txt["distance_axis"])
    axes[0].set_ylabel(txt["t_error_axis"])
    axes[0].set_yticks([0.3, 1, 3, 10, 30, 90], [num(0.3, 1, lang), "1", "3", "10", "30", "90"])
    axes[0].annotate(txt["gt_pos_note"].format(mm=num(gt_pos_mm, 2, lang)), xy=(4, ref[54]),
                      xytext=(5.5, 20), fontsize=10.5, color=MUTED,
                      arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    fig.suptitle(txt["baseline_title"],
                 x=0.04, ha="left", fontsize=14, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=fcfg["dpi"])
    plt.close(fig)


def fig_robustness(drift, cfg, out, lang="fr"):
    """Diagramme en points : une ligne par sous-ensemble de paires, un point par méthode."""
    fcfg, txt = cfg["figures"], TEXT[lang]
    subsets = list(dict.fromkeys(drift["subset"]))  # ordre du fichier : toutes, écart <= N, sans trans_t2_c
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for row, sub in enumerate(subsets):
        d = drift[drift["subset"] == sub]
        y = len(subsets) - 1 - row
        ax.axhline(y, color=GRID, lw=1, zorder=0)
        for m in methods(cfg, d["method"]):
            v = 100 * d.loc[d["method"] == m, "auc@10"].item()
            ax.scatter(v, y, s=130, color=color(cfg, m), edgecolors="white", linewidths=2, zorder=3,
                       label=label(cfg, m) if row == 0 else None)
        # résumé au bout de la ligne : fourchette des méthodes profondes, puis SIFT
        deep = 100 * d.loc[d["method"] != "sift", "auc@10"]
        sift = 100 * d.loc[d["method"] == "sift", "auc@10"].item()
        ax.text(84, y, txt["robust_summary"].format(lo=num(deep.min(), 1, lang), hi=num(deep.max(), 1, lang),
                                                    sift=num(sift, 1, lang)), va="center",
                fontsize=11, color=INK)
    n = drift.drop_duplicates("subset").set_index("subset")["n_pairs"]
    ax.set_yticks(range(len(subsets))[::-1], [f"{subset_name(s, lang)}  ({n[s]})" for s in subsets])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_ylim(-0.6, len(subsets) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(txt["robust_axis"])
    ax.legend(loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0, 1.0), fontsize=12)
    fig.suptitle(txt["robust_title"],
                 x=0.02, ha="left", y=1.0, fontsize=14, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=fcfg["dpi"])
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=LANGS, default="fr", help="langue des textes (en -> results/figures/en/)")
    lang = parser.parse_args().lang
    cfg = load_config()
    apply_style()
    tables = REPO_ROOT / cfg["outputs"]["tables_dir"]
    out_dir = lang_dir(REPO_ROOT / cfg["outputs"]["figures_dir"], lang)
    out_dir.mkdir(parents=True, exist_ok=True)
    poses = pd.read_csv(REPO_ROOT / cfg["outputs"]["poses_csv"])
    metrics = pd.read_csv(tables / "metrics.csv")
    gaps = pd.read_csv(tables / "domain_gap.csv")
    gt_file = tables / "c3vd_gt_precision.csv"
    gt = pd.read_csv(gt_file) if gt_file.exists() else None
    gt_noise = None if gt is None else np.maximum(gt["pnp_vs_gt_R_deg"], gt["pnp_vs_gt_t_deg"])

    fig_auc_curves(poses, metrics, gt_noise, cfg, out_dir / "auc_curves.png", lang)
    for ds in DATASETS:
        fig_auc_curves_single(poses, metrics, gt_noise, cfg, ds, out_dir / f"auc_curves_{ds}.png", lang)
    fig_domain_gap(gaps, cfg, out_dir / "domain_gap.png", lang)
    fig_auc_by_level(metrics, cfg, out_dir / "auc_by_level.png", lang)
    done = ["auc_curves.png", "auc_curves_eth3d.png", "auc_curves_c3vd.png", "domain_gap.png", "auc_by_level.png"]
    if gt is not None:
        fig_error_vs_baseline(poses, cfg, float(gt["pnp_vs_gt_pos_mm"].median()),
                              out_dir / "c3vd_error_vs_baseline.png", lang)
        done.append("c3vd_error_vs_baseline.png")
    else:
        print("ATTENTION : c3vd_gt_precision.csv absent -> pas de courbe de bruit ni de figure 4 "
              "(lancer scripts/checks/c3vd_gt_precision.py)")
    drift_file = tables / "c3vd_drift_check.csv"
    if drift_file.exists():
        fig_robustness(pd.read_csv(drift_file), cfg, out_dir / "c3vd_robustness.png", lang)
        done.append("c3vd_robustness.png")
    print(f"-> {out_dir.relative_to(REPO_ROOT)}/ : " + ", ".join(done))


if __name__ == "__main__":
    main()
