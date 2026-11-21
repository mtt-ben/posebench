"""Étape 1 : fabrique les paires par difficulté -> data/pairs/eth3d.csv et data/pairs/c3vd.csv.

Critères (tous dans configs/default.yaml, section pairs) :
- ETH3D : niveau d'après l'angle entre les directions de visée ; assez de points 3D communs ;
  pas de photo penchée (rotation maximale) ; paires réparties entre les scènes ;
- C3VD  : niveau d'après la distance parcourue (mm), entre images clés ; recouvrement minimal
  calculé avec la profondeur. Images = versions corrigées (lancer 01b_undistort_c3vd.py avant).
Puis tirage aléatoire (graine fixe) d'au plus per_level paires par niveau.

Sorties : les 2 CSV ; results/figures/pairs_histograms.png ;
results/figures/checks/pairs_<dataset>_<niveau>.png (planches de 10 paires, non versionnées).
Usage : python scripts/01_make_pairs.py
        python scripts/01_make_pairs.py --plot-only [--lang en]
          (redessine seulement l'histogramme à partir des CSV existants, sans refaire les paires ;
           en : textes en anglais -> results/figures/en/pairs_histograms.png)
"""

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from posebench.config import REPO_ROOT, load_config
from posebench.datasets import c3vd, eth3d
from posebench.datasets.c3vd_undistort import build_undistort_maps, load_omni_calibration, undistort_depth
from posebench.plotting import LANGS, lang_dir, level_label
from posebench.pairs import c3vd_candidates, c3vd_keyframes, eth3d_candidates, sample_per_level

try:  # les TIFF de profondeur C3VD déclenchent un avertissement inoffensif à chaque lecture
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

FIG_DIR = REPO_ROOT / "results" / "figures"
CHECK_DIR = FIG_DIR / "checks"
# niveaux ordonnés (facile -> difficile) : une seule teinte, du clair au foncé (palette de référence)
LEVEL_COLORS = {"easy": "#86b6ef", "medium": "#3987e5", "hard": "#184f95"}
# textes de l'histogramme, en français et en anglais (noms des niveaux : section figures de la config)
HIST_TEXT = {
    "fr": dict(view="ETH3D : angle entre les directions de visée (critère)",
               dist="C3VD : distance parcourue par la caméra (critère)",
               rot_eth3d="ETH3D : angle de la rotation relative", rot_c3vd="C3VD : angle de la rotation relative",
               deg="degrés", count="nombre de paires", legend="niveau (nb de paires)"),
    "en": dict(view="ETH3D: angle between the viewing directions (criterion)",
               dist="C3VD: distance travelled by the camera (criterion)",
               rot_eth3d="ETH3D: angle of the relative rotation", rot_c3vd="C3VD: angle of the relative rotation",
               deg="degrees", count="number of pairs", legend="level (number of pairs)"),
}
INK, MUTED, GRID = "#2b2b29", "#6b6a65", "#e4e3de"


def rel(path):
    return str(path.relative_to(REPO_ROOT))


def make_eth3d(cfg):
    pcfg = cfg["pairs"]["eth3d"]
    rows = []
    for scene_dir in eth3d.list_scenes(REPO_ROOT / cfg["eth3d"]["raw_dir"]):
        images = eth3d.load_scene(scene_dir)
        rows += eth3d_candidates(images, scene_dir.name, pcfg["view_angle_bins"], cfg["pairs"]["levels"],
                                 pcfg["min_covisible_points"], pcfg["min_overlap"], pcfg["max_rotation_deg"])
    df = pd.DataFrame(rows)
    df["image1"], df["image2"] = df["image1"].map(rel), df["image2"].map(rel)
    return df


def make_c3vd(cfg):
    pcfg, ccfg = cfg["pairs"]["c3vd"], cfg["c3vd"]
    calib = load_omni_calibration(REPO_ROOT / ccfg["calibration"])
    map_x, map_y, K = build_undistort_maps(calib, cfg["image"]["long_side"], ccfg["undistort_fov_deg"])
    rows = []
    for video_dir in c3vd.list_videos(REPO_ROOT / ccfg["raw_dir"]):
        video = c3vd.load_video(video_dir)
        out_dir = REPO_ROOT / ccfg["processed_dir"] / video["name"]
        # les images corrigées doivent exister et avoir été faites avec le même K
        if not np.allclose(np.loadtxt(out_dir / "K.txt"), K):
            raise RuntimeError(f"{out_dir}/K.txt différent du K de la config : relancer 01b_undistort_c3vd.py")
        paths = [out_dir / f"{p.name.split('_')[0]}.png" for p in video["images"]]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images corrigées manquantes ({missing[0]}) : lancer 01b")
        keyframes = c3vd_keyframes(video["poses"], pcfg["keyframe_min_mm"], pcfg["keyframe_min_deg"])
        depths = {i: undistort_depth(c3vd.read_depth_mm(c3vd.depth_path(video["images"][i])), map_x, map_y)
                  for i in keyframes}
        new = c3vd_candidates(video["name"], video["poses"], paths, depths, K, pcfg["distance_bins_mm"],
                              cfg["pairs"]["levels"], keyframes, pcfg["min_overlap"])
        print(f"  C3VD {video['name']} : {len(video['images'])} images, {len(keyframes)} images clés, "
              f"{len(new)} paires candidates")
        rows += new
    df = pd.DataFrame(rows)
    df["image1"], df["image2"] = df["image1"].map(rel), df["image2"].map(rel)
    return df


def count_table(df, levels):
    table = pd.crosstab(df["scene"], df["level"]).reindex(columns=levels, fill_value=0)
    table.loc["TOTAL"] = table.sum()
    return table


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)


def histograms(pairs, levels, out, cfg, lang="fr"):
    """En haut : la mesure qui définit le niveau ; en bas : l'angle de rotation réel des paires."""
    txt = HIST_TEXT[lang]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    panels = [
        ("eth3d", "view_angle_deg", txt["view"], txt["deg"], 0),
        ("c3vd", "baseline", txt["dist"], "mm", 0),
        ("eth3d", "rotation_deg", txt["rot_eth3d"], txt["deg"], 1),
        ("c3vd", "rotation_deg", txt["rot_c3vd"], txt["deg"], 1),
    ]
    for k, (ds, col, title, unit, row) in enumerate(panels):
        ax = axes[row, k % 2]
        df = pairs[ds]
        bins = np.linspace(0, df[col].max() * 1.02, 40)
        data = [df.loc[df["level"] == lv, col] for lv in levels]
        ax.hist(data, bins=bins, stacked=True, color=[LEVEL_COLORS[lv] for lv in levels],
                label=[f"{level_label(cfg, lv, lang)} ({len(d)})" for lv, d in zip(levels, data)],
                edgecolor="white", linewidth=0.6)
        style(ax, title, unit, txt["count"])
        ax.legend(frameon=False, labelcolor=INK, title=txt["legend"], title_fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def thumbnail(path, height):
    # ETH3D : lecture directement réduite par 8 (rapide) ; C3VD : image corrigée 1024 px
    flag = cv2.IMREAD_REDUCED_COLOR_8 if path.suffix.lower() == ".jpg" else cv2.IMREAD_COLOR
    img = cv2.imread(str(path), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    return cv2.resize(img, (int(round(img.shape[1] * height / img.shape[0])), height), interpolation=cv2.INTER_AREA)


def contact_sheet(df, out, n, seed, height=200):
    """Planche de n paires (une par ligne : image 1 | image 2) avec leurs chiffres."""
    sub = df.sample(n=min(n, len(df)), random_state=seed)
    rows = []
    for _, r in sub.iterrows():
        a, b = thumbnail(REPO_ROOT / r["image1"], height), thumbnail(REPO_ROOT / r["image2"], height)
        gap = np.full((height, 6, 3), 255, np.uint8)
        row = np.hstack([a, gap, b])
        name = lambda p: p.split("/")[-1].split(".")[0]  # noqa: E731
        lines = [f"{r['scene']} {name(r['image1'])}-{name(r['image2'])}",
                 f"vue {r['view_angle_deg']:.1f}  rot {r['rotation_deg']:.1f} deg  "
                 f"dist {r['baseline']:.2f}  recouv {r['overlap']:.2f}"]
        cv2.rectangle(row, (0, 0), (row.shape[1], 36), (0, 0, 0), -1)
        for k, line in enumerate(lines):
            cv2.putText(row, line, (6, 14 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    sheet = np.vstack([np.vstack([r, np.full((6, width, 3), 255, np.uint8)]) for r in rows])
    cv2.imwrite(str(out), sheet)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="redessine l'histogramme depuis les CSV existants")
    parser.add_argument("--lang", choices=LANGS, default="fr", help="langue de l'histogramme (avec --plot-only)")
    args = parser.parse_args()
    cfg = load_config()
    levels, per_level, seed = cfg["pairs"]["levels"], cfg["pairs"]["per_level"], cfg["seed"]
    out_dir = REPO_ROOT / cfg["pairs"]["out_dir"]
    if args.plot_only:
        pairs = {ds: pd.read_csv(out_dir / f"{ds}.csv") for ds in ["eth3d", "c3vd"]}
        fig_dir = lang_dir(FIG_DIR, args.lang)
        fig_dir.mkdir(parents=True, exist_ok=True)
        histograms(pairs, levels, fig_dir / "pairs_histograms.png", cfg, args.lang)
        print(f"-> {rel(fig_dir / 'pairs_histograms.png')}")
        return
    if args.lang != "fr":
        parser.error("--lang en s'utilise avec --plot-only (les paires ne dépendent pas de la langue)")
    out_dir.mkdir(parents=True, exist_ok=True)
    CHECK_DIR.mkdir(parents=True, exist_ok=True)

    print("Paires candidates :")
    candidates = {"eth3d": make_eth3d(cfg), "c3vd": make_c3vd(cfg)}
    pairs = {}
    for ds, cand in candidates.items():
        print(f"\n=== {ds} : candidates par scène et par niveau")
        print(count_table(cand, levels).to_string())
        chosen = sample_per_level(cand, levels, per_level, seed, cfg["pairs"][ds]["balance_scenes"])
        for lv in levels:
            n = (chosen["level"] == lv).sum()
            if n < per_level:
                print(f"  ATTENTION : {lv} n'a que {n} paires (< {per_level})")
        chosen.to_csv(out_dir / f"{ds}.csv", index=False, float_format="%.4f")
        pairs[ds] = chosen
        print(f"\n=== {ds} : paires retenues ({len(chosen)}) -> {rel(out_dir / f'{ds}.csv')}")
        print(count_table(chosen, levels).to_string())
        print(chosen.groupby("level")[["view_angle_deg", "rotation_deg", "baseline", "overlap"]]
              .median().reindex(levels).round(2).rename(columns=lambda c: f"médiane {c}").to_string())
        for lv in levels:
            contact_sheet(chosen[chosen["level"] == lv], CHECK_DIR / f"pairs_{ds}_{lv}.png", 10, seed)

    histograms(pairs, levels, FIG_DIR / "pairs_histograms.png", cfg)
    print(f"\nFigures : {rel(FIG_DIR / 'pairs_histograms.png')} et {rel(CHECK_DIR)}/pairs_*.png")


if __name__ == "__main__":
    main()
